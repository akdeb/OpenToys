import asyncio
import os

import mlx.core as mx
import numpy as np
from mlx_lm import generate as mx_generate
from mlx_lm import stream_generate as mx_stream_generate
from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
from mlx_lm.utils import load as load_llm
from mlx_audio.stt import load as load_stt

from model_profiles import get_llm_profile, get_realtime_profile, get_tts_profile
from sts import MingSTS
from tts import BreezeTTS, ChatterboxTTS, GenericTTS, PhononTTS, Qwen3TTS
from utils import STT, LLM, resolve_local_model_source, strip_reasoning

TTS_ENGINES = {
    "qwen3": Qwen3TTS,
    "chatterbox": ChatterboxTTS,
    "breeze": BreezeTTS,
    "generic": GenericTTS,
    "phonon": PhononTTS,
}

STS_ENGINES = {
    "ming": MingSTS,
}

try:
    from mlx_vlm import generate as mx_vlm_generate
    from mlx_vlm import load as load_vlm
    from mlx_vlm import stream_generate as mx_vlm_stream_generate
except Exception:
    mx_vlm_generate = None
    load_vlm = None
    mx_vlm_stream_generate = None

def _env_flag(name: str) -> bool:
    value = str(os.environ.get(name, "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _env_flag_with_default_true(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return True
    return _env_flag(name)


def _strip_thinking(text: str) -> str:
    return strip_reasoning(text)


def _strip_thinking_keep_ws(text: str) -> str:
    return strip_reasoning(text, trim=False, streaming=True)


def _response_text(response) -> str:
    """Pull the generated text out of whatever the backend returned.

    mlx-vlm >= 0.6 returns a GenerationResult object where older versions
    returned a plain string; str() on it yields the whole dataclass repr
    (logprobs and all), which then flows into TTS. mlx-lm still returns a str.
    """
    if isinstance(response, tuple):
        response = response[0]
    text = getattr(response, "text", None)
    return str(response) if text is None else str(text)


def _is_unsupported_thinking_kw_error(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "unexpected keyword argument 'enable_thinking'" in msg
        or 'unexpected keyword argument "enable_thinking"' in msg
        or "unexpected keyword argument 'thinking_budget'" in msg
        or 'unexpected keyword argument "thinking_budget"' in msg
    )


# Stand-in transcript while a speech-to-speech model is still answering the audio.
STS_PENDING = "[voice]"


class VoicePipeline:
    MIN_UTTERANCE_BYTES = int(16_000 * 2 * 0.4)  # shorter than 0.4 s is noise, not speech

    def __init__(
        self,
        silence_threshold=0.03,
        silence_duration=1.5,
        input_sample_rate=16_000,
        output_sample_rate=24_000,
        streaming_interval=3,
        frame_duration_ms=30,
        stt_model=STT,
        llm_model=LLM,
        tts_ref_audio: str | None = None,
        tts_backend: str = "qwen3-tts",
        sts_backend: str | None = None,
    ):
        self.silence_threshold = silence_threshold
        self.silence_duration = silence_duration
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = output_sample_rate
        self.streaming_interval = streaming_interval
        self.frame_duration_ms = frame_duration_ms

        self.stt_model_id = stt_model
        self.llm_model = llm_model
        self.tts_ref_audio = tts_ref_audio
        self.tts_backend = tts_backend
        self.sts_backend = sts_backend
        self.llm_backend = "lm"
        self.llm = None
        self.tokenizer = None
        self.stt = None
        self.tts = None
        self.sts = None
        # The user's last utterance (16 kHz int16 PCM), kept so a speech-to-speech
        # model can hear it instead of reading the transcript.
        self.last_user_pcm: bytes | None = None
        self.disable_thinking = _env_flag_with_default_true("MLX_DISABLE_THINKING")

        self.llm_lock = asyncio.Lock()
        self.stt_lock = asyncio.Lock()
        self.tts_lock = asyncio.Lock()

    async def init_models(self):
        # A speech-to-speech model does the whole turn, so the chain stays unloaded.
        if get_realtime_profile(self.sts_backend):
            await self._init_sts()
            return
        await self._init_chain()

    async def _init_chain(self):
        if self.llm is None:
            self.llm, self.tokenizer, self.llm_backend = await self.load_llm_backend(
                self.llm_model
            )
        if self.stt is None:
            self.stt = await asyncio.to_thread(lambda: load_stt(resolve_local_model_source(self.stt_model_id), strict=False))
        if self.tts is None:
            await self._init_tts()

    async def _init_sts(self):
        profile = get_realtime_profile(self.sts_backend)
        self.sts_backend = profile.id
        self.sts = STS_ENGINES[profile.engine](
            model_id=profile.repo,
            output_sample_rate=self.output_sample_rate,
            **profile.params,
        )
        await asyncio.to_thread(self.sts.load)

    async def set_sts_backend(self, backend: str | None) -> str | None:
        """Switch to a speech-to-speech model, or back to the chain with None.

        Only one side stays in memory: entering STS drops the LLM, STT and TTS,
        leaving it drops the STS model and loads them again.
        """
        profile = get_realtime_profile(backend)
        async with self.llm_lock, self.stt_lock, self.tts_lock:
            if profile:
                self.llm = self.tokenizer = self.stt = self.tts = None
                mx.clear_cache()
                self.sts_backend = profile.id
                await self._init_sts()
            else:
                self.sts = None
                self.sts_backend = None
                mx.clear_cache()
                await self._init_chain()
        return self.sts_backend

    def _load_llm_backend_sync(self, model_repo: str):
        # Prefer the already-downloaded local snapshot so loading works offline and
        # skips the HF revision check.
        model_repo = resolve_local_model_source(model_repo)

        # Nothing in this project ever sends an image to the LLM, so mlx-lm's
        # text-only path is always the one we want: on a VLM checkpoint it skips the
        # vision tower entirely, which measured ~30% faster decoding on Qwen3.8-27B
        # (11.1 -> 14.5 tok/s, M4 Pro). mlx-vlm stays as the loader fallback, not as a
        # capability choice -- some checkpoints (Muse Glimmer, Gemma 4) have no mlx-lm
        # module at all and load only through it.
        try:
            llm, tokenizer = load_llm(model_repo)
            # Mistral checkpoints load a MistralCommonBackend tokenizer with no `.vocab`,
            # which mlx-lm's default streaming detokenizer needs; the naive one only
            # needs `.decode`.
            if not hasattr(tokenizer._tokenizer, "vocab"):
                tokenizer._detokenizer_class = NaiveStreamingDetokenizer
            return llm, tokenizer, "lm"
        except Exception as lm_error:
            if load_vlm is None:
                raise RuntimeError(
                    f"mlx-lm cannot load {model_repo} ({lm_error}) and mlx-vlm is not "
                    "available as a fallback. Install/update mlx-vlm in the backend "
                    "environment."
                ) from lm_error

            # Some VLM repos need trust_remote_code; try both paths for compatibility.
            trust_remote_code = _env_flag("MLX_TRUST_REMOTE_CODE")
            vlm_errors: list[str] = []
            for trc in [trust_remote_code, True]:
                try:
                    llm, tokenizer = load_vlm(model_repo, trust_remote_code=trc)
                    return llm, tokenizer, "vlm"
                except TypeError:
                    # Older mlx-vlm versions may not accept trust_remote_code.
                    try:
                        llm, tokenizer = load_vlm(model_repo)
                        return llm, tokenizer, "vlm"
                    except Exception as e:
                        vlm_errors.append(str(e))
                except Exception as e:
                    vlm_errors.append(str(e))

            combined = "; ".join([err for err in vlm_errors if err]) or "unknown error"
            raise RuntimeError(
                f"Failed to load {model_repo} with mlx-lm ({lm_error}) "
                f"and with mlx-vlm ({combined})."
            ) from lm_error

    async def load_llm_backend(self, model_repo: str):
        return await asyncio.to_thread(lambda: self._load_llm_backend_sync(model_repo))

    async def _init_tts(self):
        profile = get_tts_profile(self.tts_backend)
        self.tts_backend = profile.id

        self.tts = TTS_ENGINES[profile.engine](
            model_id=profile.repo,
            output_sample_rate=self.output_sample_rate,
            stream=True,
            streaming_interval=self.streaming_interval,
            **profile.params,
        )

        await asyncio.to_thread(self.tts.load)

    @staticmethod
    def _normalize_tts_backend(backend: str | None) -> str:
        return get_tts_profile(backend).id

    async def set_tts_backend(self, backend: str) -> str:
        backend = self._normalize_tts_backend(backend)

        async with self.tts_lock:
            self.tts_backend = backend
            await self._init_tts()
        return backend

    def _messages_to_plain_prompt(
        self, messages, add_generation_prompt: bool = True
    ) -> str:
        lines = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "user")).strip() or "user"
            content = message.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                content = " ".join(p for p in text_parts if p)
            lines.append(f"{role}: {str(content).strip()}")
        if add_generation_prompt:
            lines.append("assistant:")
        return "\n".join(lines).strip()

    def _tokenizer_is_mistral_common(self) -> bool:
        return self.llm_backend == "lm" and not hasattr(
            getattr(self.tokenizer, "_tokenizer", None), "vocab"
        )

    def _apply_chat_template(self, messages, add_generation_prompt: bool, clear_thinking: bool | None):
        prompt = self._render_chat_template(messages, add_generation_prompt, clear_thinking)
        if hasattr(prompt, "keys"):
            prompt = list(prompt["input_ids"])
        prefix = get_llm_profile(self.llm_model).generation_prefix
        if prefix and add_generation_prompt and isinstance(prompt, str):
            prompt += prefix
        return prompt

    def _render_chat_template(self, messages, add_generation_prompt: bool, clear_thinking: bool | None):
        if not hasattr(self.tokenizer, "apply_chat_template"):
            return self._messages_to_plain_prompt(
                messages, add_generation_prompt=add_generation_prompt
            )
        # MistralCommonBackend re-encodes a rendered string as plain text (control
        # tokens like [INST] and </s> stop being special, so generation never hits
        # EOS), so for it we ask for token ids directly.
        base_kwargs = dict(
            tokenize=self._tokenizer_is_mistral_common(),
            add_generation_prompt=add_generation_prompt,
        )

        # Muse Glimmer has no on/off switch for reasoning - its template only takes
        # reasoning_strength, and leaving it unset selects the template default
        # ('high'), which burns the entire token budget on the inaudible analysis
        # channel and returns nothing to speak. So always send a bounded value,
        # including on the paths where thinking is deliberately left enabled.
        # Measured on Muse Glimmer 30B: none=214 analysis tokens, low=239,
        # off=294, unset=300 (no spoken output at all).
        strength = "none" if self.disable_thinking else "low"

        attempts: list[dict] = []
        if self.disable_thinking:
            attempts += [
                {"enable_thinking": False, "thinking_budget": 0, "reasoning_strength": strength},
                {"enable_thinking": False, "reasoning_strength": strength},
                {"enable_thinking": False},
                {"clear_thinking": True, "reasoning_strength": strength},
                {"clear_thinking": True},
            ]
        if clear_thinking is not None:
            attempts += [
                {"clear_thinking": clear_thinking, "reasoning_strength": strength},
                {"clear_thinking": clear_thinking},
            ]
        # Last resorts: bounded reasoning with no other hints, then a bare render.
        attempts += [{"reasoning_strength": strength}, {}]

        for thinking_kwargs in attempts:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, **base_kwargs, **thinking_kwargs
                )
            except TypeError:
                continue

        return self.tokenizer.apply_chat_template(messages, **base_kwargs)

    def _generate(self, prompt: str, max_tokens: int):
        if self.llm_backend == "vlm":
            if mx_vlm_generate is None:
                raise RuntimeError("mlx-vlm generate is unavailable")
            try:
                response = mx_vlm_generate(
                    self.llm,
                    self.tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    verbose=False,
                    enable_thinking=False,
                )
            except TypeError:
                response = mx_vlm_generate(
                    self.llm,
                    self.tokenizer,
                    prompt,
                    max_tokens=max_tokens,
                    verbose=False,
                    enable_thinking=False,
                )
            return _strip_thinking(_response_text(response).strip())

        lm_kwargs = dict(
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=False,
        )
        if self.disable_thinking:
            lm_kwargs["enable_thinking"] = False

        try:
            response = mx_generate(
                self.llm,
                self.tokenizer,
                **lm_kwargs,
            )
        except TypeError:
            # Older mlx-lm versions may not support enable_thinking.
            lm_kwargs.pop("enable_thinking", None)
            response = mx_generate(
                self.llm,
                self.tokenizer,
                **lm_kwargs,
            )
        return _strip_thinking(_response_text(response).strip())

    def _stream_generate_sync(self, prompt: str, max_tokens: int):
        if self.llm_backend == "vlm":
            if mx_vlm_stream_generate is None:
                raise RuntimeError("mlx-vlm stream_generate is unavailable")
            primary_kwargs = dict(
                prompt=prompt,
                max_tokens=max_tokens,
                enable_thinking=False,
                thinking_budget=0 if self.disable_thinking else None,
            )
            fallback_kwargs = dict(prompt=prompt, max_tokens=max_tokens)
            stream_creator = lambda kwargs: mx_vlm_stream_generate(
                self.llm,
                self.tokenizer,
                **kwargs,
            )
        else:
            primary_kwargs = dict(
                prompt=prompt,
                max_tokens=max_tokens,
            )
            if self.disable_thinking:
                primary_kwargs["enable_thinking"] = False
            fallback_kwargs = dict(prompt=prompt, max_tokens=max_tokens)
            stream_creator = lambda kwargs: mx_stream_generate(
                self.llm,
                self.tokenizer,
                **kwargs,
            )

        raw_accum = ""
        clean_accum = ""
        tried_fallback = False
        while True:
            try:
                stream = stream_creator(primary_kwargs if not tried_fallback else fallback_kwargs)
                for item in stream:
                    segment = getattr(item, "text", "")
                    if not segment:
                        continue
                    raw_accum += str(segment)
                    cleaned = _strip_thinking_keep_ws(raw_accum)
                    if cleaned.startswith(clean_accum):
                        delta = cleaned[len(clean_accum) :]
                    else:
                        delta = cleaned
                    clean_accum = cleaned
                    if delta:
                        yield delta
                break
            except TypeError as e:
                if tried_fallback or not _is_unsupported_thinking_kw_error(e):
                    raise
                tried_fallback = True

    async def generate_text_simple(
        self,
        prompt: str,
        max_tokens=100,
        clear_thinking: bool | None = None,
    ) -> str:
        if not self.llm or not self.tokenizer:
            raise RuntimeError("LLM not initialized")

        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = self._apply_chat_template(
            messages, add_generation_prompt=True, clear_thinking=clear_thinking
        )

        async with self.llm_lock:
            response = await asyncio.to_thread(
                lambda: self._generate(formatted_prompt, max_tokens)
            )
        return response.strip()

    async def transcribe(self, audio_bytes: bytes) -> str:
        audio = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        if self.sts:
            # Ming answers from the audio itself, so the reply must not wait for a
            # transcript. The server transcribes after the reply (transcribe_sts).
            if len(audio_bytes) < self.MIN_UTTERANCE_BYTES:
                return ""
            self.last_user_pcm = audio_bytes
            return STS_PENDING
        async with self.stt_lock:
            result = await asyncio.to_thread(self.stt.generate, mx.array(audio))
        return result.text.strip()

    async def transcribe_sts(self, audio_bytes: bytes) -> str:
        async with self.stt_lock:
            return await asyncio.to_thread(self.sts.transcribe, audio_bytes)

    async def converse_speech(
        self,
        messages,
        cancel_event: asyncio.Event = None,
        ref_audio_path: str | None = None,
        voice: str | None = None,
        max_tokens: int = 120,
        use_heard_audio: bool = True,
    ):
        """One speech-to-speech turn, as ("text", segment) and ("audio", pcm) items in order.

        The model writes the reply and speaks it a clause or sentence at a time, so the
        first sound comes before the reply is finished.
        """
        if not self.sts:
            raise RuntimeError("Speech-to-speech model not loaded")
        profile = get_realtime_profile(self.sts_backend)
        if not profile.voice_cloning:
            ref_audio_path = None
        # Built-in voices only apply when the character has no reference clip.
        voice = voice if voice and not ref_audio_path else None
        pcm = self.last_user_pcm if use_heard_audio else None
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        stream_error: list[Exception] = []

        def _run():
            try:
                for item in self.sts.converse(
                    messages, user_pcm=pcm, max_tokens=max_tokens,
                    ref_audio_path=ref_audio_path, voice=voice,
                ):
                    if cancel_event and cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, item)
            except Exception as e:
                stream_error.append(e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async with self.llm_lock, self.tts_lock:
            task = asyncio.create_task(asyncio.to_thread(_run))
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if cancel_event and cancel_event.is_set():
                        break
                    yield item
            finally:
                await task
                if stream_error:
                    raise RuntimeError(f"Speech-to-speech failed: {stream_error[0]}")

    async def generate_response(
        self,
        text: str,
        system_prompt: str = None,
        messages=None,
        max_tokens: int = 512,
        clear_thinking: bool | None = None,
    ) -> str:
        if messages is None:
            sys_content = system_prompt or (
                "{%- set enable_thinking = false %}"
                "You are a helpful voice assistant. You always respond with short "
                "sentences and never use punctuation like parentheses or colons "
                "that wouldn't appear in conversational speech."
            )
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": text},
            ]

        prompt = self._apply_chat_template(
            messages, add_generation_prompt=True, clear_thinking=clear_thinking
        )

        async with self.llm_lock:
            response = await asyncio.to_thread(
                lambda: self._generate(prompt, max_tokens)
            )
        return response.strip()

    async def stream_response(
        self,
        text: str,
        system_prompt: str = None,
        messages=None,
        max_tokens: int = 512,
        clear_thinking: bool | None = None,
        cancel_event: asyncio.Event | None = None,
    ):
        if messages is None:
            sys_content = system_prompt or (
                "{%- set enable_thinking = false %}"
                "You are a helpful voice assistant. You always respond with short "
                "sentences and never use punctuation like parentheses or colons "
                "that wouldn't appear in conversational speech."
            )
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": text},
            ]

        prompt = self._apply_chat_template(
            messages, add_generation_prompt=True, clear_thinking=clear_thinking
        )

        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        stream_error: list[Exception] = []

        def _run_stream():
            try:
                for delta in self._stream_generate_sync(prompt, max_tokens):
                    if cancel_event and cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, delta)
            except Exception as e:
                stream_error.append(e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async with self.llm_lock:
            task = asyncio.create_task(asyncio.to_thread(_run_stream))
            try:
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    if cancel_event and cancel_event.is_set():
                        break
                    yield chunk
            finally:
                await task
                if stream_error:
                    raise RuntimeError(f"LLM streaming failed: {stream_error[0]}")

    async def synthesize_speech(
        self,
        text: str,
        cancel_event: asyncio.Event = None,
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
        voice: str | None = None,
    ):
        # Only engines with built-in voices (GenericTTS) take a per-call voice.
        tts_kwargs = {"voice": voice} if voice and get_tts_profile(self.tts_backend).preset_voices else {}
        audio_queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        stream_error: list[Exception] = []

        def _tts_stream():
            try:
                for audio_bytes in self.tts.generate(
                    text, ref_audio_path=ref_audio_path, ref_text=ref_text, **tts_kwargs
                ):
                    if cancel_event and cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(audio_queue.put_nowait, audio_bytes)
            except Exception as e:
                stream_error.append(e)
            finally:
                loop.call_soon_threadsafe(audio_queue.put_nowait, None)

        async with self.tts_lock:
            tts_task = asyncio.create_task(asyncio.to_thread(_tts_stream))
            try:
                while True:
                    chunk = await audio_queue.get()
                    if chunk is None:
                        break
                    if cancel_event and cancel_event.is_set():
                        break
                    yield chunk
            finally:
                await tts_task
                if stream_error:
                    raise RuntimeError(f"TTS generation failed: {stream_error[0]}")
