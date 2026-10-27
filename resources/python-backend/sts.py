import re
from typing import Generator, Optional

import mlx.core as mx
import numpy as np

from utils import resolve_local_model_source


class MingSTS:
    """Ming 3.0 Audio: one model that transcribes, answers and speaks.

    mlx-audio has no streaming for Ming, so the reply is decoded here token by token and
    spoken a clause or sentence at a time.
    """

    CHUNK_SAMPLES = 2880
    INPUT_SAMPLE_RATE = 16_000
    MAX_TALKER_STEPS = 400  # per sentence

    def __init__(self, model_id: str, output_sample_rate: int = 24_000, voice: str = "US_James"):
        self.model_id = model_id
        self.output_sample_rate = output_sample_rate
        self.voice = voice
        self.model = None

    def load(self) -> None:
        from mlx_audio.sts import load as load_sts

        self.model = load_sts(resolve_local_model_source(self.model_id))

    @staticmethod
    def _pcm_to_float(pcm: bytes) -> np.ndarray:
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    def transcribe(self, pcm: bytes) -> str:
        if not self.model:
            raise RuntimeError("STS model not loaded")
        audio = mx.array(self._pcm_to_float(pcm))
        result = self.model.generate(audio, task="asr", sample_rate=self.INPUT_SAMPLE_RATE)
        return result.text.strip()

    def _resample(self, audio: np.ndarray, source_rate: int) -> np.ndarray:
        if source_rate == self.output_sample_rate or audio.size == 0:
            return audio
        try:
            import librosa

            return librosa.resample(audio, orig_sr=source_rate, target_sr=self.output_sample_rate)
        except Exception:
            n = int(round(audio.size * self.output_sample_rate / source_rate))
            return np.interp(np.linspace(0, audio.size - 1, n), np.arange(audio.size), audio)

    # The opening clause may end on a comma once it is this long, so speech can start sooner.
    FIRST_CLAUSE_MIN_CHARS = 24
    _SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")
    _CLAUSE_END = re.compile(r"(?<=[,;:，；：])\s+")

    def _decode_stream(
        self, messages: list[dict], user_pcm: Optional[bytes], max_tokens: int
    ) -> Generator[str, None, None]:
        """Greedy-decode the reply, yielding the text so far after each token.

        Mirrors the decode loop in mlx-audio's Ming model, which only returns once the
        whole reply is done. This version hands text over as it appears, so speech can
        start on the first sentence. The prompt is read once up front (prefill).
        """
        m = self.model
        if user_pcm:
            audio = (mx.array(self._pcm_to_float(user_pcm)), self.INPUT_SAMPLE_RATE)
            messages = [*messages[:-1], {"role": "user", "content": [{"type": "audio", "audio": audio}]}]
        _, embeds = m.prepare_messages(messages, thinking=False, sample_rate=self.INPUT_SAMPLE_RATE)
        if embeds.shape[1] + max_tokens > m.config.text_config.max_position_embeddings:
            raise ValueError("Prompt and generation exceed the model context budget")
        cache = m.make_cache()
        hidden = None
        for start in range(0, embeds.shape[1], 256):
            hidden = m.model(inputs_embeds=embeds[:, start : start + 256], cache=cache)
            mx.eval(hidden, [state.state for state in cache])
        eos_ids = m.config.text_config.eos_token_id
        eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {
            m.tokenizer.eos_token_id,
            m.tokenizer.convert_tokens_to_ids("<|role_end|>"),
        }
        tokens: list[int] = []
        for _ in range(max_tokens):
            token = int(mx.argmax(m.lm_head(hidden[:, -1]).astype(mx.float32), axis=-1)[0].item())
            if token in eos:
                return
            tokens.append(token)
            text = m.tokenizer.decode(tokens, skip_special_tokens=True)
            if not text.endswith("\ufffd"):  # a character still split across tokens
                yield text
            hidden = m.model(mx.array([[token]]), cache=cache)
        yield m.tokenizer.decode(tokens, skip_special_tokens=True)

    def _next_break(self, pending: str, first: bool) -> Optional[re.Match]:
        sentence = self._SENTENCE_END.search(pending)
        if first:
            clause = next(
                (c for c in self._CLAUSE_END.finditer(pending) if c.start() >= self.FIRST_CLAUSE_MIN_CHARS),
                None,
            )
            if clause and (not sentence or clause.start() < sentence.start()):
                return clause
        return sentence

    def _segments(self, text_stream: Generator[str, None, None]) -> Generator[str, None, None]:
        """Cut the growing reply into pieces worth speaking: the opening clause, then sentences."""
        done = 0
        first = True
        text = ""
        for text in text_stream:
            while (found := self._next_break(text[done:], first)):
                piece = text[done : done + found.start()].strip()
                done += found.end()
                first = False
                if piece:
                    yield piece
        tail = text[done:].strip()
        # A reply cut off by the token limit ends mid-sentence; once something has been
        # spoken, drop the fragment rather than say half a thought.
        if tail and (first or re.search(r"[.!?。！？]$", tail)):
            yield tail

    def converse(
        self,
        messages: list[dict],
        user_pcm: Optional[bytes] = None,
        max_tokens: int = 120,
        ref_audio_path: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> Generator[tuple[str, object], None, None]:
        """Answer the chat, yielding ("text", segment) then ("audio", pcm chunk)... per segment.

        `messages` is the chat (system, history, final user turn as text). When the
        user's own audio is given it replaces that last text turn, so the model hears
        how it was said instead of reading a transcript. Thinking and speaking take
        turns on one thread, so the first segment is spoken while the rest is still
        unwritten, and the GPU is never shared between the two.
        """
        if not self.model:
            raise RuntimeError("STS model not loaded")
        for segment in self._segments(self._decode_stream(messages, user_pcm, max_tokens)):
            yield "text", segment
            for chunk in self.speak(segment, ref_audio_path=ref_audio_path, voice=voice):
                yield "audio", chunk

    def speak(
        self,
        text: str,
        ref_audio_path: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> Generator[bytes, None, None]:
        """Voice `text`, yielding 24 kHz int16 PCM."""
        talker = self.model._get_talker()
        kwargs = dict(voice=voice or self.voice)
        if ref_audio_path:
            # The reference transcript is left out on purpose: with it the Talker replays
            # the whole reference clip as a prompt for every call (measured on an M4 Pro:
            # 1.3-2.7 s to first audio instead of 0.5 s, and it once ran on to 17 s of
            # speech for one sentence). The clip alone still sets the voice.
            kwargs.update(ref_audio=ref_audio_path)
        for generated in talker.generate(text, max_tokens=self.MAX_TALKER_STEPS, **kwargs):
            wave = np.asarray(generated.audio, dtype=np.float32).reshape(-1)
            if wave.size == 0 or not np.isfinite(wave).all():
                continue
            wave = np.clip(self._resample(wave, int(generated.sample_rate)), -1.0, 1.0)
            yield from self.chunks((wave * 32767.0).astype(np.int16).tobytes())

    def chunks(self, pcm: bytes) -> Generator[bytes, None, None]:
        step = self.CHUNK_SAMPLES * 2
        for i in range(0, len(pcm), step):
            yield pcm[i : i + step]
