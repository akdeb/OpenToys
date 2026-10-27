"""Realtime (speech-to-speech) model profiles.

One file per model; define a RealtimeProfile in it and list it in REALTIME_PROFILES.
"""

from typing import Optional

from ..base import RealtimeProfile
from . import ming_audio_tiny

REALTIME_PROFILES: tuple[RealtimeProfile, ...] = (ming_audio_tiny.PROFILE,)

_BY_ALIAS = {name: p for p in REALTIME_PROFILES for name in (p.id, *p.aliases)}


def get_realtime_profile(backend: Optional[str]) -> Optional[RealtimeProfile]:
    """None when `backend` is empty or unknown, i.e. the STT -> LLM -> TTS chain is in use."""
    return _BY_ALIAS.get((backend or "").strip().lower())
