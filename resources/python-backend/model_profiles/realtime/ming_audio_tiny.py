from ..base import RealtimeProfile

PRESET_VOICES = (
    ("US_James", "James (M)"),
    ("灵小柔", "灵小柔 (F)"),
    ("灵楷", "灵楷 (M)"),
)

PROFILE = RealtimeProfile(
    id="ming-3-audio-tiny-4bit",
    label="Ming 3.0 Audio Tiny (4-bit)",
    repo="mlx-community/Ming-3.0-audio-tiny-4bit",
    engine="ming",
    aliases=("ming", "ming-3-audio-tiny"),
    ram_gb=8,
    disk_gb=9,
    quality="Speech to speech",
    note="inclusionAI's Ming 3.0 audio model: understands your speech and answers in voice, "
    "with STT and TTS built in. Replaces the LLM, STT and TTS. Clones voices from a reference clip.",
    params=dict(voice="US_James"),
    voice_cloning=True,
    preset_voices=PRESET_VOICES,
)
