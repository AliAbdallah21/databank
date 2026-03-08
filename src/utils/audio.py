"""
Audio utility functions for DataBank pipeline.
"""

import soundfile as sf
import subprocess
import json
from pathlib import Path


def get_audio_info(audio_path: str) -> dict:
    """
    Get audio file info without loading into memory.
    Returns: {duration, sample_rate, channels, frames, file_size_bytes}
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    info = sf.info(str(path))
    return {
        "duration": info.duration,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "file_size_bytes": path.stat().st_size,
        "format": info.format,
        "subtype": info.subtype,
    }


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
