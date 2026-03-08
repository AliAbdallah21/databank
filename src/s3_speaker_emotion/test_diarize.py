# DataBank - Stage 3 Test: Speaker Diarization on Daheeh Data
#
# Tests pyannote diarization on known single-speaker data.
# Expected result: 1 speaker detected. If more, we know the sensitivity.
#
# Uses pyannote 4.x API with community-1 model.
# Loads audio with soundfile (bypasses torchcodec issue).
#
# Usage:
#    conda activate pyannote
#    cd "C:\Data bank"
#    python src/s3_speaker_emotion/test_diarize.py

import os
import time
import random
import numpy as np
import soundfile as sf
import torch
from pathlib import Path
from dotenv import load_dotenv

# Load config/.env (this script is 3 levels deep inside project root)
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

# ============================================================
#  CONFIG
# ============================================================

_daheeh_root_raw = os.getenv("DAHEEH_ROOT")
if not _daheeh_root_raw:
    raise ValueError(
        "DAHEEH_ROOT is not set. Add it to config/.env "
        "(path to the Daheeh TTS dataset root folder)"
    )
DAHEEH_WAVS = Path(_daheeh_root_raw) / "wavs"

_hf_token = os.getenv("HF_TOKEN")
if not _hf_token:
    raise ValueError(
        "HF_TOKEN is not set. Add it to config/.env "
        "(get your token from https://huggingface.co/settings/tokens)"
    )
HF_TOKEN = _hf_token

TARGET_DURATION_SEC = 300


# ============================================================
#  LOAD AND CONCATENATE DAHEEH SEGMENTS
# ============================================================

def load_test_audio(target_seconds):
    print(f"  Loading Daheeh segments to build {target_seconds}s test audio...")

    wav_files = sorted(DAHEEH_WAVS.glob("*.wav"))
    if not wav_files:
        print(f"  ERROR: No wav files in {DAHEEH_WAVS}")
        return None, None

    print(f"  Found {len(wav_files):,} wav files")

    random.seed(42)
    shuffled = list(wav_files)
    random.shuffle(shuffled)

    chunks = []
    total_dur = 0.0
    files_used = 0
    target_sr = None

    for wav_path in shuffled:
        try:
            audio, sr = sf.read(str(wav_path), dtype="float32")
        except Exception:
            continue

        if target_sr is None:
            target_sr = sr
        elif sr != target_sr:
            continue

        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        chunks.append(audio)
        total_dur += len(audio) / sr
        files_used += 1

        if total_dur >= target_seconds:
            break

    if not chunks:
        print("  ERROR: Could not load any audio")
        return None, None

    silence = np.zeros(int(0.1 * target_sr))
    full_audio = []
    for i, chunk in enumerate(chunks):
        full_audio.append(chunk)
        if i < len(chunks) - 1:
            full_audio.append(silence)

    full_audio = np.concatenate(full_audio)
    actual_dur = len(full_audio) / target_sr

    print(f"  Concatenated {files_used} segments | {actual_dur:.1f}s ({actual_dur/60:.1f} min) | SR: {target_sr}")

    return full_audio, target_sr


# ============================================================
#  RUN DIARIZATION
# ============================================================

def run_diarization(audio_array, sample_rate):
    from pyannote.audio import Pipeline

    print(f"\n  Loading pyannote pipeline...", end=" ", flush=True)
    t0 = time.time()

    # Try community-1 first (pyannote 4.x), fallback to 3.1
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=HF_TOKEN,
        )
    except Exception:
        print("community-1 not found, trying 3.1...", end=" ", flush=True)
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=HF_TOKEN,
        )

    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
        print(f"done (GPU) ({time.time()-t0:.1f}s)")
    else:
        print(f"done (CPU) ({time.time()-t0:.1f}s)")

    waveform = torch.from_numpy(audio_array).unsqueeze(0).float()
    audio_input = {
        "waveform": waveform,
        "sample_rate": sample_rate,
    }

    print(f"  Running diarization...", end=" ", flush=True)
    t0 = time.time()
    output = pipeline(audio_input)
    diarize_time = time.time() - t0
    print(f"done ({diarize_time:.1f}s)")

    return output, diarize_time


# ============================================================
#  ANALYZE RESULTS
# ============================================================

def analyze_results(output, total_duration):
    print(f"\n  {'='*55}")
    print(f"  DIARIZATION RESULTS")
    print(f"  {'='*55}")
    print(f"  Total audio: {total_duration:.1f}s ({total_duration/60:.1f} min)")
    print(f"  Output type: {type(output).__name__}")

    speakers = {}

    # Figure out how to iterate the output
    # Print available methods to help debug
    public_attrs = [x for x in dir(output) if not x.startswith('_')]
    print(f"  Available methods: {public_attrs}")

    # Try multiple approaches
    parsed = False

    # Approach 1: pyannote 4.x speaker_diarization property
    if hasattr(output, 'speaker_diarization') and not parsed:
        try:
            for turn, speaker in output.speaker_diarization:
                if speaker not in speakers:
                    speakers[speaker] = {"segments": 0, "duration": 0.0}
                speakers[speaker]["segments"] += 1
                speakers[speaker]["duration"] += turn.end - turn.start
            parsed = True
            print(f"  Parsed via: speaker_diarization")
        except Exception as e:
            print(f"  speaker_diarization failed: {e}")

    # Approach 2: pyannote 3.x itertracks
    if hasattr(output, 'itertracks') and not parsed:
        try:
            for turn, _, speaker in output.itertracks(yield_label=True):
                if speaker not in speakers:
                    speakers[speaker] = {"segments": 0, "duration": 0.0}
                speakers[speaker]["segments"] += 1
                speakers[speaker]["duration"] += turn.end - turn.start
            parsed = True
            print(f"  Parsed via: itertracks")
        except Exception as e:
            print(f"  itertracks failed: {e}")

    # Approach 3: labels() + label_timeline()
    if hasattr(output, 'labels') and not parsed:
        try:
            for speaker in output.labels():
                timeline = output.label_timeline(speaker)
                dur = sum(seg.end - seg.start for seg in timeline)
                n_segs = len(timeline)
                speakers[speaker] = {"segments": n_segs, "duration": dur}
            parsed = True
            print(f"  Parsed via: labels + label_timeline")
        except Exception as e:
            print(f"  labels approach failed: {e}")

    # Approach 4: parse string representation
    if not parsed:
        print(f"  Falling back to string parsing...")
        output_str = str(output)
        print(f"  First 300 chars: {output_str[:300]}")
        for line in output_str.strip().split('\n'):
            line = line.strip()
            if '-->' in line and 'SPEAKER' in line:
                try:
                    parts = line.split('-->')
                    start_str = parts[0].strip().lstrip('[').strip()
                    rest = parts[1].split(']')
                    end_str = rest[0].strip()
                    speaker = line.split()[-1]

                    # Parse timestamp (could be HH:MM:SS.mmm or seconds)
                    def parse_time(t):
                        if ':' in t:
                            p = t.split(':')
                            return float(p[0])*3600 + float(p[1])*60 + float(p[2])
                        return float(t)

                    start = parse_time(start_str)
                    end = parse_time(end_str)

                    if speaker not in speakers:
                        speakers[speaker] = {"segments": 0, "duration": 0.0}
                    speakers[speaker]["segments"] += 1
                    speakers[speaker]["duration"] += end - start
                    parsed = True
                except (ValueError, IndexError):
                    continue

    num_speakers = len(speakers)
    print(f"\n  Speakers detected: {num_speakers}")

    if num_speakers == 0:
        print(f"  Could not parse output. Raw output:")
        print(f"  {str(output)[:1000]}")
        return speakers

    print(f"\n  {'Speaker':<15} {'Segments':>10} {'Duration':>10} {'% of total':>12}")
    print(f"  {'-'*49}")

    for speaker in sorted(speakers.keys()):
        info = speakers[speaker]
        pct = info["duration"] / total_duration * 100
        bar = "\u2588" * int(pct / 2)
        print(f"  {speaker:<15} {info['segments']:>10} {info['duration']:>9.1f}s {pct:>10.1f}%  {bar}")

    # Assessment
    print(f"\n  {'='*55}")
    print(f"  ASSESSMENT")
    print(f"  {'='*55}")

    if num_speakers == 1:
        print(f"  PERFECT - Single speaker detected.")
        print(f"  Matches Daheeh ground truth (1 speaker).")
        print(f"  Diarization accuracy: HIGH")
    elif num_speakers == 2:
        durations = sorted([s["duration"] for s in speakers.values()], reverse=True)
        primary_pct = durations[0] / total_duration * 100
        secondary_pct = durations[1] / total_duration * 100

        if secondary_pct < 5:
            print(f"  GOOD - 2 speakers but secondary is only {secondary_pct:.1f}%")
            print(f"  Likely music/sfx being flagged as second speaker.")
            print(f"  For TTS: safe to use primary speaker ({primary_pct:.1f}%)")
        else:
            print(f"  WARNING - 2 speakers: {primary_pct:.1f}% vs {secondary_pct:.1f}%")
            print(f"  Daheeh should be 1 speaker. May be over-segmenting.")
    else:
        print(f"  WARNING - {num_speakers} speakers on single-speaker data.")
        print(f"  Possible causes: background music, tone changes, high sensitivity")

    return speakers


# ============================================================
#  MAIN
# ============================================================

def main():
    print()
    print("=" * 55)
    print("  DataBank - Diarization Test on Daheeh Data")
    print("=" * 55)

    audio, sr = load_test_audio(TARGET_DURATION_SEC)
    if audio is None:
        return

    total_duration = len(audio) / sr

    output, diarize_time = run_diarization(audio, sr)
    speakers = analyze_results(output, total_duration)

    rtf = diarize_time / total_duration
    print(f"\n  Speed: {diarize_time:.1f}s for {total_duration:.1f}s audio (RTF: {rtf:.3f}x)")

    if total_duration > 0:
        estimated_111h = 111.0 * 3600 * rtf
        print(f"  Estimated time for 111h audiobooks: {estimated_111h/3600:.1f} hours")

    print()


if __name__ == "__main__":
    main()