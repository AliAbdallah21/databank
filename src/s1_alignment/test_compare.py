# DataBank - Whisper Model Comparison Test v2
#
# Runs both large-v3 and large-v3-turbo on the first 10 minutes
# of a Daheeh episode. Outputs actual audio segments + transcripts
# to separate folders so you can listen and compare.
#
# Output structure:
#   C:\Data bank\processing\whisper_compare\large-v3\
#       seg_00000.wav
#       seg_00001.wav
#       ...
#       transcripts.txt
#
#   C:\Data bank\processing\whisper_compare\large-v3-turbo\
#       seg_00000.wav
#       seg_00001.wav
#       ...
#       transcripts.txt
#
# Usage:
#    cd "C:\Data bank"
#    python src/s1_alignment/test_compare.py

import os
import time
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from faster_whisper import WhisperModel
from dotenv import load_dotenv

# Load config/.env (this script is 3 levels deep inside project root)
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

# ============================================================
#  CONFIG
# ============================================================

_source_raw = os.getenv("WHISPER_COMPARE_SOURCE_DIR")
if not _source_raw:
    raise ValueError(
        "WHISPER_COMPARE_SOURCE_DIR is not set. Add it to config/.env "
        "(path to the audio_book directory of a test source)"
    )
SOURCE_DIR = Path(_source_raw)

_output_raw = os.getenv("WHISPER_COMPARE_OUTPUT_DIR")
if not _output_raw:
    raise ValueError(
        "WHISPER_COMPARE_OUTPUT_DIR is not set. Add it to config/.env"
    )
OUTPUT_ROOT = Path(_output_raw)

TEST_DURATION_SEC = 600  # first 10 minutes

# Segment settings — same as real pipeline
MIN_SEGMENT_SEC = 1.0
MAX_SEGMENT_SEC = 15.0
SILENCE_GAP_SEC = 0.3
AR_SENTENCE_ENDINGS = {".", "!", "?", "\u061f", "\u060c", "\u061b"}


# ============================================================
#  FIND WAV
# ============================================================

def find_wav():
    if not SOURCE_DIR.exists():
        print(f"ERROR: directory not found: {SOURCE_DIR}")
        return None
    wavs = list(SOURCE_DIR.glob("*.wav"))
    if wavs:
        return wavs[0]
    print(f"No .wav files in {SOURCE_DIR}")
    print(f"Files found: {[f.name for f in SOURCE_DIR.iterdir()]}")
    return None


# ============================================================
#  SEGMENTATION - splits whisper output on natural boundaries
# ============================================================

def build_segments(whisper_segments):
    raw = []
    for seg in whisper_segments:
        word_confs = [w.probability for w in seg.words] if seg.words else []
        avg_conf = float(np.mean(word_confs)) if word_confs else 0.0
        raw.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip(),
            "confidence": avg_conf,
        })

    if not raw:
        return []

    final = []
    buf = {
        "start": raw[0]["start"],
        "end": raw[0]["end"],
        "text": raw[0]["text"],
        "confs": [raw[0]["confidence"]],
    }

    for i in range(1, len(raw)):
        seg = raw[i]
        buf_dur = buf["end"] - buf["start"]
        gap = seg["start"] - buf["end"]

        flush = False
        if gap >= SILENCE_GAP_SEC:
            flush = True
        if buf_dur >= MAX_SEGMENT_SEC * 0.8:
            flush = True
        if buf["text"] and buf["text"][-1] in AR_SENTENCE_ENDINGS and buf_dur >= MIN_SEGMENT_SEC:
            flush = True

        if flush and buf_dur >= MIN_SEGMENT_SEC:
            final.append({
                "start": buf["start"],
                "end": buf["end"],
                "duration": buf["end"] - buf["start"],
                "text": buf["text"].strip(),
                "confidence": float(np.mean(buf["confs"])),
            })
            buf = {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "confs": [seg["confidence"]],
            }
        else:
            buf["end"] = seg["end"]
            buf["text"] += " " + seg["text"]
            buf["confs"].append(seg["confidence"])

    # flush last buffer
    buf_dur = buf["end"] - buf["start"]
    if buf_dur >= MIN_SEGMENT_SEC:
        final.append({
            "start": buf["start"],
            "end": buf["end"],
            "duration": buf["end"] - buf["start"],
            "text": buf["text"].strip(),
            "confidence": float(np.mean(buf["confs"])),
        })

    # split anything still too long
    result = []
    for seg in final:
        if seg["duration"] <= MAX_SEGMENT_SEC:
            result.append(seg)
        else:
            n = int(np.ceil(seg["duration"] / MAX_SEGMENT_SEC))
            part_dur = seg["duration"] / n
            for p in range(n):
                s = seg["start"] + p * part_dur
                e = min(seg["start"] + (p + 1) * part_dur, seg["end"])
                result.append({
                    "start": s,
                    "end": e,
                    "duration": e - s,
                    "text": seg["text"] if p == 0 else f"[CONT] {seg['text']}",
                    "confidence": seg["confidence"],
                })

    return result


# ============================================================
#  SAVE SEGMENTS TO FOLDER
# ============================================================

def save_segments(segments, audio_array, sample_rate, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    transcript_lines = []

    for idx, seg in enumerate(segments):
        # Save audio
        start_sample = max(0, int(seg["start"] * sample_rate))
        end_sample = min(len(audio_array), int(seg["end"] * sample_rate))
        seg_audio = audio_array[start_sample:end_sample]

        if len(seg_audio) == 0:
            continue

        filename = f"seg_{idx:05d}.wav"
        sf.write(str(output_dir / filename), seg_audio, sample_rate, subtype="PCM_16")

        # Build transcript line
        line = (
            f"[{idx:05d}] "
            f"{seg['start']:7.2f}s - {seg['end']:7.2f}s | "
            f"dur={seg['duration']:.2f}s | "
            f"conf={seg['confidence']:.4f} | "
            f"{filename}\n"
            f"         {seg['text']}\n"
        )
        transcript_lines.append(line)
        saved += 1

    # Write transcripts file
    transcript_path = output_dir / "transcripts.txt"
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(f"Model output - {len(segments)} segments\n")
        f.write(f"{'='*80}\n\n")
        for line in transcript_lines:
            f.write(line + "\n")

    return saved


# ============================================================
#  RUN ONE MODEL
# ============================================================

def run_model(model_name, audio_16k, sr_16k, audio_original, sr_original, output_dir):
    print(f"\n{'='*60}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")

    # Load model
    t0 = time.time()
    model = WhisperModel(model_name, device="cuda", compute_type="float16")
    load_time = time.time() - t0
    print(f"  Load time: {load_time:.1f}s")

    # Transcribe
    print(f"  Transcribing...")
    t0 = time.time()
    segments_iter, info = model.transcribe(
        audio_16k,
        language="ar",
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300, speech_pad_ms=100),
    )
    whisper_segments = list(segments_iter)
    transcribe_time = time.time() - t0

    print(f"  Transcribe time: {transcribe_time:.1f}s")
    print(f"  Whisper raw segments: {len(whisper_segments)}")

    # Re-segment
    natural_segments = build_segments(whisper_segments)
    print(f"  Natural segments: {len(natural_segments)}")

    # Collect stats
    all_confs = []
    for seg in whisper_segments:
        if seg.words:
            for w in seg.words:
                all_confs.append(w.probability)

    confs = np.array(all_confs) if all_confs else np.array([0.0])
    durations = [s["duration"] for s in natural_segments]

    # Save segments
    print(f"  Saving to {output_dir}...")
    saved = save_segments(natural_segments, audio_original, sr_original, output_dir)
    print(f"  Saved {saved} segment files")

    # Stats
    stats = {
        "model": model_name,
        "transcribe_time": transcribe_time,
        "rtf": transcribe_time / (len(audio_16k) / sr_16k),
        "whisper_segments": len(whisper_segments),
        "natural_segments": len(natural_segments),
        "total_words": len(all_confs),
        "avg_conf": float(np.mean(confs)),
        "median_conf": float(np.median(confs)),
        "pct_above_85": float(np.mean(confs >= 0.85) * 100),
        "pct_above_70": float(np.mean(confs >= 0.70) * 100),
        "avg_duration": float(np.mean(durations)) if durations else 0,
        "min_duration": float(np.min(durations)) if durations else 0,
        "max_duration": float(np.max(durations)) if durations else 0,
    }

    # Print
    print(f"\n  --- Stats ---")
    print(f"  Speed:           {transcribe_time:.1f}s (RTF: {stats['rtf']:.3f}x)")
    print(f"  Words found:     {stats['total_words']}")
    print(f"  Avg confidence:  {stats['avg_conf']:.4f}")
    print(f"  Grade A (>=.85): {stats['pct_above_85']:.1f}%")
    print(f"  Grade B+(>=.70): {stats['pct_above_70']:.1f}%")
    print(f"  Segment lengths: avg={stats['avg_duration']:.1f}s  min={stats['min_duration']:.1f}s  max={stats['max_duration']:.1f}s")

    # Free GPU
    del model
    import torch
    torch.cuda.empty_cache()

    return stats


# ============================================================
#  MAIN
# ============================================================

def main():
    wav_path = find_wav()
    if wav_path is None:
        return

    print(f"Source: {wav_path}")
    print(f"Testing first {TEST_DURATION_SEC}s ({TEST_DURATION_SEC/60:.0f} minutes)")

    # Load audio
    print(f"Loading audio...")
    audio_original, sr_original = sf.read(str(wav_path), dtype="float32")
    if len(audio_original.shape) > 1:
        audio_original = np.mean(audio_original, axis=1)

    max_samples = int(TEST_DURATION_SEC * sr_original)
    if len(audio_original) > max_samples:
        audio_original = audio_original[:max_samples]

    actual_dur = len(audio_original) / sr_original
    print(f"Loaded: {actual_dur:.1f}s | Original SR: {sr_original} | Samples: {len(audio_original):,}")

    # Resample to 16kHz for Whisper
    TARGET_SR = 16000
    if sr_original != TARGET_SR:
        print(f"Resampling {sr_original} -> {TARGET_SR} Hz...")
        audio_16k = librosa.resample(audio_original, orig_sr=sr_original, target_sr=TARGET_SR)
        print(f"Resampled: {len(audio_16k):,} samples at {TARGET_SR} Hz")
    else:
        audio_16k = audio_original

    # Check it's not silence
    max_amp = np.max(np.abs(audio_16k))
    mean_amp = np.mean(np.abs(audio_16k))
    print(f"Max amplitude: {max_amp:.4f} | Mean: {mean_amp:.6f}")
    if max_amp < 0.01:
        print("WARNING: Audio appears to be mostly silence!")

    # Run both models
    # Pass 16k audio for Whisper, original audio + SR for saving segments
    stats_v3 = run_model(
        "large-v3",
        audio_16k, TARGET_SR,
        audio_original, sr_original,
        OUTPUT_ROOT / "large-v3"
    )

    stats_turbo = run_model(
        "large-v3-turbo",
        audio_16k, TARGET_SR,
        audio_original, sr_original,
        OUTPUT_ROOT / "large-v3-turbo"
    )

    # Comparison
    print(f"\n{'='*60}")
    print(f"  COMPARISON")
    print(f"{'='*60}")
    print(f"  {'':25s} {'large-v3':>12s} {'turbo':>12s}")
    print(f"  {'-'*50}")
    print(f"  {'Speed (seconds)':25s} {stats_v3['transcribe_time']:>12.1f} {stats_turbo['transcribe_time']:>12.1f}")
    print(f"  {'Real-time factor':25s} {stats_v3['rtf']:>12.3f}x {stats_turbo['rtf']:>12.3f}x")
    print(f"  {'Whisper segments':25s} {stats_v3['whisper_segments']:>12d} {stats_turbo['whisper_segments']:>12d}")
    print(f"  {'Natural segments':25s} {stats_v3['natural_segments']:>12d} {stats_turbo['natural_segments']:>12d}")
    print(f"  {'Total words':25s} {stats_v3['total_words']:>12d} {stats_turbo['total_words']:>12d}")
    print(f"  {'Avg confidence':25s} {stats_v3['avg_conf']:>12.4f} {stats_turbo['avg_conf']:>12.4f}")
    print(f"  {'Median confidence':25s} {stats_v3['median_conf']:>12.4f} {stats_turbo['median_conf']:>12.4f}")
    print(f"  {'% Grade A (>=0.85)':25s} {stats_v3['pct_above_85']:>11.1f}% {stats_turbo['pct_above_85']:>11.1f}%")
    print(f"  {'% Grade B+ (>=0.70)':25s} {stats_v3['pct_above_70']:>11.1f}% {stats_turbo['pct_above_70']:>11.1f}%")
    print(f"  {'Avg segment duration':25s} {stats_v3['avg_duration']:>11.1f}s {stats_turbo['avg_duration']:>11.1f}s")

    speed_ratio = stats_v3['transcribe_time'] / max(stats_turbo['transcribe_time'], 0.01)
    conf_diff = stats_v3['avg_conf'] - stats_turbo['avg_conf']

    print(f"\n  Turbo is {speed_ratio:.1f}x faster")
    print(f"  Confidence diff: {conf_diff:+.4f} ({'v3 better' if conf_diff > 0 else 'turbo better' if conf_diff < 0 else 'same'})")

    print(f"\n  Output folders:")
    print(f"    large-v3:       {OUTPUT_ROOT / 'large-v3'}")
    print(f"    large-v3-turbo: {OUTPUT_ROOT / 'large-v3-turbo'}")
    print(f"\n  Open both transcripts.txt files and listen to the .wav segments")
    print(f"  to judge which model + segmentation works better for your data.")


if __name__ == "__main__":
    main()