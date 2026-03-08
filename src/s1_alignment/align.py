# DataBank - Stage 1: Alignment Engine
#
# Takes audiobooks and re-processes them from ORIGINAL full-length WAVs.
# Audio with NO transcription goes in -> aligned audio + text pairs come out.
#
# Usage:
#    cd "C:\Data bank"
#    conda activate DataBank
#    python src/s1_alignment/align.py

import sys
import io

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace'
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding='utf-8', errors='replace'
    )

import os
import uuid
import shutil
import csv
import time
import argparse
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm
from dotenv import load_dotenv

# Ensure project root is in sys.path so 'src' package is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.db import execute, test_connection, execute_many
from src.utils.logger import get_logger

# Load config
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

log = get_logger("s1_alignment")


# ============================================================
#  CONFIG FROM .env
# ============================================================

AUDIOBOOK_BASE = Path(os.getenv("AUDIOBOOK_BASE_DIR", r"D:\\"))

SEGMENTS_OUTPUT_DIR = Path(os.getenv("SEGMENTS_OUTPUT_DIR", r"C:\Data bank\processing\segments"))
SEGMENTS_AUDIO_DIR = SEGMENTS_OUTPUT_DIR / "audio"
SEGMENTS_META_DIR = SEGMENTS_OUTPUT_DIR / "metadata"

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = "cuda" if os.getenv("CUDA_DEVICE", "0") != "cpu" else "cpu"
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
WHISPER_LANGUAGE = "ar"
WHISPER_TARGET_SR = 16000

MIN_SEGMENT_SEC = float(os.getenv("MIN_SEGMENT_DURATION", "1.0"))
MAX_SEGMENT_SEC = float(os.getenv("MAX_SEGMENT_DURATION", "15.0"))
SILENCE_GAP_SEC = float(os.getenv("SILENCE_MIN_GAP_MS", "300")) / 1000.0

GRADE_A_CONF = float(os.getenv("GRADE_A_MIN_CONFIDENCE", "0.85"))
GRADE_B_CONF = float(os.getenv("GRADE_B_MIN_CONFIDENCE", "0.70"))
GRADE_A_SNR = 15.0
GRADE_B_SNR = float(os.getenv("MIN_SNR_DB", "10.0"))

AR_SENTENCE_ENDINGS = {".", "!", "?", "\u061f", "\u060c", "\u061b"}


# ============================================================
#  WHISPER MODEL (loaded once)
# ============================================================

_whisper_model = None


def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        print(f"  Loading Whisper {WHISPER_MODEL} on {WHISPER_DEVICE}...", end=" ", flush=True)
        t0 = time.time()
        _whisper_model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
        print(f"done ({time.time()-t0:.1f}s)")
    return _whisper_model


# ============================================================
#  SNR CALCULATION
# ============================================================

def compute_snr(audio_array, sample_rate):
    if len(audio_array) == 0:
        return 0.0

    frame_size = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)

    if len(audio_array) < frame_size:
        return 0.0

    energies = []
    for i in range(0, len(audio_array) - frame_size, hop):
        frame = audio_array[i:i + frame_size]
        energies.append(np.mean(frame ** 2))

    if not energies:
        return 0.0

    energies = np.sort(np.array(energies))
    n = len(energies)
    noise = np.mean(energies[:max(1, n // 10)]) + 1e-10
    signal = np.mean(energies[n // 2:]) + 1e-10

    return float(10.0 * np.log10(signal / noise))


# ============================================================
#  SEGMENTATION
# ============================================================

def build_segments(whisper_segments):
    raw = []
    for seg in whisper_segments:
        word_confs = [w.probability for w in seg.words] if seg.words else []
        avg_conf = float(np.mean(word_confs)) if word_confs else 0.0
        raw.append({
            "start": float(seg.start),
            "end": float(seg.end),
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

    buf_dur = buf["end"] - buf["start"]
    if buf_dur >= MIN_SEGMENT_SEC:
        final.append({
            "start": buf["start"],
            "end": buf["end"],
            "duration": buf["end"] - buf["start"],
            "text": buf["text"].strip(),
            "confidence": float(np.mean(buf["confs"])),
        })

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
                    "start": float(s),
                    "end": float(e),
                    "duration": float(e - s),
                    "text": seg["text"] if p == 0 else f"[SPLIT_{p}]",
                    "confidence": float(seg["confidence"]),
                })

    return result


# ============================================================
#  PROCESS ONE BOOK
# ============================================================

def process_book(source_id, book_name, original_wav_path, book_num, total_books):
    print(f"\n{'='*70}")
    print(f"  [{book_num}/{total_books}] {book_name}")
    print(f"  {original_wav_path}")
    print(f"{'='*70}")

    book_output_dir = SEGMENTS_AUDIO_DIR / book_name
    book_output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load audio
    print(f"  [1/5] Loading audio...", end=" ", flush=True)
    t0 = time.time()
    try:
        audio_original, sr_original = sf.read(str(original_wav_path), dtype="float32")
    except Exception as e:
        print(f"FAILED: {e}")
        return 0, 0.0, 1

    if len(audio_original.shape) > 1:
        audio_original = np.mean(audio_original, axis=1)

    total_duration = len(audio_original) / sr_original
    print(f"{total_duration/3600:.2f}h | SR:{sr_original} ({time.time()-t0:.1f}s)")

    # Step 2: Resample
    if sr_original != WHISPER_TARGET_SR:
        print(f"  [2/5] Resampling {sr_original} -> {WHISPER_TARGET_SR} Hz...", end=" ", flush=True)
        t0 = time.time()
        audio_16k = librosa.resample(audio_original, orig_sr=sr_original, target_sr=WHISPER_TARGET_SR)
        print(f"done ({time.time()-t0:.1f}s)")
    else:
        audio_16k = audio_original
        print(f"  [2/5] Already 16kHz, skip")

    # Step 3: Transcribe
    print(f"  [3/5] Transcribing with {WHISPER_MODEL}...")
    t0 = time.time()
    model = get_whisper()

    segments_iter, info = model.transcribe(
        audio_16k,
        language=WHISPER_LANGUAGE,
        beam_size=WHISPER_BEAM_SIZE,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=int(SILENCE_GAP_SEC * 1000),
            speech_pad_ms=100,
        ),
    )

    whisper_segments = []
    for seg in segments_iter:
        whisper_segments.append(seg)
        if len(whisper_segments) % 500 == 0:
            elapsed = time.time() - t0
            print(f"         ...{len(whisper_segments)} raw segments ({elapsed:.0f}s)", flush=True)

    transcribe_time = time.time() - t0
    rtf = transcribe_time / total_duration
    print(f"         {len(whisper_segments)} raw segments | {transcribe_time:.1f}s (RTF: {rtf:.3f}x)")

    # Step 4: Re-segment
    print(f"  [4/5] Re-segmenting...", end=" ", flush=True)
    natural_segments = build_segments(whisper_segments)
    print(f"{len(natural_segments)} natural segments")

    if not natural_segments:
        print(f"  WARNING: No segments produced!")
        return 0, 0.0, 1

    # Delete old segments
    execute("DELETE FROM emotion_labels WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)", (source_id,))
    execute("DELETE FROM speaker_labels WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)", (source_id,))
    execute("DELETE FROM dialect_labels WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)", (source_id,))
    execute("DELETE FROM quality_scores WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)", (source_id,))
    execute("DELETE FROM segments WHERE source_id = %s", (source_id,))

    # Step 5: Save + grade
    new_count = 0
    total_dur = 0.0
    errors = 0
    grade_counts = {"A": 0, "B": 0, "C": 0}
    metadata_rows = []  # for CSV export

    seg_bar = tqdm(
        natural_segments,
        desc=f"  [5/5] Saving {book_name[:15]}",
        unit="seg",
        bar_format="  [5/5] Saving |{bar:35}| {n_fmt}/{total_fmt}",
        leave=False,
        file=sys.stdout,
        dynamic_ncols=True,
    )

    for idx, seg in enumerate(seg_bar):
        segment_id = str(uuid.uuid4())
        filename = f"{book_name}_seg{idx:05d}.wav"
        output_path = book_output_dir / filename

        start_sample = max(0, int(seg["start"] * sr_original))
        end_sample = min(len(audio_original), int(seg["end"] * sr_original))
        seg_audio = audio_original[start_sample:end_sample]

        if len(seg_audio) == 0:
            errors += 1
            continue

        try:
            sf.write(str(output_path), seg_audio, sr_original, subtype="PCM_16")
        except Exception as e:
            log.warning(f"Failed to write segment {output_path}: {e}")
            errors += 1
            continue

        snr = compute_snr(seg_audio, sr_original)
        conf = float(seg["confidence"])
        text = seg["text"]
        needs_review = False

        if not text or len(text.strip()) < 3 or text.startswith("[SPLIT_"):
            needs_review = True
            grade = "C"
        else:
            chars_per_sec = len(text) / max(seg["duration"], 0.1)
            if chars_per_sec < 2.0 or chars_per_sec > 30.0:
                needs_review = True

            if conf >= GRADE_A_CONF and snr >= GRADE_A_SNR:
                grade = "A"
            elif conf >= GRADE_B_CONF and snr >= GRADE_B_SNR:
                grade = "B"
            else:
                grade = "C"
        
        grade_counts[grade] += 1

        chars_per_sec = len(text) / max(seg["duration"], 0.1) if text else 0.0

        # Store metadata for later use in batch insertion
        seg["metadata"] = {
            "transcript": text,
            "overall_grade": grade,
            "base_score": conf, # Using confidence as base score for now
            "words_diff": 0, # Placeholder
            "words_cer": 100 # Placeholder
        }
        seg["grade"] = grade
        seg["snr"] = snr
        seg["confidence"] = conf
        seg["needs_review"] = needs_review
        seg["chars_per_sec"] = chars_per_sec
        seg["audio_path"] = output_path
        seg["segment_id"] = segment_id

        new_count += 1
        total_dur += seg["duration"]
        # --- DELETED metadata_rows dict syntax error ---

        seg_bar.set_postfix(A=grade_counts["A"], B=grade_counts["B"], C=grade_counts["C"], err=errors)

    # Batch insert to DB
    db_records = []
    for i, seg in enumerate(natural_segments):
        if "segment_id" not in seg: continue
        
        db_records.append((
            seg["segment_id"],
            source_id,
            str(seg["audio_path"]),
            seg["text"],
            float(seg["start"]),
            float(seg["end"]),
            float(seg["duration"]),
            i
        ))
    
    if db_records:
        execute_many(
            """INSERT INTO segments (id, source_id, audio_path, text, start_time, end_time, duration, segment_index)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            db_records
        )
        
        # Insert quality scores
        qs_records = []
        for seg in natural_segments:
            if "segment_id" not in seg: continue
            qs_records.append((
                seg["segment_id"],
                float(seg["confidence"]),
                float(seg["snr"]),
                float(seg["chars_per_sec"]),
                seg["grade"],
                seg["needs_review"]
            ))
        
        execute_many(
            """INSERT INTO quality_scores (segment_id, whisper_confidence, snr_db, text_duration_ratio, grade, needs_review)
            VALUES (%s, %s, %s, %s, %s, %s)""",
            qs_records
        )

    execute("UPDATE sources SET total_duration = %s WHERE id = %s", (float(total_dur), source_id))

    # Reconstruct metadata_rows for CSV
    metadata_rows = []
    for info in natural_segments:
        if "audio_path" not in info: continue
        metadata_rows.append({
            "filename": info["audio_path"].name,
            "text": info["text"],
            "duration": round(float(info["duration"]), 3),
            "start_time": round(float(info["start"]), 3),
            "end_time": round(float(info["end"]), 3),
            "confidence": round(float(info["confidence"]), 4),
            "snr_db": round(float(info["snr"]), 2),
            "grade": info["grade"],
            "needs_review": info["needs_review"]
        })

    # Save metadata CSV for this book
    meta_dir = SEGMENTS_META_DIR / book_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    csv_path = meta_dir / "metadata.csv"

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "text", "duration", "start_time", "end_time",
            "confidence", "snr_db", "grade", "needs_review"
        ])
        writer.writeheader()
        writer.writerows(metadata_rows)

    hours = total_dur / 3600
    print(f"\n  Result: {new_count} segs | {hours:.2f}h | A:{grade_counts['A']} B:{grade_counts['B']} C:{grade_counts['C']} | err:{errors}")
    print(f"  Audio:  {book_output_dir}")
    print(f"  CSV:    {csv_path}")

    return new_count, total_dur, errors


# ============================================================
#  FIND ORIGINAL WAV
# ============================================================

def find_original_wav(book_name):
    wav_path = AUDIOBOOK_BASE / book_name / "audio_book" / f"{book_name}_audio.wav"
    if wav_path.exists():
        return wav_path

    book_dir = AUDIOBOOK_BASE / book_name / "audio_book"
    if book_dir.exists():
        wavs = list(book_dir.glob("*.wav"))
        if wavs:
            return wavs[0]

    alt = AUDIOBOOK_BASE / book_name / f"{book_name}_audio.wav"
    if alt.exists():
        return alt

    return None


# ============================================================
#  MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="DataBank Stage 1 Alignment")
    parser.add_argument("--source-ids", nargs="+", type=str, help="Specific source IDs to process")
    args = parser.parse_args()

    print()
    print("=" * 70)
    print("  DataBank Stage 1: Alignment Engine")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Model:   {WHISPER_MODEL}")
    print(f"  Input:   {AUDIOBOOK_BASE}")
    print(f"  Output:  {SEGMENTS_OUTPUT_DIR}")
    print("=" * 70)

    if not test_connection():
        print("ERROR: Cannot connect to database.")
        return

    process_audiobooks(source_ids=args.source_ids)

def process_audiobooks(source_ids=None):
    """
    Process all unaligned audiobook sources.
    If source_ids is provided, filter the processing.
    """
    log.info("Starting audiobook alignment batch...")
    
    SEGMENTS_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    SEGMENTS_META_DIR.mkdir(parents=True, exist_ok=True)

    run_id = str(uuid.uuid4())
    execute(
        "INSERT INTO pipeline_runs (id, stage, status, started_at) VALUES (%s, %s, %s, %s)",
        (run_id, "s1_alignment", "running", datetime.now())
    )
    
    if not source_ids:
        # --all mode: silently skip processed books
        query = "SELECT id, name FROM sources WHERE source_type = 'audiobook' AND id NOT IN (SELECT DISTINCT source_id FROM segments) ORDER BY ingested_at"
        sources = execute(query, fetch=True)
    else:
        # Targeted mode: process specific IDs, check if already processed
        placeholders = ', '.join(['%s'] * len(source_ids))
        query = f"SELECT id, name FROM sources WHERE source_type = 'audiobook' AND id IN ({placeholders}) ORDER BY ingested_at"
        sources = execute(query, tuple(source_ids), fetch=True)
        
        if sources:
            final_sources = []
            for src_id, src_name in sources:
                res = execute("SELECT COUNT(*), COALESCE(SUM(duration), 0) FROM segments WHERE source_id = %s", (src_id,), fetch=True)
                seg_count = res[0][0]
                dur_secs = res[0][1]
                
                if seg_count > 0:
                    dur_hours = float(dur_secs) / 3600.0
                    print("\n  ┌─────────────────────────────────────────────────────┐")
                    print(f"  │  Book already processed: {src_name}".ljust(56) + "│")
                    print(f"  │  Existing segments: {seg_count} | Duration: {dur_hours:.2f}h".ljust(56) + "│")
                    print("  │                                                     │")
                    print("  │  Options:                                           │")
                    print("  │  [r] Re-process from scratch (deletes all existing  │")
                    print("  │      segments + downstream labels for this book)    │")
                    print("  │  [s] Skip this book                                 │")
                    print("  │  [k] Keep existing, run downstream stages only      │")
                    print("  └─────────────────────────────────────────────────────┘")
                    
                    while True:
                        choice = input("  Choice: ").strip().lower()
                        if choice == 'r':
                            print(f"\n  Re-processing {src_name} — deleting old segments and metadata...")
                            
                            # Cleanup old processing files
                            audio_out = SEGMENTS_AUDIO_DIR / src_name
                            meta_out = SEGMENTS_META_DIR / src_name
                            
                            # Safety check
                            assert "processing" in str(audio_out) and "segments" in str(audio_out), f"Safety check failed: {audio_out}"
                            
                            try:
                                if audio_out.exists():
                                    wav_count = len(list(audio_out.glob("*.wav")))
                                    shutil.rmtree(audio_out)
                                    log.info(f"  Cleaned up {wav_count} old segment WAVs from {audio_out}")
                                
                                if meta_out.exists():
                                    shutil.rmtree(meta_out)
                                    log.info(f"  Cleaned up old metadata from {meta_out}")
                                    
                                # Recreate directories
                                audio_out.mkdir(parents=True, exist_ok=True)
                                meta_out.mkdir(parents=True, exist_ok=True)
                            except Exception as e:
                                log.warning(f"  Cleanup failed for {src_name}: {e}")
                                
                            # Deletion of DB segments happens automatically in process_book
                            final_sources.append((src_id, src_name))
                            break
                        elif choice == 's':
                            print(f"\n  Skipping {src_name}")
                            break
                        elif choice == 'k':
                            print(f"\n  Keeping existing segments for {src_name}")
                            break
                else:
                    final_sources.append((src_id, src_name))
            sources = final_sources

    if not sources:
        log.info("No audiobooks found to process.")
        print("\n  No audiobooks found to process.") # Added print for user feedback
        execute(
            "UPDATE pipeline_runs SET status=%s, segments_processed=%s, completed_at=%s WHERE id=%s",
            ("completed", 0, datetime.now(), run_id)
        )
        return 0, 0.0, 0 # Return values for consistency

    # Pre-check WAV availability
    valid_books = []
    skipped_books = []
    for source_id, book_name in sources: # Changed 'rows' to 'sources'
        wav = find_original_wav(book_name)
        if wav:
            valid_books.append((source_id, book_name, wav))
        else:
            skipped_books.append(book_name)

    print(f"\n  Total audiobooks in DB: {len(sources)}")
    print(f"  With WAV files:        {len(valid_books)}")
    print(f"  Missing WAV (skipped): {len(skipped_books)}")

    if skipped_books:
        print(f"\n  Skipped books:")
        for name in skipped_books:
            print(f"    - {name}")

    print(f"\n  Starting processing of {len(valid_books)} books...\n")

    total_segments = 0
    total_duration = 0.0
    total_errors = 0
    books_processed = 0
    pipeline_start = time.time()

    for i, (source_id, book_name, wav_path) in enumerate(valid_books):
        try:
            n_segs, dur, errs = process_book(
                source_id, book_name, wav_path,
                book_num=i + 1,
                total_books=len(valid_books)
            )
            total_segments += n_segs
            total_duration += dur
            total_errors += errs
            books_processed += 1
        except Exception as e:
            print(f"\n  FAILED: {book_name} — {e}")
            log.error(f"FAILED: {book_name} - {e}", exc_info=True)
            total_errors += 1

        # 10% Progress logging
        total_pbar_step = max(1, len(valid_books) // 10)
        if (i+1) % total_pbar_step == 0:
             pct = ((i+1) / len(valid_books)) * 100
             log.info(f"  [{pct:2.0f}%] {i+1}/{len(valid_books)} books aligned...")

        print(f"  [{i+1}/{len(valid_books)}] {book_name}: {n_segs} segs, {dur/3600:.2f}h - done")

    # ── Final Summary ──
    total_elapsed = time.time() - pipeline_start

    print(f"\n\n{'='*70}")
    print(f"  STAGE 1 COMPLETE")
    print(f"{'='*70}")
    print(f"  Books processed:  {books_processed}")
    print(f"  Books skipped:    {len(skipped_books)}")
    print(f"  Total segments:   {total_segments:,}")
    print(f"  Total duration:   {total_duration/3600:.2f} hours")
    print(f"  Total errors:     {total_errors}")
    print(f"  Wall time:        {str(timedelta(seconds=int(total_elapsed)))}")

    grade_rows = execute(
        """SELECT qs.grade, COUNT(*)
        FROM quality_scores qs
        JOIN segments s ON qs.segment_id = s.id
        JOIN sources src ON s.source_id = src.id
        WHERE src.source_type = 'audiobook'
        GROUP BY qs.grade ORDER BY qs.grade""",
        fetch=True
    )
    if grade_rows:
        print(f"\n  Quality Distribution:")
        for grade, count in grade_rows:
            pct = count / max(total_segments, 1) * 100
            bar = "█" * int(pct / 2)
            print(f"    Grade {grade}: {count:>6,} ({pct:5.1f}%) {bar}")

    review_rows = execute(
        """SELECT COUNT(*)
        FROM quality_scores qs
        JOIN segments s ON qs.segment_id = s.id
        JOIN sources src ON s.source_id = src.id
        WHERE src.source_type = 'audiobook' AND qs.needs_review = TRUE""",
        fetch=True
    )
    if review_rows:
        print(f"    Needs review: {review_rows[0][0]:,}")

    execute(
        "UPDATE pipeline_runs SET status=%s, segments_processed=%s, completed_at=%s WHERE id=%s",
        ("completed", total_segments, datetime.now(), run_id)
    )

    print(f"\n  Output: {SEGMENTS_AUDIO_DIR}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()