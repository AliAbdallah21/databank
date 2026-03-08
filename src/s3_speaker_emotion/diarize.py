# DataBank - Stage 3: Speaker Diarization (with chunked processing)
#
# Runs pyannote on ORIGINAL full-length audiobook WAVs.
# For books > CHUNK_THRESHOLD hours: splits into 30-min chunks,
# diarizes each chunk, merges speaker labels.
# Skips books already processed (re-run safe).
#
# Usage:
#    conda activate pyannote
#    cd "C:\Data bank"
#    python src/s3_speaker_emotion/diarize.py

import sys
import io
from pathlib import Path

# Ensure project root is in sys.path so 'src' package is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace'
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding='utf-8', errors='replace'
    )

import os
import gc
import csv
import time
import logging
import numpy as np
import soundfile as sf
import torch
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm
from dotenv import load_dotenv

_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

import psycopg2
from src.utils.db import execute as db_execute, execute_many, test_connection, validate_env
from src.utils.logger import get_logger

log = get_logger("s3_diarize")


# ============================================================
#  CONFIG
# ============================================================

_hf_token = os.getenv("HF_TOKEN")
if not _hf_token:
    raise ValueError(
        "HF_TOKEN is not set. Add it to config/.env "
        "(get your token from https://huggingface.co/settings/tokens)"
    )
HF_TOKEN = _hf_token
AUDIOBOOK_BASE = Path(os.getenv("AUDIOBOOK_BASE_DIR", r"D:\\"))
SEGMENTS_META_DIR = Path(os.getenv("SEGMENTS_OUTPUT_DIR", r"C:\Data bank\processing\segments")) / "metadata"

# Chunking config
CHUNK_THRESHOLD_HOURS = 3.0   # books longer than this get chunked
CHUNK_DURATION_SEC = 1800     # 30 minutes per chunk

# ============================================================
#  LOGGING
# ============================================================

log_dir = Path(os.getenv("LOGS_DIR", r"C:\Data bank\logs"))
log_dir.mkdir(parents=True, exist_ok=True)
log_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_dir / f"s3_diarize_{log_timestamp}.log", encoding="utf-8"),
    ]
)
log = logging.getLogger("s3_diarize")


# ============================================================
#  PYANNOTE PIPELINE (loaded once)
# ============================================================

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from pyannote.audio import Pipeline

        print(f"  Loading pyannote community-1...", end=" ", flush=True)
        t0 = time.time()
        _pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=HF_TOKEN,
        )
        if torch.cuda.is_available():
            _pipeline.to(torch.device("cuda"))
            print(f"done (GPU) ({time.time()-t0:.1f}s)")
        else:
            print(f"done (CPU) ({time.time()-t0:.1f}s)")
    return _pipeline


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
#  DIARIZE A SINGLE CHUNK (returns list of speaker turns)
# ============================================================

def diarize_chunk(audio_chunk, sr, pipeline):
    """Diarize a chunk of audio. Returns list of {start, end, speaker}."""
    waveform = torch.from_numpy(audio_chunk).unsqueeze(0).float()
    audio_input = {"waveform": waveform, "sample_rate": sr}

    output = pipeline(audio_input)

    turns = []
    for turn, speaker in output.speaker_diarization:
        turns.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker,
        })

    # Free GPU memory
    del waveform, audio_input, output
    torch.cuda.empty_cache()

    return turns


# ============================================================
#  DIARIZE FULL AUDIO (chunked if needed)
# ============================================================

def diarize_audio(audio, sr, book_name):
    """
    Diarize audio. If longer than CHUNK_THRESHOLD, split into chunks.
    Returns list of {start, end, speaker} turns with global timestamps.
    """
    total_dur = len(audio) / sr
    total_hours = total_dur / 3600
    pipeline = get_pipeline()

    if total_hours <= CHUNK_THRESHOLD_HOURS:
        # Process as single piece
        print(f"  [2/4] Diarizing full audio ({total_hours:.2f}h)...", end=" ", flush=True)
        t0 = time.time()
        turns = diarize_chunk(audio, sr, pipeline)
        diarize_time = time.time() - t0
        rtf = diarize_time / total_dur
        print(f"done ({diarize_time:.1f}s | RTF: {rtf:.3f}x)")
        return turns

    # Chunked processing
    chunk_samples = int(CHUNK_DURATION_SEC * sr)
    num_chunks = int(np.ceil(len(audio) / chunk_samples))
    print(f"  [2/4] Diarizing in {num_chunks} chunks ({CHUNK_DURATION_SEC//60}min each)...")

    all_turns = []
    t0 = time.time()

    for i in range(num_chunks):
        start_sample = i * chunk_samples
        end_sample = min((i + 1) * chunk_samples, len(audio))
        chunk = audio[start_sample:end_sample]
        chunk_offset = start_sample / sr  # offset in seconds

        chunk_dur = len(chunk) / sr
        print(f"    Chunk {i+1}/{num_chunks} ({chunk_dur/60:.1f}min, offset {chunk_offset/60:.1f}min)...", end=" ", flush=True)

        ct = time.time()
        turns = diarize_chunk(chunk, sr, pipeline)

        # Adjust timestamps to global time
        for turn in turns:
            turn["start"] += chunk_offset
            turn["end"] += chunk_offset
            # Prefix speaker IDs with chunk index to avoid cross-chunk collision
            turn["speaker"] = f"C{i}_{turn['speaker']}"

        all_turns.extend(turns)
        print(f"{len(turns)} turns ({time.time()-ct:.1f}s)")

        # Aggressive cleanup between chunks
        gc.collect()
        torch.cuda.empty_cache()

    total_time = time.time() - t0
    rtf = total_time / total_dur
    print(f"    Total: {len(all_turns)} turns | {total_time:.1f}s | RTF: {rtf:.3f}x")

    # Merge speakers across chunks using a simple heuristic:
    # Within each chunk, pyannote assigns SPEAKER_00, SPEAKER_01, etc.
    # Across chunks, we can't be sure SPEAKER_00 in chunk 1 = SPEAKER_00 in chunk 2.
    # For audiobooks with 1 primary narrator: the dominant speaker in each chunk
    # is almost certainly the same person. We remap dominant speakers to SPEAKER_00.
    all_turns = merge_chunk_speakers(all_turns, num_chunks)

    return all_turns


def merge_chunk_speakers(turns, num_chunks):
    """
    Simple merge: in each chunk, find the dominant speaker (most time),
    remap all dominant speakers to SPEAKER_00.
    Non-dominant speakers get unique IDs: SPEAKER_01, SPEAKER_02, etc.
    """
    # Group turns by chunk
    chunk_turns = {}
    for turn in turns:
        # Extract chunk index from speaker ID like "C0_SPEAKER_00"
        parts = turn["speaker"].split("_", 1)
        chunk_idx = parts[0]  # "C0", "C1", etc.
        original_spk = parts[1] if len(parts) > 1 else turn["speaker"]

        if chunk_idx not in chunk_turns:
            chunk_turns[chunk_idx] = {}
        if original_spk not in chunk_turns[chunk_idx]:
            chunk_turns[chunk_idx][original_spk] = 0.0
        chunk_turns[chunk_idx][original_spk] += turn["end"] - turn["start"]

    # Find dominant speaker per chunk
    chunk_dominant = {}
    for chunk_idx, speakers in chunk_turns.items():
        dominant = max(speakers, key=speakers.get)
        chunk_dominant[chunk_idx] = dominant

    # Remap: dominant → SPEAKER_00, others get sequential IDs
    other_counter = 1
    other_map = {}  # (chunk_idx, original_spk) → new_id

    merged_turns = []
    for turn in turns:
        parts = turn["speaker"].split("_", 1)
        chunk_idx = parts[0]
        original_spk = parts[1] if len(parts) > 1 else turn["speaker"]

        if original_spk == chunk_dominant.get(chunk_idx):
            new_speaker = "SPEAKER_00"
        else:
            key = (chunk_idx, original_spk)
            if key not in other_map:
                other_map[key] = f"SPEAKER_{other_counter:02d}"
                other_counter += 1
            new_speaker = other_map[key]

        merged_turns.append({
            "start": turn["start"],
            "end": turn["end"],
            "speaker": new_speaker,
        })

    return merged_turns


# ============================================================
#  MAP DIARIZATION TURNS TO SEGMENTS
# ============================================================

def map_speakers_to_segments(turns, segment_rows):
    segment_speakers = {}

    for seg_id, start_time, end_time, duration in segment_rows:
        seg_start = float(start_time)
        seg_end = float(end_time)
        seg_dur = seg_end - seg_start

        speaker_durations = {}
        for turn in turns:
            overlap_start = max(seg_start, turn["start"])
            overlap_end = min(seg_end, turn["end"])
            overlap = max(0, overlap_end - overlap_start)

            if overlap > 0:
                speaker = turn["speaker"]
                if speaker not in speaker_durations:
                    speaker_durations[speaker] = 0.0
                speaker_durations[speaker] += overlap

        if speaker_durations:
            dominant = max(speaker_durations, key=speaker_durations.get)
            confidence = speaker_durations[dominant] / seg_dur if seg_dur > 0 else 0
            segment_speakers[seg_id] = {
                "speaker": dominant,
                "confidence": min(float(confidence), 1.0),
                "all_speakers": speaker_durations,
            }
        else:
            segment_speakers[seg_id] = {
                "speaker": "UNKNOWN",
                "confidence": 0.0,
                "all_speakers": {},
            }

    return segment_speakers


# ============================================================
#  UPDATE METADATA CSV
# ============================================================

def update_metadata_csv(book_name, segment_speakers):
    meta_dir = SEGMENTS_META_DIR / book_name
    csv_path = meta_dir / "metadata.csv"

    if not csv_path.exists():
        log.warning(f"    No metadata.csv found for {book_name}")
        return

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        for row in reader:
            rows.append(row)

    filename_to_speaker = {}
    for seg_id, info in segment_speakers.items():
        result = db_execute(
            "SELECT audio_path FROM segments WHERE id = %s",
            (seg_id,),
            fetch=True
        )
        if result:
            filename = Path(result[0][0]).name
            filename_to_speaker[filename] = {
                "speaker_id": info["speaker"],
                "speaker_confidence": round(info["confidence"], 4),
            }

    if "speaker_id" not in fields:
        fields.append("speaker_id")
    if "speaker_confidence" not in fields:
        fields.append("speaker_confidence")

    for row in rows:
        filename = row.get("filename", "")
        if filename in filename_to_speaker:
            row["speaker_id"] = filename_to_speaker[filename]["speaker_id"]
            row["speaker_confidence"] = filename_to_speaker[filename]["speaker_confidence"]
        else:
            row["speaker_id"] = "UNKNOWN"
            row["speaker_confidence"] = 0.0

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
#  CHECK IF BOOK ALREADY PROCESSED
# ============================================================

def is_book_processed(source_id):
    """Check if this book already has speaker labels."""
    result = db_execute(
        """SELECT COUNT(*) FROM speaker_labels
        WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)""",
        (source_id,),
        fetch=True
    )
    return result and result[0][0] > 0


# ============================================================
#  PROCESS ONE BOOK
# ============================================================

def process_book(source_id, book_name, book_num, total_books):
    print(f"\n{'='*65}")
    print(f"  [{book_num}/{total_books}] {book_name}")
    print(f"{'='*65}")

    # Check if already processed
    if is_book_processed(source_id):
        print(f"  Already processed, skipping (delete speaker_labels to re-run)")
        return -1, {}

    original_wav = find_original_wav(book_name)
    if original_wav is None:
        print(f"  No original WAV found, skipping")
        return 0, {}

    print(f"  Original: {original_wav}")

    segment_rows = db_execute(
        """SELECT id, start_time, end_time, duration
        FROM segments
        WHERE source_id = %s
        ORDER BY segment_index""",
        (source_id,),
        fetch=True
    )

    if not segment_rows:
        print(f"  No segments found, skipping")
        return 0, {}

    print(f"  Segments: {len(segment_rows)}")

    # Step 1: Load original WAV
    print(f"  [1/4] Loading original audio...", end=" ", flush=True)
    t0 = time.time()
    try:
        audio, sr = sf.read(str(original_wav), dtype="float32")
    except Exception as e:
        print(f"FAILED: {e}")
        return 0, {}

    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    total_dur = len(audio) / sr
    print(f"{total_dur/3600:.2f}h | SR:{sr} ({time.time()-t0:.1f}s)")

    # Step 2: Diarize (auto-chunks if long)
    turns = diarize_audio(audio, sr, book_name)

    # Free the full audio immediately
    del audio
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3: Map speakers to segments
    print(f"  [3/4] Mapping speakers to segments...", end=" ", flush=True)
    segment_speakers = map_speakers_to_segments(turns, segment_rows)

    unique_speakers = set()
    speaker_seg_counts = {}
    for info in segment_speakers.values():
        spk = info["speaker"]
        unique_speakers.add(spk)
        if spk not in speaker_seg_counts:
            speaker_seg_counts[spk] = 0
        speaker_seg_counts[spk] += 1

    num_speakers = len(unique_speakers - {"UNKNOWN"})
    is_single = num_speakers <= 1
    print(f"{num_speakers} speaker(s)")

    if speaker_seg_counts:
        primary_speaker = max(
            [(spk, cnt) for spk, cnt in speaker_seg_counts.items() if spk != "UNKNOWN"],
            key=lambda x: x[1],
            default=("UNKNOWN", 0)
        )[0]
    else:
        primary_speaker = "UNKNOWN"

    total_segs = len(segment_speakers)
    print(f"\n  {'Speaker':<15} {'Segments':>10} {'%':>8}")
    print(f"  {'-'*35}")
    for spk in sorted(speaker_seg_counts.keys()):
        cnt = speaker_seg_counts[spk]
        pct = cnt / total_segs * 100
        marker = " <-- primary" if spk == primary_speaker else ""
        bar = "\u2588" * int(pct / 2)
        print(f"  {spk:<15} {cnt:>10} {pct:>7.1f}% {bar}{marker}")

    # Step 4: Write to DB + CSV
    print(f"  [4/4] Writing to DB + CSV...", end=" ", flush=True)

    db_execute(
        "DELETE FROM speaker_labels WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)",
        (source_id,)
    )

    db_records = [
        (seg_id, f"{book_name}_{info['speaker']}", is_single)
        for seg_id, info in segment_speakers.items()
    ]

    if db_records:
        execute_many(
            """INSERT INTO speaker_labels (segment_id, speaker_id, is_single_speaker)
            VALUES (%s, %s, %s)""",
            db_records
        )
    
    insert_count = len(db_records)
    print(f"done ({insert_count} labels)")

    update_metadata_csv(book_name, segment_speakers)

    print(f"\n  Result: {num_speakers} speaker(s) | {'SINGLE' if is_single else 'MULTI'} | primary: {primary_speaker} | {insert_count} labels")

    # Cleanup after each book
    del turns, segment_speakers
    gc.collect()
    torch.cuda.empty_cache()

    return num_speakers, speaker_seg_counts


# ============================================================
#  MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="DataBank Stage 3 Diarization")
    parser.add_argument("--source-ids", nargs="+", type=str, help="Specific source IDs to process")
    args = parser.parse_args()

    print()
    print("=" * 65)
    print("  DataBank Stage 3: Speaker Diarization")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Source:  {AUDIOBOOK_BASE}")
    print(f"  Chunk threshold: {CHUNK_THRESHOLD_HOURS}h | Chunk size: {CHUNK_DURATION_SEC//60}min")
    print("=" * 65)

    try:
        db_execute("SELECT 1", fetch=True)
        print("  [OK] PostgreSQL connected")
    except Exception as e:
        print(f"  [FAIL] PostgreSQL: {e}")
        return

    query = """SELECT s.id, s.name, COUNT(seg.id) as seg_count
        FROM sources s
        JOIN segments seg ON seg.source_id = s.id
        WHERE s.source_type = 'audiobook'"""
    params = []

    if args.source_ids:
        placeholders = ', '.join(['%s'] * len(args.source_ids))
        query += f" AND s.id IN ({placeholders})"
        params.extend(args.source_ids)

    query += """ GROUP BY s.id, s.name
        HAVING COUNT(seg.id) > 0
        ORDER BY s.name"""

    rows = db_execute(query, tuple(params) if params else None, fetch=True)

    if not rows:
        print("  No audiobooks with segments found. Run Stage 1 first.")
        return

    total_books = len(rows)
    total_segs = sum(r[2] for r in rows)
    print(f"  Found {total_books} audiobooks with {total_segs:,} total segments\n")

    pipeline_start = time.time()
    books_processed = 0
    books_skipped = 0
    books_single = 0
    books_multi = 0
    books_failed = 0
    all_speaker_counts = {}

    for i, (source_id, book_name, seg_count) in enumerate(rows):
        try:
            num_speakers, speaker_dist = process_book(
                source_id, book_name,
                book_num=i + 1,
                total_books=total_books
            )

            if num_speakers == -1:
                books_skipped += 1
            elif num_speakers == 0:
                books_failed += 1
            else:
                books_processed += 1
                all_speaker_counts[book_name] = num_speakers
                if num_speakers <= 1:
                    books_single += 1
                else:
                    books_multi += 1

        except Exception as e:
            print(f"\n  FAILED: {book_name} - {e}")
            log.error(f"FAILED: {book_name}", exc_info=True)
            books_failed += 1

            # Aggressive cleanup after failure
            gc.collect()
            torch.cuda.empty_cache()

        # Running summary
        elapsed = time.time() - pipeline_start
        done = i + 1
        books_left = total_books - done
        active = books_processed + books_failed  # exclude skipped from ETA calc
        if active > 0:
            avg = elapsed / done
            eta = str(timedelta(seconds=int(avg * books_left)))
        else:
            eta = "..."

        print(f"\n  {'─'*55}")
        print(f"  Progress: {done}/{total_books} | Single: {books_single} | Multi: {books_multi} | Skipped: {books_skipped} | Failed: {books_failed} | ETA: {eta}")
        print(f"  {'─'*55}")

    # Final summary
    total_elapsed = time.time() - pipeline_start

    print(f"\n\n{'='*65}")
    print(f"  STAGE 3 COMPLETE")
    print(f"{'='*65}")
    print(f"  Books processed:      {books_processed}")
    print(f"  Books skipped:        {books_skipped} (already done)")
    print(f"  Books failed:         {books_failed}")
    print(f"  Single-speaker books: {books_single}")
    print(f"  Multi-speaker books:  {books_multi}")
    print(f"  Wall time:            {str(timedelta(seconds=int(total_elapsed)))}")

    print(f"\n  Per-book speaker counts:")
    for name, count in sorted(all_speaker_counts.items()):
        label = "SINGLE" if count <= 1 else f"MULTI ({count} speakers)"
        print(f"    {name}: {label}")

    single_hours = db_execute(
        """SELECT COALESCE(SUM(s.duration), 0) / 3600.0
        FROM segments s
        JOIN speaker_labels sl ON sl.segment_id = s.id
        WHERE sl.is_single_speaker = TRUE""",
        fetch=True
    )
    if single_hours:
        print(f"\n  TTS-usable (single speaker): {single_hours[0][0]:.2f} hours")

    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()