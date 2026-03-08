# DataBank → Chatterbox Exporter v2 (Clean Audiobooks, Multi-Speaker)
#
# Strict filtering:
#   - Grade A only
#   - Speakers with 300+ Grade A segments (enough data to learn)
#   - Duration 2-15s (skip ultra-short segments)
#   - No flagged/review segments
#   - No [SPLIT_N] segments
#   - Min whisper confidence 0.85
#
# Usage:
#    conda activate DataBank
#    cd "C:\Data bank"
#    python src/exporters/export_audiobooks_2.py

import os
import sys
import io
import csv
import shutil
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from dotenv import load_dotenv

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

# Load config/.env (this script is 3 levels deep: src/exporters/ -> project root)
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

import psycopg2

# ============================================================
#  CONFIG
# ============================================================

_db_url = os.getenv("DATABASE_URL")
if not _db_url:
    raise ValueError(
        "DATABASE_URL is not set. Check config/.env"
    )
DATABASE_URL = _db_url

DEFAULT_OUTPUT = os.getenv("TTS_EXPORT_V2_OUTPUT_DIR", "")

# Quality filters
GRADE = "A"
MIN_DURATION = 2.0
MAX_DURATION = 15.0
MIN_CONFIDENCE = 0.85
MIN_SPEAKER_SEGMENTS = 300  # speakers with fewer segments get excluded

from src.utils.logger import get_logger
log = get_logger("exporter_v2")


# ============================================================
#  DATABASE HELPER
# ============================================================

def query(sql, params=None):
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in rows]
    finally:
        conn.close()


# ============================================================
#  STEP 1: FIND QUALIFYING SPEAKERS
# ============================================================

def get_qualifying_speakers(min_segments):
    """Find speakers with enough Grade A segments to train on."""
    sql = """
    SELECT 
        sl.speaker_id,
        COUNT(*) as seg_count,
        SUM(seg.duration) as total_duration
    FROM segments seg
    JOIN sources src ON seg.source_id = src.id
    JOIN quality_scores qs ON qs.segment_id = seg.id
    JOIN speaker_labels sl ON sl.segment_id = seg.id
    WHERE src.source_type = 'audiobook'
      AND qs.grade = 'A'
      AND qs.needs_review = FALSE
      AND seg.duration >= %s
      AND seg.duration <= %s
      AND qs.whisper_confidence >= %s
    GROUP BY sl.speaker_id
    HAVING COUNT(*) >= %s
    ORDER BY SUM(seg.duration) DESC
    """
    rows = query(sql, (MIN_DURATION, MAX_DURATION, MIN_CONFIDENCE, min_segments))
    return {r["speaker_id"]: r for r in rows}


# ============================================================
#  STEP 2: EXPORT SEGMENTS
# ============================================================

def export(output_dir, min_speaker_segments=MIN_SPEAKER_SEGMENTS, copy_audio=True):
    output_dir = Path(output_dir)
    wavs_dir = output_dir / "wavs"

    # Clean output directory if it exists
    if wavs_dir.exists():
        print(f"\n  Cleaning old export at {wavs_dir}...")
        shutil.rmtree(str(wavs_dir))
    wavs_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 65)
    print("  DataBank → Chatterbox Exporter v2 (Clean)")
    print(f"  Output:         {output_dir}")
    print(f"  Grade:          {GRADE} only")
    print(f"  Duration:       {MIN_DURATION}-{MAX_DURATION}s")
    print(f"  Min confidence: {MIN_CONFIDENCE}")
    print(f"  Min speaker segs: {min_speaker_segments}")
    print("=" * 65)

    # Step 1: Find qualifying speakers
    print(f"\n  Finding speakers with {min_speaker_segments}+ clean segments...", end=" ", flush=True)
    speakers = get_qualifying_speakers(min_speaker_segments)
    print(f"{len(speakers)} speakers qualify")

    if not speakers:
        print("  No speakers qualify. Try lowering --min-speaker-segs.")
        return

    total_qualifying_segs = sum(s["seg_count"] for s in speakers.values())
    total_qualifying_hours = sum(s["total_duration"] for s in speakers.values()) / 3600

    print(f"\n  Total qualifying: {total_qualifying_segs:,} segments | {total_qualifying_hours:.2f} hours")

    # Step 2: Query all segments for qualifying speakers
    speaker_ids = list(speakers.keys())
    placeholders = ",".join(["%s"] * len(speaker_ids))

    sql = f"""
    SELECT
        seg.id,
        seg.audio_path,
        COALESCE(NULLIF(seg.text_normalized, ''), seg.text) AS text,
        seg.duration,
        seg.start_time,
        seg.end_time,
        qs.grade,
        qs.whisper_confidence,
        qs.snr_db,
        qs.needs_review,
        src.name AS source_name,
        COALESCE(sl.speaker_id, 'UNKNOWN') AS speaker_id,
        COALESCE(sl.is_single_speaker, FALSE) AS is_single_speaker,
        COALESCE(dl.dialect, 'unknown') AS dialect,
        COALESCE(dl.confidence, 0.0) AS dialect_confidence
    FROM segments seg
    JOIN sources src ON seg.source_id = src.id
    JOIN quality_scores qs ON qs.segment_id = seg.id
    LEFT JOIN speaker_labels sl ON sl.segment_id = seg.id
    LEFT JOIN dialect_labels dl ON dl.segment_id = seg.id
    WHERE src.source_type = 'audiobook'
      AND qs.grade = 'A'
      AND qs.needs_review = FALSE
      AND seg.duration >= %s
      AND seg.duration <= %s
      AND qs.whisper_confidence >= %s
      AND sl.speaker_id IN ({placeholders})
    ORDER BY sl.speaker_id, src.name, seg.segment_index
    """

    params = [MIN_DURATION, MAX_DURATION, MIN_CONFIDENCE] + speaker_ids

    print(f"\n  Querying segments...", end=" ", flush=True)
    t0 = time.time()
    rows = query(sql, params)
    print(f"{len(rows):,} segments ({time.time()-t0:.1f}s)")

    # Filter out [SPLIT_N] and garbage text
    before = len(rows)
    rows = [r for r in rows if r["text"]
            and not r["text"].startswith("[SPLIT_")
            and len(r["text"].strip()) >= 5
            and not r["text"].strip().startswith("[NO_TRANSCRIPT")]
    after = len(rows)
    if before != after:
        print(f"  Filtered {before - after} bad text segments → {after:,} remaining")

    if not rows:
        print("  No segments remaining after filtering.")
        return

    # Stats
    total_duration = sum(r["duration"] for r in rows)
    speaker_set = set(r["speaker_id"] for r in rows)
    source_set = set(r["source_name"] for r in rows)

    dialect_counts = {}
    speaker_durations = {}
    for r in rows:
        d = r["dialect"]
        dialect_counts[d] = dialect_counts.get(d, 0) + 1
        spk = r["speaker_id"]
        speaker_durations[spk] = speaker_durations.get(spk, 0.0) + r["duration"]

    print(f"\n  Final dataset:")
    print(f"    Segments:  {len(rows):,}")
    print(f"    Duration:  {total_duration/3600:.2f} hours")
    print(f"    Sources:   {len(source_set)} books")
    print(f"    Speakers:  {len(speaker_set)}")

    print(f"\n  Dialects:")
    for d in sorted(dialect_counts.keys(), key=lambda x: dialect_counts[x], reverse=True):
        cnt = dialect_counts[d]
        pct = cnt / len(rows) * 100
        print(f"    {d:<12} {cnt:>6,} ({pct:.1f}%)")

    print(f"\n  Speakers:")
    for spk in sorted(speaker_durations.keys(), key=lambda x: speaker_durations[x], reverse=True):
        dur = speaker_durations[spk]
        seg_cnt = sum(1 for r in rows if r["speaker_id"] == spk)
        print(f"    {spk[:55]:<55} {dur/3600:.2f}h ({seg_cnt:,} segs)")

    # Step 3: Copy audio + write metadata
    print(f"\n  {'Copying' if copy_audio else 'Linking'} audio files...")

    metadata = []
    copied = 0
    errors = 0

    from tqdm import tqdm
    log_step = max(1, len(rows) // 10)
    for i, r in enumerate(tqdm(rows, desc="  Exporting", unit="seg", bar_format="  Exporting |{bar:40}| {n_fmt}/{total_fmt}", leave=False, file=sys.stdout, dynamic_ncols=True)):
        src_path = Path(r["audio_path"])

        if not src_path.exists():
            errors += 1
            continue

        filename = src_path.name
        dst_path = wavs_dir / filename

        # Handle duplicate filenames across books
        if dst_path.exists():
            book_prefix = r["source_name"][:15].replace(" ", "_")
            filename = f"{book_prefix}_{filename}"
            dst_path = wavs_dir / filename

        if copy_audio:
            try:
                shutil.copy2(str(src_path), str(dst_path))
                copied += 1
            except Exception as e:
                errors += 1
                continue
        else:
            copied += 1

        metadata.append({
            "filename": filename,
            "text": r["text"],
            "duration": round(r["duration"], 3),
            "speaker_id": r["speaker_id"],
            "source_name": r["source_name"],
            "grade": r["grade"],
            "confidence": round(r["whisper_confidence"] or 0.0, 4),
            "snr_db": round(r["snr_db"] or 0.0, 2),
            "dialect": r["dialect"],
            "dialect_confidence": round(r["dialect_confidence"] or 0.0, 4),
            "is_single_speaker": r["is_single_speaker"],
        })

        if i > 0 and i % log_step == 0:
            pct = (i / len(rows)) * 100
            log.info(f"    [{pct:2.0f}%] {i}/{len(rows)} segments exported...")

    # Write full metadata CSV (for analysis)
    csv_path = output_dir / "metadata_full.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "text", "duration", "speaker_id", "source_name",
            "grade", "confidence", "snr_db", "dialect", "dialect_confidence",
            "is_single_speaker",
        ])
        writer.writeheader()
        writer.writerows(metadata)

    # Write pipe-delimited metadata for Chatterbox dataset.py
    # Format: filename|text|speaker_id
    train_csv_path = output_dir / "metadata.csv"
    with open(train_csv_path, "w", encoding="utf-8") as f:
        for m in metadata:
            f.write(f"{m['filename']}|{m['text']}|{m['speaker_id']}\n")

    # Write speaker manifest
    speaker_manifest_path = output_dir / "speakers.csv"
    with open(speaker_manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker_id", "segments", "hours"])
        for spk in sorted(speaker_durations.keys(), key=lambda x: speaker_durations[x], reverse=True):
            dur = speaker_durations[spk]
            seg_count = sum(1 for m in metadata if m["speaker_id"] == spk)
            writer.writerow([spk, seg_count, round(dur / 3600, 3)])

    print(f"\n  Done!")
    print(f"    Copied:   {copied:,} files")
    print(f"    Errors:   {errors}")
    print(f"    metadata.csv:      {train_csv_path} ({len(metadata):,} rows)")
    print(f"    metadata_full.csv: {csv_path}")
    print(f"    speakers.csv:      {speaker_manifest_path}")
    print(f"    wavs/:             {wavs_dir}")

    # Estimate disk usage
    avg_size_kb = 100  # rough estimate per segment
    est_gb = copied * avg_size_kb / 1024 / 1024
    print(f"    Est. size:         ~{est_gb:.1f} GB")
    print("=" * 65)
    print()


# ============================================================
#  CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Export clean audiobook data for Chatterbox training (v2)")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-speaker-segs", type=int, default=MIN_SPEAKER_SEGMENTS,
                        help="Minimum Grade A segments per speaker (default: 300)")
    parser.add_argument("--no-copy", action="store_true", help="Metadata only, skip audio copy")

    args = parser.parse_args()

    export(
        output_dir=args.output,
        min_speaker_segments=args.min_speaker_segs,
        copy_audio=not args.no_copy,
    )


if __name__ == "__main__":
    main()