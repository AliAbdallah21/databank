# DataBank → Chatterbox Exporter (Audiobooks, Multi-Speaker)
#
# Queries PostgreSQL for audiobook segments that passed Stage 1/2/3,
# copies audio files, writes metadata.csv with speaker_id column.
#
# Usage:
#    conda activate DataBank
#    cd "C:\Data bank"
#    python src/exporters/export_audiobooks.py
#
# Or copy this file wherever and run it directly.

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

DEFAULT_OUTPUT = os.getenv("TTS_EXPORT_OUTPUT_DIR", "")

# Filters
DEFAULT_GRADES = ("A", "B", "C")       # all grades
MIN_DURATION = 1.0                      # seconds
MAX_DURATION = 15.0                     # seconds
MIN_CONFIDENCE = 0.0                    # whisper confidence (0 = no filter)
EXCLUDE_NEEDS_REVIEW = True             # skip flagged segments
EXCLUDE_SPLIT_SEGMENTS = True           # skip [SPLIT_N] text segments

from src.utils.logger import get_logger
log = get_logger("exporter")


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
#  MAIN EXPORT
# ============================================================

def export(output_dir, grades, min_dur, max_dur, dialect_filter=None, speaker_filter=None, copy_audio=True):
    output_dir = Path(output_dir)
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 65)
    print("  DataBank → Chatterbox Exporter (Audiobooks)")
    print(f"  Output: {output_dir}")
    print(f"  Grades: {grades}")
    print(f"  Duration: {min_dur}-{max_dur}s")
    if dialect_filter:
        print(f"  Dialect: {dialect_filter}")
    if speaker_filter:
        print(f"  Speaker: {speaker_filter}")
    print("=" * 65)

    # Build query
    grade_placeholders = ",".join(["%s"] * len(grades))

    sql = f"""
    SELECT
        seg.id,
        seg.audio_path,
        seg.text,
        seg.duration,
        seg.start_time,
        seg.end_time,
        qs.grade,
        qs.whisper_confidence,
        qs.snr_db,
        qs.needs_review,
        src.name AS source_name,
        src.source_type,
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
      AND qs.grade IN ({grade_placeholders})
      AND seg.duration >= %s
      AND seg.duration <= %s
    """

    params = list(grades) + [min_dur, max_dur]

    if EXCLUDE_NEEDS_REVIEW:
        sql += " AND qs.needs_review = FALSE"

    if dialect_filter:
        sql += " AND dl.dialect = %s"
        params.append(dialect_filter)

    if speaker_filter:
        sql += " AND sl.speaker_id = %s"
        params.append(speaker_filter)

    sql += " ORDER BY src.name, seg.segment_index"

    print(f"\n  Querying database...", end=" ", flush=True)
    t0 = time.time()
    rows = query(sql, params)
    print(f"{len(rows):,} segments found ({time.time()-t0:.1f}s)")

    if not rows:
        print("  No segments match filters. Exiting.")
        return

    # Filter out [SPLIT_N] text segments
    if EXCLUDE_SPLIT_SEGMENTS:
        before = len(rows)
        rows = [r for r in rows if not r["text"].startswith("[SPLIT_")]
        after = len(rows)
        if before != after:
            print(f"  Excluded {before - after} SPLIT segments → {after:,} remaining")

    # Filter out empty/garbage text
    rows = [r for r in rows if r["text"] and len(r["text"].strip()) >= 3]
    print(f"  After text filter: {len(rows):,} segments")

    # Stats
    total_duration = sum(r["duration"] for r in rows)
    speakers = set(r["speaker_id"] for r in rows)
    sources = set(r["source_name"] for r in rows)
    dialects = {}
    grades_count = {}
    speaker_durations = {}

    for r in rows:
        d = r["dialect"]
        dialects[d] = dialects.get(d, 0) + 1
        g = r["grade"]
        grades_count[g] = grades_count.get(g, 0) + 1
        spk = r["speaker_id"]
        speaker_durations[spk] = speaker_durations.get(spk, 0.0) + r["duration"]

    print(f"\n  Summary:")
    print(f"    Segments:  {len(rows):,}")
    print(f"    Duration:  {total_duration/3600:.2f} hours")
    print(f"    Sources:   {len(sources)} books")
    print(f"    Speakers:  {len(speakers)} unique")

    print(f"\n  Grades:")
    for g in sorted(grades_count.keys()):
        cnt = grades_count[g]
        pct = cnt / len(rows) * 100
        print(f"    {g}: {cnt:,} ({pct:.1f}%)")

    print(f"\n  Dialects:")
    for d in sorted(dialects.keys()):
        cnt = dialects[d]
        pct = cnt / len(rows) * 100
        print(f"    {d}: {cnt:,} ({pct:.1f}%)")

    print(f"\n  Top 10 speakers by duration:")
    sorted_speakers = sorted(speaker_durations.items(), key=lambda x: x[1], reverse=True)[:10]
    for spk, dur in sorted_speakers:
        seg_count = sum(1 for r in rows if r["speaker_id"] == spk)
        print(f"    {spk[:50]:<50} {dur/3600:.2f}h ({seg_count:,} segs)")

    # Copy audio + write metadata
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

        # Use original filename (already unique per book from Stage 1)
        filename = src_path.name
        dst_path = wavs_dir / filename

        # Handle duplicate filenames across books
        if dst_path.exists():
            # Prefix with book name hash to avoid collision
            book_prefix = r["source_name"][:10].replace(" ", "_")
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

    # Write full metadata CSV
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

    # Write speaker manifest (speaker_id → segment count + hours)
    speaker_manifest_path = output_dir / "speakers.csv"
    with open(speaker_manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker_id", "segments", "hours"])
        for spk, dur in sorted(speaker_durations.items(), key=lambda x: x[1], reverse=True):
            seg_count = sum(1 for m in metadata if m["speaker_id"] == spk)
            writer.writerow([spk, seg_count, round(dur / 3600, 3)])

    print(f"\n  Done!")
    print(f"    Copied:   {copied:,} files")
    print(f"    Errors:   {errors}")
    print(f"    metadata.csv:      {train_csv_path} ({len(metadata):,} rows)")
    print(f"    metadata_full.csv: {csv_path}")
    print(f"    speakers.csv:      {speaker_manifest_path}")
    print(f"    wavs/:             {wavs_dir}")
    print(f"    Total size:        ~{copied * 100 / 1024:.1f} MB (est)")
    print("=" * 65)
    print()


# ============================================================
#  CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Export DataBank audiobook segments for Chatterbox training")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--grades", type=str, default="A,B,C", help="Comma-separated grades to include")
    parser.add_argument("--min-dur", type=float, default=MIN_DURATION, help="Minimum segment duration (seconds)")
    parser.add_argument("--max-dur", type=float, default=MAX_DURATION, help="Maximum segment duration (seconds)")
    parser.add_argument("--dialect", type=str, default=None, help="Filter by dialect (e.g. Egyptian)")
    parser.add_argument("--speaker", type=str, default=None, help="Filter by speaker_id")
    parser.add_argument("--no-copy", action="store_true", help="Don't copy audio files (metadata only)")

    args = parser.parse_args()
    grades = tuple(args.grades.split(","))

    export(
        output_dir=args.output,
        grades=grades,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        dialect_filter=args.dialect,
        speaker_filter=args.speaker,
        copy_audio=not args.no_copy,
    )


if __name__ == "__main__":
    main()