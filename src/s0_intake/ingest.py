# DataBank - Stage 0: Data Intake
#
# Ingests two data sources into the DataBank database:
#
# 1. DAHEEH (pre-aligned TTS data)
#    Already aligned, single speaker, variable length - GOLD data
#
# 2. AUDIOBOOKS (rough-aligned, needs reprocessing)
#    Fixed 10s segments, multi-speaker, Whisper hallucinations present
#
# This script does NOT modify any source files.
# It reads them in place and registers metadata in PostgreSQL.
#
# IDEMPOTENT — safe to re-run. Uses ON CONFLICT DO NOTHING with
# natural unique keys: (name, source_type) for sources, audio_path
# for segments. Downstream labels (dialect, speaker, quality) are
# never deleted or touched on re-runs.
#
# Usage:
#    cd "C:\Data bank"
#    conda activate DataBank
#    python src/s0_intake/ingest.py

import sys
import io

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace'
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding='utf-8', errors='replace'
    )

import csv
import os
import uuid
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from dotenv import load_dotenv

# Ensure project root is in sys.path so 'src' package is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Load config/.env before accessing os.getenv
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

from src.utils.db import execute, execute_many, test_connection, validate_env
from src.utils.audio import get_audio_info
from src.utils.logger import get_logger

log = get_logger("s0_intake")


# ============================================================
#  CONFIG — All paths loaded from config/.env
# ============================================================

_daheeh_root_raw = os.getenv("DAHEEH_ROOT")
if not _daheeh_root_raw:
    raise ValueError(
        "DAHEEH_ROOT is not set. Add it to config/.env "
        "(path to the Daheeh TTS dataset root, containing wavs/ and metadata_full.csv)"
    )
DAHEEH_ROOT = Path(_daheeh_root_raw)
DAHEEH_WAVS = DAHEEH_ROOT / "wavs"
DAHEEH_CSV = DAHEEH_ROOT / "metadata_full.csv"

_parts_raw = os.getenv("AUDIOBOOK_PARTS")
if not _parts_raw:
    raise ValueError(
        "AUDIOBOOK_PARTS is not set. Add it to config/.env "
        "(comma-separated list, e.g. D:\\part1,D:\\part2,D:\\part3)"
    )
AUDIOBOOK_PARTS = [Path(p.strip()) for p in _parts_raw.split(",") if p.strip()]


# ============================================================
#  ENSURE IDEMPOTENCY CONSTRAINTS EXIST
#
#  Applies UNIQUE constraints to the live database if they are
#  not already present. Safe to run on existing databases —
#  uses ADD CONSTRAINT IF NOT EXISTS.
#
#  Required for ON CONFLICT DO NOTHING to work.
# ============================================================

def ensure_idempotency_constraints():
    """
    Ensure the UNIQUE constraints that power idempotency are in place.
    Checks pg_constraint before issuing ALTER TABLE so it's safe on any DB state.
    PostgreSQL does not support ADD CONSTRAINT IF NOT EXISTS, so we check first.
    """
    log.info("Checking idempotency constraints...")

    constraints = [
        (
            "uq_sources_name_type",
            "ALTER TABLE sources ADD CONSTRAINT uq_sources_name_type UNIQUE (name, source_type)"
        ),
        (
            "uq_segments_audio_path",
            "ALTER TABLE segments ADD CONSTRAINT uq_segments_audio_path UNIQUE (audio_path)"
        ),
    ]

    for constraint_name, alter_sql in constraints:
        # Check whether the constraint already exists in pg_constraint
        existing = execute(
            "SELECT 1 FROM pg_constraint WHERE conname = %s",
            (constraint_name,),
            fetch=True
        )
        if existing:
            log.info(f"  Constraint {constraint_name}: already exists, skipping")
        else:
            try:
                execute(alter_sql)
                log.info(f"  Constraint {constraint_name}: created OK")
            except Exception as e:
                log.error(
                    f"  Constraint {constraint_name} could not be applied: {e}\n"
                    f"  If you have duplicate rows in the table, deduplicate them first."
                )
                raise



# ============================================================
#  DAHEEH INGESTION — Pre-aligned gold data
# ============================================================

def ingest_daheeh():
    """
    Ingest the Daheeh TTS dataset.
    Each row in metadata_full.csv becomes a segment.
    Groups by source_video to create source entries.

    IDEMPOTENT: uses ON CONFLICT (name, source_type) DO NOTHING for sources,
    and ON CONFLICT (audio_path) DO NOTHING for segments.
    On re-run, existing rows are skipped and downstream labels are preserved.
    """
    log.info("=" * 60)
    log.info("INGESTING DAHEEH DATA (pre-aligned)")
    log.info(f"  CSV:  {DAHEEH_CSV}")
    log.info(f"  Wavs: {DAHEEH_WAVS}")
    log.info("=" * 60)

    if not DAHEEH_CSV.exists():
        log.error(f"CSV not found: {DAHEEH_CSV}")
        return 0, 0.0, 0, 0

    if not DAHEEH_WAVS.exists():
        log.error(f"Wavs folder not found: {DAHEEH_WAVS}")
        return 0, 0.0, 0, 0

    # Read CSV
    rows = []
    with open(DAHEEH_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    log.info(f"  Found {len(rows):,} rows in CSV")

    # Group by source_video to create source entries
    videos = {}
    for row in rows:
        video = row.get("source_video", "unknown")
        if video not in videos:
            videos[video] = []
        videos[video].append(row)

    log.info(f"  Found {len(videos)} unique source videos")

    total_segments_new = 0
    total_segments_skipped = 0
    total_sources_new = 0
    total_sources_skipped = 0
    total_errors = 0
    total_duration = 0.0

    for video_name, video_rows in tqdm(videos.items(), desc="Daheeh videos", file=sys.stdout, dynamic_ncols=True):
        source_name = f"الدحيح - {video_name}"
        source_duration = sum(float(r.get("duration", 0)) for r in video_rows)

        # --- SOURCE: ON CONFLICT (name, source_type) DO NOTHING ---
        # If the source already exists, we skip the insert and find the existing id.
        result = execute(
            """
            INSERT INTO sources (id, name, source_type, language_hint, has_transcript,
                                 raw_audio_path, total_duration, notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT ON CONSTRAINT uq_sources_name_type DO NOTHING
            RETURNING id
            """,
            (
                str(uuid.uuid4()),
                source_name,
                "youtube",
                "ar-eg",
                True,
                str(DAHEEH_WAVS),
                source_duration,
                "Pre-aligned Chatterbox TTS dataset. Single speaker. Variable length. Egyptian dialect."
            ),
            fetch=True
        )

        if result:
            # Row was inserted — new source
            source_id = result[0][0]
            total_sources_new += 1
        else:
            # Row already existed — look up the existing id
            existing = execute(
                "SELECT id FROM sources WHERE name = %s AND source_type = %s",
                (source_name, "youtube"),
                fetch=True
            )
            source_id = existing[0][0]
            total_sources_skipped += 1

        # --- SEGMENTS ---
        for idx, row in enumerate(video_rows):
            filename = row.get("filename", "")
            text = row.get("text", "")
            duration = float(row.get("duration", 0))
            source_segment = row.get("source_segment", "")

            # Build audio path
            audio_path = DAHEEH_WAVS / filename
            if not str(filename).endswith(".wav"):
                audio_path = DAHEEH_WAVS / f"{filename}.wav"

            if not audio_path.exists():
                log.debug(f"  Audio not found, skipping: {audio_path}")
                total_errors += 1
                continue

            if not text.strip():
                log.debug(f"  Empty text, skipping: {filename}")
                total_errors += 1
                continue

            # Extract segment index from source_segment if possible
            seg_idx = None
            if source_segment:
                try:
                    seg_idx = int(source_segment.split("_")[-1])
                except (ValueError, IndexError):
                    seg_idx = idx

            segment_id = str(uuid.uuid4())

            # --- SEGMENT: ON CONFLICT (audio_path) DO NOTHING ---
            seg_result = execute(
                """
                INSERT INTO segments (id, source_id, audio_path, text, start_time,
                                      end_time, duration, segment_index)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT ON CONSTRAINT uq_segments_audio_path DO NOTHING
                RETURNING id
                """,
                (
                    segment_id,
                    source_id,
                    str(audio_path),
                    text.strip(),
                    0.0,
                    duration,
                    duration,
                    seg_idx
                ),
                fetch=True
            )

            if seg_result:
                # New segment — also insert labels
                new_seg_id = seg_result[0][0]
                total_segments_new += 1
                total_duration += duration

                # Quality score — Daheeh is pre-aligned, Grade A
                execute(
                    """
                    INSERT INTO quality_scores (segment_id, whisper_confidence, grade, needs_review)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (segment_id) DO NOTHING
                    """,
                    (new_seg_id, 0.95, "A", False)
                )

                # Dialect label — Egyptian
                execute(
                    """
                    INSERT INTO dialect_labels (segment_id, dialect, confidence, detection_method, register)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (segment_id) DO NOTHING
                    """,
                    (new_seg_id, "egyptian", 0.99, "metadata", "mixed")
                )

                # Speaker label — single speaker (Daheeh host)
                execute(
                    """
                    INSERT INTO speaker_labels (segment_id, speaker_id, is_single_speaker)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (segment_id) DO NOTHING
                    """,
                    (new_seg_id, "daheeh_host", True)
                )
            else:
                # Segment already existed — skip labels entirely (preserve downstream work)
                total_segments_skipped += 1

    hours = total_duration / 3600
    log.info(f"  Daheeh ingestion complete:")
    log.info(f"    Sources:  {total_sources_new:,} new | {total_sources_skipped:,} already existed")
    log.info(f"    Segments: {total_segments_new:,} new | {total_segments_skipped:,} already existed")
    log.info(f"    Duration added: {hours:.2f} hours")
    log.info(f"    Errors:   {total_errors:,}")

    return total_segments_new, hours, total_sources_new, total_sources_skipped


# ============================================================
#  AUDIOBOOK INGESTION — Rough-aligned, needs reprocessing
# ============================================================

def ingest_audiobooks():
    """
    Ingest audiobook data from AUDIOBOOK_PARTS directories.

    Structure: partN/book_name/segment_NNNN/audio.wav + transcript.txt

    These are fixed 10s segments with known issues:
    - Whisper hallucinations in transcripts
    - Multi-speaker content
    - Forced 10s splits (not natural boundaries)

    All segments are ingested as Grade C (needs reprocessing in Stage 1).

    IDEMPOTENT: uses ON CONFLICT (name, source_type) DO NOTHING for sources,
    and ON CONFLICT (audio_path) DO NOTHING for segments.
    On re-run, existing rows are skipped and downstream labels are preserved.
    """
    log.info("=" * 60)
    log.info("INGESTING AUDIOBOOK DATA (needs reprocessing)")
    log.info(f"  Parts: {len(AUDIOBOOK_PARTS)}")
    log.info("=" * 60)

    total_segments_new = 0
    total_segments_skipped = 0
    total_sources_new = 0
    total_sources_skipped = 0
    total_errors = 0
    total_duration = 0.0
    total_books = 0

    # Known Whisper hallucination patterns to flag
    hallucination_patterns = [
        "ترجمة نانسي",
        "اشتركوا في القناة",
        "ترجمة من الفرنسية",
        "ترجمة إلى العربية",
        "شاهدوا المزيد",
        "اشترك في القناة",
        "لا تنسوا الاشتراك",
        "أعجبني هذا الفيديو",
        "ترجمة حفصة",
        "ترجمة سارة",
    ]

    for part_dir in AUDIOBOOK_PARTS:
        if not part_dir.exists():
            log.warning(f"  Part directory not found, skipping: {part_dir}")
            continue

        log.info(f"  Scanning {part_dir}...")

        # Each subfolder in partN is a book
        book_dirs = [d for d in part_dir.iterdir() if d.is_dir()]
        log.info(f"    Found {len(book_dirs)} books in {part_dir.name}")

        for book_dir in tqdm(book_dirs, desc=f"{part_dir.name} books", file=sys.stdout, dynamic_ncols=True):
            book_name = book_dir.name
            total_books += 1

            # Count segments first
            segment_dirs = sorted([
                d for d in book_dir.iterdir()
                if d.is_dir() and d.name.startswith("segment_")
            ])

            if not segment_dirs:
                log.debug(f"    No segments in {book_name}, skipping")
                continue

            # --- SOURCE: ON CONFLICT (name, source_type) DO NOTHING ---
            result = execute(
                """
                INSERT INTO sources (id, name, source_type, language_hint, has_transcript,
                                     raw_audio_path, notes)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT ON CONSTRAINT uq_sources_name_type DO NOTHING
                RETURNING id
                """,
                (
                    str(uuid.uuid4()),
                    book_name,
                    "audiobook",
                    "ar",
                    True,
                    str(book_dir),
                    f"Audiobook from {part_dir.name}. Fixed 10s segments. Multi-speaker. Needs re-alignment."
                ),
                fetch=True
            )

            if result:
                source_id = result[0][0]
                is_new_source = True
                total_sources_new += 1
            else:
                existing = execute(
                    "SELECT id FROM sources WHERE name = %s AND source_type = %s",
                    (book_name, "audiobook"),
                    fetch=True
                )
                source_id = existing[0][0]
                is_new_source = False
                total_sources_skipped += 1

            book_duration = 0.0
            book_segments_new = 0

            for seg_dir in segment_dirs:
                audio_file = seg_dir / "audio.wav"
                transcript_file = seg_dir / "transcript.txt"

                if not audio_file.exists():
                    log.debug(f"      No audio.wav in {seg_dir.name}")
                    total_errors += 1
                    continue

                # Read transcript
                text = ""
                if transcript_file.exists():
                    try:
                        text = transcript_file.read_text(encoding="utf-8").strip()
                    except UnicodeDecodeError:
                        try:
                            text = transcript_file.read_text(encoding="cp1256").strip()
                        except Exception:
                            log.debug(f"      Can't read transcript: {transcript_file}")
                            text = ""

                # Get audio duration
                try:
                    audio_info = get_audio_info(str(audio_file))
                    duration = audio_info["duration"]
                except Exception as e:
                    log.debug(f"      Can't read audio: {audio_file} — {e}")
                    total_errors += 1
                    continue

                # Check for hallucination patterns
                is_hallucinated = any(pattern in text for pattern in hallucination_patterns)
                needs_review = is_hallucinated or len(text) < 5 or not text

                # Extract segment index
                seg_idx = None
                try:
                    seg_idx = int(seg_dir.name.split("_")[-1])
                except (ValueError, IndexError):
                    pass

                segment_id = str(uuid.uuid4())

                # --- SEGMENT: ON CONFLICT (audio_path) DO NOTHING ---
                seg_result = execute(
                    """
                    INSERT INTO segments (id, source_id, audio_path, text, start_time,
                                          end_time, duration, segment_index)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT ON CONSTRAINT uq_segments_audio_path DO NOTHING
                    RETURNING id
                    """,
                    (
                        segment_id,
                        source_id,
                        str(audio_file),
                        text if text else "[NO_TRANSCRIPT]",
                        seg_idx * 10.0 if seg_idx is not None else 0.0,
                        (seg_idx * 10.0 + duration) if seg_idx is not None else duration,
                        duration,
                        seg_idx
                    ),
                    fetch=True
                )

                if seg_result:
                    # New segment — also insert quality score
                    new_seg_id = seg_result[0][0]
                    total_segments_new += 1
                    book_duration += duration
                    total_duration += duration
                    book_segments_new += 1

                    # Grade C — needs reprocessing
                    execute(
                        """
                        INSERT INTO quality_scores (segment_id, grade, needs_review, reviewed)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (segment_id) DO NOTHING
                        """,
                        (new_seg_id, "C", needs_review, False)
                    )
                else:
                    # Segment already existed — leave quality score entirely intact
                    total_segments_skipped += 1

            # Only update total_duration for the source if we added new segments
            if is_new_source or book_segments_new > 0:
                execute(
                    """
                    UPDATE sources SET total_duration = COALESCE(total_duration, 0) + %s
                    WHERE id = %s
                    """,
                    (book_duration, source_id)
                )

    hours = total_duration / 3600
    log.info(f"  Audiobook ingestion complete:")
    log.info(f"    Books:    {total_books:,} scanned")
    log.info(f"    Sources:  {total_sources_new:,} new | {total_sources_skipped:,} already existed")
    log.info(f"    Segments: {total_segments_new:,} new | {total_segments_skipped:,} already existed")
    log.info(f"    Duration added: {hours:.2f} hours")
    log.info(f"    Errors:   {total_errors:,}")

    return total_segments_new, hours, total_sources_new, total_sources_skipped


# ============================================================
#  SUMMARY — Show what's in the database
# ============================================================

def print_summary():
    """Print a summary of what's in the database."""
    log.info("=" * 60)
    log.info("DATABASE SUMMARY")
    log.info("=" * 60)

    # Total sources
    rows = execute("SELECT source_type, COUNT(*), COALESCE(SUM(total_duration), 0) FROM sources GROUP BY source_type", fetch=True)
    for source_type, count, duration in rows:
        hours = duration / 3600 if duration else 0
        log.info(f"  {source_type:12s}: {count:6,} sources | {hours:8.2f} hours")

    # Total segments
    rows = execute("SELECT COUNT(*), COALESCE(SUM(duration), 0) FROM segments", fetch=True)
    if rows:
        seg_count, total_dur = rows[0]
        log.info(f"  Total segments: {seg_count:,}")
        log.info(f"  Total duration: {total_dur / 3600:.2f} hours")

    # Quality distribution
    rows = execute("SELECT grade, COUNT(*) FROM quality_scores GROUP BY grade ORDER BY grade", fetch=True)
    if rows:
        log.info("  Quality grades:")
        for grade, count in rows:
            log.info(f"    Grade {grade}: {count:,}")

    # Flagged for review
    rows = execute("SELECT COUNT(*) FROM quality_scores WHERE needs_review = TRUE", fetch=True)
    if rows:
        log.info(f"  Needs review: {rows[0][0]:,}")


# ============================================================
#  TARGETED INTAKE — Specific files
# ============================================================

def ingest_specific_sources(wav_paths):
    """
    Ingest a specific list of .wav files.
    Infers book name from folder structure:
    - If parent is "audio_book", book name is grandparent.
    - Else book name is parent folder name.
    
    Returns the UUIDs of the registered sources.
    """
    log.info("=" * 60)
    log.info("INGESTING TARGETED SOURCES")
    log.info(f"  Files: {len(wav_paths)}")
    log.info("=" * 60)

    total_segments_new = 0
    total_segments_skipped = 0
    total_sources_new = 0
    total_sources_skipped = 0
    total_errors = 0
    total_duration = 0.0
    
    source_ids = set()

    for wav_path_str in tqdm(wav_paths, desc="Targeted files", file=sys.stdout, dynamic_ncols=True):
        wav_file = Path(wav_path_str)
        if not wav_file.exists() or not wav_file.is_file():
            log.warning(f"  File not found or not a file: {wav_file}")
            total_errors += 1
            continue
            
        # Infer book name
        parent = wav_file.parent
        if parent.name == "audio_book":
            book_name = parent.parent.name
        else:
            book_name = wav_file.stem
            
        # --- SOURCE: ON CONFLICT DO NOTHING ---
        result = execute(
            """
            INSERT INTO sources (id, name, source_type, language_hint, has_transcript,
                                 raw_audio_path, notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT ON CONSTRAINT uq_sources_name_type DO NOTHING
            RETURNING id
            """,
            (
                str(uuid.uuid4()),
                book_name,
                "audiobook",
                "ar",
                True,
                str(wav_file.parent),
                f"Targeted ingestion. Audiobook. Needs re-alignment."
            ),
            fetch=True
        )

        if result:
            source_id = result[0][0]
            is_new_source = True
            total_sources_new += 1
        else:
            existing = execute(
                "SELECT id FROM sources WHERE name = %s AND source_type = %s",
                (book_name, "audiobook"),
                fetch=True
            )
            source_id = existing[0][0]
            is_new_source = False
            total_sources_skipped += 1
            
        source_ids.add(source_id)

        # Get audio duration
        duration = 0.0
        try:
            audio_info = get_audio_info(str(wav_file))
            duration = audio_info["duration"]
        except Exception as e:
            log.debug(f"      Can't read audio: {wav_file} — {e}")
            total_errors += 1
            continue

        # Extract transcript if exists (same folder but transcript.txt)
        transcript_file = wav_file.with_name("transcript.txt")
        text = ""
        if transcript_file.exists():
            try:
                text = transcript_file.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError:
                try:
                    text = transcript_file.read_text(encoding="cp1256").strip()
                except Exception:
                    pass
                    
        is_hallucinated = any(pattern in text for pattern in [
            "ترجمة نانسي", "اشتركوا في القناة", "ترجمة من الفرنسية", "ترجمة إلى العربية",
            "شاهدوا المزيد", "اشترك في القناة", "لا تنسوا الاشتراك", "أعجبني هذا الفيديو",
            "ترجمة حفصة", "ترجمة سارة",
        ])
        needs_review = is_hallucinated or len(text) < 5 or not text

        # Extract segment index
        seg_idx = None
        try:
            seg_idx = int(parent.name.split("_")[-1])
        except (ValueError, IndexError):
            pass

        segment_id = str(uuid.uuid4())

        # --- SEGMENT: ON CONFLICT DO NOTHING ---
        seg_result = execute(
            """
            INSERT INTO segments (id, source_id, audio_path, text, start_time,
                                  end_time, duration, segment_index)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT ON CONSTRAINT uq_segments_audio_path DO NOTHING
            RETURNING id
            """,
            (
                segment_id,
                source_id,
                str(wav_file),
                text if text else "[NO_TRANSCRIPT]",
                seg_idx * 10.0 if seg_idx is not None else 0.0,
                (seg_idx * 10.0 + duration) if seg_idx is not None else duration,
                duration,
                seg_idx
            ),
            fetch=True
        )

        if seg_result:
            new_seg_id = seg_result[0][0]
            total_segments_new += 1
            total_duration += duration
            
            # Grade C — needs reprocessing
            execute(
                """
                INSERT INTO quality_scores (segment_id, grade, needs_review, reviewed)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (segment_id) DO NOTHING
                """,
                (new_seg_id, "C", needs_review, False)
            )
            
            execute(
                """
                UPDATE sources SET total_duration = COALESCE(total_duration, 0) + %s
                WHERE id = %s
                """,
                (duration, source_id)
            )
        else:
            total_segments_skipped += 1

    hours = total_duration / 3600
    log.info(f"  Targeted ingestion complete:")
    log.info(f"    Sources:  {total_sources_new:,} new | {total_sources_skipped:,} already existed")
    log.info(f"    Segments: {total_segments_new:,} new | {total_segments_skipped:,} already existed")
    log.info(f"    Duration added: {hours:.2f} hours")
    log.info(f"    Errors:   {total_errors:,}")

    return list(source_ids), total_segments_new, hours, total_sources_new, total_sources_skipped


# ============================================================
#  MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="DataBank Stage 0 Intake")
    parser.add_argument("--sources", nargs="+", help="Specific wav paths to ingest")
    args = parser.parse_args()

    log.info("DataBank Stage 0: Intake")
    log.info("Stage 0 is idempotent — safe to re-run")
    log.info(f"Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Validate required environment variables before doing anything
    validate_env(required=["DATABASE_URL", "DAHEEH_ROOT", "AUDIOBOOK_PARTS"])

    # Test DB connection
    if not test_connection():
        log.error("Cannot connect to database. Exiting.")
        return

    # Ensure UNIQUE constraints are in place for idempotency
    ensure_idempotency_constraints()

    # Record pipeline run
    run_id = str(uuid.uuid4())
    execute(
        """
        INSERT INTO pipeline_runs (id, stage, status, started_at)
        VALUES (%s, %s, %s, %s)
        """,
        (run_id, "s0_intake", "running", datetime.now())
    )

    try:
        if args.sources:
            # Targeted intake
            source_ids, new_segs, hours, src_new, src_skip = ingest_specific_sources(args.sources)
            total_new = new_segs
            total_src_new = src_new
            total_src_skip = src_skip
            
            # Critical: Print the source IDs to stdout so the orchestrator (run.py) can capture them
            print()
            print("---TARGETED_SOURCE_IDS---")
            for sid in source_ids:
                print(sid)
            print("-------------------------")
            print()
        else:
            # Full intake
            # Ingest Daheeh
            d_segs_new, d_hours, d_src_new, d_src_skip = ingest_daheeh()

            # Ingest Audiobooks
            a_segs_new, a_hours, a_src_new, a_src_skip = ingest_audiobooks()

            # Run-level summary
            total_new = (d_segs_new or 0) + (a_segs_new or 0)
            total_src_new = (d_src_new or 0) + (a_src_new or 0)
            total_src_skip = (d_src_skip or 0) + (a_src_skip or 0)

        log.info("=" * 60)
        log.info("STAGE 0 RUN SUMMARY")
        log.info("=" * 60)
        log.info(f"  Sources:  {total_src_new:,} new inserted | {total_src_skip:,} already existed (skipped)")
        log.info(f"  Segments: {total_new:,} new inserted | skipped existing (downstream labels preserved)")

        if total_new == 0 and total_src_new == 0:
            log.info("  → This was a no-op re-run. Database unchanged.")

        # Full database summary
        print_summary()

        # Update pipeline run
        execute(
            """
            UPDATE pipeline_runs
            SET status = %s, segments_processed = %s, completed_at = %s
            WHERE id = %s
            """,
            ("completed", total_new, datetime.now(), run_id)
        )

        log.info("Stage 0 complete.")

    except Exception as e:
        log.error(f"Stage 0 failed: {e}", exc_info=True)
        execute(
            """
            UPDATE pipeline_runs
            SET status = %s, error_message = %s, completed_at = %s
            WHERE id = %s
            """,
            ("failed", str(e), datetime.now(), run_id)
        )
        raise


if __name__ == "__main__":
    main()