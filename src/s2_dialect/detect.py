# DataBank - Stage 2: Dialect Detection
#
# Detects Arabic dialect for every segment using the Tamyiz model.
# Classifies: Egyptian, MSA, Gulf, Levantine, Maghrebi
#
# Processes ALL segments (Daheeh + audiobooks).
# Writes to dialect_labels table + updates metadata CSVs.
#
# Uses: badrex/mms-300m-arabic-dialect-identifier (Wav2Vec2, 300M params)
# Audio must be 16kHz. Segments < 2s are skipped (not enough signal).
#
# Usage:
#    conda activate DataBank
#    cd "C:\Data bank"
#    python src/s2_dialect/detect.py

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
import csv
import time
import uuid
import argparse
import numpy as np
import soundfile as sf
import librosa
import torch
from datetime import datetime, timedelta
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
from tqdm import tqdm
from dotenv import load_dotenv

from src.utils.db import execute, test_connection
from src.utils.logger import get_logger

# Load config
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

log = get_logger("s2_dialect")


# ============================================================
#  CONFIG
# ============================================================

MODEL_ID = "badrex/mms-300m-arabic-dialect-identifier"
TARGET_SR = 16000
MIN_DURATION_SEC = 2.0  # skip segments shorter than this
BATCH_SIZE = 16  # segments per batch

SEGMENTS_META_DIR = Path(os.getenv("SEGMENTS_OUTPUT_DIR", r"C:\Data bank\processing\segments")) / "metadata"

_daheeh_root_raw = os.getenv("DAHEEH_ROOT")
if not _daheeh_root_raw:
    raise ValueError(
        "DAHEEH_ROOT is not set. Add it to config/.env "
        "(path to the Daheeh TTS dataset root folder)"
    )
DAHEEH_WAVS = Path(_daheeh_root_raw) / "wavs"

# Egyptian text markers (secondary signal)
EGYPTIAN_MARKERS = {
    "ده", "دي", "دول", "كده", "عشان", "علشان", "ازاي", "إزاي",
    "ليه", "بتاع", "بتاعت", "بتاعه", "بتوع", "حاجة", "حاجات",
    "دلوقتي", "هنا", "كمان", "برضو", "برضه", "يعني", "بقى",
    "خلاص", "طيب", "ماشي", "اهو", "بس",
}

GULF_MARKERS = {
    "هالحين", "وايد", "يالس", "شلون", "زين", "خوش",
    "حيل", "يمكن", "عيل", "هالشكل",
}

LEVANTINE_MARKERS = {
    "هيك", "هلق", "هلأ", "كتير", "منيح", "شو",
    "كيف", "هلا", "بدي", "بده",
}


# ============================================================
#  CLASSIFIER (loaded once)
# ============================================================

_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline as hf_pipeline

        device = 0 if torch.cuda.is_available() else -1
        device_name = "GPU" if device == 0 else "CPU"

        print(f"  Loading Tamyiz dialect classifier...", end=" ", flush=True)
        t0 = time.time()
        _classifier = hf_pipeline(
            "audio-classification",
            model=MODEL_ID,
            device=device,
        )
        print(f"done ({device_name}) ({time.time()-t0:.1f}s)")
    return _classifier


# ============================================================
#  TEXT-BASED DIALECT MARKERS
# ============================================================

def detect_text_markers(text):
    """Secondary signal: detect dialect markers in text."""
    if not text:
        return None, []

    words = set(text.split())

    egyptian_hits = words & EGYPTIAN_MARKERS
    gulf_hits = words & GULF_MARKERS
    levantine_hits = words & LEVANTINE_MARKERS

    markers = []
    if egyptian_hits:
        markers.append(("Egyptian", len(egyptian_hits), list(egyptian_hits)))
    if gulf_hits:
        markers.append(("Gulf", len(gulf_hits), list(gulf_hits)))
    if levantine_hits:
        markers.append(("Levantine", len(levantine_hits), list(levantine_hits)))

    if markers:
        # Return dialect with most markers
        markers.sort(key=lambda x: x[1], reverse=True)
        return markers[0][0], markers[0][2]

    return None, []


# ============================================================
#  LOAD AUDIO FOR CLASSIFICATION
# ============================================================

def load_audio_16k(audio_path):
    """Load and resample to 16kHz."""
    try:
        audio, sr = sf.read(str(audio_path), dtype="float32")
    except Exception:
        return None

    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

    return audio


# ============================================================
#  PROCESS SEGMENTS IN BATCHES
# ============================================================

def process_segments(segment_rows, source_name, source_type):
    """Process a list of segments, return dialect results."""
    classifier = get_classifier()
    results = {}
    skipped = 0

    # Filter out short segments
    valid_segments = []
    for seg_id, audio_path, duration, text in segment_rows:
        if duration and float(duration) >= MIN_DURATION_SEC:
            valid_segments.append((seg_id, audio_path, duration, text))
        else:
            skipped += 1
            results[seg_id] = {
                "dialect": "unknown",
                "confidence": 0.0,
                "text_dialect": None,
                "text_markers": [],
                "skipped": True,
            }

    if not valid_segments:
        return results, skipped

    # Process in batches
    pbar = tqdm(
        range(0, len(valid_segments), BATCH_SIZE),
        desc=f"    {source_name[:20]:<20}",
        unit="batch",
        leave=False, # Don't leave nested bars
        bar_format="    {l_bar}{bar:30}{r_bar}",
    )

    for batch_start in pbar:
        batch = valid_segments[batch_start:batch_start + BATCH_SIZE]

        # Load audio for batch
        batch_audio = []
        batch_ids = []
        batch_texts = []

        for seg_id, audio_path, duration, text in batch:
            audio = load_audio_16k(audio_path)
            if audio is not None and len(audio) > 0:
                batch_audio.append(audio)
                batch_ids.append(seg_id)
                batch_texts.append(text or "")
            else:
                results[seg_id] = {
                    "dialect": "unknown",
                    "confidence": 0.0,
                    "text_dialect": None,
                    "text_markers": [],
                    "skipped": True,
                }

        if not batch_audio:
            continue

        # Run classifier on batch
        try:
            predictions = classifier(
                [{"raw": a, "sampling_rate": TARGET_SR} for a in batch_audio],
                batch_size=len(batch_audio),
            )
        except Exception as e:
            log.warning(f"    Classifier failed on batch: {e}")
            for seg_id in batch_ids:
                results[seg_id] = {
                    "dialect": "unknown",
                    "confidence": 0.0,
                    "text_dialect": None,
                    "text_markers": [],
                    "skipped": False,
                }
            continue

        # Parse results
        for seg_id, text, preds in zip(batch_ids, batch_texts, predictions):
            # preds is a list of {label, score} sorted by score
            top = preds[0]
            dialect = top["label"]
            confidence = float(top["score"])

            # Text markers as secondary signal
            text_dialect, text_markers = detect_text_markers(text)

            results[seg_id] = {
                "dialect": dialect,
                "confidence": confidence,
                "text_dialect": text_dialect,
                "text_markers": text_markers,
                "all_predictions": {p["label"]: round(float(p["score"]), 4) for p in preds},
                "skipped": False,
            }

        # Update bar
        dialect_counts = {}
        for r in results.values():
            d = r["dialect"]
            dialect_counts[d] = dialect_counts.get(d, 0) + 1
        pbar.set_postfix(**{k: v for k, v in sorted(dialect_counts.items())[:3]})

    return results, skipped


# ============================================================
#  UPDATE METADATA CSV
# ============================================================

def update_metadata_csv(book_name, segment_results):
    """Add dialect and dialect_confidence columns to metadata CSV."""
    meta_dir = SEGMENTS_META_DIR / book_name
    csv_path = meta_dir / "metadata.csv"

    if not csv_path.exists():
        return

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        for row in reader:
            rows.append(row)

    # Build filename → dialect lookup
    filename_to_dialect = {}
    for seg_id, info in segment_results.items():
        result = execute(
            "SELECT audio_path FROM segments WHERE id = %s",
            (seg_id,),
            fetch=True
        )
        if result:
            filename = Path(result[0][0]).name
            filename_to_dialect[filename] = {
                "dialect": info["dialect"],
                "dialect_confidence": round(info["confidence"], 4),
            }

    # Add columns
    if "dialect" not in fields:
        fields.append("dialect")
    if "dialect_confidence" not in fields:
        fields.append("dialect_confidence")

    for row in rows:
        filename = row.get("filename", "")
        if filename in filename_to_dialect:
            row["dialect"] = filename_to_dialect[filename]["dialect"]
            row["dialect_confidence"] = filename_to_dialect[filename]["dialect_confidence"]
        else:
            row["dialect"] = "unknown"
            row["dialect_confidence"] = 0.0

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
#  WRITE TO DATABASE
# ============================================================

def write_dialect_labels(source_id, segment_results):
    """Write dialect labels to DB for all segments of a source."""
    # Delete old labels
    execute(
        "DELETE FROM dialect_labels WHERE segment_id IN (SELECT id FROM segments WHERE source_id = %s)",
        (source_id,)
    )

    count = 0
    for seg_id, info in segment_results.items():
        markers_list = info.get("text_markers", []) or None

        execute(
            """INSERT INTO dialect_labels
            (segment_id, dialect, confidence, detection_method, register, text_dialect_markers)
            VALUES (%s, %s, %s, %s, %s, %s)""",
            (
                seg_id,
                info["dialect"],
                float(info["confidence"]),
                "audio" if not info.get("skipped") else "skipped",
                info.get("text_dialect"),  # register field stores text-detected dialect
                markers_list,
            )
        )
        count += 1

    return count


# ============================================================
#  MAIN
# ============================================================

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="DataBank Stage 2 Dialect Detection")
    parser.add_argument("--source-ids", nargs="+", type=str, help="Specific source IDs to process (e.g., 1 2 3)")
    args = parser.parse_args()

    print()
    print("=" * 65)
    print("  DataBank Stage 2: Dialect Detection")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Model: {MODEL_ID}")
    if args.source_ids:
        print(f"  Processing specific source IDs: {', '.join(map(str, args.source_ids))}")
    print("=" * 65)

    if not test_connection():
        print("  ERROR: Cannot connect to database.")
        return

    run_id = str(uuid.uuid4())
    execute(
        "INSERT INTO pipeline_runs (id, stage, status, started_at) VALUES (%s, %s, %s, %s)",
        (run_id, "s2_dialect", "running", datetime.now())
    )

    # Get all sources with segments
    query = """
        SELECT s.id, s.name, s.source_type, COUNT(seg.id) as seg_count
        FROM sources s
        JOIN segments seg ON seg.source_id = s.id
    """
    params = []
    if args.source_ids:
        query += f" WHERE s.id IN ({', '.join(['%s'] * len(args.source_ids))})"
        params.extend(args.source_ids)

    query += """
        GROUP BY s.id, s.name, s.source_type
        ORDER BY s.source_type, s.name
    """
    sources = execute(query, tuple(params), fetch=True)


    total_sources = len(sources)
    total_segs = sum(r[3] for r in sources)
    print(f"\n  Sources: {total_sources} | Segments: {total_segs:,}")
    print(f"  Min duration: {MIN_DURATION_SEC}s | Batch size: {BATCH_SIZE}\n")

    pipeline_start = time.time()
    total_processed = 0
    total_skipped = 0
    global_dialect_counts = {}

    for i, (source_id, source_name, source_type, seg_count) in enumerate(sources):
        print(f"\n  [{i+1}/{total_sources}] [{source_type}] {source_name} ({seg_count:,} segs)")

        # Get segments with audio path, duration, and text
        segment_rows = execute(
            """SELECT s.id, s.audio_path, s.duration, s.text
            FROM segments s
            WHERE s.source_id = %s
            ORDER BY s.segment_index""",
            (source_id,),
            fetch=True
        )

        if not segment_rows:
            continue

        # Process
        t0 = time.time()
        results, skipped = process_segments(segment_rows, source_name, source_type)
        process_time = time.time() - t0

        # Count dialects for this source
        source_dialects = {}
        for info in results.values():
            d = info["dialect"]
            source_dialects[d] = source_dialects.get(d, 0) + 1
            global_dialect_counts[d] = global_dialect_counts.get(d, 0) + 1

        log.info(f"  [{i+1}/{total_sources}] {source_name} ({seg_count} segs) - Dialects: " + 
                 ", ".join([f"{d}: {c}" for d, c in sorted(source_dialects.items())]))
        
        # 10% Progress logging
        total_pbar_step = max(1, total_segs // 10)
        current_progress = total_processed + total_skipped
        if current_progress > 0 and current_progress % total_pbar_step < seg_count:
             pct = (current_progress / total_segs) * 100
             log.info(f"    [{pct:2.0f}%] {current_progress}/{total_segs} segments processed...")

    # Final summary
    total_elapsed = time.time() - pipeline_start

    print(f"\n\n{'='*65}")
    print(f"  STAGE 2 COMPLETE")
    print(f"{'='*65}")
    print(f"  Total processed: {total_processed:,}")
    print(f"  Total skipped:   {total_skipped:,} (< {MIN_DURATION_SEC}s)")
    print(f"  Wall time:       {str(timedelta(seconds=int(total_elapsed)))}")

    print(f"\n  Dialect Distribution (all sources):")
    total_all = sum(global_dialect_counts.values())
    for dialect in sorted(global_dialect_counts.keys()):
        cnt = global_dialect_counts[dialect]
        pct = cnt / total_all * 100 if total_all > 0 else 0
        bar = "\u2588" * int(pct / 2)
        print(f"    {dialect:<12} {cnt:>7,} ({pct:5.1f}%) {bar}")

    # Text vs audio agreement
    agreement = execute(
        """SELECT COUNT(*) FROM dialect_labels
        WHERE register IS NOT NULL AND register = dialect""",
        fetch=True
    )
    disagreement = execute(
        """SELECT COUNT(*) FROM dialect_labels
        WHERE register IS NOT NULL AND register != dialect""",
        fetch=True
    )
    if agreement and disagreement:
        agree = agreement[0][0]
        disagree = disagreement[0][0]
        total_both = agree + disagree
        if total_both > 0:
            print(f"\n  Audio-Text Agreement: {agree:,}/{total_both:,} ({agree/total_both*100:.1f}%)")
            if disagree > 0:
                print(f"  Disagreements: {disagree:,} (audio says X, text markers say Y)")

    execute(
        "UPDATE pipeline_runs SET status=%s, segments_processed=%s, completed_at=%s WHERE id=%s",
        ("completed", total_processed, datetime.now(), run_id)
    )

    print(f"\n{'='*65}\n")


if __name__ == "__main__":
    main()