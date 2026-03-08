# DataBank
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)
![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-336791.svg?style=for-the-badge&logo=postgresql&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-22C55E.svg?style=for-the-badge)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900.svg?style=for-the-badge&logo=nvidia&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-64748B.svg?style=for-the-badge)
![Arabic NLP](https://img.shields.io/badge/Arabic-NLP-DC2626.svg?style=for-the-badge)

> **The automated Arabic speech dataset pipeline.**
> Turn raw audiobooks and YouTube audio into production-grade TTS / STT / LLM training data — fully labeled, speaker-separated, dialect-classified, and quality-graded.
>
> Built by [Ali Abdallah](https://github.com/AliAbdallah21) · If this helped you, please give it a ⭐

---

## The Problem

Arabic is spoken by **400 million people** across wildly different dialects. Yet publicly available, high-quality Arabic speech datasets are nearly nonexistent. What exists is either:

- Too small (< 100 hours)
- Poorly aligned (forced 10s splits, no natural boundaries)
- Missing metadata (no dialect, no speaker, no quality grade)
- Single-dialect only (usually MSA, ignoring Egyptian, Gulf, Levantine, Maghrebi)
- Behind paywalls or restrictive licenses

**DataBank solves this.** Give it an Arabic audiobook or YouTube recording. It gives you back a fully labeled, speaker-separated, dialect-aware dataset ready to train a TTS or STT model — without touching a single file manually.

---

## What It Produces

```
MyDataset/
├── wavs/                    ← Precisely cut WAV segments (16kHz, mono, 16-bit PCM)
├── metadata.csv             ← Training-ready:  filename|text|speaker_id
├── metadata_full.csv        ← Full analysis:   grade, SNR, dialect, confidence, duration
└── speakers.csv             ← Speaker manifest: speaker_id, segments, total_hours
```

### Quality Grading System

Every segment is automatically graded based on two signals: **Whisper transcription confidence** and **acoustic Signal-to-Noise Ratio (SNR)**:

| Grade | Whisper Confidence | SNR     | Use Case                          |
|-------|--------------------|---------|-----------------------------------|
| **A** | ≥ 0.85             | ≥ 15 dB | Golden data — TTS training        |
| **B** | ≥ 0.70             | ≥ 10 dB | Good data — STT / pre-training    |
| **C** | < 0.70             | < 10 dB | Noisy / uncertain — reject or LLM |

### `metadata_full.csv` columns

| Column | Description |
|--------|-------------|
| `filename` | Segment WAV filename |
| `text` | Transcription (normalized) |
| `duration` | Length in seconds |
| `speaker_id` | Unique speaker identifier (e.g. `bookname_SPEAKER_00`) |
| `source_name` | Parent audiobook or source name |
| `grade` | Quality grade: A, B, or C |
| `confidence` | Whisper transcription confidence (0.0–1.0) |
| `snr_db` | Signal-to-Noise Ratio in dB |
| `dialect` | Detected Arabic dialect |
| `dialect_confidence` | Dialect classifier confidence (0.0–1.0) |
| `is_single_speaker` | `True` if only one speaker detected in segment |

---

## Pipeline Architecture

DataBank uses a **two-environment architecture** to sidestep a real-world dependency conflict: `faster-whisper` uses the `ctranslate2` C++ backend, which clashes with `pyannote.audio`'s strict `torch` requirements at the CUDA level. Splitting into two isolated conda environments gives you full performance from both without compromise.

```
Raw Audio (WAV)
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 0 — Intake                        [env: DataBank]    │
│  Scans source folders, registers audio in PostgreSQL         │
│  Idempotent: safe to re-run, never overwrites existing data  │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1 — Alignment                     [env: DataBank]    │
│  faster-whisper (large-v3-turbo) + VAD + word timestamps    │
│  Splits audio at natural sentence boundaries (not fixed 10s) │
│  Grades each segment A/B/C, writes WAVs + metadata CSV       │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2 — Dialect Detection             [env: DataBank]    │
│  badrex/mms-300m-arabic-dialect-identifier (Wav2Vec2 300M)  │
│  Classifies: Egyptian · MSA · Gulf · Levantine · Maghrebi   │
│  Secondary text-marker signal for validation                 │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3 — Speaker Diarization           [env: pyannote]    │
│  pyannote/speaker-diarization-community-1                    │
│  Auto-chunks books > 3h into 30-min windows                 │
│  Maps each segment to a dominant speaker ID                  │
│  run.py handles env switch automatically via conda run       │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4 — Text Normalization            [env: DataBank]    │
│  Removes diacritics (tashkeel), normalizes Alef variants    │
│  Strips Whisper hallucinations, cleans zero-width chars      │
│  Populates text_normalized in PostgreSQL                     │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  EXPORT — Chatterbox-ready Dataset                          │
│  v1: all grades, flexible filters                           │
│  v2: Grade A only, strict (min 300 segs/speaker)            │
└─────────────────────────────────────────────────────────────┘
```

### Stage Reference Table

| Stage | Name | Script | Env | Key Model |
|-------|------|--------|-----|-----------|
| 0 | Intake | `src/s0_intake/ingest.py` | DataBank | PostgreSQL 18 |
| 1 | Alignment | `src/s1_alignment/align.py` | DataBank | `faster-whisper` large-v3-turbo |
| 2 | Dialect | `src/s2_dialect/detect.py` | DataBank | `badrex/mms-300m-arabic-dialect-identifier` |
| 3 | Diarization | `src/s3_speaker_emotion/diarize.py` | pyannote | `pyannote/speaker-diarization-community-1` |
| 4 | Normalization | `src/s4_text_processing/normalize.py` | DataBank | Rule-based Arabic NLP |

---

## Tools & Models

| Tool | Role | Why This Choice |
|------|------|-----------------|
| **faster-whisper** (large-v3-turbo) | Stage 1 — transcription | 4× faster than OpenAI Whisper via `ctranslate2`. Word-level timestamps enable surgical cuts. |
| **badrex/mms-300m-arabic-dialect-identifier** | Stage 2 — dialect | Wav2Vec2 300M params. Trained specifically on Arabic dialect data. Audio-first signal + text marker validation. |
| **pyannote/speaker-diarization-community-1** | Stage 3 — diarization | Best open-source DER. Handles long-form audio via 30-min chunking with speaker remapping. |
| **PostgreSQL 18** | Pipeline backbone | Relational store for all metadata. Enables complex export filters (dialect + grade + speaker + duration). |
| **FFmpeg** | Audio preprocessing | Sample rate conversion, bit depth normalization, format handling. |
| **soundfile** | Audio I/O | Used instead of `torchaudio` — critical on Windows where `torchaudio` causes CUDA DLL conflicts. |

---

## Requirements

### Hardware

| Component | Minimum | Tested On |
|-----------|---------|-----------|
| GPU | Any NVIDIA (CUDA 11+) | RTX 5060 Ti 16GB |
| VRAM | 8 GB | 16 GB (both stages simultaneously) |
| RAM | 16 GB | 32 GB recommended for large books |
| Storage | 50 GB free | ~10 GB per hour of source audio |
| CUDA | 11.x | 12.8 |

> **CPU mode**: Possible but Stage 1 will be ~10× slower and Stage 3 ~5× slower.

### Software

- [Anaconda](https://www.anaconda.com/download) or Miniconda
- [PostgreSQL 18](https://www.postgresql.org/download/)
- [FFmpeg 7.0+](https://ffmpeg.org/download.html) — must be in system PATH
- Git

---

## Installation

> Follow every step in order. Do not skip environment verification steps.

### Step 1 — Check your CUDA version

```bash
nvidia-smi
```

Look at the top-right corner for **"CUDA Version"**. You need **12.x** for the exact package versions listed below.

If your CUDA is older (11.x), replace `cu128` with `cu118` in the pip install commands.

---

### Step 2 — Install Anaconda

Download from [anaconda.com/download](https://www.anaconda.com/download).

**Windows:** Run the `.exe`. During install, check **"Add Anaconda to my PATH"**.

**Linux:**
```bash
bash Anaconda3-*.sh
```

**macOS:** Run the `.pkg` installer.

Verify:
```bash
conda --version
# Expected: conda 24.x.x or higher
```

---

### Step 3 — Initialize conda in your shell

**Windows PowerShell:**
```powershell
conda init powershell
# Close and reopen PowerShell
```

**Linux / macOS:**
```bash
conda init bash
source ~/.bashrc
# Or for zsh:
conda init zsh
source ~/.zshrc
```

---

### Step 4 — Clone the repository

```bash
git clone https://github.com/AliAbdallah21/databank.git
cd databank
```

---

### Step 5 — Create the `DataBank` environment (Python 3.11)

This environment runs Stages 0, 1, 2, 4 and all exporters.

```bash
conda create -n DataBank python=3.11 -y
conda activate DataBank
```

Install PyTorch with CUDA 12.8:
```bash
pip install torch==2.10.0+cu128 torchaudio==2.10.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
```

Install pipeline dependencies:
```bash
pip install faster-whisper==1.2.1 \
            transformers==5.2.0 \
            psycopg2-binary==2.9.11 \
            python-dotenv==1.2.1 \
            tqdm==4.67.3 \
            numpy pandas \
            soundfile==0.13.1 \
            librosa==0.11.0 \
            pydub pyloudnorm \
            colorama \
            huggingface_hub
```

Verify GPU:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

Expected output:
```
CUDA: True
GPU: NVIDIA GeForce RTX XXXX
```

---

### Step 6 — Create the `pyannote` environment (Python 3.10)

This environment runs **Stage 3 only** (speaker diarization).

```bash
conda create -n pyannote python=3.10 -y
conda activate pyannote
```

Install PyTorch with CUDA 12.8:
```bash
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
```

Install pyannote:
```bash
pip install "pyannote.audio==4.0.3" \
            psycopg2-binary==2.9.11 \
            python-dotenv==1.2.1 \
            tqdm==4.67.1 \
            soundfile==0.13.1 \
            faster-whisper==1.2.1
```

> **⚠️ Important:** Do NOT reinstall `torchaudio` separately after this. `pyannote` uses `soundfile` for audio I/O. A second `torchaudio` install can break CUDA DLL loading on Windows.

---

### Step 7 — HuggingFace setup (required for Stage 3)

Stage 3 downloads `pyannote/speaker-diarization-community-1` from HuggingFace. This requires:

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → **New token** → type: `read`
3. Visit [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) → click **"Agree and access repository"**
4. Save your token — you'll add it to `.env` in Step 9

> **First run note:** Stage 3 will download ~1 GB of model weights on first execution. This is normal. Wait for "Loading pyannote..." to complete before assuming a crash.

---

### Step 8 — PostgreSQL setup

1. Download and install PostgreSQL 18 from [postgresql.org/download](https://www.postgresql.org/download/)
2. During installation: **remember the password you set for the `postgres` user**
3. Create the database:

```sql
-- In pgAdmin query tool or psql:
CREATE DATABASE databank;
```

4. Apply the schema:

```bash
# Using psql CLI:
psql -U postgres -d databank -f db/schema.sql

# Or open db/schema.sql in pgAdmin and click Execute (▶)
```

The schema creates 8 tables: `sources`, `segments`, `quality_scores`, `dialect_labels`, `speaker_labels`, `emotion_labels`, `dataset_exports`, `pipeline_runs`.

---

### Step 9 — Configure `.env`

```bash
# Windows:
copy config\.env.example config\.env

# Linux / macOS:
cp config/.env.example config/.env
```

Open `config/.env` and fill in your values:

```env
# Required — minimum to run the pipeline:
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/databank
HF_TOKEN=hf_your_token_here

# Your audio source paths:
AUDIOBOOK_BASE_DIR=D:\
AUDIOBOOK_PARTS=D:\part1,D:\part2,D:\part3

# Daheeh pre-aligned dataset (if you have it):
DAHEEH_ROOT=C:\path\to\MyTTSDataset_Dahih_114h

# Export output paths:
TTS_EXPORT_OUTPUT_DIR=C:\path\to\export\AudiobookDataset
TTS_EXPORT_V2_OUTPUT_DIR=C:\path\to\export\AudiobookDataset_v2
```

See `config/.env.example` for the full list of configurable variables including Whisper model size, quality thresholds, and GPU device selection.

---

### Step 10 — Verify your full setup

```bash
conda activate DataBank
python debug_env.py
```

**What the output means:**

| Symbol | Meaning |
|--------|---------|
| `[OK]` | Ready |
| `[MISSING]` | Fix this before running the pipeline |
| `torchcodec warning` (pyannote env) | Harmless — pipeline uses `soundfile`, not `torchcodec` |

All critical sections must show `[OK]` before proceeding.

---

## Audio Source Structure

### Audiobooks

Each book needs a single full-length WAV file. The pipeline handles all cutting internally.

```
D:\part1\
└── اخر ایام نوفمبر\
    └── audio_book\
        └── اخر ایام نوفمبر_audio.wav    ← single master WAV
```

Arabic book names are fully supported (UTF-8 paths).

### Daheeh / Pre-aligned YouTube

For datasets that are already segmented:

```
C:\MyTTSDataset_Dahih_114h\
├── wavs\
│   ├── daheeh_ep01_001.wav
│   ├── daheeh_ep01_002.wav
│   └── ...
└── metadata_full.csv    ← must contain: filename, text, duration, source_video
```

---

## Running the Pipeline

### Quick Start — process one file end-to-end

```bash
conda activate DataBank
python run.py --file "D:\اخر ایام نوفمبر\audio_book\اخر ایام نوفمبر_audio.wav"
```

That's it. All 5 stages run automatically. Stage 3 switches to the `pyannote` environment via `conda run` without any manual intervention.

---

### Full CLI Reference

```bash
python run.py [MODE] [CONTROL FLAGS]
```

**Modes (pick one):**

| Flag | Description |
|------|-------------|
| `--all` | Process everything unprocessed in the database |
| `--file "path/to/audio.wav"` | Process a single WAV file |
| `--folder "path/to/folder"` | Process all WAVs in a folder |
| `--input "file1.wav" "folder2"` | Process multiple files/folders at once |

**Control flags:**

| Flag | Description |
|------|-------------|
| `--stages 0,1,2` | Run only these specific stage numbers |
| `--from-stage 2` | Resume from stage 2 through to the end |
| `--export v1` or `--export v2` | Run exporter standalone (no pipeline) |
| `--dry-run` | Preview the execution plan without running anything |
| `--skip-stage3-wait` | For CI/automation — fail instead of pausing for manual Stage 3 input |

**Examples:**

```bash
# Re-run dialect detection only on a specific book
python run.py --file "D:\mybook\audio_book\mybook.wav" --stages 2

# Resume a failed run from Stage 3
python run.py --file "D:\mybook\audio_book\mybook.wav" --from-stage 3

# Process 3 books at once
python run.py --input "D:\book1\audio_book\b1.wav" "D:\book2\audio_book\b2.wav" "D:\book3"

# Dry run to preview what would execute
python run.py --dry-run --all
```

---

## What to Expect at Each Stage

### Stage 0 — Intake
**Time:** seconds

Scans your source directories, registers new audio sources in PostgreSQL. Fully idempotent — safe to re-run at any time.

```
Sources:  1 new | 0 already existed
Segments: 2,276 new | 0 already existed
Duration added: 3.88 hours
Stage 0 complete.
```

**Creates:** rows in `sources` table with UUID, name, type, path, and duration.

---

### Stage 1 — Alignment
**Time:** ~15 min per hour of audio (RTX 5060 Ti)

Loads the full-length WAV, transcribes with `faster-whisper`, and cuts at natural sentence boundaries using VAD + silence detection. Each segment is graded A/B/C.

```
[1/1] اخر ایام نوفمبر
  [3/5] Transcribing with large-v3-turbo...
        2,276 raw segments | 312.4s (RTF: 0.022x)
  [4/5] Re-segmenting... 2,276 natural segments

  Result: 2,276 segs | 3.88h | A:2217 B:41 C:14 | err:0
  Audio:  C:\Data bank\processing\segments\audio\اخر ایام نوفمبر\
  CSV:    C:\Data bank\processing\segments\metadata\اخر ایام نوفمبر\metadata.csv
```

**Creates:** WAV files in `processing/segments/audio/<book>/`, rows in `segments` and `quality_scores`.

---

### Stage 2 — Dialect Detection
**Time:** ~2–3 min per 2,000 segments

Runs every segment through `badrex/mms-300m-arabic-dialect-identifier` in batches of 16. A secondary text-marker pass validates the audio classification.

```
  Dialect Distribution (all sources):
    Egyptian     26,432 (54.4%) ███████████████████████████
    MSA          13,452 (27.7%) ██████████████
    Levantine     5,296 (10.9%) █████
    unknown       1,768  (3.6%) █
    Gulf          1,190  (2.4%) █
    Maghrebi        470  (1.0%) 
```

**Creates:** rows in `dialect_labels`.

---

### Stage 3 — Speaker Diarization
**Time:** ~7 min per hour of audio

Runs `pyannote` on the original full-length WAV. Books longer than 3 hours are automatically chunked into 30-minute windows and merged. The dominant speaker across all segments becomes `SPEAKER_00`.

```
  SPEAKER_00    2231   97.9%  ████████████████████████████████████████████ <-- primary
  SPEAKER_01      45    2.1%  █

  Result: 1 speaker(s) | SINGLE | primary: SPEAKER_00 | 2,276 labels
```

**Creates:** rows in `speaker_labels`. Speaker IDs are formatted as `<bookname>_SPEAKER_00`.

---

### Stage 4 — Text Normalization
**Time:** < 5 seconds for 2,000 segments

Cleans all transcriptions: removes tashkeel (diacritics), normalizes Alef variants, strips Whisper hallucination patterns, removes zero-width characters, normalizes Arabic punctuation.

```
  Result: 2,276 processed, 1,645 updated in 2.3s
  Stage 4 complete.
```

**Creates:** populates `text_normalized` column in `segments`.

---

## Exporting Your Dataset

### V2 — Grade A strict (recommended for TTS training)

```bash
conda activate DataBank
python src/exporters/export_audiobooks_2.py \
  --output "C:\MyTTSDataset" \
  --min-speaker-segs 300
```

Filters applied: Grade A only · Whisper confidence ≥ 0.85 · Duration 2–15s · No flagged segments · Only speakers with 300+ qualifying segments.

```
  Total qualifying: 48,608 segments | 77.77 hours
  Sources:   26 books
  Speakers:  27

  Dialects:
    Egyptian     26,432 (54.4%)
    MSA          13,452 (27.7%)
    Levantine     5,296 (10.9%)
```

---

### V1 — Flexible (for STT or maximum data)

```bash
python src/exporters/export_audiobooks.py \
  --output "C:\MyDataset" \
  --grades A,B \
  --dialect Egyptian \
  --min-dur 1.0 \
  --max-dur 15.0
```

Available filters: `--grades`, `--min-dur`, `--max-dur`, `--dialect`, `--speaker`, `--no-copy`

---

### Metadata preview (no audio copy)

```bash
python src/exporters/export_audiobooks_2.py \
  --output "C:\Preview" \
  --no-copy
```

Generates all CSVs instantly without copying any WAV files. Use this to inspect the dataset before committing to a full export.

---

## Database Schema

All pipeline state lives in PostgreSQL. You can query it directly at any time.

```sql
-- How much data do I have?
SELECT source_type, COUNT(*), ROUND(SUM(total_duration)/3600, 2) AS hours
FROM sources GROUP BY source_type;

-- Grade distribution
SELECT grade, COUNT(*) FROM quality_scores GROUP BY grade ORDER BY grade;

-- Egyptian Grade A segments ready for export
SELECT COUNT(*), ROUND(SUM(s.duration)/3600, 2) AS hours
FROM segments s
JOIN quality_scores qs ON qs.segment_id = s.id
JOIN dialect_labels dl ON dl.segment_id = s.id
WHERE qs.grade = 'A' AND dl.dialect = 'Egyptian';

-- Speaker breakdown for a specific book
SELECT sl.speaker_id, COUNT(*), ROUND(SUM(s.duration)/3600, 3) AS hours
FROM segments s
JOIN sources src ON s.source_id = src.id
JOIN speaker_labels sl ON sl.segment_id = s.id
WHERE src.name = 'اخر ایام نوفمبر'
GROUP BY sl.speaker_id ORDER BY hours DESC;
```

---

## Troubleshooting

| # | Error | Cause | Fix |
|---|-------|-------|-----|
| 1 | `DATABASE_URL missing` | `.env` not configured | Run `copy config\.env.example config\.env` and fill in values |
| 2 | `HF_TOKEN not set` | Missing HuggingFace token | Add `HF_TOKEN=hf_...` to `config/.env` |
| 3 | HuggingFace 401 / access denied | Model terms not accepted | Visit [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) and accept |
| 4 | `conda` not recognized | Conda not initialized | Run `conda init powershell` (Windows) or `conda init bash` (Linux) and restart terminal |
| 5 | `ModuleNotFoundError: src` | Running from wrong directory | Always `cd` to the project root before running any script |
| 6 | No WAV files discovered | Wrong path structure | Check `AUDIOBOOK_BASE_DIR` ends with `\` on Windows. Verify folder structure matches expected layout |
| 7 | CUDA out of memory | Beam size too high | Set `WHISPER_BEAM_SIZE=2` in `.env`. For very long books set `CUDA_DEVICE=cpu` |
| 8 | Stage 3 hangs at "Loading pyannote..." | First-run model download (~1GB) | Wait. This is normal. It will only happen once |
| 9 | Stage 3 `conda run` failed | `pyannote` env not found | Confirm `conda env list` shows `pyannote`. Re-run Step 6 if missing |
| 10 | `torchcodec` warning in pyannote env | torchcodec DLL mismatch | Harmless. Pipeline uses `soundfile` — ignore this warning |
| 11 | Stage 4 shows duration like `1772998523s` | Known cosmetic logging bug | Data in DB is correct. Bug does not affect export |
| 12 | `tqdm` prints a new line per batch | Non-TTY subprocess detection | Functional only issue. Run stages directly to see clean progress bars |
| 13 | `[SPLIT_N]` segments in export | Force-split overlong segments | V2 exporter excludes these automatically. Safe to ignore |
| 14 | No segments qualify for export | Quality threshold too strict | Lower `--min-speaker-segs` or check `quality_scores` table for grade distribution |
| 15 | `FFmpeg not found` | FFmpeg not in PATH | Add `C:\ffmpeg\bin` to Windows System Environment Variables |
| 16 | `UnicodeDecodeError` on transcript | Non-UTF-8 transcript file | Pipeline auto-retries with `cp1256` encoding. If it persists, delete the `transcript.txt` |
| 17 | Book already processed prompt | Stage 1 targeted mode | Choose `[r]` to reprocess, `[s]` to skip, or `[k]` to keep existing and run downstream only |
| 18 | Segments show `[NO_TRANSCRIPT]` | Missing or empty transcript file | Stage 0 placeholder. Run Stage 1 to generate proper transcription via Whisper |

---

## Project Structure

```
databank/
│
├── config/
│   ├── .env                 ← Your local secrets (never committed)
│   ├── .env.example         ← Template — copy this to .env
│   └── pipeline.yaml        ← Pipeline configuration reference
│
├── db/
│   └── schema.sql           ← Full PostgreSQL schema (8 tables)
│
├── src/
│   ├── s0_intake/
│   │   └── ingest.py        ← Stage 0: scan + register sources
│   ├── s1_alignment/
│   │   └── align.py         ← Stage 1: Whisper transcription + segmentation
│   ├── s2_dialect/
│   │   └── detect.py        ← Stage 2: MMS dialect classifier
│   ├── s3_speaker_emotion/
│   │   └── diarize.py       ← Stage 3: pyannote diarization
│   ├── s4_text_processing/
│   │   └── normalize.py     ← Stage 4: Arabic text normalization
│   ├── exporters/
│   │   ├── export_audiobooks.py    ← V1: all grades, flexible filters
│   │   └── export_audiobooks_2.py ← V2: Grade A strict, TTS-ready
│   └── utils/
│       ├── db.py            ← PostgreSQL helpers + connection pooling
│       ├── audio.py         ← Audio utilities (SNR, sample rate)
│       └── logger.py        ← Structured logging
│
├── tests/                   ← Validation scripts (coming in v2)
│
├── processing/              ← Generated at runtime, ignored by Git
│   └── segments/
│       ├── audio/           ← Cut WAV files per book
│       └── metadata/        ← Per-book metadata CSVs
│
├── raw/                     ← Your source audio (ignored by Git)
├── logs/                    ← Pipeline logs (ignored by Git)
├── datasets/                ← Export staging (ignored by Git)
│
├── debug_env.py             ← Full environment diagnostic tool
├── run.py                   ← Master pipeline orchestrator
├── .gitignore
└── README.md
```

---

## Roadmap

- [ ] Stage 5: Cloud storage integration (S3 / GCS export)
- [ ] Stage 6: Audio augmentation (speed, pitch, noise)
- [ ] Emotion detection (neutral, happy, angry, sad, excited)
- [ ] STT exporter (Kaldi / ESPnet format)
- [ ] LLM exporter (instruction-following pairs from transcripts)
- [ ] Speaker embedding extraction
- [ ] Automated test suite
- [ ] Docker container for zero-setup deployment

---

## Contributing

Contributions are welcome. Arabic NLP is an underserved field and every improvement matters.

1. Fork the repository
2. Create a branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request

Areas that need the most help: testing, Linux/macOS compatibility, STT exporters, and the emotion detection stage.

---

## Citation

If you use DataBank in research or build something with it, please cite:

```bibtex
@software{databank2026,
  author  = {Ali Abdallah},
  title   = {DataBank: Automated Arabic Speech Dataset Pipeline},
  year    = {2026},
  url     = {https://github.com/AliAbdallah21/databank},
  note    = {TTS/STT/LLM training data generation from Arabic audiobooks}
}
```

---

## License

MIT License — free to use, modify, and distribute with attribution.

---

<div align="center">
  <sub>Built with obsession for Arabic NLP · <a href="https://github.com/AliAbdallah21">AliAbdallah21</a></sub>
</div>