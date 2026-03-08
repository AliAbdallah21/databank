-- ============================================================
-- DataBank - Database Schema
-- Run this against your local PostgreSQL to create the database
-- ============================================================

-- Create the database (run this separately in psql or pgAdmin first):
-- CREATE DATABASE databank;

-- Then connect to databank and run everything below:

-- ============================================================
-- SOURCES: where did the raw data come from
-- ============================================================
CREATE TABLE IF NOT EXISTS sources (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            TEXT NOT NULL,                    -- "الدحيح - فيزياء الحركة"
    source_type     TEXT NOT NULL,                    -- youtube, audiobook, podcast, scraped
    url             TEXT,                             -- original URL if applicable
    language_hint   TEXT DEFAULT 'ar',                -- ar, ar-eg, ar-sa, en, unknown
    has_transcript  BOOLEAN DEFAULT FALSE,
    raw_audio_path  TEXT,                             -- path to raw audio file
    raw_text_path   TEXT,                             -- path to raw text file
    total_duration  REAL,                             -- seconds, filled after intake
    file_size_bytes BIGINT,
    ingested_at     TIMESTAMP DEFAULT NOW(),
    notes           TEXT,
    -- Idempotency: (name, source_type) is the natural unique key for ON CONFLICT
    CONSTRAINT uq_sources_name_type UNIQUE (name, source_type)
);

-- ============================================================
-- SEGMENTS: the core unit — one audio chunk + its text
-- ============================================================
CREATE TABLE IF NOT EXISTS segments (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id       UUID NOT NULL REFERENCES sources(id),
    audio_path      TEXT NOT NULL,                    -- path to segment wav file
    text            TEXT NOT NULL,                    -- transcription
    text_diacritized TEXT,                            -- with tashkeel (filled in Stage 4)
    text_normalized TEXT,                             -- cleaned text (filled in Stage 4)
    start_time      REAL NOT NULL,                    -- seconds from source start
    end_time        REAL NOT NULL,
    duration        REAL NOT NULL,                    -- end - start
    segment_index   INTEGER,                         -- order within source
    created_at      TIMESTAMP DEFAULT NOW(),
    -- Idempotency: audio_path is globally unique (each segment wav is at a unique path)
    CONSTRAINT uq_segments_audio_path UNIQUE (audio_path)
);

CREATE INDEX idx_segments_source ON segments(source_id);
CREATE INDEX idx_segments_duration ON segments(duration);

-- ============================================================
-- QUALITY_SCORES: how good is each segment
-- ============================================================
CREATE TABLE IF NOT EXISTS quality_scores (
    segment_id          UUID PRIMARY KEY REFERENCES segments(id),
    whisper_confidence  REAL,           -- 0.0 to 1.0
    snr_db              REAL,           -- signal to noise ratio
    text_duration_ratio REAL,           -- chars per second (catches misalignment)
    grade               CHAR(1),        -- A, B, C
    needs_review        BOOLEAN DEFAULT FALSE,
    reviewed            BOOLEAN DEFAULT FALSE,
    scored_at           TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- DIALECT_LABELS: what dialect is this segment
-- ============================================================
CREATE TABLE IF NOT EXISTS dialect_labels (
    segment_id          UUID PRIMARY KEY REFERENCES segments(id),
    dialect             TEXT NOT NULL,   -- egyptian, gulf, levantine, maghrebi, msa, mixed
    confidence          REAL,
    detection_method    TEXT,            -- audio_classifier, text_heuristic, manual, metadata
    register            TEXT,            -- formal, informal, mixed
    text_dialect_markers TEXT[],         -- array of detected markers
    labeled_at          TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- SPEAKER_LABELS: who is talking
-- ============================================================
CREATE TABLE IF NOT EXISTS speaker_labels (
    segment_id          UUID PRIMARY KEY REFERENCES segments(id),
    speaker_id          TEXT NOT NULL,   -- "daheeh_host", "speaker_001"
    embedding_path      TEXT,            -- path to speaker embedding vector
    is_single_speaker   BOOLEAN DEFAULT TRUE,
    labeled_at          TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- EMOTION_LABELS: how do they sound
-- ============================================================
CREATE TABLE IF NOT EXISTS emotion_labels (
    segment_id          UUID PRIMARY KEY REFERENCES segments(id),
    emotion             TEXT NOT NULL,   -- neutral, happy, angry, sad, excited, sarcastic
    confidence          REAL,
    detection_method    TEXT,            -- audio_model, text_model
    labeled_at          TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- DATASET_EXPORTS: versioned dataset tracking
-- ============================================================
CREATE TABLE IF NOT EXISTS dataset_exports (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    version         TEXT NOT NULL,       -- "arabic_tts_egyptian_v1.0"
    export_type     TEXT NOT NULL,       -- tts, stt, llm
    segment_count   INTEGER,
    total_duration  REAL,                -- total hours
    filters_applied JSONB,               -- what quality/dialect/speaker filters were used
    export_path     TEXT,
    checksum_md5    TEXT,
    real_hours      REAL,
    synthetic_hours REAL,
    augmented_hours REAL,
    exported_at     TIMESTAMP DEFAULT NOW()
);

-- ============================================================
-- PIPELINE_RUNS: track what the pipeline did and when
-- ============================================================
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    stage           TEXT NOT NULL,       -- s0_intake, s1_alignment, etc.
    source_id       UUID REFERENCES sources(id),
    status          TEXT NOT NULL,       -- running, completed, failed
    segments_processed INTEGER DEFAULT 0,
    errors          INTEGER DEFAULT 0,
    started_at      TIMESTAMP DEFAULT NOW(),
    completed_at    TIMESTAMP,
    log_path        TEXT,
    error_message   TEXT
);

-- ============================================================
-- IDEMPOTENCY CONSTRAINTS (run if not already applied)
--
-- These UNIQUE constraints are REQUIRED for Stage 0 to be
-- idempotent via ON CONFLICT DO NOTHING.
--
-- NOTE: PostgreSQL does NOT support ADD CONSTRAINT IF NOT EXISTS.
-- Stage 0 handles this automatically by checking pg_constraint
-- before issuing ALTER TABLE.
--
-- To apply manually on an existing database, check first:
--   SELECT 1 FROM pg_constraint WHERE conname = 'uq_sources_name_type';
--   SELECT 1 FROM pg_constraint WHERE conname = 'uq_segments_audio_path';
--
-- If the above return no rows, apply:
--   ALTER TABLE sources
--     ADD CONSTRAINT uq_sources_name_type UNIQUE (name, source_type);
--
--   ALTER TABLE segments
--     ADD CONSTRAINT uq_segments_audio_path UNIQUE (audio_path);
--
-- If your existing data has duplicates, remove them first, e.g.:
--   DELETE FROM sources a USING sources b
--   WHERE a.id > b.id
--     AND a.name = b.name
--     AND a.source_type = b.source_type;
-- ============================================================


