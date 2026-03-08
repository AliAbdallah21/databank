"""
DataBank - Environment Diagnostic Script
=========================================
Run from the project root in either conda environment:

    conda activate DataBank  && python debug_env.py
    conda activate pyannote  && python debug_env.py

Never crashes — every check is wrapped in try/except.
"""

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
import sys
import platform
from pathlib import Path

# ── Load .env early so os.getenv picks up values ──────────────────────────────
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / "config" / ".env"
    load_dotenv(_env_path)
    _dotenv_ok = True
except ImportError:
    _dotenv_ok = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def section(title: str):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)

def ok(label, value=""):
    print(f"  [OK]      {label}" + (f": {value}" if value else ""))

def warn(label, value=""):
    print(f"  [WARN]    {label}" + (f": {value}" if value else ""))

def missing(label, value=""):
    print(f"  [MISSING] {label}" + (f": {value}" if value else ""))

def mask(value: str) -> str:
    """Show first 4 chars then **** for credentials/tokens."""
    if not value:
        return "(empty)"
    if len(value) <= 4:
        return "****"
    return value[:4] + "****"

def try_import(module_name: str):
    """Attempt to import a module. Returns (module_or_None, version_str)."""
    try:
        import importlib
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "installed (no __version__)")
        return mod, version
    except Exception as e:
        return None, str(e)


# ── 1. SYSTEM INFO ────────────────────────────────────────────────────────────

section("1. SYSTEM INFO")
print(f"  Python version : {sys.version}")
print(f"  Python path    : {sys.executable}")
print(f"  OS             : {platform.system()} {platform.release()} ({platform.machine()})")
print(f"  CWD            : {os.getcwd()}")
conda_env = os.environ.get("CONDA_DEFAULT_ENV", "(not set)")
print(f"  Conda env      : {conda_env}")


# ── 2. CUDA & GPU ─────────────────────────────────────────────────────────────

section("2. CUDA & GPU")
torch_mod, torch_ver = try_import("torch")
if torch_mod is None:
    missing("torch not importable", torch_ver)
else:
    print(f"  PyTorch version: {torch_ver}")
    try:
        cuda_available = torch_mod.cuda.is_available()
        print(f"  CUDA available : {cuda_available}")
        if cuda_available:
            print(f"  CUDA version   : {torch_mod.version.cuda}")
            device_count = torch_mod.cuda.device_count()
            for i in range(device_count):
                name = torch_mod.cuda.get_device_name(i)
                props = torch_mod.cuda.get_device_properties(i)
                total_vram = props.total_memory / (1024 ** 3)
                allocated = torch_mod.cuda.memory_allocated(i) / (1024 ** 3)
                free_vram = total_vram - allocated
                print(f"  GPU {i}          : {name}")
                print(f"  VRAM total     : {total_vram:.2f} GB")
                print(f"  VRAM used      : {allocated:.2f} GB")
                print(f"  VRAM free      : {free_vram:.2f} GB")
        else:
            warn("No CUDA GPU detected — pipeline will run on CPU (slower)")
    except Exception as e:
        warn(f"Error reading CUDA info: {e}")


# ── 3. CONFIG / .ENV CHECK ────────────────────────────────────────────────────

section("3. CONFIG / .ENV CHECK")
if not _dotenv_ok:
    warn("python-dotenv not importable — .env was NOT loaded")
else:
    env_file = Path(__file__).parent / "config" / ".env"
    if env_file.exists():
        ok("config/.env found", str(env_file))
    else:
        missing("config/.env NOT found", str(env_file))

# Required variables and whether to mask them
REQUIRED_VARS = [
    ("DATABASE_URL",               True),   # mask — contains password
    ("DAHEEH_ROOT",                False),
    ("AUDIOBOOK_PARTS",            False),
    ("AUDIOBOOK_BASE_DIR",         False),
    ("WHISPER_COMPARE_SOURCE_DIR", False),
    ("WHISPER_COMPARE_OUTPUT_DIR", False),
    ("TTS_EXPORT_OUTPUT_DIR",      False),
    ("TTS_EXPORT_V2_OUTPUT_DIR",   False),
    ("HF_TOKEN",                   True),   # mask — secret token
]

print()
print(f"  {'Variable':<30}  {'Status':<10}  Preview")
print(f"  {'-'*30}  {'-'*10}  {'-'*30}")
for var, should_mask in REQUIRED_VARS:
    value = os.getenv(var)
    if value:
        preview = mask(value) if should_mask else (value[:50] + "..." if len(value) > 50 else value)
        print(f"  {var:<30}  {'SET':<10}  {preview}")
    else:
        print(f"  {var:<30}  MISSING")


# ── 4. PATH VALIDATION ────────────────────────────────────────────────────────

section("4. PATH VALIDATION")

PATH_VARS = [
    "DAHEEH_ROOT",
    "AUDIOBOOK_BASE_DIR",
    "WHISPER_COMPARE_SOURCE_DIR",
    "WHISPER_COMPARE_OUTPUT_DIR",
    "TTS_EXPORT_OUTPUT_DIR",
    "TTS_EXPORT_V2_OUTPUT_DIR",
]

for var in PATH_VARS:
    value = os.getenv(var)
    if not value:
        missing(f"{var} (not set)")
        continue
    p = Path(value)
    if p.exists():
        ok(f"{var}", str(p))
    else:
        missing(f"{var}", str(p))

# AUDIOBOOK_PARTS — comma-separated list
parts_raw = os.getenv("AUDIOBOOK_PARTS", "")
if parts_raw:
    print()
    print("  AUDIOBOOK_PARTS:")
    for part in parts_raw.split(","):
        part = part.strip()
        if not part:
            continue
        p = Path(part)
        if p.exists():
            try:
                book_count = sum(1 for d in p.iterdir() if d.is_dir())
                ok(f"  {part}", f"{book_count} subdirectories")
            except Exception:
                ok(f"  {part}", "(exists)")
        else:
            missing(f"  {part}")
else:
    missing("AUDIOBOOK_PARTS (not set)")


# ── 5. DATABASE CONNECTION ────────────────────────────────────────────────────

section("5. DATABASE CONNECTION")
db_url = os.getenv("DATABASE_URL")
if not db_url:
    missing("DATABASE_URL not set — cannot attempt connection")
else:
    try:
        import psycopg2
        conn = psycopg2.connect(db_url, connect_timeout=5)
        cur = conn.cursor()

        cur.execute("SELECT version()")
        pg_ver = cur.fetchone()[0]
        ok("Connected to PostgreSQL")
        print(f"  Version        : {pg_ver[:80]}")

        print()
        print(f"  {'Table':<22}  {'Row count':>10}")
        print(f"  {'-'*22}  {'-'*10}")
        tables = [
            "sources", "segments", "quality_scores",
            "dialect_labels", "speaker_labels", "emotion_labels"
        ]
        for table in tables:
            try:
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                count = cur.fetchone()[0]
                print(f"  {table:<22}  {count:>10,}")
            except Exception as e:
                print(f"  {table:<22}  ERROR: {e}")

        cur.close()
        conn.close()

    except ImportError:
        missing("psycopg2 not importable — install it or activate DataBank env")
    except Exception as e:
        missing("Could not connect to PostgreSQL")
        print(f"  Error          : {e}")
        print(f"  Hint           : Check DATABASE_URL in config/.env and that PostgreSQL is running")


# ── 6. PACKAGE CHECK ─────────────────────────────────────────────────────────

section("6. PACKAGE CHECK")

PACKAGES = [
    # (import_name, display_name)
    ("torch",           "torch"),
    ("faster_whisper",  "faster-whisper"),
    ("librosa",         "librosa"),
    ("soundfile",       "soundfile"),
    ("transformers",    "transformers"),
    ("psycopg2",        "psycopg2"),
    ("dotenv",          "python-dotenv"),
    ("tqdm",            "tqdm"),
    ("numpy",           "numpy"),
]

print(f"  {'Package':<22}  {'Status':<10}  Version")
print(f"  {'-'*22}  {'-'*10}  {'-'*30}")

importable = {}
for import_name, display_name in PACKAGES:
    mod, ver = try_import(import_name)
    importable[import_name] = mod is not None
    if mod is not None:
        print(f"  {display_name:<22}  {'OK':<10}  {ver}")
    else:
        print(f"  {display_name:<22}  MISSING    {ver[:60] if len(ver) > 60 else ver}")

# pyannote — expected to be missing in DataBank env
print()
print(f"  {'pyannote.audio':<22}  ", end="")
pa_mod, pa_ver = try_import("pyannote.audio")
importable["pyannote.audio"] = pa_mod is not None
if pa_mod is not None:
    print(f"{'OK':<10}  {pa_ver}")
else:
    print(f"MISSING    (expected in DataBank env)")

print()
print("  NOTE: If pyannote.audio shows MISSING, that is expected in the")
print("        DataBank environment. Switch with: conda activate pyannote")


# ── 7. WHICH STAGES CAN RUN IN THIS ENV? ─────────────────────────────────────

section("7. STAGE COMPATIBILITY")

def stage_ok(name, desc, conda_env_hint, required_pkgs):
    all_ok = all(importable.get(p, False) for p in required_pkgs)
    if all_ok:
        print(f"  [OK]      {name} - {desc:<28}  (conda activate {conda_env_hint})")
    else:
        missing_pkgs = [p for p in required_pkgs if not importable.get(p, False)]
        print(f"  [MISSING {', '.join(missing_pkgs)}] {name} - {desc:<20}  (conda activate {conda_env_hint})")

stage_ok("Stage 0", "Intake",        "DataBank", ["psycopg2", "tqdm", "dotenv"])
stage_ok("Stage 1", "Alignment",     "DataBank", ["faster_whisper", "soundfile", "numpy"])
stage_ok("Stage 2", "Dialect",       "DataBank", ["torch", "transformers", "librosa"])
stage_ok("Stage 3", "Diarization",   "pyannote", ["pyannote.audio"])
stage_ok("Stage 4", "Normalization", "DataBank", ["psycopg2", "tqdm"])


# ── ENVIRONMENT GUESS ─────────────────────────────────────────────────────────

section("ACTIVE ENVIRONMENT")
conda_env_name = os.environ.get("CONDA_DEFAULT_ENV", "")
has_pyannote   = importable.get("pyannote.audio", False)
has_databank   = importable.get("faster_whisper", False) and importable.get("psycopg2", False)

if conda_env_name:
    print(f"  Active environment appears to be: {conda_env_name}")
elif has_pyannote and not has_databank:
    print(f"  Active environment appears to be: pyannote")
elif has_databank and not has_pyannote:
    print(f"  Active environment appears to be: DataBank")
else:
    print(f"  Active environment appears to be: unknown")
    print(f"    (Set CONDA_DEFAULT_ENV or activate a named conda environment)")



import subprocess
for env in ["DataBank", "pyannote"]:
    print(f"\n{'='*60}")
    print(f"  Packages in '{env}' environment")
    print(f"{'='*60}")
    result = subprocess.run(
        ["conda", "run", "-n", env, "pip", "list"],
        capture_output=True, text=True
    )
    print(result.stdout)
print()
