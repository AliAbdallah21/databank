"""
DataBank Master Pipeline Orchestrator (run.py)
==============================================
Runs the full modular DataBank pipeline from Stage 0 to Stage 4, followed by Export.

ARCHITECTURE: TWO CONDA ENVIRONMENTS
------------------------------------
The pipeline requires two separate environments due to conflicting dependencies:
  1. 'DataBank' env (Python 3.11): Runs Stages 0, 1, 2, 4, and Exporters.
  2. 'pyannote' env (Python 3.10): Runs Stage 3 *ONLY* (diarize.py).

This script automatically handles the environment switch for Stage 3 using
`conda run -n pyannote`. If that fails, it pauses and provides clear manual
instructions for the user to run Stage 3 in a separate terminal before continuing.

USAGE:
  python run.py --all                # Run all stages
  python run.py --stages 0,1,2       # Specific stages only
  python run.py --from-stage 2       # Resume from stage 2
  python run.py --export v1          # Run specific exporter
  python run.py --dry-run --all      # Print execution plan without running

Run `python run.py --help` for all options.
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
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import psycopg2
from dotenv import load_dotenv
from colorama import init, Fore, Style

# Initialize colorama for Windows support
init()

# Load .env for early validation
try:
    # The dotenv import is already handled above, but keeping this structure
    # for the load_dotenv call to maintain original error handling for the file itself.
    _env_path = Path(__file__).parent / "config" / ".env"
    load_dotenv(_env_path)
except ImportError:
    pass

# ==============================================================================
#  STAGE DEFINITIONS
# ==============================================================================

STAGES = {
    0: {
        "name": "Intake",
        "script": "src/s0_intake/ingest.py",
        "env": "DataBank"
    },
    1: {
        "name": "Alignment",
        "script": "src/s1_alignment/align.py",
        "env": "DataBank"
    },
    2: {
        "name": "Dialect",
        "script": "src/s2_dialect/detect.py",
        "env": "DataBank"
    },
    3: {
        "name": "Diarization",
        "script": "src/s3_speaker_emotion/diarize.py",
        "env": "pyannote"
    },
    4: {
        "name": "Normalization",
        "script": "src/s4_text_processing/normalize.py",
        "env": "DataBank"
    }
}

EXPORTERS = {
    "v1": {
        "name": "Exporter v1 (Standard)",
        "script": "src/exporters/export_audiobooks.py",
        "env": "DataBank"
    },
    "v2": {
        "name": "Exporter v2 (Strict Quality)",
        "script": "src/exporters/export_audiobooks_2.py",
        "env": "DataBank"
    }
}


# ==============================================================================
#  HELPERS
# ==============================================================================

def format_duration(seconds: float) -> str:
    """Format seconds into a readable string like '4h 23m' or '1m 12s'."""
    if seconds < 60:
        return f"{int(seconds)}s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"

def get_timestamp():
    """Return HH:MM:SS string."""
    return datetime.now().strftime("%H:%M:%S")

def check_env_vars():
    """Fail early if critical environment variables are missing."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print("\n[ERROR] DATABASE_URL is missing. Please check config/.env\n")
        sys.exit(1)

def check_postgres():
    """Quick check that PostgreSQL is reachable."""
    try:
        import psycopg2
        conn = psycopg2.connect(os.getenv("DATABASE_URL"), connect_timeout=3)
        conn.close()
    except Exception as e:
        print(f"\n{Fore.RED}[ERROR] Cannot connect to PostgreSQL: {e}{Style.RESET_ALL}")
        print("Please check DATABASE_URL and ensure the server is running.\n")
        sys.exit(1)


def resolve_targets(args):
    """
    Resolve --file, --folder, or --input arguments into a flat list of .wav files.
    Returns (wav_paths, dict_of_inferred_books)
    """
    targets = []
    
    if args.file:
        targets.append(Path(args.file))
    if args.folder:
        targets.append(Path(args.folder))
    if args.input:
        targets.extend([Path(p) for p in args.input])
        
    wav_paths = []
    book_maps = {}  # wav_path -> inferred book name
    
    for target in targets:
        target = target.resolve()
        if not target.exists():
            print(f"{Fore.RED}Target not found: {target}{Style.RESET_ALL}")
            continue
            
        if target.is_file() and target.suffix.lower() == ".wav":
            wav_paths.append(target)
        elif target.is_dir():
            wav_paths.extend(list(target.rglob("*.wav")))
            
    # Deduplicate and infer
    unique_wavs = sorted(list(set(wav_paths)))
    final_wavs = []
    
    for wav in unique_wavs:
        # Simple inference matchting ingest.py rules:
        if wav.parent.name == "audio_book":
            book_name = wav.parent.parent.name
        else:
            book_name = wav.stem
            
        final_wavs.append(str(wav))
        book_maps[str(wav)] = book_name
        
    return final_wavs, book_maps

def prompt_targeted_plan(wav_paths, book_maps, is_dry_run):
    """Summarize and prompt before targeted execution."""
    print()
    print(f"{Fore.CYAN}=== Targeted Execution Plan ==={Style.RESET_ALL}")
    print(f"Total .wav files discovered: {Fore.YELLOW}{len(wav_paths)}{Style.RESET_ALL}")
    
    # Group by inferred book
    by_book = {}
    for w, b in book_maps.items():
        by_book.setdefault(b, []).append(w)
        
    print(f"Inferred Books ({len(by_book)}):")
    for b, files in by_book.items():
        print(f"  - {Fore.GREEN}{b}{Style.RESET_ALL} ({len(files)} files)")
        
    if not is_dry_run:
        ans = input(f"\nProceed with running the pipeline on these specific files? [{Fore.GREEN}y/n{Style.RESET_ALL}]: ").strip().lower()
        if ans not in ['y', 'yes']:
            print(f"{Fore.RED}Aborted by user.{Style.RESET_ALL}")
            sys.exit(0)

def extract_source_ids(stage0_output_lines):
    """Parse ingest.py stdout to find new source IDs."""
    ids = []
    capture = False
    for line in stage0_output_lines:
        line = line.strip()
        if line == "---TARGETED_SOURCE_IDS---":
            capture = True
            continue
        if line == "-------------------------":
            capture = False
            continue
        if capture and line:
            ids.append(line)
    return ids

# ==============================================================================
# Execution Core
# ==============================================================================

def print_banner():
    """Prints a welcoming banner."""
    print(f"\n{Fore.BLUE}╔═════════════════════════════════════════════════════════════════════════╗")
    print(f"║ {Fore.CYAN}DataBank Master Pipeline Orchestrator{Style.RESET_ALL}                         {Fore.BLUE}║")
    print(f"║ {Fore.YELLOW}Running on Python {sys.version.split(' ')[0]} in {os.getcwd()}{Style.RESET_ALL} {Fore.BLUE}║")
    print(f"╚═════════════════════════════════════════════════════════════════════════╝{Style.RESET_ALL}\n")

def print_dry_run(step_name, command, env):
    """Prints a dry run message."""
    print(f"{Fore.YELLOW}[DRY RUN] {step_name}{Style.RESET_ALL}")
    print(f"  {Fore.MAGENTA}Env:{Style.RESET_ALL} {env}")
    print(f"  {Fore.MAGENTA}Cmd:{Style.RESET_ALL} {command}\n")

def run_python_stage(stage_num: int, description: str, script_path: str, conda_env: str = "DataBank", skip_stage3_wait: bool = False, is_dry_run: bool = False, stage_args: list = None) -> tuple[bool, list[str]]:
    """
    Run a Python script in the appropriate conda environment.
    Streams output live to the console.
    Returns (True if successful, captured_output_lines) or (False, []).
    """
    full_path = Path(script_path).resolve()
    if not full_path.exists():
        print(f"{Fore.RED}[ERROR] Script not found: {full_path}{Style.RESET_ALL}")
        return False, []

    cmd = []
    captured_lines = []
    process = None
    
    is_windows = sys.platform == "win32"
    
    # Enforce UTF-8 in subshells
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(Path(__file__).parent.resolve())

    # Standard DataBank env stages run using the exact same python executable
    # that started run.py. This ensures zero env drift.
    if conda_env == "DataBank":
        cmd = [sys.executable, str(full_path)]
        if stage_args:
            cmd.extend(stage_args)
        
    # Stage 3 needs the pyannote env.
    elif conda_env == "pyannote":
        # First, attempt automatic conda run
        print(f"{Fore.CYAN}Attempting to run Stage {stage_num} ({description}) automatically via `conda run -n pyannote`...{Style.RESET_ALL}")
        
        # Conda run command construction
        cmd = ["conda", "run", "-n", "pyannote"]
        if not is_windows: # --no-capture-output is problematic on Windows
            cmd.append("--no-capture-output")
        cmd.extend(["python", str(full_path)])
        if stage_args:
            cmd.extend(stage_args)

        if is_dry_run:
            print_dry_run(f"Stage {stage_num}: {description}", " ".join(cmd), conda_env)
            return True, []

        try:
            # We use subprocess.run with capture_output=True for the automatic attempt
            # to allow checking its output for errors, but stream stdout/stderr live.
            # This is tricky. For live streaming, Popen is better.
            # Let's try Popen first, and if it fails, then fall back to manual.
            print(f"{Fore.YELLOW}Executing: {' '.join(cmd)}{Style.RESET_ALL}")
            process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT, 
                text=True, 
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                env=env
            )
            for line in process.stdout:
                print(line, end='') # Print live
                captured_lines.append(line.strip())
            process.wait()

            if process.returncode == 0:
                return True, captured_lines
            else:
                success_strings = ["STAGE 1 COMPLETE", "STAGE 2 COMPLETE", "STAGE 3 COMPLETE", "STAGE 4 COMPLETE", "Stage 0 complete", "complete in"]
                for line in captured_lines:
                    if any(s in line for s in success_strings):
                        return True, captured_lines
                print(f"\n{Fore.YELLOW}[WARN] Automatic pyannote run failed with exit code {process.returncode}.{Style.RESET_ALL}")
        except FileNotFoundError:
            print(f"\n{Fore.RED}[WARN] 'conda' command not found. Is Conda installed and in your PATH?{Style.RESET_ALL}")
        except Exception as e:
            print(f"\n{Fore.RED}[WARN] Failed to execute `conda run`: {e}{Style.RESET_ALL}")

        # If we reach here, automatic execution failed. Fall back to manual pause if not skipped.
        if skip_stage3_wait:
            print(f"{Fore.RED}[ERROR] Stage {stage_num} automatic run failed and --skip-stage3-wait is active. Failing pipeline.{Style.RESET_ALL}")
            return False, []

        print("\n" + Fore.YELLOW + "═" * 54)
        print("║  ACTION REQUIRED — SWITCH TERMINAL FOR STAGE 3       ║")
        print("║                                                      ║")
        print("║  Stage 3 (Diarization) requires the pyannote env.    ║")
        print("║                                                      ║")
        print("║  Open a NEW terminal and run:                        ║")
        print(f"║    {Fore.GREEN}conda activate pyannote{Style.RESET_ALL}                           ║")
        print(f"║    {Fore.GREEN}cd \"{Path.cwd()}\"{Style.RESET_ALL}".ljust(53 + len(Fore.GREEN) + len(Style.RESET_ALL)) + " ║")
        print(f"║    {Fore.GREEN}python {script_path} {' '.join(stage_args) if stage_args else ''}{Style.RESET_ALL}".ljust(53 + len(Fore.GREEN) + len(Style.RESET_ALL) + len(' '.join(stage_args) if stage_args else '') + 1) + " ║")
        print("║                                                      ║")
        print("║  Wait for it to finish, then come back here          ║")
        print("║  and press ENTER to continue with Stage 4...         ║")
        print("╚" + "═" * 52 + "╝" + Style.RESET_ALL + "\n")
        
        input(f"{Fore.CYAN}Press ENTER when Stage {stage_num} is complete to resume the pipeline...{Style.RESET_ALL}")
        return True, [] # Assume manual run was successful, no output captured

    else:
        print(f"{Fore.RED}[ERROR] Unknown target environment: {conda_env}{Style.RESET_ALL}")
        return False, []

    if is_dry_run:
        print_dry_run(f"Stage {stage_num}: {description}", " ".join(cmd), conda_env)
        return True, []

    # Actually execute the standard subprocess (Stages 0, 1, 2, 4, Exporters)
    try:
        # Popen without capture_output connects stdout/stderr directly to the terminal,
        # providing perfect unbuffered live streaming.
        # For capturing output, we need to redirect.
        print(f"{Fore.YELLOW}Executing: {' '.join(cmd)}{Style.RESET_ALL}")
        process = subprocess.Popen(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True, 
            bufsize=1,
            encoding="utf-8",
            errors="replace",
            env=env
        )
        for line in process.stdout:
            print(line, end='') # Print live
            captured_lines.append(line.strip())
        process.wait()
        if process.returncode == 0:
            return True, captured_lines
        else:
            success_strings = ["STAGE 1 COMPLETE", "STAGE 2 COMPLETE", "STAGE 3 COMPLETE", "STAGE 4 COMPLETE", "Stage 0 complete", "complete in"]
            for line in captured_lines:
                if any(s in line for s in success_strings):
                    return True, captured_lines
            return False, captured_lines
    except KeyboardInterrupt:
        print(f"\n{Fore.RED}>> Stage {stage_num} interrupted by user.{Style.RESET_ALL}")
        if process:
            process.terminate()
        return False, captured_lines
    except Exception as e:
        print(f"\n{Fore.RED}[ERROR] Subprocess execution failed: {e}{Style.RESET_ALL}")
        return False, []


# ==============================================================================
#  MAIN RUNNER
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="DataBank Master Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --all                # Run all stages, prompt for export at end
  python run.py --stages 0,1,2       # Specific stages only
  python run.py --from-stage 2       # Resume from stage 2
  python run.py --dry-run --all      # Preview without running
  python run.py --export v1          # Run specific exporter standalone
  python run.py --file "path/to/audio.wav" --stages 0,1 # Process a single file
  python run.py --folder "path/to/book_folder" --all # Process all files in a folder
  python run.py --input "file1.wav" "folder2" --from-stage 1 # Process multiple inputs
        """
    )
    
    # Run Modes
    mode_group = parser.add_mutually_exclusive_group(required=False)
    mode_group.add_argument("--all", action="store_true", help="Run pipeline on the entire database (default if no other mode specified)")
    mode_group.add_argument("--file", type=str, help="Run pipeline on a specific .wav file")
    mode_group.add_argument("--folder", type=str, help="Run pipeline on all .wav files in a specific folder")
    mode_group.add_argument("--input", type=str, nargs="+", help="Run pipeline on multiple specific files/folders")
    
    # Execution Control
    parser.add_argument("--stages", type=str, help="Comma-separated list of stages to run (e.g., 0,1,2)")
    parser.add_argument("--from-stage", type=int, choices=range(5), help="Resume pipeline from specific stage N to end (inclusive)")
    parser.add_argument("--dry-run", action="store_true", help="Preview exactly what commands will be run without executing them")
    parser.add_argument("--export", type=str, choices=["v1", "v2"], help="Run exporter after pipeline finishes (or standalone if no stages)")
    parser.add_argument("--skip-stage3-wait", action="store_true", help="Do not wait for manual input if Stage 3 conda automatic run fails (for CI)")
    
    args = parser.parse_args()

    # If no mode is specified, default to --all
    try:
        if not any([args.all, args.file, args.folder, args.input, args.export]):
            args.all = True
    except AttributeError:
        # If args.all isn't present because another mutually exclusive argument was triggered
        pass
        
    return args

def main():
    args = parse_args()

    # Determine which stages to run
    plan = []
    
    if args.stages:
        try:
            req_stages = [int(s.strip()) for s in args.stages.split(",")]
            for s in req_stages:
                if s not in STAGES:
                    print(f"Invalid stage number: {s}")
                    sys.exit(1)
                plan.append(s)
        except ValueError:
            print("Invalid --stages format. Use comma-separated numbers like 0,1,2")
            sys.exit(1)
            
    elif args.from_stage is not None:
        plan = [s for s in sorted(STAGES.keys()) if s >= args.from_stage]
        
    elif args.all or args.file or args.folder or args.input:
        # Default behavior: run all stages if --all or targeted modes are used without specific stages
        plan = sorted(STAGES.keys())

    # Pre-flight checks
    if not args.dry_run:
        check_env_vars()
        check_postgres()

    print_banner()
    
    # Build execution tuples
    stages_to_run = [(s, STAGES[s]["name"], STAGES[s]["script"]) for s in plan]
    
    # Run the Pipeline
    if stages_to_run or args.export: # Run pipeline if stages are planned OR if only an export is requested
        success = execute_pipeline(stages_to_run, args)
        if not success:
            sys.exit(1)


def execute_pipeline(stages_to_run, args):
    """Execute the specified stages in order, with error handling and retry logic."""
    print(f"\n{Fore.CYAN}--- Starting Pipeline Execution ---{Style.RESET_ALL}")
    print(f"Stages to run: {', '.join(map(str, [s for s, _, _ in stages_to_run]))}")
    if args.dry_run:
        print(f"{Fore.YELLOW}WARNING: DRY RUN MODE. No commands will actually be executed.{Style.RESET_ALL}")
    
    targeted_mode = any([args.file, args.folder, args.input])
    targeted_wavs = []
    book_maps = {}
    
    if targeted_mode:
        targeted_wavs, book_maps = resolve_targets(args)
        if not targeted_wavs:
            print(f"{Fore.RED}No valid .wav files found based on input arguments. Aborting.{Style.RESET_ALL}")
            return False
        prompt_targeted_plan(targeted_wavs, book_maps, args.dry_run)
        
    captured_source_ids = []
    results = []
    pipeline_start = time.time()

    for stage_num, desc, script_path in stages_to_run:
        print(f"\n┌{'─'*45}┐")
        print(f"│  Stage {stage_num}: {desc:<20}   [{get_timestamp()}]  │")
        print(f"└{'─'*45}┘")
        
        stage_start = time.time()
        success = False
        while not success:
            stage_args = []
            
            # Inject targeted execution arguments
            if targeted_mode:
                if stage_num == 0:
                    stage_args = ["--sources"] + targeted_wavs
                elif stage_num in [1, 2, 3, 4]:
                    # Need captured IDs from Stage 0 to filter downstream
                    if not captured_source_ids and not args.dry_run:
                        print(f"{Fore.RED}Error: Cannot run targeted Stage {stage_num} without source IDs from Stage 0.{Style.RESET_ALL}")
                        print("If using --from-stage or --stages with targeted modes, you MUST run Stage 0 in the same batch so it can grab the UUIDs.")
                        return False
                    
                    if captured_source_ids:
                        stage_args = ["--source-ids"] + captured_source_ids

            current_stage_env = STAGES[stage_num]["env"]
            success, output_lines = run_python_stage(
                stage_num=stage_num,
                description=desc,
                script_path=script_path,
                conda_env=current_stage_env,
                skip_stage3_wait=args.skip_stage3_wait,
                is_dry_run=args.dry_run,
                stage_args=stage_args
            )
            
            # Attempt to capture source IDs from Stage 0 output
            if stage_num == 0 and targeted_mode and success and not args.dry_run:
                captured_source_ids = extract_source_ids(output_lines)
                if not captured_source_ids:
                    print(f"{Fore.YELLOW}Warning: Targeted mode was used, but Stage 0 did not output any recognizable source IDs. Downstream stages will process an empty list.{Style.RESET_ALL}")
                else:
                    print(f"{Fore.GREEN}Captured {len(captured_source_ids)} Source IDs from Stage 0 to pass to downstream stages.{Style.RESET_ALL}")

            stage_end = time.time()
            duration = stage_end - stage_start

            if success:
                dur_str = format_duration(duration)
                if current_stage_env == "pyannote" and duration < 10 and not args.dry_run: # Heuristic for manual run
                    dur_str = "manual"
                print(f"\n{Fore.GREEN}✓ Stage {stage_num} ({desc}) complete in {dur_str}.{Style.RESET_ALL}")
                results.append((stage_num, desc, "✓ done", dur_str))
                break # Exit retry loop
            else:
                print(f"\n{Fore.RED}❌ Stage {stage_num} ({desc}) FAILED after {format_duration(duration)}.{Style.RESET_ALL}")
                results.append((stage_num, desc, "❌ failed", format_duration(duration)))
                
                if args.dry_run: # Dry run fails immediately
                    print(f"{Fore.RED}Dry run failed. Aborting.{Style.RESET_ALL}")
                    return False

                while True:
                    choice = input(f"\nStage failed. Options:\n  [{Fore.GREEN}r{Style.RESET_ALL}] Retry\n  [{Fore.YELLOW}s{Style.RESET_ALL}] Skip and continue\n  [{Fore.RED}q{Style.RESET_ALL}] Quit\nChoice: ").strip().lower()
                    if choice == 'r':
                        print(f"\n{Fore.CYAN}Retrying Stage {stage_num} ({desc})...{Style.RESET_ALL}")
                        stage_start = time.time() # Reset timer for retry
                        # The while not success loop will catch this and retry
                        break
                    elif choice == 's':
                        print(f"{Fore.YELLOW}Skipping Stage {stage_num} ({desc}).{Style.RESET_ALL}")
                        success = True # Proceed to next stage
                        break
                    elif choice == 'q':
                        print(f"{Fore.RED}Pipeline execution aborted by user.{Style.RESET_ALL}")
                        return False

    return True, results, time.time() - pipeline_start

def print_summary(results, total_duration):
    """Print the final pipeline run summary table."""
    if not results:
        return
        
    print("\n╔" + "═"*54 + "╗")
    print("║  PIPELINE SUMMARY                                    ║")
    print("╠" + "═"*10 + "╦" + "═"*19 + "╦" + "═"*10 + "╦" + "═"*11 + "╣")
    print("║  Stage   ║  Name             ║  Status  ║  Duration ║")
    print("╠" + "═"*10 + "╬" + "═"*19 + "╬" + "═"*10 + "╬" + "═"*11 + "╣")
    
    for s, name, status, dur in results:
        print(f"║  {str(s):<8}║  {name:<17}║  {status:<8}║  {dur:<9}║")
        
    print("╚" + "═"*10 + "╩" + "═"*19 + "╩" + "═"*10 + "╩" + "═"*11 + "╝")
    print(f"Total wall time: {format_duration(total_duration)}\n")


if __name__ == "__main__":
    main()
