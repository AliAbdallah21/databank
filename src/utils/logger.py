"""
Logging setup for DataBank pipeline.
"""

import logging
from pathlib import Path
from datetime import datetime


def get_logger(stage_name: str, log_dir: str = None) -> logging.Logger:
    """
    Get a logger that writes to both console and file.

    Args:
        stage_name: e.g. "s0_intake", "s1_alignment"
        log_dir: path to logs folder, defaults to PROJECT_ROOT/logs
    """
    if log_dir is None:
        log_dir = Path(__file__).parent.parent.parent / "logs"

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{stage_name}_{timestamp}.log"

    logger = logging.getLogger(stage_name)
    logger.setLevel(logging.DEBUG)

    # Don't add handlers if they already exist (avoid duplicates)
    if logger.handlers:
        return logger

    import sys
    # Console handler — INFO and above
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S"
    ))

    # File handler — everything including DEBUG
    file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))

    logger.addHandler(console)
    logger.addHandler(file_handler)

    return logger
