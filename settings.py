"""Pinned native adapters and local workload limits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.getenv('INFERENCE_LAB_DATA_DIR') or ROOT / '.runtime').expanduser().resolve()
ADAPTERS = ROOT / 'adapters'
NATIVE_THREADS = 3
RSS_LIMIT = 12 * 2**30
NATIVE_DEADLINE = 1200
MAX_POSITIONS = 8
MAX_NEW_TOKENS = 3
