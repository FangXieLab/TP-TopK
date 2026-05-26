"""Compatibility shim for the migrated Core5 model registry."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rs_core5.models.registry import *  # noqa: F401, F403
from rs_core5.models.registry import MODEL_CHOICES, build_model
