"""Make `src` importable when pytest runs from the project folder or from tests/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
