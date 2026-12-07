import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# A full test run must never write into the project tree.  Several components
# default to *relative* paths (runs/, models/adapters/) and a few tests build
# them bare; run from a scratch directory so any such write lands in a temp
# folder, never next to the shipped datasets.  Tests that need the project
# root use the absolute ROOT above, so the chdir is invisible to them.
os.chdir(tempfile.mkdtemp(prefix="cdist-tests-"))
