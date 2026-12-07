#!/usr/bin/env python
"""Entry point that works without installing the package."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cooperative_distillation.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
