#!/usr/bin/env python
"""Run the test suite with pytest if available, otherwise with the bundled runner."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))


def main() -> int:
    args = sys.argv[1:]
    try:
        import pytest  # noqa: F401
    except ImportError:
        import minipytest
        pattern = ""
        verbose = "-v" in args
        if "-k" in args:
            pattern = args[args.index("-k") + 1]
        return minipytest.run(ROOT / "tests", pattern=pattern, verbose=verbose)
    return subprocess.call([sys.executable, "-m", "pytest", str(ROOT / "tests"), *args])


if __name__ == "__main__":
    sys.exit(main())
