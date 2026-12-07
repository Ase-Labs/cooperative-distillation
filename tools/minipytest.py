"""A 200-line stand-in for pytest, so the tests run with no dependencies.

The project's premise is that verification must never be skipped because
something was not installed.  The test suite is written in ordinary pytest
style; if pytest is present it is used, and if it is not, this module registers
itself under the name ``pytest`` and provides the three features the suite
actually uses: ``approx``, ``raises`` and plain ``assert``.

Usage::

    python run_tests.py            # picks pytest if available, this otherwise
    python run_tests.py -k decision
"""

from __future__ import annotations

import importlib.util
import math
import sys
import traceback
import types
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

__all__ = ["install", "run", "approx", "raises"]


class _Approx:
    def __init__(self, expected: Any, rel: Optional[float] = None,
                 abs: Optional[float] = None) -> None:  # noqa: A002
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _tolerance(self, expected: float) -> float:
        if self.abs is not None and self.rel is not None:
            return max(self.abs, self.rel * builtins_abs(expected))
        if self.abs is not None:
            return self.abs
        rel = 1e-6 if self.rel is None else self.rel
        return max(1e-12, rel * builtins_abs(expected))

    def __eq__(self, other: Any) -> bool:
        if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):
            if len(self.expected) != len(other):
                return False
            return all(_Approx(e, self.rel, self.abs) == o
                       for e, o in zip(self.expected, other))
        if isinstance(self.expected, dict) and isinstance(other, dict):
            if set(self.expected) != set(other):
                return False
            return all(_Approx(self.expected[k], self.rel, self.abs) == other[k]
                       for k in self.expected)
        try:
            expected = float(self.expected)
            actual = float(other)
        except (TypeError, ValueError):
            return bool(self.expected == other)
        if math.isnan(expected) or math.isnan(actual):
            return math.isnan(expected) and math.isnan(actual)
        if math.isinf(expected) or math.isinf(actual):
            return expected == actual
        return builtins_abs(expected - actual) <= self._tolerance(expected)

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __lt__(self, other: Any) -> bool:
        return float(self.expected) < float(other)

    def __gt__(self, other: Any) -> bool:
        return float(self.expected) > float(other)

    def __repr__(self) -> str:
        detail = []
        if self.rel is not None:
            detail.append("rel=%s" % self.rel)
        if self.abs is not None:
            detail.append("abs=%s" % self.abs)
        return "approx(%r%s)" % (self.expected,
                                 (", " + ", ".join(detail)) if detail else "")


builtins_abs = abs


def approx(expected: Any, rel: Optional[float] = None,
           abs: Optional[float] = None) -> _Approx:  # noqa: A002
    return _Approx(expected, rel, abs)


class _Raises:
    def __init__(self, expected, match: Optional[str] = None) -> None:
        self.expected = expected
        self.match = match
        self.value: Optional[BaseException] = None

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            names = (self.expected if isinstance(self.expected, tuple)
                     else (self.expected,))
            raise AssertionError("DID NOT RAISE %s"
                                 % ", ".join(e.__name__ for e in names))
        if not issubclass(exc_type, self.expected):
            return False
        if self.match is not None:
            import re
            if not re.search(self.match, str(exc)):
                raise AssertionError("exception message %r does not match %r"
                                     % (str(exc), self.match))
        self.value = exc
        return True


def raises(expected, match: Optional[str] = None) -> _Raises:
    return _Raises(expected, match)


def _skip(reason: str = "") -> None:
    raise _Skipped(reason)


class _Skipped(Exception):
    pass


class _Mark:
    def __getattr__(self, name: str):
        def decorator(*args: Any, **kwargs: Any):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def wrap(func: Callable) -> Callable:
                return func
            return wrap
        return decorator


def install() -> types.ModuleType:
    """Register this shim under the name ``pytest`` if the real one is absent."""
    try:
        import pytest as real  # noqa: F401
        return real
    except ImportError:
        pass
    module = types.ModuleType("pytest")
    module.approx = approx           # type: ignore[attr-defined]
    module.raises = raises           # type: ignore[attr-defined]
    module.skip = _skip              # type: ignore[attr-defined]
    module.fail = lambda msg="": (_ for _ in ()).throw(AssertionError(msg))  # type: ignore
    module.mark = _Mark()            # type: ignore[attr-defined]
    module.fixture = lambda *a, **k: (a[0] if a and callable(a[0])
                                      else (lambda f: f))  # type: ignore
    module.__doc__ = "minimal stand-in provided by tools/minipytest.py"
    sys.modules["pytest"] = module
    return module


def _load(path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def run(directory: str | Path, *, pattern: str = "", verbose: bool = False) -> int:
    install()
    root = Path(directory)
    conftest = root / "conftest.py"
    if conftest.exists():
        _load(conftest)
    files = sorted(root.glob("test_*.py"))
    passed = failed = skipped = 0
    failures: List[Tuple[str, str]] = []
    for path in files:
        module = _load(path)
        names = [n for n in dir(module) if n.startswith("test_")
                 and callable(getattr(module, n))]
        for name in sorted(names):
            label = "%s::%s" % (path.name, name)
            if pattern and pattern not in label:
                continue
            try:
                getattr(module, name)()
                passed += 1
                sys.stdout.write("." if not verbose else "PASS %s\n" % label)
            except _Skipped:
                skipped += 1
                sys.stdout.write("s" if not verbose else "SKIP %s\n" % label)
            except BaseException:  # noqa: BLE001 - a test failure is data
                failed += 1
                sys.stdout.write("F" if not verbose else "FAIL %s\n" % label)
                failures.append((label, traceback.format_exc()))
            sys.stdout.flush()
    sys.stdout.write("\n")
    for label, trace in failures:
        print("=" * 70)
        print("FAILED %s" % label)
        print(trace.rstrip())
    print("-" * 70)
    print("%d passed, %d failed, %d skipped, %d file(s)"
          % (passed, failed, skipped, len(files)))
    return 0 if failed == 0 else 1
