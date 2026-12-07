"""The task record: one small broken Python function plus its tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..artifacts import sha256_json
from ..algorithms.fingerprint import ast_fingerprint, signature_of

__all__ = ["Task", "load_tasks", "save_tasks", "pool_digest", "to_zfabric_solve_task"]

POOLS = ("diagnosis", "development", "hidden_test", "retention")
SLICES = ("target", "transfer", "general")


@dataclass
class Task:
    task_id: str
    pool: str
    skill: str
    slice: str
    instruction: str
    buggy_code: str
    entry_point: str
    tests: List[Dict[str, Any]]
    reference_solution: str
    failure_category: str = ""
    difficulty: int = 2
    family: str = ""
    shape: str = ""
    domain: str = ""
    tags: List[str] = field(default_factory=list)
    schema: str = "cooperative-distillation-task-v1"

    # ------------------------------------------------------------------ views
    def prompt(self) -> str:
        """The exact text the student model receives."""
        return (
            "%s\n\n"
            "Fix the function `%s`. Return the complete corrected function in a "
            "single ```python code block. Do not add explanations outside the "
            "code block.\n\n"
            "```python\n%s\n```" % (self.instruction.strip(), self.entry_point,
                                    self.buggy_code.strip())
        )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def public_view(self) -> Dict[str, Any]:
        """What a teacher model is allowed to see about a diagnosis case.

        Deliberately omits ``reference_solution`` and the test bodies: a
        teacher that sees the reference answer stops diagnosing and starts
        copying, and a teacher that sees the tests writes to the tests.
        """
        return {
            "task_id": self.task_id,
            "skill": self.skill,
            "instruction": self.instruction,
            "buggy_code": self.buggy_code,
            "entry_point": self.entry_point,
            "difficulty": self.difficulty,
            "test_count": len(self.tests),
        }

    def digest(self) -> str:
        return sha256_json({
            "instruction": self.instruction,
            "buggy_code": self.buggy_code,
            "entry_point": self.entry_point,
            "tests": self.tests,
        })

    def signature(self):
        return signature_of(self.task_id,
                            self.instruction,
                            self.buggy_code + "\n" + self.reference_solution)

    def ast_fingerprint(self) -> Optional[str]:
        return ast_fingerprint(self.reference_solution)


def load_tasks(path: str | Path) -> List[Task]:
    rows: List[Task] = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        raw.setdefault("slice", "target")
        raw.pop("schema", None)
        rows.append(Task(schema="cooperative-distillation-task-v1", **raw))
    return rows


def save_tasks(path: str | Path, tasks: Sequence[Task]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.as_dict(), sort_keys=True,
                                    ensure_ascii=False) + "\n")
    return target


def pool_digest(tasks: Sequence[Task]) -> str:
    """Order-independent fingerprint of a pool, used by the pre-registration."""
    return sha256_json(sorted(t.digest() for t in tasks))


def to_zfabric_solve_task(task: Task) -> Dict[str, Any]:
    """Export in ``zfabric-solve-task-v1`` shape.

    The existing z_fabric solver and its benchmark harness can then run the
    same items, which keeps the two projects comparable instead of producing
    two incompatible notions of "passed".
    """
    checks: List[str] = []
    for i, case in enumerate(task.tests):
        args = json.dumps(case.get("args", []))
        kwargs = json.dumps(case.get("kwargs", {}))
        if case.get("expect_raises"):
            names = case["expect_raises"]
            names = names if isinstance(names, list) else [names]
            checks.append(
                "    def test_%d(self):\n"
                "        with self.assertRaises((%s,)):\n"
                "            solution.%s(*%s, **%s)\n"
                % (i, ", ".join(names), task.entry_point, args, kwargs))
        elif "expect_equals" in case:
            checks.append(
                "    def test_%d(self):\n"
                "        self.assertEqual(solution.%s(*%s, **%s), %s)\n"
                % (i, task.entry_point, args, kwargs,
                   json.dumps(case["expect_equals"])))
        elif "expect_approx" in case:
            target, tol = case["expect_approx"]
            checks.append(
                "    def test_%d(self):\n"
                "        self.assertAlmostEqual(solution.%s(*%s, **%s), %s, delta=%s)\n"
                % (i, task.entry_point, args, kwargs, json.dumps(target),
                   json.dumps(tol)))
        elif "expect_unordered" in case:
            checks.append(
                "    def test_%d(self):\n"
                "        self.assertEqual(sorted(solution.%s(*%s, **%s)), sorted(%s))\n"
                % (i, task.entry_point, args, kwargs,
                   json.dumps(case["expect_unordered"])))
        else:
            checks.append(
                "    def test_%d(self):\n"
                "        self.assertTrue(%s)\n"
                % (i, case.get("check", "True").replace(
                    "result", "solution.%s(*%s, **%s)"
                    % (task.entry_point, args, kwargs))))
    test_module = ("import unittest\nimport solution\n\n\n"
                   "class GeneratedTests(unittest.TestCase):\n"
                   + "\n".join(checks)
                   + "\n\nif __name__ == '__main__':\n    unittest.main()\n")
    return {
        "schema": "zfabric-solve-task-v1",
        "task_id": task.task_id.lower(),
        "title": "%s (%s)" % (task.entry_point, task.skill),
        "instruction": task.prompt(),
        "requirements": [
            "Write the corrected function into solution.py.",
            "Keep the entry point named %s." % task.entry_point,
        ],
        "constraints": ["Standard library only.", "No changes to test_solution.py."],
        "starter_files": [
            {"path": "solution.py", "editable": True, "content": task.buggy_code},
            {"path": "test_solution.py", "editable": False, "content": test_module},
        ],
        "verification": {"commands": [
            {"argv": ["{python}", "-m", "unittest", "-v"], "timeout_seconds": 60}
        ]},
    }
