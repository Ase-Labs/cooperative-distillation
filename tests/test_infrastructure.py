"""Sandbox, artifact chain, pre-registration, schema validator, task pools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cooperative_distillation.artifacts import RunStore, sha256_json
from cooperative_distillation.jsonschema_lite import ValidationError, validate, validate_lite
from cooperative_distillation.preregistration import Preregistration, check, freeze
from cooperative_distillation.sandbox.runner import SandboxRunner
from cooperative_distillation.student.extract import extract_code
from cooperative_distillation.tasks.generator import generate_pools
from cooperative_distillation.tasks.model import to_zfabric_solve_task
from cooperative_distillation.tasks.pools import check_separation, pool_summary

RUNNER = SandboxRunner(timeout_seconds=10.0)


# --------------------------------------------------------------------------
# sandbox
# --------------------------------------------------------------------------

def test_sandbox_runs_a_correct_function():
    result = RUNNER.run("def f(x):\n    return x + 1\n", "f",
                        [{"id": "a", "args": [1], "expect_equals": 2},
                         {"id": "b", "args": [10], "expect_equals": 11}])
    assert result.status == "passed"
    assert result.all_passed is True
    assert result.score == 1.0


def test_sandbox_reports_individual_failures():
    result = RUNNER.run("def f(x):\n    return x\n", "f",
                        [{"id": "a", "args": [1], "expect_equals": 2},
                         {"id": "b", "args": [2], "expect_equals": 2}])
    assert result.status == "failed"
    assert result.passed_tests == 1
    assert result.failed_test_ids() == ["a"]
    assert result.score == pytest.approx(0.5)


def test_sandbox_checks_expected_exceptions():
    code = "def f(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x\n"
    result = RUNNER.run(code, "f", [
        {"id": "raises", "args": [-1], "expect_raises": "ValueError"},
        {"id": "subclass", "args": [-1], "expect_raises": "Exception"},
        {"id": "normal", "args": [3], "expect_equals": 3}])
    assert result.all_passed is True


def test_sandbox_fails_when_an_expected_exception_is_not_raised():
    result = RUNNER.run("def f(x):\n    return x\n", "f",
                        [{"id": "r", "args": [-1], "expect_raises": "ValueError"}])
    assert result.all_passed is False


def test_sandbox_survives_a_syntax_error():
    result = RUNNER.run("def f(:\n    pass\n", "f",
                        [{"id": "a", "args": [], "expect_equals": None}])
    assert result.status == "error"
    assert result.score == 0.0


def test_sandbox_reports_a_missing_entry_point():
    result = RUNNER.run("def other():\n    return 1\n", "f",
                        [{"id": "a", "args": [], "expect_equals": 1}])
    assert result.status == "error"
    assert "entry point" in result.error


def test_sandbox_enforces_the_timeout():
    runner = SandboxRunner(timeout_seconds=2.0)
    result = runner.run("def f():\n    while True:\n        pass\n", "f",
                        [{"id": "a", "args": [], "expect_equals": 1}])
    assert result.status == "timeout"
    assert result.score == 0.0


def test_sandbox_rejects_empty_code():
    result = RUNNER.run("", "f", [{"id": "a", "args": []}])
    assert result.status == "no_code"


def test_sandbox_scrubs_credentials_from_the_environment():
    import os
    os.environ["CDIST_TEST_API_KEY"] = "should-not-be-visible"
    try:
        code = ("import os\n\n\ndef f():\n"
                "    return 'CDIST_TEST_API_KEY' in os.environ\n")
        result = RUNNER.run(code, "f", [{"id": "a", "args": [],
                                         "expect_equals": False}])
        assert result.all_passed is True
    finally:
        os.environ.pop("CDIST_TEST_API_KEY", None)


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------

def test_extraction_prefers_a_fenced_block_that_defines_the_entry_point():
    answer = ("Sure, here you go:\n\n```python\ndef f(x):\n    return x\n```\n"
              "Hope that helps.")
    out = extract_code(answer, "f")
    assert out.strategy.startswith("fenced_block")
    assert out.has_entry_point is True
    assert "return x" in out.code


def test_extraction_handles_an_unterminated_fence():
    out = extract_code("```python\ndef f(x):\n    return x\n", "f")
    assert out.has_entry_point is True


def test_extraction_handles_bare_code():
    out = extract_code("def f(x):\n    return x\n", "f")
    assert out.parses and out.has_entry_point


def test_extraction_reports_a_missing_definition():
    out = extract_code("I would use a try/except here.", "f")
    assert out.has_entry_point is False
    assert out.note


def test_extraction_picks_the_block_with_the_entry_point():
    answer = ("```python\nprint('hello')\n```\nand then\n"
              "```python\ndef target(x):\n    return x\n```")
    out = extract_code(answer, "target")
    assert out.has_entry_point is True


# --------------------------------------------------------------------------
# artifacts
# --------------------------------------------------------------------------

def test_run_store_chain_verifies(tmp_path=None):
    import tempfile
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    store.write_json("a.json", {"x": 1})
    store.write_json("round_001/b.json", {"y": [1, 2, 3]})
    store.write_jsonl("round_001/rows.jsonl", [{"i": 1}, {"i": 2}])
    report = store.verify()
    assert report["intact"] is True
    assert report["entries"] == 3


def test_run_store_detects_a_modified_artifact():
    import tempfile
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    store.write_json("a.json", {"x": 1})
    (root / "a.json").write_text(json.dumps({"x": 2}), encoding="utf-8")
    report = store.verify()
    assert report["intact"] is False
    assert any("modified" in p for p in report["problems"])


def test_run_store_detects_a_deleted_artifact():
    import tempfile
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    store.write_json("a.json", {"x": 1})
    (root / "a.json").unlink()
    report = store.verify()
    assert report["intact"] is False
    assert any("missing" in p for p in report["problems"])


def test_run_store_refuses_to_overwrite_by_default():
    import tempfile
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    store.write_json("a.json", {"x": 1})
    with pytest.raises(FileExistsError):
        store.write_json("a.json", {"x": 2})


def test_run_store_refuses_to_escape_its_directory():
    import tempfile
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    with pytest.raises(ValueError):
        store.write_json("../escaped.json", {"x": 1})


# --------------------------------------------------------------------------
# pre-registration
# --------------------------------------------------------------------------

def _prereg(**overrides):
    payload = dict(
        experiment_id="t", target_skill="s",
        thresholds={"minimum_target_gain": 0.05, "alpha": 0.05},
        pool_sizes={"diagnosis": 50}, pool_digests={"diagnosis": "abc"},
        student={"path": "x"}, teachers=[{"role": "a"}],
        training_defaults={"epochs": 2}, seeds={"base_seed": 1000},
        max_rounds=5, control_arms=["A", "C"], created_at="2026-07-30T00:00:00Z")
    payload.update(overrides)
    return Preregistration(**payload)


def test_preregistration_detects_a_changed_threshold():
    import tempfile
    store = RunStore(Path(tempfile.mkdtemp()))
    freeze(store, _prereg())
    ok = check(store, {"minimum_target_gain": 0.05, "alpha": 0.05},
               live_pool_digests={"diagnosis": "abc"})
    assert ok["ok"] is True
    tampered = check(store, {"minimum_target_gain": 0.01, "alpha": 0.05},
                     live_pool_digests={"diagnosis": "abc"})
    assert tampered["ok"] is False
    assert tampered["differences"][0]["field"] == "thresholds.minimum_target_gain"


def test_preregistration_detects_a_changed_pool():
    import tempfile
    store = RunStore(Path(tempfile.mkdtemp()))
    freeze(store, _prereg())
    out = check(store, {"minimum_target_gain": 0.05, "alpha": 0.05},
                live_pool_digests={"diagnosis": "different"})
    assert out["ok"] is False


def test_preregistration_detects_an_edited_file():
    import tempfile
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    freeze(store, _prereg())
    body = json.loads((root / "preregistration.json").read_text(encoding="utf-8"))
    body["thresholds"]["minimum_target_gain"] = 0.001
    (root / "preregistration.json").write_text(json.dumps(body), encoding="utf-8")
    out = check(store, {"minimum_target_gain": 0.001, "alpha": 0.05})
    assert out["file_tampered"] is True
    assert out["ok"] is False


def test_preregistration_refuses_a_second_different_freeze():
    import tempfile
    store = RunStore(Path(tempfile.mkdtemp()))
    freeze(store, _prereg())
    freeze(store, _prereg())                      # identical: idempotent
    with pytest.raises(FileExistsError):
        freeze(store, _prereg(max_rounds=9))


# --------------------------------------------------------------------------
# schema validator
# --------------------------------------------------------------------------

SCHEMA = {
    "type": "object",
    "required": ["a", "b"],
    "additionalProperties": False,
    "properties": {
        "a": {"type": "integer", "minimum": 1, "maximum": 5},
        "b": {"type": "string", "enum": ["x", "y"]},
        "c": {"type": "array", "items": {"type": "number"}, "minItems": 1},
    },
}


def test_schema_accepts_a_valid_instance():
    assert validate_lite({"a": 3, "b": "x", "c": [1.5]}, SCHEMA) == []


def test_schema_reports_each_kind_of_violation():
    assert any("missing required" in e for e in validate_lite({"a": 1}, SCHEMA))
    assert any("above maximum" in e for e in validate_lite({"a": 9, "b": "x"}, SCHEMA))
    assert any("enum" in e for e in validate_lite({"a": 1, "b": "z"}, SCHEMA))
    assert any("unexpected" in e for e in validate_lite({"a": 1, "b": "x", "d": 1},
                                                        SCHEMA))
    assert any("type" in e for e in validate_lite({"a": "1", "b": "x"}, SCHEMA))
    assert any("minItems" in e for e in validate_lite({"a": 1, "b": "x", "c": []},
                                                      SCHEMA))


def test_validate_raises_on_demand():
    with pytest.raises(ValidationError):
        validate({"a": 99}, SCHEMA)
    assert validate({"a": 99}, SCHEMA, raise_on_error=False)


def test_shipped_schemas_accept_the_shipped_examples():
    root = Path(__file__).resolve().parents[1]
    schema = json.loads((root / "schemas" / "task.schema.json").read_text(
        encoding="utf-8"))
    tasks_file = root / "datasets" / "diagnosis" / "tasks.jsonl"
    if not tasks_file.exists():
        pytest.skip("run init-datasets first")
    for line in tasks_file.read_text(encoding="utf-8").splitlines()[:10]:
        assert validate_lite(json.loads(line), schema) == []


# --------------------------------------------------------------------------
# task generation and pool separation
# --------------------------------------------------------------------------

def test_generation_produces_consistent_verified_tasks():
    pools = generate_pools(verify=True)
    assert {k: len(v) for k, v in pools.items()} == {
        "diagnosis": 50, "development": 40, "hidden_test": 100, "retention": 40}
    hidden = pools["hidden_test"]
    assert sum(1 for t in hidden if t.slice == "target") == 60
    assert sum(1 for t in hidden if t.slice == "transfer") == 40


def test_generation_is_deterministic():
    a = generate_pools(verify=False)
    b = generate_pools(verify=False)
    for pool in a:
        assert [t.digest() for t in a[pool]] == [t.digest() for t in b[pool]]


def test_the_pools_do_not_overlap():
    pools = generate_pools(verify=False)
    report = check_separation(pools)
    assert report.clean is True, report.violations[:3]
    assert report.duplicate_ids == []


def test_the_transfer_slice_holds_out_families_and_shapes():
    pools = generate_pools(verify=False)
    visible = {t.family for name in ("diagnosis", "development") for t in pools[name]}
    transfer = [t for t in pools["hidden_test"] if t.slice == "transfer"]
    assert {t.family for t in transfer} - visible, "no held-out family in the transfer slice"
    visible_shapes = {t.shape for name in ("diagnosis", "development")
                      for t in pools[name]}
    assert {t.shape for t in transfer}.isdisjoint(visible_shapes)


def test_pool_summary_reports_the_composition():
    pools = generate_pools(verify=False)
    summary = pool_summary(pools["diagnosis"])
    assert summary["count"] == 50
    assert len(summary["families"]) > 8
    assert len(summary["difficulty"]) >= 3
    assert summary["digest"]


def test_zfabric_export_has_the_expected_shape():
    pools = generate_pools(verify=False)
    exported = to_zfabric_solve_task(pools["diagnosis"][0])
    assert exported["schema"] == "zfabric-solve-task-v1"
    assert [f["path"] for f in exported["starter_files"]] == ["solution.py",
                                                             "test_solution.py"]
    assert exported["starter_files"][1]["editable"] is False
    assert exported["verification"]["commands"][0]["argv"][0] == "{python}"
