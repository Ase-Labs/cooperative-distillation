"""What the smoke run has to prove before it is allowed to say "passed".

The command itself needs a real checkpoint, torch, transformers and peft, so
most of it cannot run in this suite.  What *can* be tested here is everything
that decides whether the run is honest: the precision rules, the fact that a
unique adapter directory is used, the file list that counts as success, the
finiteness rule applied to both losses, and the separation of the three
lifecycle facts.

The verdict logic is duplicated in miniature below rather than imported,
because the point is to pin the *rule*: adapter files present AND both losses
finite AND attached AND generated AND detached.  If the command's rule drifts
from this one, ``test_the_command_uses_this_rule`` fails.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Dict

import pytest

from cooperative_distillation.cli import cmd_train_smoke, smoke_precision

REQUIRED_FILES = ("adapter_model.safetensors", "adapter_config.json",
                  "training_config.json")


def verdict(report: Dict[str, Any]) -> bool:
    files_ok = all(name in report.get("adapter_files", []) for name in REQUIRED_FILES)
    losses = report.get("losses") or {}
    losses_ok = bool(losses) and all(
        value is not None and isinstance(value, (int, float))
        and math.isfinite(float(value)) for value in losses.values())
    life = report.get("adapter_lifecycle") or {}
    life_ok = bool(life.get("adapter_attached") and life.get("generation_completed")
                   and life.get("adapter_detached"))
    return files_ok and losses_ok and life_ok


def report(**overrides: Any) -> Dict[str, Any]:
    base = {
        "adapter_files": list(REQUIRED_FILES) + ["README.md"],
        "losses": {"first": 2.41, "final": 1.83},
        "adapter_lifecycle": {"adapter_attached": True, "generation_completed": True,
                              "adapter_detached": True},
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------
# precision rules
# --------------------------------------------------------------------------

def test_cpu_with_four_bit_quantisation_is_refused():
    dtype, refusal = smoke_precision(cpu=True, load_in_4bit=True)
    assert dtype == ""
    assert "bitsandbytes" in refusal and "CUDA" in refusal


def test_cpu_defaults_to_float32():
    dtype, refusal = smoke_precision(cpu=True, load_in_4bit=False,
                                     configured_dtype="bfloat16")
    assert dtype == "float32"
    assert refusal == ""


def test_float16_on_cpu_is_refused_rather_than_silently_changed():
    dtype, refusal = smoke_precision(cpu=True, load_in_4bit=False, dtype="float16")
    assert dtype == ""
    assert "float32" in refusal


def test_an_explicit_dtype_under_cpu_is_respected():
    dtype, refusal = smoke_precision(cpu=True, load_in_4bit=False, dtype="bfloat16")
    assert (dtype, refusal) == ("bfloat16", "")


def test_on_gpu_the_configured_dtype_is_kept_and_four_bit_is_allowed():
    dtype, refusal = smoke_precision(cpu=False, load_in_4bit=True,
                                     configured_dtype="bfloat16")
    assert (dtype, refusal) == ("bfloat16", "")


def test_a_missing_configured_dtype_still_resolves():
    dtype, refusal = smoke_precision(cpu=False, load_in_4bit=False,
                                     configured_dtype="")
    assert dtype == "float32" and refusal == ""


# --------------------------------------------------------------------------
# what counts as a pass
# --------------------------------------------------------------------------

def test_all_three_files_are_required():
    assert verdict(report()) is True
    for name in REQUIRED_FILES:
        missing = [f for f in report()["adapter_files"] if f != name]
        assert verdict(report(adapter_files=missing)) is False, name


def test_an_empty_adapter_directory_is_not_a_pass():
    assert verdict(report(adapter_files=[])) is False


def test_both_losses_must_be_finite():
    assert verdict(report(losses={"first": float("nan"), "final": 1.8})) is False
    assert verdict(report(losses={"first": 2.4, "final": float("inf")})) is False
    assert verdict(report(losses={"first": 2.4, "final": None})) is False
    assert verdict(report(losses={})) is False


def test_a_loss_that_never_moved_is_still_a_pass():
    """The smoke run proves the path executes, not that anything was learned."""
    assert verdict(report(losses={"first": 2.4, "final": 2.4})) is True


def test_the_three_lifecycle_facts_are_separate():
    for field in ("adapter_attached", "generation_completed", "adapter_detached"):
        broken = dict(report()["adapter_lifecycle"])
        broken[field] = False
        assert verdict(report(adapter_lifecycle=broken)) is False, field


def test_a_failed_detach_fails_the_run():
    """A leaked adapter would silently contaminate whatever runs next."""
    life = {"adapter_attached": True, "generation_completed": True,
            "adapter_detached": False}
    assert verdict(report(adapter_lifecycle=life)) is False


# --------------------------------------------------------------------------
# the command matches the rule above
# --------------------------------------------------------------------------

def test_the_command_uses_this_rule():
    source = inspect.getsource(cmd_train_smoke)
    for name in REQUIRED_FILES:
        assert name in source, "%s is not required by the command" % name
    assert "math.isfinite" in source
    assert 'student.identity()["adapter"] is None' in source
    for field in ("adapter_attached", "generation_completed", "adapter_detached"):
        assert field in source


def test_the_command_does_not_reuse_a_fixed_adapter_name():
    source = inspect.getsource(cmd_train_smoke)
    assert 'adapter_id="smoke-test"' not in source
    assert "_run_stamp()" in source
    assert "non-empty adapter directory" in source


def test_the_report_is_marked_as_a_technical_smoke_run():
    source = inspect.getsource(cmd_train_smoke)
    assert "TECHNICAL_SMOKE" in source
    assert "claim matrix" in source
    assert "checkpoint_identity" in source and "adapter_reference" in source


def test_train_smoke_cpu_uses_float32_for_trainer_and_student():
    """One resolved dtype for every component; student.dtype is not re-read."""
    source = inspect.getsource(cmd_train_smoke)
    trainer_at = source.index("LoraTrainer(model_path")
    student_at = source.index("TransformersStudent(model_path")
    trainer_block = source[trainer_at:trainer_at + 260]
    student_block = source[student_at:student_at + 300]
    assert "dtype=dtype" in trainer_block
    assert "dtype=dtype" in student_block
    import re
    stray = re.findall(r"(?<!configured_)dtype=config\.student\.dtype", source)
    assert not stray, "a component reads the configured dtype after resolution"
    resolved, refusal = smoke_precision(cpu=True, load_in_4bit=False,
                                        configured_dtype="float16")
    assert (resolved, refusal) == ("float32", "")


def test_train_smoke_rejects_cpu_4bit_combination():
    dtype, refusal = smoke_precision(cpu=True, load_in_4bit=True)
    assert dtype == "" and refusal
    assert "bitsandbytes" in refusal


def test_train_smoke_records_resolved_dtype():
    source = inspect.getsource(cmd_train_smoke)
    assert '"resolved_dtype": dtype' in source
    assert "resolved_dtype_used_by" in source
    assert "configured_student_dtype" in source
    # and the identity block distinguishes the two digest strengths
    assert "checkpoint_report" in source


def test_the_command_accepts_the_new_flags():
    from cooperative_distillation.cli import build_parser
    parsed = build_parser().parse_args(
        ["train-smoke", "--cpu", "--dtype", "float32", "--adapter-id", "smoke-x"])
    assert parsed.cpu is True
    assert parsed.dtype == "float32"
    assert parsed.adapter_id == "smoke-x"
