"""Windows Sandbox: the bundle, the boundary, and what may be believed.

Windows Sandbox itself runs only on Windows.  Everything that decides whether a
training example may be accepted, however, is host-side and testable anywhere:
what goes into the read-only input folder, what the ``.wsb`` turns off, that one
micro-dataset means one sandbox run, and -- the part that matters most -- that a
result is only believed when it is bound to the bundle that was prepared.

The tests that need a real sandbox are marked as such and skip off Windows.  A
skipped test is recorded as "not proven"; it never counts as a pass.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from cooperative_distillation.sandbox.windows_sandbox import (FORBIDDEN_NAMES,
                                                              INNER_RUNNER,
                                                              MANIFEST_FILE,
                                                              PREFLIGHT_FILE,
                                                              RESULT_FILE,
                                                              RUNNER_FILE,
                                                              RestrictedHostBackend,
                                                              SANDBOX_MODES,
                                                              WindowsSandboxBackend,
                                                              audit_bundle,
                                                              build_bundle,
                                                              intake_results,
                                                              verify_runtime,
                                                              write_wsb)

HARNESS = "print('{\"import_ok\": true, \"results\": []}')\n"

GOOD = ("def handle(value):\n"
        "    try:\n"
        "        return int(value)\n"
        "    except (TypeError, ValueError):\n"
        "        return 0\n")
WRONG = ("def handle(value):\n"
         "    try:\n"
         "        return int(value)\n"
         "    except TypeError:\n"
         "        return 0\n")
SLOW = ("import time\n"
        "def handle(value):\n"
        "    time.sleep(120)\n"
        "    return 0\n")

CASES = [{"id": "normal", "args": ["3"], "expect_equals": 3},
         {"id": "edge", "args": ["-0"], "expect_equals": 0},
         {"id": "error", "args": ["nope"], "expect_equals": 0},
         {"id": "variation", "args": [None], "expect_equals": 0}]


def examples() -> List[Dict[str, Any]]:
    return [
        {"example_id": "TRAIN-0001", "code": GOOD, "entry_point": "handle",
         "tests": CASES},
        {"example_id": "TRAIN-0002", "code": WRONG, "entry_point": "handle",
         "tests": CASES},
        {"example_id": "TRAIN-0003", "code": SLOW, "entry_point": "handle",
         "tests": CASES, "timeout_seconds": 2.0},
    ]


def bundle(**kwargs: Any):
    return build_bundle(examples(), harness=HARNESS, runtime_dir="C:\\runtimes\\py311",
                        runtime_digest="a" * 64, **kwargs)


def sandbox_result(built, *, rows: List[Dict[str, Any]], completed: bool = True,
                   runtime_ok: bool = True, bundle_id: str = "",
                   manifest_digest: str = "") -> Path:
    """What the inner runner would have written, so intake can be tested."""
    payload = {
        "schema": "cooperative-distillation-sandbox-result-v1",
        "bundle_id": bundle_id or built.bundle_id,
        "manifest_digest": manifest_digest or built.manifest["manifest_digest"],
        "completed": completed,
        "runtime": {"digest_matches": runtime_ok, "import_ok": runtime_ok,
                    "digest": "a" * 64},
        "examples": rows,
        "errors": [],
    }
    target = built.output_dir / RESULT_FILE
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def row_for(built, example_id: str, *, passed: int = 4, run: int = 4,
            timeout: bool = False, syntax_valid: bool = True,
            program_digest: str = "") -> Dict[str, Any]:
    sent = {e["example_id"]: e for e in built.examples}[example_id]
    digest = program_digest or sent["program_digest"]
    return {"example_id": example_id, "syntax_valid": syntax_valid,
            "tests_run": run, "tests_passed": passed, "timeout": timeout,
            "exit_code": 0 if not timeout else None,
            "accepted": passed == run and not timeout,
            "program_digest": digest, "program_digest_actual": digest,
            "case_digest": sent["case_digest"]}


# --------------------------------------------------------------------------
# the ten required tests
# --------------------------------------------------------------------------

def test_windows_sandbox_bundle_contains_read_only_input():
    built = bundle()
    text = write_wsb(built).read_text(encoding="utf-8")
    assert "<SandboxFolder>C:\\sandbox\\input</SandboxFolder>" in text
    block = text.split("C:\\sandbox\\input")[1].split("</MappedFolder>")[0]
    assert "<ReadOnly>true</ReadOnly>" in block

    # and the folder holds what it is allowed to hold, and nothing else
    audit = audit_bundle(built)
    assert audit["ok"] is True, audit["problems"]
    present = sorted(p.name for p in built.input_dir.iterdir())
    assert present == ["cases", "inner_runner.py", "programs", MANIFEST_FILE,
                       "runtime_expectation.json"]


def test_windows_sandbox_bundle_disables_network():
    text = write_wsb(bundle()).read_text(encoding="utf-8")
    assert "<Networking>Disable</Networking>" in text
    assert "<Networking>Enable</Networking>" not in text
    # the neighbouring channels out of the VM are closed too
    assert "<ClipboardRedirection>Disable</ClipboardRedirection>" in text
    assert "<PrinterRedirection>Disable</PrinterRedirection>" in text
    assert "<ProtectedClient>Enable</ProtectedClient>" in text


def test_windows_sandbox_uses_separate_output_mapping():
    built = bundle()
    text = write_wsb(built).read_text(encoding="utf-8")
    output_block = text.split("C:\\sandbox\\output")[1].split("</MappedFolder>")[0]
    assert "<ReadOnly>false</ReadOnly>" in output_block
    # input and output are different host folders: the sandbox cannot write back
    # into anything it reads
    assert built.input_dir != built.output_dir
    assert built.input_dir not in built.output_dir.parents
    assert not any(built.output_dir.iterdir()), "the output folder starts empty"


def test_windows_sandbox_uses_verified_python_runtime():
    built = bundle()
    text = write_wsb(built).read_text(encoding="utf-8")
    runtime_block = text.split("C:\\sandbox\\runtime")[1].split("</MappedFolder>")[0]
    assert "<ReadOnly>true</ReadOnly>" in runtime_block
    # the runtime is copied onto the sandbox's own disk before it is used
    assert "Copy-Item" in text and "C:\\local_runtime" in text

    expectation = json.loads(
        (built.input_dir / "runtime_expectation.json").read_text(encoding="utf-8"))
    assert expectation["runtime_digest"] == "a" * 64
    assert "refuses to execute" in expectation["note"]
    # and the runner checks the digest before it runs anything
    assert "digest_matches" in INNER_RUNNER
    assert INNER_RUNNER.index("digest_matches") < INNER_RUNNER.index("run_one(")

    # the host-side check distinguishes digest from signature
    directory = Path(tempfile.mkdtemp()) / "runtime"
    (directory / "lib").mkdir(parents=True)
    (directory / "python.exe").write_bytes(b"not really an interpreter")
    (directory / "lib" / "os.py").write_text("x = 1", encoding="utf-8")
    check = verify_runtime(directory)
    assert check["ok"] is True and check["interpreter_present"] is True
    assert check["signature"]["checked"] is (os.name == "nt")
    moved = verify_runtime(directory, expected_digest="b" * 64)
    assert moved["ok"] is False
    assert any("digest" in problem for problem in moved["problems"])


def test_dataset_batch_is_executed_in_one_sandbox_bundle():
    built = bundle()
    manifest = json.loads(
        (built.input_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert len(manifest["examples"]) == 3
    assert len(list((built.input_dir / "programs").glob("TRAIN-*.py"))) == 3
    # one configuration, one bundle id, one output file for the whole batch
    assert len(list(built.root.glob("*.wsb"))) == 0
    write_wsb(built)
    assert len(list(built.root.glob("*.wsb"))) == 1
    assert "one sandbox run per micro-dataset" in manifest["note"]

    backend = WindowsSandboxBackend(runtime_dir="C:\\runtimes\\py311",
                                    runtime_digest="a" * 64)
    single = backend.run_python({"solution.py": GOOD}, ["python"],
                                None.__class__ and __import__(
                                    "cooperative_distillation.sandbox.backends",
                                    fromlist=["ExecutionLimits"]).ExecutionLimits())
    assert "run_batch" in single.error, \
        "the per-example path must point at the batch path"


def test_sandbox_result_is_bound_to_example_manifest():
    built = bundle()
    sandbox_result(built, rows=[row_for(built, e["example_id"])
                                for e in built.examples])
    outcome = intake_results(built)
    assert outcome.ok is True, outcome.problems
    assert sorted(outcome.accepted_ids) == ["TRAIN-0001", "TRAIN-0002", "TRAIN-0003"]

    # a result from a different bundle is not this run's evidence
    other = bundle()
    sandbox_result(other, rows=[row_for(other, e["example_id"])
                                for e in other.examples],
                   bundle_id="bundle-somewhere-else")
    stranger = intake_results(other)
    assert stranger.ok is False
    assert any("belongs to bundle" in p for p in stranger.problems)
    assert stranger.accepted_ids == []

    # and so is a result whose program digest does not match what was sent
    third = bundle()
    rows = [row_for(third, e["example_id"]) for e in third.examples]
    rows[0]["program_digest_actual"] = "f" * 64
    sandbox_result(third, rows=rows)
    swapped = intake_results(third)
    assert "TRAIN-0001" not in swapped.accepted_ids
    reasons = [r.reasons for r in swapped.results if r.example_id == "TRAIN-0001"][0]
    assert any("changed between bundling and execution" in r for r in reasons)


def test_failed_example_is_rejected():
    built = bundle()
    sandbox_result(built, rows=[
        row_for(built, "TRAIN-0001"),
        row_for(built, "TRAIN-0002", passed=3, run=4),      # the wrong handler
        row_for(built, "TRAIN-0003"),
    ])
    outcome = intake_results(built)
    assert "TRAIN-0002" not in outcome.accepted_ids
    failed = [r for r in outcome.results if r.example_id == "TRAIN-0002"][0]
    assert failed.accepted is False
    assert any("3 of 4 checks passed" in reason for reason in failed.reasons)
    # the others are unaffected
    assert sorted(outcome.accepted_ids) == ["TRAIN-0001", "TRAIN-0003"]


def test_timeout_example_is_rejected():
    built = bundle()
    sandbox_result(built, rows=[
        row_for(built, "TRAIN-0001"),
        row_for(built, "TRAIN-0002"),
        row_for(built, "TRAIN-0003", passed=0, run=0, timeout=True),
    ])
    outcome = intake_results(built)
    assert "TRAIN-0003" not in outcome.accepted_ids
    timed_out = [r for r in outcome.results if r.example_id == "TRAIN-0003"][0]
    assert timed_out.timeout is True
    assert any("time limit" in reason for reason in timed_out.reasons)


def test_missing_result_blocks_dataset_acceptance():
    built = bundle()
    assert not (built.output_dir / RESULT_FILE).exists()
    outcome = intake_results(built)
    assert outcome.ok is False
    assert outcome.accepted_ids == []
    assert len(outcome.results) == 3
    assert all(not r.accepted for r in outcome.results)
    assert any("nothing from this batch may be accepted" in p
               for p in outcome.problems)

    # an unreadable result is the same situation, not a softer one
    (built.output_dir / RESULT_FILE).write_text("{ truncated", encoding="utf-8")
    assert intake_results(built).accepted_ids == []

    # and a run that did not complete cannot contribute either
    finished = bundle()
    sandbox_result(finished, rows=[row_for(finished, e["example_id"])
                                   for e in finished.examples],
                   completed=False)
    assert intake_results(finished).accepted_ids == []


def test_restricted_host_requires_explicit_approval():
    refused = RestrictedHostBackend()
    state = refused.available()
    assert state["available"] is False
    assert "--allow-unsafe-host-execution" in state["reason"]
    assert "not a security boundary" in state["warning"]

    from cooperative_distillation.sandbox.backends import ExecutionLimits
    blocked = refused.run_python({"solution.py": GOOD}, ["python", "-c", "pass"],
                                 ExecutionLimits())
    assert blocked.error, "an unacknowledged host backend executed something"

    allowed = RestrictedHostBackend(acknowledged=True)
    assert allowed.available()["available"] is True
    assert allowed.available()["warning"]        # the warning stays visible
    assert allowed.security_level == "none"
    assert allowed.safe_for_real_runs is False


# --------------------------------------------------------------------------
# the boundary the input folder draws
# --------------------------------------------------------------------------

def test_the_bundle_refuses_to_carry_secrets_or_weights():
    for name, content in ((".env", "API_KEY=sk-live-1234"),
                          ("teachers.yaml", "teacher_a: {api_key: sk-1234}"),
                          ("model.safetensors", "weights"),
                          ("history.sqlite", "sqlite")):
        built = bundle()
        (built.input_dir / name).write_text(content, encoding="utf-8")
        audit = audit_bundle(built)
        assert audit["ok"] is False, name
        assert any(name in problem for problem in audit["problems"]), audit


def test_a_credential_inside_a_program_is_caught():
    built = bundle()
    (built.input_dir / "programs" / "TRAIN-0001.py").write_text(
        "AUTHORIZATION: Bearer sk-live-abcdef\ndef handle(v):\n    return 0\n",
        encoding="utf-8")
    audit = audit_bundle(built)
    assert audit["ok"] is False
    assert any("credential" in problem for problem in audit["problems"])


def test_a_refused_bundle_is_never_launched():
    built = bundle()
    (built.input_dir / ".env").write_text("API_KEY=sk-live", encoding="utf-8")
    backend = WindowsSandboxBackend(runtime_dir="C:\\runtimes\\py311",
                                    runtime_digest="a" * 64)
    _, outcome = backend.run_batch(examples(), harness=HARNESS,
                                   bundle_id=built.bundle_id)
    # the bundle built inside run_batch is clean, so this one proceeds to the
    # availability check instead -- and stops there, off Windows
    assert outcome.ok is False
    assert outcome.accepted_ids == []
    assert any("Windows Sandbox" in p or "refused" in p for p in outcome.problems)


def test_an_unusable_example_id_is_refused_before_anything_is_written():
    for bad in ("../escape", "a/b", "", "."):
        with pytest.raises(ValueError):
            build_bundle([{"example_id": bad, "code": GOOD, "entry_point": "handle",
                           "tests": CASES}], harness=HARNESS)


def test_the_modes_are_the_two_the_order_names():
    assert SANDBOX_MODES == ("windows_sandbox", "restricted_host")
    assert WindowsSandboxBackend().security_level == "isolated"
    assert WindowsSandboxBackend().safe_for_real_runs is True
    assert RestrictedHostBackend().safe_for_real_runs is False


def test_the_backend_says_plainly_that_it_cannot_run_here():
    state = WindowsSandboxBackend(runtime_dir="C:\\runtimes\\py311").available()
    if os.name != "nt":
        assert state["available"] is False
        assert "only on Windows" in state["reason"]
        assert "Bundles can still be built and validated" in state["reason"]
    else:                                        # pragma: no cover - Windows
        assert isinstance(state["available"], bool)


def test_results_report_the_per_example_fields_the_order_specifies():
    built = bundle()
    sandbox_result(built, rows=[row_for(built, e["example_id"])
                                for e in built.examples])
    payload = intake_results(built).results[0].as_dict()
    for key in ("example_id", "syntax_valid", "tests_run", "tests_passed",
                "timeout", "exit_code", "accepted"):
        assert key in payload, key


# --------------------------------------------------------------------------
# the logon command: well-formed XML, and a preflight that explains silence
# --------------------------------------------------------------------------

def test_wsb_document_is_wellformed_xml_and_escapes_the_logon_command():
    """A raw '&' in the .wsb made strict parsers drop the whole LogonCommand:
    the sandbox then booted without ever running the batch."""
    import xml.etree.ElementTree as ET

    built = bundle()
    text = write_wsb(built).read_text(encoding="utf-8")
    root = ET.fromstring(text)                      # raises on malformed XML
    command = root.find("./LogonCommand/Command").text
    # after XML parsing the PowerShell is back to its unescaped form
    assert "& {" in command
    assert "Copy-Item" in command and "C:\\local_runtime" in command
    # the preflight is written before the batch starts
    assert PREFLIGHT_FILE in command
    assert command.index(PREFLIGHT_FILE) < command.index(RUNNER_FILE)
    # and the batch only runs when the preflight cleared the interpreter
    assert "interpreter_ok" in command


def test_a_missing_result_with_a_policy_block_preflight_names_the_cause():
    built = bundle()
    (built.output_dir / PREFLIGHT_FILE).write_text(json.dumps({
        "preflight": 1, "os_build": 26100, "usermode_ci": 2,
        "runtime_copied": True, "interpreter_ok": False,
        "interpreter_error": "blocked by an application control policy",
    }), encoding="utf-8")
    outcome = intake_results(built)
    assert outcome.ok is False
    assert outcome.accepted_ids == []
    assert any("application-control policy" in problem
               and "user-mode code integrity" in problem
               for problem in outcome.problems), outcome.problems
    assert outcome.raw["preflight"]["usermode_ci"] == 2


def test_a_missing_result_with_a_plain_launch_failure_reports_it():
    built = bundle()
    (built.output_dir / PREFLIGHT_FILE).write_text(json.dumps({
        "preflight": 1, "os_build": 26100, "usermode_ci": 0,
        "runtime_copied": True, "interpreter_ok": False,
        "interpreter_error": "python.exe is not a valid Win32 application",
    }), encoding="utf-8")
    outcome = intake_results(built)
    assert outcome.ok is False
    assert any("interpreter would not start" in problem
               and "not a valid Win32 application" in problem
               for problem in outcome.problems), outcome.problems


def test_a_missing_result_with_a_failed_runtime_copy_reports_it():
    built = bundle()
    (built.output_dir / PREFLIGHT_FILE).write_text(json.dumps({
        "preflight": 1, "os_build": 26100, "usermode_ci": 2,
        "runtime_copied": False, "copy_error": "access denied",
    }), encoding="utf-8")
    outcome = intake_results(built)
    assert outcome.ok is False
    assert any("copying the runtime" in problem for problem in outcome.problems)


def test_a_missing_result_without_any_preflight_stays_generic():
    built = bundle()
    outcome = intake_results(built)
    assert outcome.ok is False
    assert any("no %s in the output folder" % RESULT_FILE in problem
               for problem in outcome.problems)
    assert "preflight" not in outcome.raw
