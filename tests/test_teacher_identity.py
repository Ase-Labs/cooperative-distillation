"""Who a teacher is, and where it answers, are different facts.

The defect these tests exist for: the preflight fingerprinted members as
``endpoint + model list``, so the same model served on ports 8080 and 8081
looked like two different teachers.  Two instances of one model are one
perspective -- the critique step becomes the model agreeing with itself, and
"two teachers beat one" is untestable in that setup.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from cooperative_distillation.panel.panel import TeacherPanel, TeacherSpec


def identity(spec: TeacherSpec, **kwargs: Any) -> Dict[str, Any]:
    return TeacherPanel.member_identity(spec, **kwargs)


def preflight_rows(specs, healths):
    """Run the identity comparison the way preflight does, without sockets."""
    panel = TeacherPanel(specs, mode="external")

    class FakeProvider:
        def __init__(self, info): self.info = info
        def health(self): return self.info

    panel._make_provider = lambda spec, base: FakeProvider(   # type: ignore
        healths[spec.role])
    return panel.preflight()


# --------------------------------------------------------------------------
# the three required tests
# --------------------------------------------------------------------------

def test_same_model_on_different_ports_is_detected():
    specs = [
        TeacherSpec(role="teacher_a", base_url="http://127.0.0.1:8080/v1"),
        TeacherSpec(role="teacher_b", base_url="http://127.0.0.1:8081/v1"),
    ]
    healths = {
        "teacher_a": {"reachable": True, "models": ["qwen2.5-32b-instruct"]},
        "teacher_b": {"reachable": True, "models": ["qwen2.5-32b-instruct"]},
    }
    report = preflight_rows(specs, healths)
    assert report["ready"] is False
    assert any("same model" in p and "different endpoints" in p
               for p in report["problems"]), report["problems"]
    assert any("agreeing with itself" in p for p in report["problems"])


def test_different_models_on_same_server_are_detected():
    specs = [
        TeacherSpec(role="teacher_a", base_url="http://127.0.0.1:8080/v1"),
        TeacherSpec(role="teacher_b", base_url="http://127.0.0.1:8080/v1"),
    ]
    healths = {
        "teacher_a": {"reachable": True, "models": ["granite-3.1-8b"]},
        "teacher_b": {"reachable": True, "models": ["qwen2.5-32b"]},
    }
    report = preflight_rows(specs, healths)
    assert report["ready"] is False
    assert any("same endpoint" in p for p in report["problems"])


def test_endpoint_identity_is_not_model_identity():
    spec = TeacherSpec(role="teacher_a", base_url="http://127.0.0.1:8080/v1")
    info = identity(spec, served_models=["granite-3.1-8b"])
    # three separate fields, as the order requires
    assert info["endpoint_identity"] == "http://127.0.0.1:8080/v1"
    assert info["model_identity"] == "served:granite-3.1-8b"
    assert "8080" not in info["model_identity"], \
        "the port leaked into the model identity"
    # moving the same model to another port changes the endpoint, not the model
    moved = TeacherSpec(role="teacher_b", base_url="http://127.0.0.1:8081/v1")
    other = identity(moved, served_models=["granite-3.1-8b"])
    assert other["endpoint_identity"] != info["endpoint_identity"]
    assert other["model_identity"] == info["model_identity"]


# --------------------------------------------------------------------------
# the identity ladder
# --------------------------------------------------------------------------

def test_a_model_file_digest_beats_everything():
    path = Path(tempfile.mkdtemp()) / "granite.gguf"
    path.write_bytes(b"gguf-magic" + b"w" * 4096)
    spec = TeacherSpec(role="teacher_a", model_path=str(path),
                       base_url="http://127.0.0.1:8080/v1")
    info = identity(spec, served_models=["whatever-the-server-says"])
    assert info["source"] == "model_file_digest"
    assert info["model_identity"].startswith("file:")
    assert info["model_digest"]
    # the same file on another port: same model identity
    other = identity(TeacherSpec(role="teacher_b", model_path=str(path),
                                 base_url="http://127.0.0.1:8081/v1"))
    assert other["model_identity"] == info["model_identity"]
    # a different file: different identity
    sibling = Path(path.parent) / "qwen.gguf"
    sibling.write_bytes(b"gguf-magic" + b"x" * 4096)
    third = identity(TeacherSpec(role="teacher_c", model_path=str(sibling)))
    assert third["model_identity"] != info["model_identity"]


def test_the_declaration_fallback_carries_a_warning():
    spec = TeacherSpec(role="teacher_a", base_url="http://127.0.0.1:8080/v1",
                       label="Granite local")
    # no file, no metadata, no canonical name: only the user's word is left
    info = identity(spec, declared=spec.label)
    assert info["source"] == "user_declaration"
    assert info["model_identity"] == "declared:Granite local"
    assert "nothing was verified" in info["warning"]

    named = identity(TeacherSpec(role="teacher_a", model_name="granite-3.1-8b"))
    assert named["source"] == "canonical_name"
    assert named["warning"] == ""


def test_the_preflight_row_carries_all_three_identities():
    specs = [
        TeacherSpec(role="teacher_a", base_url="http://127.0.0.1:8080/v1"),
        TeacherSpec(role="teacher_b", base_url="http://127.0.0.1:8081/v1"),
    ]
    healths = {
        "teacher_a": {"reachable": True, "models": ["granite-3.1-8b"]},
        "teacher_b": {"reachable": True, "models": ["qwen2.5-32b"]},
    }
    report = preflight_rows(specs, healths)
    assert report["ready"] is True, report["problems"]
    for row in report["members"]:
        assert row["endpoint_identity"]
        assert row["model_identity"]
        assert "model_digest" in row
        assert row["identity_source"]
