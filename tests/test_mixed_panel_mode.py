"""Mixed panels: external members must stay out of the VRAM plan.

Regression guard: in ``auto`` mode ``decide_mode`` handed *every* spec to the
co-residency planner, including external members with an empty ``model_path``.
``Path("")`` is ``"."``, and planning the current directory as a GGUF made
``doctor`` fail with ``PermissionError: '.'`` instead of producing a
preflight report.  Only members this process starts itself occupy VRAM.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from cooperative_distillation.panel.panel import TeacherPanel, TeacherSpec


class RecordingAutopilot:
    """Stands in for the llama_autopilot bridge and remembers what it saw."""

    def __init__(self) -> None:
        self.planned: List[str] = []

    def coresidency(self, specs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        self.planned = [str(s.get("model_path")) for s in specs]
        return {"decidable": False, "concurrent": False,
                "reason": "stub: cannot measure", "footprints": []}

    def status(self) -> Dict[str, Any]:
        return {"available": False}


def _mixed_panel(autopilot: RecordingAutopilot) -> TeacherPanel:
    specs = [
        TeacherSpec(role="teacher_a", label="Local GGUF",
                    model_path="C:/models/a.gguf", port=8081),
        TeacherSpec(role="teacher_b", label="External server",
                    model_path="", base_url="http://127.0.0.1:8082/v1",
                    port=8082),
    ]
    return TeacherPanel(specs, mode="auto", autopilot=autopilot)


def test_external_members_stay_out_of_the_vram_plan():
    autopilot = RecordingAutopilot()
    decision = _mixed_panel(autopilot).decide_mode()
    # only the local GGUF was planned -- never the empty external path
    assert autopilot.planned == ["C:/models/a.gguf"]
    assert "" not in autopilot.planned


def test_external_members_are_reported_separately():
    decision = _mixed_panel(RecordingAutopilot()).decide_mode()
    assert decision["external_members"] == ["teacher_b"]
    assert "teacher_b" in decision["external_note"]
    # and the mode decision still happens on the local member alone
    assert decision["mode"] in ("sequential", "concurrent")


def test_a_fully_external_panel_never_touches_the_planner():
    autopilot = RecordingAutopilot()
    specs = [TeacherSpec(role="teacher_a", model_path="",
                         base_url="http://127.0.0.1:8080/v1", port=8080),
             TeacherSpec(role="teacher_b", model_path="",
                         base_url="http://127.0.0.1:8081/v1", port=8081)]
    decision = TeacherPanel(specs, mode="auto", autopilot=autopilot).decide_mode()
    assert decision["mode"] == "external"
    assert autopilot.planned == []
