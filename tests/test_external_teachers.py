"""External teacher servers: reported, never assumed, stopped.

The defect these tests exist for: with ``panel.mode: external`` the suite does
not own the processes on ports 8080 and 8081.  ``stop_all()`` nonetheless
emitted "teachers released", training began with two 30B models still resident,
and the resource report recorded the opposite of the truth.

The rule now: only ``STOP_CONFIRMED`` -- an owned process stopped, or a
configured stop hook that ran *and* whose endpoint went dark -- counts as a
release.  Everything else is named for what it is.
"""

from __future__ import annotations

import http.server
import socket
import threading
from typing import Any, Dict, List

import pytest

from cooperative_distillation.panel.panel import (ResourceArbiter, TeacherPanel,
                                                  TeacherSpec)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class FakeServer:
    """Something listening on a port that the suite did not start."""

    def __init__(self) -> None:
        self.port = free_port()
        self._httpd = http.server.HTTPServer(
            ("127.0.0.1", self.port),
            http.server.BaseHTTPRequestHandler)
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def external_panel(*ports: int, hooks: Dict[str, str] = None) -> TeacherPanel:
    specs = []
    for index, port in enumerate(ports):
        role = "teacher_%s" % "ab"[index]
        specs.append(TeacherSpec(
            role=role, label=role, base_url="http://127.0.0.1:%d/v1" % port,
            port=port, stop_command=(hooks or {}).get(role, "")))
    return TeacherPanel(specs, mode="external")


# --------------------------------------------------------------------------

def test_stop_states_are_the_documented_ones():
    assert TeacherPanel.STOP_STATES == (
        "STOP_REQUESTED", "STOP_CONFIRMED", "STILL_RUNNING",
        "MANUAL_ACTION_REQUIRED", "NOTHING_TO_STOP")


def test_external_servers_are_not_claimed_released():
    server_a, server_b = FakeServer(), FakeServer()
    try:
        panel = external_panel(server_a.port, server_b.port)
        report = panel.stop_all()
        assert report["all_released"] is False
        assert sorted(report["not_released"]) == ["teacher_a", "teacher_b"]
        for role in ("teacher_a", "teacher_b"):
            member = report["members"][role]
            assert member["state"] == "MANUAL_ACTION_REQUIRED"
            assert "cannot stop it" in member["detail"]
            assert "VRAM" in member["detail"]
    finally:
        server_a.stop()
        server_b.stop()


def test_a_dead_external_endpoint_is_nothing_to_stop():
    port = free_port()                        # nothing listens here
    panel = external_panel(port)
    report = panel.stop_all()
    assert report["members"]["teacher_a"]["state"] == "NOTHING_TO_STOP"
    assert report["all_released"] is True


def test_a_stop_hook_only_counts_when_the_endpoint_goes_dark():
    server = FakeServer()
    try:
        # the hook runs successfully but stops nothing
        panel = external_panel(server.port, hooks={"teacher_a": "true"})
        report = panel.stop_all()
        member = report["members"]["teacher_a"]
        assert member["state"] == "STILL_RUNNING"
        assert member["ownership"] == "external_hooks"
        assert report["all_released"] is False
    finally:
        server.stop()

    # once the server is really gone, the same hook confirms
    panel = external_panel(server.port, hooks={"teacher_a": "true"})
    report = panel.stop_all()
    assert report["members"]["teacher_a"]["state"] == "STOP_CONFIRMED"
    assert report["all_released"] is True


def test_require_stopped_demands_manual_action():
    server = FakeServer()
    try:
        panel = external_panel(server.port)
        gate = panel.require_stopped()
        assert gate["ok"] is False
        assert gate["action_required"], "no action was named"
        assert "Bitte Lehrerserver stoppen." in gate["message"]
    finally:
        server.stop()
    assert external_panel(server.port).require_stopped()["ok"] is True


def test_the_arbiter_records_an_unconfirmed_release_as_unconfirmed():
    server = FakeServer()
    events: List[Dict[str, Any]] = []
    try:
        panel = external_panel(server.port)
        arbiter = ResourceArbiter(panel, on_event=events.append)
        with arbiter.phase_scope("train"):
            pass
        report = arbiter.summary()
        unconfirmed = report["unconfirmed_releases"]
        assert unconfirmed, "the resident teacher was reported as released"
        assert unconfirmed[0]["released"] == "panel"
        assert "teacher_a" in unconfirmed[0]["not_released"]
        kinds = [event.get("event") for event in events]
        assert "resource_release_unconfirmed" in kinds
        assert "never assumed" in report["note"]
    finally:
        server.stop()


def test_the_round_report_is_scoped_to_the_round():
    panel = external_panel(free_port())       # dead endpoint: clean releases
    arbiter = ResourceArbiter(panel)
    with arbiter.phase_scope("diagnose"):
        pass
    first_round = arbiter.summary(since=None)
    mark = arbiter.mark()
    with arbiter.phase_scope("train"):
        pass
    with arbiter.phase_scope("evaluate"):
        pass
    second_round = arbiter.summary(since=mark)
    assert second_round["scope"] == "round"
    phases = [row["phase"] for row in second_round["phases"]]
    assert phases == ["train", "evaluate"], \
        "the round report leaked earlier rounds: %s" % phases
    assert len(first_round["phases"]) == 1


def test_mock_mode_has_nothing_to_stop_and_says_so():
    specs = [TeacherSpec(role="teacher_a"), TeacherSpec(role="teacher_b")]
    panel = TeacherPanel(specs, mode="mock")
    report = panel.stop_all()
    assert report["all_released"] is True
    for member in report["members"].values():
        assert member["state"] == "NOTHING_TO_STOP"
