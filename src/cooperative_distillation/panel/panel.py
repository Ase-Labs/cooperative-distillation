"""The teacher panel (Gremium): several local models, one GPU.

The plan assumes two teachers reachable on ports 8080 and 8081.  On a real
workstation that assumption breaks the moment one of them is a 30B Q4 model
occupying 17 GB: two of those do not co-reside, and the student still needs
VRAM to train in.  So the panel has three modes and picks one from measurement,
not from hope:

``concurrent``  every member stays loaded on its own port.  Chosen when the
                autopilot's memory planner says the footprints fit together.
``sequential``  one member at a time on a shared port.  Roles are served in
                an order that minimises swaps, and every swap is counted and
                reported, because swaps are the dominant cost in this mode.
``external``    the servers are already running (started by the autopilot UI or
                by the user's PowerShell scripts).  The panel only verifies
                identity and never starts or stops anything.

Two safeguards that matter:

* **Model identity is verified**, not assumed.  Pointing two teacher slots at
  one running server is an easy mistake that produces a "two teacher" result
  which is really one model talking to itself.  :meth:`TeacherPanel.preflight`
  refuses that configuration.
* **The GPU is arbitrated.**  :class:`ResourceArbiter` gives exactly one phase
  the GPU at a time; entering ``train`` stops the teacher servers first.  A
  LoRA run that dies of OOM at step 40 because a teacher is still resident is
  a wasted hour, every time.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from ..providers.base import Provider
from ..providers.openai_compatible import OpenAICompatibleProvider
from .autopilot import Autopilot, AutopilotUnavailable, ModelFootprint

__all__ = ["TeacherSpec", "ServerHandle", "TeacherPanel", "ResourceArbiter",
           "PanelError"]


class PanelError(RuntimeError):
    pass


@dataclass
class TeacherSpec:
    role: str                       # logical slot: teacher_a, teacher_b, ...
    label: str = ""
    model_path: str = ""            # GGUF path; empty means "already running"
    base_url: str = ""              # used in external mode
    port: int = 0
    device: str = "auto"            # auto | cpu | gpu:N
    context: int = 16384
    timeout_seconds: float = 900.0
    extra_args: str = ""
    api_key_env: str = ""
    model_name: str = "server"
    #: External hooks.  Only a stop that ran *and* was verified counts as a
    #: release; a configured command that fails is STILL_RUNNING, not success.
    start_command: str = ""
    stop_command: str = ""
    health_url: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "label": self.label or self.role,
                "model_path": self.model_path, "base_url": self.base_url,
                "port": self.port, "device": self.device, "context": self.context,
                "timeout_seconds": self.timeout_seconds,
                "start_command": self.start_command,
                "stop_command": self.stop_command, "health_url": self.health_url}


# --------------------------------------------------------------------------
# process supervision
# --------------------------------------------------------------------------

_UNKNOWN_FLAG_HINTS = ("unrecognized", "unknown argument", "invalid argument",
                       "error while handling argument")


@dataclass
class ServerHandle:
    """One llama-server process, started with a computed command line."""

    spec: TeacherSpec
    args: List[str]
    env: Dict[str, str]
    process: Optional[subprocess.Popen] = None
    log: List[str] = field(default_factory=list)
    started_at: float = 0.0
    repairs: List[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return "http://127.0.0.1:%d/v1" % self.spec.port

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    # ---------------------------------------------------------------- start
    def start(self, *, ready_timeout: float = 900.0, max_attempts: int = 3) -> None:
        args = list(self.args)
        for attempt in range(1, max_attempts + 1):
            self.process = subprocess.Popen(
                args, env={**os.environ, **self.env},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, bufsize=1,
                shell=False)
            self.started_at = time.monotonic()
            failure = self._await_ready(ready_timeout)
            if failure is None:
                self.args = args
                return
            self.stop()
            repaired = self._repair(args, failure)
            if repaired is None:
                raise PanelError("llama-server for %s failed to start: %s"
                                 % (self.spec.role, failure[:400]))
            self.repairs.append("attempt %d: %s" % (attempt, repaired[0]))
            args = repaired[1]
        raise PanelError("llama-server for %s did not become ready after %d attempts"
                         % (self.spec.role, max_attempts))

    def _await_ready(self, timeout: float) -> Optional[str]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.is_running():
                self._drain()
                return "\n".join(self.log[-25:]) or "process exited"
            if _health_ok(self.spec.port):
                self._drain()
                return None
            time.sleep(1.0)
        self._drain()
        return "timeout after %.0f s waiting for /health" % timeout

    def _drain(self) -> None:
        if self.process is None or self.process.stdout is None:
            return
        try:
            while True:
                line = self.process.stdout.readline()
                if not line:
                    break
                self.log.append(line.rstrip())
                if len(self.log) > 4000:
                    del self.log[:2000]
        except (ValueError, OSError):
            pass

    @staticmethod
    def _repair(args: List[str], failure: str) -> Optional[tuple]:
        lowered = failure.lower()
        if any(hint in lowered for hint in _UNKNOWN_FLAG_HINTS):
            for token in args:
                if token.startswith("--") and token.strip("-").lower() in lowered:
                    trimmed = [a for a in args if a != token]
                    return ("removed unsupported flag %s" % token, trimmed)
        if "--jinja" in args and ("template" in lowered or "jinja" in lowered):
            return ("retried without --jinja", [a for a in args if a != "--jinja"])
        if "out of memory" in lowered or "cudamalloc" in lowered:
            if "-ngl" in args:
                idx = args.index("-ngl")
                if idx + 1 < len(args):
                    try:
                        current = int(args[idx + 1])
                    except ValueError:
                        current = 999
                    reduced = max(0, int(current * 0.6) if current < 900 else 20)
                    trimmed = list(args)
                    trimmed[idx + 1] = str(reduced)
                    return ("out of memory: reduced -ngl to %d" % reduced, trimmed)
        return None

    # ----------------------------------------------------------------- stop
    def stop(self, *, grace: float = 20.0) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                self.process.terminate()
                self.process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self.process.kill()
                with contextlib.suppress(Exception):
                    self.process.wait(timeout=10.0)
            except Exception:  # noqa: BLE001
                pass
        self._drain()
        self.process = None

    def as_dict(self) -> Dict[str, Any]:
        return {"role": self.spec.role, "port": self.spec.port,
                "running": self.is_running(), "repairs": self.repairs,
                "command": " ".join(self.args[:6]) + (" ..." if len(self.args) > 6 else ""),
                "log_tail": self.log[-8:]}


def _health_ok(port: int, host: str = "127.0.0.1", timeout: float = 3.0) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen("http://%s:%d%s" % (host, port, path),
                                        timeout=timeout) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError):
            continue
    return False


# --------------------------------------------------------------------------
# the panel
# --------------------------------------------------------------------------

class TeacherPanel:
    def __init__(
        self,
        specs: Sequence[TeacherSpec],
        *,
        mode: str = "auto",             # auto | concurrent | sequential | external
        autopilot: Optional[Autopilot] = None,
        shared_port: Optional[int] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        provider_factory: Optional[Callable[..., Provider]] = None,
        guard: Optional[Any] = None,
        ready_timeout: float = 900.0,
    ) -> None:
        if not specs:
            raise PanelError("a panel needs at least one member")
        self.specs = list(specs)
        self.requested_mode = mode
        self.mode = mode
        self.autopilot = autopilot if autopilot is not None else Autopilot()
        self.shared_port = shared_port or (self.specs[0].port or 8080)
        self.on_event = on_event or (lambda payload: None)
        self.provider_factory = provider_factory
        self.guard = guard
        self.ready_timeout = float(ready_timeout)
        self.handles: Dict[str, ServerHandle] = {}
        self.providers: Dict[str, Provider] = {}
        self.loaded: List[str] = []
        self.swaps = 0
        self.coresidency: Dict[str, Any] = {}
        self.identity: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ setup
    def _emit(self, kind: str, **payload: Any) -> None:
        self.on_event({"event": kind, "panel_mode": self.mode, **payload})

    def _make_provider(self, spec: TeacherSpec, base_url: str) -> Provider:
        if self.provider_factory is not None:
            return self.provider_factory(spec=spec, base_url=base_url)
        return OpenAICompatibleProvider(
            base_url=base_url, model=spec.model_name, name=spec.role,
            timeout_seconds=spec.timeout_seconds, api_key_env=spec.api_key_env,
            guard=self.guard)

    def decide_mode(self) -> Dict[str, Any]:
        """Choose ``concurrent`` or ``sequential`` from measured footprints."""
        if self.requested_mode != "auto":
            self.mode = self.requested_mode
            return {"mode": self.mode, "reason": "explicitly configured",
                    "decidable": True}
        if all(not s.model_path for s in self.specs):
            self.mode = "external"
            return {"mode": "external", "decidable": True,
                    "reason": "no model paths configured; assuming running servers"}
        # Only members we start ourselves occupy VRAM.  An external server
        # (base_url, empty model_path) must not enter the footprint plan:
        # Path("") is ".", and planning a directory as a GGUF crashed the
        # whole preflight with a PermissionError.
        local = [s for s in self.specs if s.model_path]
        external = [s for s in self.specs if not s.model_path]
        report = self.autopilot.coresidency(
            [{"role": s.role, "model_path": s.model_path, "device": s.device,
              "context": s.context} for s in local])
        report["external_members"] = [s.role for s in external]
        if external:
            report["external_note"] = (
                "%d member(s) run externally and occupy no planned VRAM: %s"
                % (len(external), ", ".join(s.role for s in external)))
        self.coresidency = report
        if not report.get("decidable"):
            self.mode = "sequential"
            report["mode"] = "sequential"
            report["reason"] = (str(report.get("reason", "")) +
                                "; defaulting to sequential, which is always safe")
            return report
        self.mode = "concurrent" if report.get("concurrent") else "sequential"
        report["mode"] = self.mode
        return report

    # --------------------------------------------------------------- preflight
    @staticmethod
    def member_identity(spec: "TeacherSpec", *, served_models: Sequence[str] = (),
                        declared: str = "") -> Dict[str, Any]:
        """Who this member *is*, independent of where it answers.

        The port is an address, not an identity: the same GGUF served on 8080
        and 8081 is one model twice, and a panel of two such slots is one model
        talking to itself.  Identity sources in descending reliability:

        1. the model file's own digest, when a path is known;
        2. the model list the server reports;
        3. the canonical model name plus file metadata;
        4. an explicit user declaration -- accepted, with a warning attached.
        """
        endpoint = spec.base_url or "http://127.0.0.1:%d/v1" % (spec.port or 0)
        out: Dict[str, Any] = {"endpoint_identity": endpoint,
                               "model_identity": "", "model_digest": "",
                               "source": "", "warning": ""}
        path = Path(spec.model_path) if spec.model_path else None
        if path is not None and path.is_file():
            hasher = hashlib.sha256()
            size = path.stat().st_size
            hasher.update(str(size).encode("utf-8"))
            with path.open("rb") as handle:
                hasher.update(handle.read(1 << 20))
                if size > (1 << 20):
                    handle.seek(max(0, size - (1 << 20)))
                    hasher.update(handle.read(1 << 20))
            out["model_digest"] = hasher.hexdigest()
            out["model_identity"] = "file:%s" % out["model_digest"][:24]
            out["source"] = "model_file_digest"
            return out
        real = [m for m in served_models
                if str(m).strip() and str(m).strip().lower() != "server"]
        if real:
            out["model_identity"] = "served:%s" % ",".join(sorted(map(str, real)))
            out["source"] = "server_metadata"
            return out
        name = (spec.model_name or "").strip()
        if name and name.lower() != "server":
            out["model_identity"] = "named:%s" % name
            out["source"] = "canonical_name"
            return out
        if declared:
            out["model_identity"] = "declared:%s" % declared
            out["source"] = "user_declaration"
            out["warning"] = ("identity rests on the user's declaration only; "
                              "nothing was verified")
            return out
        out["model_identity"] = "unknown"
        out["source"] = "none"
        out["warning"] = ("no verifiable model identity: no file, no server "
                          "metadata, no canonical name")
        return out

    def preflight(self) -> Dict[str, Any]:
        """Check reachability and, crucially, that the members are distinct."""
        decision = self.decide_mode()
        rows: List[Dict[str, Any]] = []
        served: Dict[str, str] = {}
        problems: List[str] = []
        model_seen: Dict[str, str] = {}
        endpoint_seen: Dict[str, str] = {}
        for spec in self.specs:
            base = spec.base_url or "http://127.0.0.1:%d/v1" % (spec.port or self.shared_port)
            provider = self._make_provider(spec, base)
            info = provider.health()
            models = info.get("models") or []
            identity = self.member_identity(spec, served_models=models,
                                            declared=spec.label)
            rows.append({"role": spec.role, "base_url": base,
                         "reachable": bool(info.get("reachable")),
                         "models": models, "error": info.get("error", ""),
                         "endpoint_identity": identity["endpoint_identity"],
                         "model_identity": identity["model_identity"],
                         "model_digest": identity["model_digest"],
                         "identity_source": identity["source"],
                         "identity_warning": identity["warning"]})
            if self.mode == "sequential" or not info.get("reachable"):
                continue
            # two slots on one endpoint: one server answering twice
            if base in endpoint_seen:
                problems.append(
                    "%s and %s point at the same endpoint (%s). Two panel slots "
                    "on one server is not a two-teacher experiment."
                    % (endpoint_seen[base], spec.role, base))
            endpoint_seen[base] = spec.role
            # the same model behind two ports: two instances, one perspective.
            # The address is deliberately NOT part of this comparison.
            model_id = identity["model_identity"]
            if model_id and model_id != "unknown":
                if model_id in model_seen:
                    problems.append(
                        "%s and %s serve the same model (%s) on different "
                        "endpoints. Two instances of one model are not two "
                        "teacher perspectives; the critique would be the model "
                        "agreeing with itself." % (model_seen[model_id],
                                                   spec.role, model_id))
                model_seen[model_id] = spec.role
            elif identity["warning"]:
                problems.append("%s: %s" % (spec.role, identity["warning"]))
        if self.mode == "external":
            unreachable = [r["role"] for r in rows if not r["reachable"]]
            if unreachable:
                problems.append("external mode but these members are unreachable: %s"
                                % ", ".join(unreachable))
        out = {"mode": self.mode, "decision": decision, "members": rows,
               "problems": problems, "ready": not problems,
               "autopilot": self.autopilot.status()}
        self._emit("preflight", **out)
        return out

    # ------------------------------------------------------------------ loading
    def _spec(self, role: str) -> TeacherSpec:
        for spec in self.specs:
            if spec.role == role:
                return spec
        raise PanelError("unknown panel member %r" % role)

    def _port_for(self, spec: TeacherSpec) -> int:
        if self.mode == "sequential":
            return self.shared_port
        return spec.port or self.shared_port

    def ensure_loaded(self, role: str) -> Provider:
        """Make ``role`` serviceable, swapping members out if necessary."""
        spec = self._spec(role)
        if self.mode == "mock":
            # An offline stand-in, so the *real* command path -- run, approve,
            # resume -- can be exercised end to end without two 30B servers.
            # Everything it produces carries evidence_class SIMULATION.
            from ..providers.mock import MockTeacherProvider
            provider = self.providers.get(role) or MockTeacherProvider(
                name=role, model="mock-%s" % role,
                plant_defects=role.endswith("_a"))
            self.providers[role] = provider
            return provider
        if self.mode == "external" or not spec.model_path:
            base = spec.base_url or "http://127.0.0.1:%d/v1" % (spec.port or self.shared_port)
            provider = self.providers.get(role) or self._make_provider(spec, base)
            self.providers[role] = provider
            return provider

        port = self._port_for(spec)
        if self.mode == "sequential":
            for other in list(self.loaded):
                if other != role:
                    self._unload(other)
                    self.swaps += 1
        if role in self.loaded and self.handles[role].is_running():
            return self.providers[role]

        if _health_ok(port):
            # a server is already listening; adopt it rather than fighting for the port
            base = "http://127.0.0.1:%d/v1" % port
            provider = self._make_provider(spec, base)
            self.providers[role] = provider
            self.loaded.append(role)
            self._emit("adopted_existing_server", role=role, port=port)
            return provider

        env: Dict[str, str] = {}
        if spec.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        elif spec.device.startswith("gpu:"):
            env["CUDA_VISIBLE_DEVICES"] = spec.device.split(":", 1)[1]
        reserve = 0.0
        if self.mode == "concurrent":
            reserve = sum(
                float(f.get("gpu_total_mb") or 0.0)
                for f in (self.coresidency.get("footprints") or [])
                if f.get("role") in self.loaded)
        args = self.autopilot.command(spec.model_path, port, context=spec.context,
                                      device=spec.device,
                                      reserve_extra_mb=reserve,
                                      extra=spec.extra_args)
        handle = ServerHandle(spec=spec, args=args, env=env)
        self._emit("starting_server", role=role, port=port, command=args)
        handle.start(ready_timeout=self.ready_timeout)
        self.handles[role] = handle
        provider = self._make_provider(spec, handle.base_url)
        if isinstance(provider, OpenAICompatibleProvider):
            provider.resolve_model()
            self.identity[role] = provider.identity()
        self.providers[role] = provider
        self.loaded.append(role)
        self._emit("server_ready", role=role, port=port,
                   repairs=handle.repairs, model=getattr(provider, "model", ""))
        return provider

    def _unload(self, role: str) -> None:
        handle = self.handles.get(role)
        if handle is not None:
            handle.stop()
            self._emit("server_stopped", role=role, port=handle.spec.port)
        if role in self.loaded:
            self.loaded.remove(role)

    @contextlib.contextmanager
    def member(self, role: str):
        """Context manager yielding a ready provider for ``role``."""
        provider = self.ensure_loaded(role)
        try:
            yield provider
        finally:
            pass  # unloading is driven by the schedule, not by scope exit

    #: What a stop attempt can end in.  ``teachers released`` is not one of
    #: them: it is a conclusion, and it has to be earned per member.
    STOP_STATES = ("STOP_REQUESTED", "STOP_CONFIRMED", "STILL_RUNNING",
                   "MANUAL_ACTION_REQUIRED", "NOTHING_TO_STOP")

    def stop_all(self) -> Dict[str, Any]:
        """Release the panel's memory -- or say plainly that it could not.

        v0.1.1 emitted "teachers released" whichever mode it was in.  In
        ``external`` mode the suite never owned those processes: the servers on
        8080 and 8081 were started by a person, they keep their weights in VRAM,
        and calling ``stop_all`` changed nothing at all.  Training then began
        with two large models still resident, and the resource report said the
        opposite.

        The return value is per member, and only ``STOP_CONFIRMED`` means the
        port is free.
        """
        members: Dict[str, Dict[str, Any]] = {}
        for spec in self.specs:
            members[spec.role] = self._stop_member(spec)
        confirmed = [r for r, m in members.items()
                     if m["state"] in ("STOP_CONFIRMED", "NOTHING_TO_STOP")]
        blocked = [r for r, m in members.items()
                   if m["state"] in ("STILL_RUNNING", "MANUAL_ACTION_REQUIRED")]
        report = {"members": members, "released": sorted(confirmed),
                  "not_released": sorted(blocked),
                  "all_released": not blocked,
                  "mode": self.mode}
        self._emit("panel_stop", **report)
        return report

    def _stop_member(self, spec: "TeacherSpec") -> Dict[str, Any]:
        role = spec.role
        if self.mode == "mock":
            return {"state": "NOTHING_TO_STOP", "role": role,
                    "detail": "mock provider: nothing is resident"}

        if role in self.loaded and role in self.handles:
            # managed: the suite started this process and holds its handle
            self._emit("teacher_stop", role=role, state="STOP_REQUESTED")
            self._unload(role)
            still = self._reachable(spec)
            state = "STILL_RUNNING" if still else "STOP_CONFIRMED"
            self._emit("teacher_stop", role=role, state=state)
            return {"state": state, "role": role, "ownership": "managed",
                    "detail": ("the process was stopped and the endpoint no longer "
                               "answers" if state == "STOP_CONFIRMED" else
                               "the process was stopped but the endpoint still "
                               "answers; something else is serving that port")}

        if spec.stop_command:
            # external with hooks: an explicit command, and then a check
            self._emit("teacher_stop", role=role, state="STOP_REQUESTED")
            ran = self._run_hook(spec.stop_command)
            still = self._reachable(spec)
            state = "STILL_RUNNING" if still else "STOP_CONFIRMED"
            self._emit("teacher_stop", role=role, state=state)
            return {"state": state, "role": role, "ownership": "external_hooks",
                    "command": spec.stop_command, "returncode": ran.get("returncode"),
                    "detail": ran.get("detail", "")}

        if not self._reachable(spec):
            return {"state": "NOTHING_TO_STOP", "role": role,
                    "ownership": "external_manual",
                    "detail": "the endpoint does not answer; nothing is resident"}

        return {"state": "MANUAL_ACTION_REQUIRED", "role": role,
                "ownership": "external_manual",
                "endpoint": spec.base_url or "port %s" % (spec.port or
                                                          self.shared_port),
                "detail": ("this server was started outside the suite, so the suite "
                           "cannot stop it. Its weights are still in VRAM. Stop it "
                           "and free port %s, or configure stop_command for this "
                           "member." % (spec.port or self.shared_port))}

    def _reachable(self, spec: "TeacherSpec") -> bool:
        """Does anything still answer on this member's endpoint?"""
        import socket
        host, port = "127.0.0.1", int(spec.port or self.shared_port)
        base = spec.base_url or ""
        if base.startswith("http"):
            try:
                from urllib.parse import urlparse
                parsed = urlparse(base)
                host = parsed.hostname or host
                port = int(parsed.port or port)
            except (ValueError, TypeError):      # pragma: no cover - defensive
                pass
        try:
            with socket.create_connection((host, port), timeout=1.5):
                return True
        except OSError:
            return False

    def _run_hook(self, command: str) -> Dict[str, Any]:
        import subprocess
        try:
            proc = subprocess.run(command, shell=True, capture_output=True,
                                  text=True, timeout=120)
            return {"returncode": proc.returncode,
                    "detail": (proc.stderr or proc.stdout or "")[:400]}
        except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
            return {"returncode": -1, "detail": "%s: %s" % (type(exc).__name__, exc)}

    def require_stopped(self, *, interactive: bool = False) -> Dict[str, Any]:
        """Insist that every member is actually down before training starts.

        In ``external_manual`` mode this is where a real run has to wait for a
        person.  Returning "please stop them" and continuing anyway would be the
        same lie in a politer form.
        """
        report = self.stop_all()
        if report["all_released"]:
            return {**report, "ok": True, "action_required": []}
        actions = [
            "stop %s (%s) and free the port" % (role, info.get("endpoint", ""))
            for role, info in sorted(report["members"].items())
            if info["state"] in ("MANUAL_ACTION_REQUIRED", "STILL_RUNNING")]
        return {**report, "ok": False, "action_required": actions,
                "message": ("Bitte Lehrerserver stoppen.\n" + "\n".join(actions))}

    # ------------------------------------------------------------- scheduling
    @staticmethod
    def swap_plan(sequence: Sequence[str]) -> Dict[str, Any]:
        """Count the loads a role sequence costs in sequential mode.

        The protocol's design -> critique -> revise order costs three loads per
        round because the designer has to come back.  That is inherent, and the
        number belongs in the round report next to the wall-clock so the cost of
        the cooperative design is visible rather than mysterious.
        """
        loads = 0
        current: Optional[str] = None
        for role in sequence:
            if role != current:
                loads += 1
                current = role
        return {"sequence": list(sequence), "loads": loads,
                "unavoidable_minimum": len(set(sequence)),
                "note": ("each load of a 30B Q4 model costs roughly the time to read "
                         "17 GB from disk; batching all work for one role together is "
                         "the only lever")}

    def summary(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "members": [s.as_dict() for s in self.specs],
            "loaded": list(self.loaded),
            "swaps": self.swaps,
            "coresidency": self.coresidency,
            "identity": self.identity,
            "handles": [h.as_dict() for h in self.handles.values()],
            "autopilot": self.autopilot.status(),
        }


# --------------------------------------------------------------------------
# GPU arbitration
# --------------------------------------------------------------------------

class ResourceArbiter:
    """Serialises the four accelerator-hungry phases of a round.

    ``diagnose`` and ``evaluate`` need the student; ``teach`` needs the panel;
    ``train`` needs the whole device.  Entering a phase releases whatever the
    previous one held.  Without this the only symptom is an out-of-memory error
    in the middle of the most expensive step -- and in v0.1.0 the class existed
    but was never instantiated, so the release never happened.

    What is released, and why each one matters on a single GPU:

    ``train``     the student model *and* every teacher server.  A resident
                  0.5B student is small; a resident 30B teacher is not, and the
                  trainer needs to load its own copy of the base weights plus
                  optimiser state.
    ``teach``     the student.  The panel is about to load a large model.
    ``diagnose``  the teachers, and the trainer's leftover model -- the trainer
                  keeps its base model alive after ``train`` returns unless it is
                  told otherwise.
    ``evaluate``  the same, so the fresh adapter is measured with the GPU to
                  itself.
    """

    PHASES = ("idle", "diagnose", "teach", "train", "evaluate")

    #: phase -> what must be released before entering it
    RELEASES: Dict[str, Tuple[str, ...]] = {
        "diagnose": ("panel", "trainer"),
        "teach": ("student", "trainer"),
        "train": ("student", "panel"),
        "evaluate": ("trainer", "panel"),
    }

    def __init__(self, panel: Optional[TeacherPanel] = None,
                 *, student_release: Optional[Callable[[], None]] = None,
                 trainer_release: Optional[Callable[[], None]] = None,
                 on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
                 free_gpu_for_training: bool = True,
                 enabled: bool = True) -> None:
        self.panel = panel
        self.student_release = student_release
        self.trainer_release = trainer_release
        self.on_event = on_event or (lambda payload: None)
        self.free_gpu_for_training = free_gpu_for_training
        self.enabled = bool(enabled)
        self.phase = "idle"
        self.history: List[Dict[str, Any]] = []
        self.releases: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ release
    def _release(self, what: str, phase: str) -> bool:
        performed = False
        confirmed = True
        detail: Dict[str, Any] = {}
        if what == "student" and self.student_release is not None:
            self.student_release()
            performed = True
        elif what == "panel" and self.panel is not None:
            report = self.panel.stop_all()
            performed = True
            # stop_all no longer *asserts* a release; it reports one.  In
            # external mode without hooks the servers keep running, and this
            # record must say so instead of "teachers released".
            if isinstance(report, dict):
                confirmed = bool(report.get("all_released", True))
                detail = {"not_released": report.get("not_released", []),
                          "members": {role: info.get("state")
                                      for role, info in
                                      (report.get("members") or {}).items()}}
        elif what == "trainer" and self.trainer_release is not None:
            self.trainer_release()
            performed = True
        if performed:
            entry = {"phase": phase, "released": what, "confirmed": confirmed}
            if detail:
                entry.update(detail)
            self.releases.append(entry)
            self.on_event({"event": ("resource_released" if confirmed
                                     else "resource_release_unconfirmed"),
                           "resource": what, "for_phase": phase, **detail})
        return performed

    @contextlib.contextmanager
    def phase_scope(self, phase: str):
        if phase not in self.PHASES:
            raise ValueError("unknown phase %r" % phase)
        previous = self.phase
        started = time.monotonic()
        released: List[str] = []
        if self.enabled:
            for what in self.RELEASES.get(phase, ()):
                if what == "panel" and phase == "train" and not self.free_gpu_for_training:
                    continue
                if self._release(what, phase):
                    released.append(what)
        self.phase = phase
        self.on_event({"event": "phase_enter", "phase": phase, "previous": previous,
                       "released": released})
        try:
            yield self
        finally:
            elapsed = time.monotonic() - started
            self.history.append({"phase": phase, "seconds": round(elapsed, 2),
                                 "released": released})
            self.phase = "idle"
            self.on_event({"event": "phase_exit", "phase": phase,
                           "seconds": round(elapsed, 2)})

    def mark(self) -> Dict[str, int]:
        """Where the logs stand now, so a caller can scope a report to a round."""
        return {"history": len(self.history), "releases": len(self.releases)}

    def summary(self, *, since: Optional[Mapping[str, int]] = None
                ) -> Dict[str, Any]:
        """The accounting -- whole-run by default, or one round via ``since``.

        v0.1.1 wrote the *cumulative* log into every round's
        ``11_resources.json``, so round 3's report contained round 1's releases.
        A per-round report starts from the mark taken when the round began.
        """
        start_history = int((since or {}).get("history", 0))
        start_releases = int((since or {}).get("releases", 0))
        history = self.history[start_history:]
        releases = self.releases[start_releases:]
        totals: Dict[str, float] = {}
        for row in history:
            totals[row["phase"]] = totals.get(row["phase"], 0.0) + float(row["seconds"])
        unconfirmed = [row for row in releases if not row.get("confirmed", True)]
        return {
            "enabled": self.enabled,
            "scope": "round" if since else "run",
            "phases": history,
            "totals": {k: round(v, 2) for k, v in totals.items()},
            "releases": releases,
            "unconfirmed_releases": unconfirmed,
            "release_policy": {k: list(v) for k, v in self.RELEASES.items()},
            "note": ("one phase holds the accelerator at a time; entering a phase "
                     "releases what the previous one held. A release with "
                     "confirmed=false means the resource is still resident -- "
                     "external teacher servers are reported, never assumed, "
                     "stopped."),
        }
