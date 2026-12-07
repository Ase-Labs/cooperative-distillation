"""Bridge to ``llama_autopilot.py`` -- reuse its GGUF reader and memory planner.

The autopilot already solves the hard part of running local GGUF teachers: it
reads the model header binarily (layer count, head dimensions, per-layer tensor
sizes, expert weights), measures GPUs, VRAM, RAM and physical cores, and then
*computes* a placement instead of guessing one.  Re-deriving that here would be
both wasteful and worse.

What is used from it: the pure functions only --
``read_model``, ``detect_hardware``, ``build_plan``, ``build_command``,
``find_llama_server``, ``probe_binary``.  The process supervisor is
deliberately not reused: the autopilot's ``ServerProcess`` is built around its
own single-server UI state, and this project needs several servers with
independent lifecycles and GPU pinning.  Keeping the coupling to pure
functions means the user can update their autopilot without breaking this.

If the autopilot cannot be found, :class:`Autopilot` degrades to a plain
``llama-server`` command line and says so, rather than failing the run.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["Autopilot", "AutopilotUnavailable", "ModelFootprint"]

_SEARCH_NAMES = ("llama_autopilot.py",)
_SEARCH_HINTS = (
    ".", "tools", "third_party", "..",
    "D:/Tools/llama-autopilot", "D:/llama-autopilot", "D:/Claude Projekte",
    "C:/Tools/llama-autopilot",
)


class AutopilotUnavailable(RuntimeError):
    pass


@dataclass
class ModelFootprint:
    """What one loaded teacher is expected to occupy."""

    model_path: str
    name: str
    arch: str
    quant: str
    size_mb: float
    n_layer: int
    n_ctx_train: int
    gpu_mb: float
    cpu_mb: float
    kv_gpu_mb: float
    context: int
    ngl: int
    mode: str
    warnings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    @property
    def gpu_total_mb(self) -> float:
        return self.gpu_mb + self.kv_gpu_mb

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model_path": self.model_path, "name": self.name, "arch": self.arch,
            "quant": self.quant, "size_mb": round(self.size_mb, 1),
            "n_layer": self.n_layer, "n_ctx_train": self.n_ctx_train,
            "gpu_mb": round(self.gpu_mb, 1), "kv_gpu_mb": round(self.kv_gpu_mb, 1),
            "gpu_total_mb": round(self.gpu_total_mb, 1),
            "cpu_mb": round(self.cpu_mb, 1), "context": self.context,
            "ngl": self.ngl, "mode": self.mode,
            "warnings": self.warnings, "reasons": self.reasons[:6],
        }


class Autopilot:
    """Thin, defensive wrapper around the autopilot module."""

    def __init__(self, module_path: Optional[str] = None) -> None:
        self.module_path: Optional[str] = None
        self.module: Optional[Any] = None
        self._caps: Optional[Dict[str, Any]] = None
        self._binary: Optional[str] = None
        self.load_error: str = ""
        path = module_path or self.discover()
        if path:
            try:
                self.module = self._import(path)
                self.module_path = path
            except Exception as exc:  # noqa: BLE001 - never fail the run on this
                self.load_error = "%s: %s" % (type(exc).__name__, exc)

    # ------------------------------------------------------------- discovery
    @staticmethod
    def discover() -> Optional[str]:
        env = os.environ.get("LLAMA_AUTOPILOT")
        if env and Path(env).is_file():
            return str(Path(env).resolve())
        here = Path(__file__).resolve()
        roots = [Path(h) for h in _SEARCH_HINTS]
        roots += [here.parents[i] for i in range(3, min(6, len(here.parents)))]
        for root in roots:
            for name in _SEARCH_NAMES:
                candidate = root / name
                try:
                    if candidate.is_file():
                        return str(candidate.resolve())
                except OSError:
                    continue
        return None

    @staticmethod
    def _import(path: str) -> Any:
        spec = importlib.util.spec_from_file_location("llama_autopilot_bridge", path)
        if spec is None or spec.loader is None:
            raise AutopilotUnavailable("cannot load %s" % path)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("llama_autopilot_bridge", module)
        spec.loader.exec_module(module)
        return module

    @property
    def available(self) -> bool:
        return self.module is not None

    def status(self) -> Dict[str, Any]:
        return {"available": self.available, "module_path": self.module_path,
                "error": self.load_error,
                "binary": self.binary(), "capabilities_probed": self._caps is not None}

    # ---------------------------------------------------------------- binary
    def binary(self) -> Optional[str]:
        if self._binary:
            return self._binary
        env = os.environ.get("LLAMA_SERVER")
        if env and Path(env).is_file():
            self._binary = env
            return self._binary
        if self.available:
            try:
                found = self.module.find_llama_server(time_budget=10.0)
                if found:
                    self._binary = str(found[0].get("path"))
                    return self._binary
            except Exception:  # noqa: BLE001
                pass
        for name in ("llama-server", "llama-server.exe", "server"):
            which = shutil.which(name)
            if which:
                self._binary = which
                return self._binary
        return None

    def capabilities(self) -> Dict[str, Any]:
        if self._caps is not None:
            return self._caps
        binary = self.binary()
        if self.available and binary:
            try:
                self._caps = dict(self.module.probe_binary(binary))
            except Exception as exc:  # noqa: BLE001
                self._caps = {"ok": False, "error": str(exc), "flags": []}
        else:
            self._caps = {"ok": False, "flags": [], "error": "no llama-server found"}
        return self._caps

    # -------------------------------------------------------------- hardware
    def hardware(self) -> Dict[str, Any]:
        if not self.available:
            return {"gpus": [], "ram_free_mb": 0, "physical_cores": os.cpu_count() or 4,
                    "backend": "unknown", "source": "unavailable"}
        hw = self.module.detect_hardware()
        out = hw.to_dict()
        out["source"] = "llama_autopilot"
        return out

    # ----------------------------------------------------------------- plans
    def plan(self, model_path: str, *, context: Optional[int] = None,
             device: str = "auto", profile: str = "sweetspot",
             reserve_extra_mb: float = 0.0) -> ModelFootprint:
        """Compute the placement for one GGUF, optionally pinned to a device."""
        if not self.available:
            raise AutopilotUnavailable(
                "llama_autopilot.py was not found. Set the environment variable "
                "LLAMA_AUTOPILOT to its path, or place it next to this project, "
                "or configure teachers with explicit command lines.")
        model = self.module.read_model_cached(Path(model_path)) \
            if hasattr(self.module, "read_model_cached") \
            else self.module.read_model(Path(model_path))
        hw = self.module.detect_hardware()
        overrides: Dict[str, Any] = {}
        if context:
            overrides["ctx"] = int(context)
        if device == "cpu":
            overrides["ngl"] = 0
        elif device.startswith("gpu:"):
            overrides["main_gpu"] = int(device.split(":", 1)[1] or 0)
        plan = self.module.build_plan(model, hw, profile=profile, overrides=overrides,
                                      reserve_extra_mb=reserve_extra_mb,
                                      caps=self.capabilities())
        return ModelFootprint(
            model_path=str(model.path),
            name=str(getattr(model, "name", "") or Path(model_path).stem),
            arch=str(getattr(model, "arch", "?")),
            quant=str(getattr(model, "quant", "?")),
            size_mb=float(getattr(model, "size_bytes", 0)) / (1024.0 * 1024.0),
            n_layer=int(getattr(model, "n_layer", 0)),
            n_ctx_train=int(getattr(model, "n_ctx_train", 0)),
            gpu_mb=float(getattr(plan, "weights_gpu_mb", 0.0)),
            cpu_mb=float(getattr(plan, "weights_cpu_mb", 0.0)),
            kv_gpu_mb=float(getattr(plan, "kv_gpu_mb", 0.0)),
            context=int(getattr(plan, "ctx", context or 4096)),
            ngl=int(getattr(plan, "ngl", 0)),
            mode=str(getattr(plan, "mode", "gpu")),
            warnings=list(getattr(plan, "warnings", []) or []),
            reasons=list(getattr(plan, "reasons", []) or []),
        )

    def command(self, model_path: str, port: int, *, context: Optional[int] = None,
                device: str = "auto", profile: str = "sweetspot",
                reserve_extra_mb: float = 0.0, host: str = "127.0.0.1",
                extra: str = "") -> List[str]:
        binary = self.binary()
        if not binary:
            raise AutopilotUnavailable(
                "no llama-server binary found. Set LLAMA_SERVER to its full path.")
        if not self.available:
            args = [binary, "-m", model_path, "--host", host, "--port", str(port),
                    "-c", str(context or 16384), "--parallel", "1"]
            if device == "cpu":
                args += ["-ngl", "0"]
            else:
                args += ["-ngl", "999"]
            return args
        model = self.module.read_model_cached(Path(model_path)) \
            if hasattr(self.module, "read_model_cached") \
            else self.module.read_model(Path(model_path))
        hw = self.module.detect_hardware()
        overrides: Dict[str, Any] = {"parallel": 1}
        if context:
            overrides["ctx"] = int(context)
        if device == "cpu":
            overrides["ngl"] = 0
        elif device.startswith("gpu:"):
            overrides["main_gpu"] = int(device.split(":", 1)[1] or 0)
        plan = self.module.build_plan(model, hw, profile=profile, overrides=overrides,
                                      reserve_extra_mb=reserve_extra_mb,
                                      caps=self.capabilities())
        return list(self.module.build_command(binary, model, plan, port,
                                              self.capabilities(), host=host,
                                              jinja=True, extra=extra))

    # ----------------------------------------------------------- co-residency
    def coresidency(self, specs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Can these teachers all stay loaded at once?

        Planned in load order with each model's GPU footprint fed forward as
        ``reserve_extra_mb``, which is exactly how the autopilot's own planner
        expresses "this much VRAM is already taken".  A 30B Q4 teacher and a 4B
        teacher usually fit together; two 30B teachers usually do not, and then
        the panel switches to sequential mode instead of thrashing.
        """
        if not self.available:
            return {"decidable": False, "concurrent": False,
                    "reason": "llama_autopilot.py unavailable, cannot measure VRAM",
                    "footprints": []}
        hw = self.hardware()
        gpu_free = sum(float(g.get("free_mb") or 0) for g in hw.get("gpus") or [])
        used = 0.0
        footprints: List[Dict[str, Any]] = []
        offloaded: List[str] = []
        for spec in specs:
            device = str(spec.get("device") or "auto")
            fp = self.plan(str(spec.get("model_path")), context=spec.get("context"),
                           device=device, reserve_extra_mb=used)
            if device != "cpu" and fp.mode != "cpu":
                used += fp.gpu_total_mb
            if fp.mode == "cpu" or fp.ngl == 0:
                offloaded.append(fp.name)
            footprints.append({"role": spec.get("role"), **fp.as_dict()})
        headroom = gpu_free - used
        concurrent = headroom > 512.0
        return {
            "decidable": True,
            "concurrent": bool(concurrent),
            "gpu_free_mb": round(gpu_free, 1),
            "planned_gpu_mb": round(used, 1),
            "headroom_mb": round(headroom, 1),
            "cpu_only_members": offloaded,
            "reason": ("all members fit into VRAM at once"
                       if concurrent else
                       "planned VRAM %.0f MB exceeds the free %.0f MB; the panel "
                       "will load members one at a time"
                       % (used, gpu_free)),
            "footprints": footprints,
        }
