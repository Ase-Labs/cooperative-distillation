#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llama-autopilot – Ein Modell wählen, Port wählen, fertig.

Startet llama.cpp (llama-server) mit automatisch berechneten Einstellungen.
Es wird nichts geraten: die GGUF-Datei wird direkt gelesen (Layer, Head-Dims,
Tensorgrößen), die Hardware wird gemessen, daraus wird der Speicherplan
berechnet.

Voraussetzungen: Python 3.9+. Keine externen Pakete.
Start:  python llama_autopilot.py
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import deque
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

APP_NAME = "llama-autopilot"
APP_VERSION = "1.0.0"

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

MB = 1024 * 1024
GB = 1024 * 1024 * 1024

# Windows: Unterprozesse ohne aufpoppendes Konsolenfenster starten.
_CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0
_CREATE_NEW_PROCESS_GROUP = 0x00000200 if IS_WIN else 0


def log_debug(msg: str) -> None:
    if os.environ.get("AUTOPILOT_DEBUG"):
        sys.stderr.write("[debug] %s\n" % msg)


def run_cmd(args: List[str], timeout: float = 12.0) -> Tuple[int, str]:
    """Kommando ausführen, stdout+stderr zurückgeben. Wirft nie."""
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            creationflags=_CREATE_NO_WINDOW,
        )
        return proc.returncode, proc.stdout.decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        log_debug("run_cmd %s -> %s" % (args[:2], exc))
        return -1, ""


# ---------------------------------------------------------------------------
# Konfiguration (persistent)
# ---------------------------------------------------------------------------

def config_dir() -> Path:
    if IS_WIN:
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    elif IS_MAC:
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


DEFAULT_CONFIG: Dict[str, Any] = {
    "llama_server_path": "",
    "model_dirs": [],
    "last_model": "",
    "port": 8080,
    "profile": "sweetspot",
    "expose_lan": False,
    "jinja": True,
    "extra_args": "",
    "reserve_override_mb": 0,
    "manual": {},          # {"ngl": int, "ctx": int, ...} -> nur wenn gesetzt
    "gguf_cache": {},      # key -> geparste Metadaten
}


class Config:
    def __init__(self) -> None:
        self.path = config_dir() / "config.json"
        self.data: Dict[str, Any] = dict(DEFAULT_CONFIG)
        self._lock = threading.Lock()
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = dict(DEFAULT_CONFIG)
                merged.update(raw)
                self.data = merged
        except FileNotFoundError:
            pass
        except Exception as exc:  # noqa: BLE001
            log_debug("config load failed: %s" % exc)

    def save(self) -> None:
        with self._lock:
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
                tmp.replace(self.path)
            except Exception as exc:  # noqa: BLE001
                log_debug("config save failed: %s" % exc)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


CONFIG = Config()


# ---------------------------------------------------------------------------
# GGUF-Reader
# ---------------------------------------------------------------------------
# Format: "GGUF" | version u32 | tensor_count u64 | kv_count u64
#         dann KV-Paare, dann Tensor-Infos, dann (aligned) Tensordaten.

GGUF_MAGIC = b"GGUF"

_T_UINT8, _T_INT8, _T_UINT16, _T_INT16, _T_UINT32, _T_INT32 = 0, 1, 2, 3, 4, 5
_T_FLOAT32, _T_BOOL, _T_STRING, _T_ARRAY = 6, 7, 8, 9
_T_UINT64, _T_INT64, _T_FLOAT64 = 10, 11, 12

_SCALAR_FMT = {
    _T_UINT8: ("<B", 1), _T_INT8: ("<b", 1),
    _T_UINT16: ("<H", 2), _T_INT16: ("<h", 2),
    _T_UINT32: ("<I", 4), _T_INT32: ("<i", 4),
    _T_FLOAT32: ("<f", 4), _T_BOOL: ("<B", 1),
    _T_UINT64: ("<Q", 8), _T_INT64: ("<q", 8),
    _T_FLOAT64: ("<d", 8),
}

# ggml-Typ -> (Name, Blockgröße, Bytes pro Block). Nur für die Anzeige der
# Quantisierung; die Größenberechnung nutzt die Tensor-Offsets.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}


class GGUFError(Exception):
    pass


class _Reader:
    """Kleiner Cursor über einen gepufferten Datei-Handle."""

    def __init__(self, fh, version: int = 3) -> None:
        self.fh = fh
        self.version = version

    def raw(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise GGUFError("Datei endet vorzeitig")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.raw(4))[0]

    def count(self) -> int:
        # GGUF v1 nutzte 32-Bit-Längen, ab v2 64-Bit.
        if self.version == 1:
            return struct.unpack("<I", self.raw(4))[0]
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self) -> str:
        n = self.count()
        if n > 64 * MB:
            raise GGUFError("unplausible Stringlänge")
        return self.raw(n).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        n = self.count()
        self.fh.seek(n, os.SEEK_CUR)

    def value(self, vtype: int, keep: bool = True) -> Any:
        if vtype in _SCALAR_FMT:
            fmt, size = _SCALAR_FMT[vtype]
            val = struct.unpack(fmt, self.raw(size))[0]
            return bool(val) if vtype == _T_BOOL else val
        if vtype == _T_STRING:
            if keep:
                return self.string()
            self.skip_string()
            return None
        if vtype == _T_ARRAY:
            etype = self.u32()
            n = self.count()
            if etype in _SCALAR_FMT:
                fmt, size = _SCALAR_FMT[etype]
                total = size * n
                if keep and n <= 4096:
                    data = self.raw(total)
                    return list(struct.unpack("<%d%s" % (n, fmt[1]), data))
                self.fh.seek(total, os.SEEK_CUR)
                return {"__array_len__": n}
            if etype == _T_STRING:
                for _ in range(n):
                    self.skip_string()
                return {"__array_len__": n}
            raise GGUFError("unbekannter Array-Typ %d" % etype)
        raise GGUFError("unbekannter Werttyp %d" % vtype)


# Diese Schlüssel werden vollständig gelesen, alles andere wird übersprungen.
_KEEP_PREFIXES = ("general.", "split.", "tokenizer.ggml.model", "tokenizer.ggml.tokens")
_KEEP_SUFFIXES = (
    ".block_count", ".context_length", ".embedding_length", ".feed_forward_length",
    ".attention.head_count", ".attention.head_count_kv", ".attention.key_length",
    ".attention.value_length", ".expert_count", ".expert_used_count",
    ".rope.freq_base", ".vocab_size", ".expert_feed_forward_length",
    ".attention.sliding_window", ".ssm.state_size", ".ssm.conv_kernel",
    ".ssm.inner_size", ".ssm.time_step_rank", ".ssm.group_count",
)


def _want_key(key: str) -> bool:
    if key.startswith("general.chat_template") or key.startswith("tokenizer.chat_template"):
        return False
    if key.startswith(_KEEP_PREFIXES):
        return True
    return key.endswith(_KEEP_SUFFIXES)


def _parse_gguf_header(path: Path) -> Dict[str, Any]:
    """Liest KV-Metadaten und Tensor-Infos einer einzelnen GGUF-Datei."""
    with open(path, "rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise GGUFError("keine GGUF-Datei")
        version = struct.unpack("<I", fh.read(4))[0]
        if version not in (1, 2, 3):
            raise GGUFError("GGUF-Version %d wird nicht unterstützt" % version)
        rd = _Reader(fh, version)
        tensor_count = rd.count()
        kv_count = rd.count()
        if tensor_count > 1_000_000 or kv_count > 100_000:
            raise GGUFError("unplausible Header-Zähler")

        meta: Dict[str, Any] = {}
        has_chat_template = False
        for _ in range(kv_count):
            key = rd.string()
            vtype = rd.u32()
            if "chat_template" in key:
                has_chat_template = True
            keep = _want_key(key)
            val = rd.value(vtype, keep=keep)
            if keep and val is not None:
                meta[key] = val

        tensors: List[Tuple[str, int, int]] = []  # (name, offset, ggml_type)
        for _ in range(tensor_count):
            name = rd.string()
            ndim = rd.u32()
            if ndim > 8:
                raise GGUFError("unplausible Tensor-Dimension")
            fh.seek(8 * ndim if version >= 2 else 4 * ndim, os.SEEK_CUR)
            ttype = rd.u32()
            offset = struct.unpack("<Q", rd.raw(8))[0]
            tensors.append((name, offset, ttype))

        alignment = int(meta.get("general.alignment", 32) or 32)
        pos = fh.tell()
        data_start = pos + ((alignment - (pos % alignment)) % alignment)
        file_size = path.stat().st_size

    return {
        "version": version,
        "meta": meta,
        "tensors": tensors,
        "data_start": data_start,
        "file_size": file_size,
        "has_chat_template": has_chat_template,
    }


def _tensor_sizes(header: Dict[str, Any]) -> Dict[str, int]:
    """Größe jedes Tensors aus den Offset-Abständen (robust, typunabhängig)."""
    tensors = sorted(header["tensors"], key=lambda t: t[1])
    payload = max(0, header["file_size"] - header["data_start"])
    sizes: Dict[str, int] = {}
    for i, (name, offset, _ttype) in enumerate(tensors):
        end = tensors[i + 1][1] if i + 1 < len(tensors) else payload
        sizes[name] = max(0, end - offset)
    return sizes


_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def shard_files(path: Path) -> List[Path]:
    """Alle Teile eines gesplitteten Modells (sonst nur die Datei selbst)."""
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    total = int(m.group("total"))
    stem = m.group("stem")
    parts = []
    for i in range(1, total + 1):
        cand = path.parent / ("%s-%05d-of-%05d.gguf" % (stem, i, total))
        if cand.exists():
            parts.append(cand)
    return parts or [path]


def is_first_shard(path: Path) -> bool:
    m = _SHARD_RE.match(path.name)
    return (m is None) or (int(m.group("idx")) == 1)


@dataclass
class ModelInfo:
    path: str = ""
    name: str = ""
    arch: str = "?"
    size_bytes: int = 0
    n_layer: int = 0
    n_embd: int = 0
    n_head: int = 0
    n_head_kv: int = 0
    key_length: int = 0
    value_length: int = 0
    n_ctx_train: int = 0
    n_ff: int = 0
    n_vocab: int = 0
    n_expert: int = 0
    n_expert_used: int = 0
    quant: str = "?"
    layer_bytes: List[int] = field(default_factory=list)
    expert_bytes: List[int] = field(default_factory=list)   # MoE-Anteil je Layer
    overhead_bytes: int = 0                                  # Embeddings, Output, Norms
    shards: int = 1
    has_chat_template: bool = False
    recurrent: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1 and any(b > 0 for b in self.expert_bytes)

    def kv_bytes_per_token(self, kv_bits: float) -> float:
        """KV-Cache-Bytes pro Token über alle Layer."""
        per_layer = self.n_head_kv * (self.key_length + self.value_length) * kv_bits
        return per_layer * self.n_layer

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["is_moe"] = self.is_moe
        d.pop("layer_bytes", None)
        d.pop("expert_bytes", None)
        return d


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, list) and value:
        # z. B. head_count_kv als Liste pro Layer (hybride Architekturen)
        nums = [v for v in value if isinstance(v, (int, float))]
        return int(max(nums)) if nums else default
    if isinstance(value, dict):
        return int(value.get("__array_len__", default))
    return default


def read_model(path: Path) -> ModelInfo:
    """GGUF lesen, inkl. aller Shards. Wirft GGUFError bei kaputten Dateien."""
    parts = shard_files(path)
    head = _parse_gguf_header(parts[0])
    meta = head["meta"]
    arch = str(meta.get("general.architecture", "?"))

    def mv(suffix: str, default: Any = 0) -> Any:
        return meta.get("%s%s" % (arch, suffix), default)

    info = ModelInfo(path=str(path), name=str(meta.get("general.name") or path.stem))
    info.arch = arch
    info.n_layer = _as_int(mv(".block_count"))
    info.n_embd = _as_int(mv(".embedding_length"))
    info.n_head = _as_int(mv(".attention.head_count"))
    info.n_head_kv = _as_int(mv(".attention.head_count_kv")) or info.n_head
    info.n_ctx_train = _as_int(mv(".context_length"))
    info.n_ff = _as_int(mv(".feed_forward_length"))
    info.n_expert = _as_int(mv(".expert_count"))
    info.n_expert_used = _as_int(mv(".expert_used_count"))
    info.has_chat_template = bool(head["has_chat_template"])
    info.shards = len(parts)

    head_dim = (info.n_embd // info.n_head) if info.n_head else 0
    info.key_length = _as_int(mv(".attention.key_length")) or head_dim
    info.value_length = _as_int(mv(".attention.value_length")) or head_dim

    vocab = meta.get("tokenizer.ggml.tokens")
    info.n_vocab = _as_int(vocab) or _as_int(mv(".vocab_size"))

    # Tensorgrößen über alle Shards einsammeln
    sizes: Dict[str, int] = {}
    types: Dict[str, int] = {}
    total = 0
    for i, part in enumerate(parts):
        h = head if i == 0 else _parse_gguf_header(part)
        sizes.update(_tensor_sizes(h))
        for name, _off, ttype in h["tensors"]:
            types[name] = ttype
        total += h["file_size"]
    info.size_bytes = total

    layer_bytes = [0] * max(info.n_layer, 1)
    expert_bytes = [0] * max(info.n_layer, 1)
    overhead = 0
    blk_re = re.compile(r"^blk\.(\d+)\.")
    for name, size in sizes.items():
        m = blk_re.match(name)
        if m:
            idx = int(m.group(1))
            if 0 <= idx < len(layer_bytes):
                layer_bytes[idx] += size
                if "exps" in name or "experts" in name:
                    expert_bytes[idx] += size
                continue
        overhead += size
    info.layer_bytes = layer_bytes
    info.expert_bytes = expert_bytes
    info.overhead_bytes = overhead

    if info.n_layer and not any(layer_bytes):
        # Sollte nicht vorkommen; dann gleichmäßig verteilen.
        per = max(0, total - overhead) // info.n_layer
        info.layer_bytes = [per] * info.n_layer
        info.notes.append("Layergrößen geschätzt (Tensornamen unbekannt)")

    # Dominierender Quantisierungstyp der Gewichte
    counts: Dict[int, int] = {}
    for name, ttype in types.items():
        if name.endswith(".weight") and "norm" not in name:
            counts[ttype] = counts.get(ttype, 0) + sizes.get(name, 0)
    ftype = str(meta.get("general.file_type", "")) if meta.get("general.file_type") is not None else ""
    if counts:
        best = max(counts.items(), key=lambda kv: kv[1])[0]
        info.quant = GGML_TYPES.get(best, ("TYPE_%d" % best, 0, 0))[0]
    elif ftype:
        info.quant = "ftype %s" % ftype

    # Architekturen mit nicht-standardmäßigem KV-Cache
    if any(k.startswith("%s.ssm." % arch) for k in meta):
        info.recurrent = True
        info.notes.append("Rekurrente/hybride Architektur – KV-Bedarf wird konservativ geschätzt")
    if arch.startswith("deepseek2") or _as_int(mv(".attention.kv_lora_rank")) > 0:
        info.notes.append("MLA-Attention – tatsächlicher KV-Cache ist meist kleiner als berechnet")
    if info.n_layer == 0 or info.n_embd == 0:
        info.notes.append("Unvollständige Metadaten – Plan ist eine grobe Schätzung")

    return info


def read_model_cached(path: Path) -> ModelInfo:
    st = path.stat()
    key = "%s|%d|%d" % (str(path), st.st_size, int(st.st_mtime))
    cache = CONFIG.get("gguf_cache") or {}
    hit = cache.get(key)
    if isinstance(hit, dict):
        try:
            return ModelInfo(**hit)
        except Exception:  # noqa: BLE001
            pass
    info = read_model(path)
    if len(cache) > 200:
        cache = {}
    cache[key] = asdict(info)
    CONFIG.set("gguf_cache", cache)
    CONFIG.save()
    return info


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------

@dataclass
class Gpu:
    index: int
    name: str
    total_mb: int
    free_mb: int
    backend: str = "cuda"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Hardware:
    os_name: str = ""
    cpu_name: str = ""
    logical_cores: int = 0
    physical_cores: int = 0
    ram_total_mb: int = 0
    ram_free_mb: int = 0
    gpus: List[Gpu] = field(default_factory=list)
    unified_memory: bool = False
    backend: str = "cpu"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gpus"] = [g.to_dict() for g in self.gpus]
        return d


def _physical_cores() -> int:
    try:
        if IS_LINUX:
            rc, out = run_cmd(["lscpu", "-p=Core,Socket"], timeout=5)
            if rc == 0 and out:
                pairs = {line for line in out.splitlines() if line and not line.startswith("#")}
                if pairs:
                    return len(pairs)
            seen = set()
            cur: Dict[str, str] = {}
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    cur[k.strip()] = v.strip()
                elif cur:
                    seen.add((cur.get("physical id"), cur.get("core id")))
                    cur = {}
            seen.discard((None, None))
            if seen:
                return len(seen)
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "hw.physicalcpu"], timeout=5)
            if rc == 0 and out.strip().isdigit():
                return int(out.strip())
        elif IS_WIN:
            rc, out = run_cmd(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                timeout=20)
            digits = re.findall(r"\d+", out)
            if rc == 0 and digits:
                return int(digits[0])
    except Exception as exc:  # noqa: BLE001
        log_debug("physical cores: %s" % exc)
    logical = os.cpu_count() or 4
    return max(1, logical // 2)


def _cpu_name() -> str:
    try:
        if IS_LINUX:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
            if rc == 0 and out.strip():
                return out.strip()
        elif IS_WIN:
            name = os.environ.get("PROCESSOR_IDENTIFIER", "")
            if name:
                return name
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine() or "CPU"


def _ram_mb() -> Tuple[int, int]:
    """(gesamt, verfügbar) in MB."""
    try:
        if IS_LINUX:
            total = avail = 0
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) // 1024
            if total:
                return total, (avail or total // 2)
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
            if rc == 0 and out.strip().isdigit():
                total = int(out.strip()) // MB
                free = total // 2
                rc2, vm = run_cmd(["vm_stat"], timeout=5)
                if rc2 == 0:
                    page = 16384 if platform.machine() == "arm64" else 4096
                    m = re.search(r"Pages free:\s+(\d+)", vm)
                    m2 = re.search(r"Pages inactive:\s+(\d+)", vm)
                    if m:
                        free = (int(m.group(1)) + (int(m2.group(1)) if m2 else 0)) * page // MB
                return total, free
        elif IS_WIN:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys // MB), int(stat.ullAvailPhys // MB)
    except Exception as exc:  # noqa: BLE001
        log_debug("ram: %s" % exc)
    return 8192, 4096


def _nvidia_gpus() -> List[Gpu]:
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return []
    rc, out = run_cmd([exe, "--query-gpu=index,name,memory.total,memory.free",
                       "--format=csv,noheader,nounits"], timeout=15)
    if rc != 0:
        return []
    gpus: List[Gpu] = []
    for line in out.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 4 or not cells[0].isdigit():
            continue
        try:
            gpus.append(Gpu(index=int(cells[0]), name=cells[1],
                            total_mb=int(float(cells[2])), free_mb=int(float(cells[3])),
                            backend="cuda"))
        except ValueError:
            continue
    return gpus


def _amd_gpus() -> List[Gpu]:
    exe = shutil.which("rocm-smi")
    if not exe:
        return []
    rc, out = run_cmd([exe, "--showmeminfo", "vram", "--csv"], timeout=15)
    if rc != 0:
        return []
    gpus: List[Gpu] = []
    for line in out.strip().splitlines():
        if not line.lower().startswith("card"):
            continue
        nums = re.findall(r"\d{6,}", line)
        if len(nums) >= 2:
            total = int(nums[0]) // MB
            used = int(nums[1]) // MB
            idx = len(gpus)
            gpus.append(Gpu(index=idx, name="AMD GPU %d" % idx, total_mb=total,
                            free_mb=max(0, total - used), backend="rocm"))
    return gpus


def detect_hardware() -> Hardware:
    hw = Hardware()
    hw.os_name = "%s %s" % (platform.system(), platform.release())
    hw.cpu_name = _cpu_name()
    hw.logical_cores = os.cpu_count() or 4
    hw.physical_cores = _physical_cores()
    hw.ram_total_mb, hw.ram_free_mb = _ram_mb()

    gpus = _nvidia_gpus() or _amd_gpus()
    if gpus:
        hw.gpus = gpus
        hw.backend = gpus[0].backend
    elif IS_MAC and platform.machine() == "arm64":
        # Unified Memory: Metal darf per Default rund 70 % belegen.
        budget = int(hw.ram_total_mb * 0.72)
        free_budget = min(budget, int(hw.ram_free_mb * 0.85))
        hw.gpus = [Gpu(index=0, name="Apple Silicon (Metal, Unified Memory)",
                       total_mb=budget, free_mb=max(free_budget, 1024), backend="metal")]
        hw.unified_memory = True
        hw.backend = "metal"
    else:
        hw.backend = "cpu"
    return hw


# ---------------------------------------------------------------------------
# llama-server finden
# ---------------------------------------------------------------------------

BIN_NAMES = ["llama-server.exe", "llama-server"] if IS_WIN else ["llama-server"]
LEGACY_NAMES = ["server.exe", "server"] if IS_WIN else ["server"]

_SKIP_DIRS = {
    "windows", "system32", "syswow64", "$recycle.bin", "system volume information",
    "node_modules", ".git", "proc", "sys", "dev", "snap", "appdata\\locallow",
    "winsxs", "installer", "driverstore", "site-packages", "__pycache__",
}


def _binary_candidates_roots() -> List[Path]:
    roots: List[Path] = []
    home = Path.home()
    env = os.environ.get("LLAMA_CPP_DIR") or os.environ.get("LLAMA_HOME")
    if env:
        roots.append(Path(env))
    if IS_WIN:
        drives = []
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            root = Path("%s:\\" % letter)
            try:
                if root.exists():
                    drives.append(root)
            except OSError:
                continue
        for drive in drives:
            for sub in ("Tools", "llama.cpp", "llama", "AI", "KI", "Programme", "opt",
                        "Program Files", "Program Files (x86)"):
                roots.append(drive / sub)
            roots.append(drive)
        roots += [
            home / "AppData" / "Local" / "Programs",
            home / "scoop" / "apps",
            home / "Downloads",
            home / "Desktop",
        ]
    else:
        roots += [
            Path("/usr/local/bin"), Path("/usr/bin"), Path("/opt"),
            Path("/opt/homebrew/bin"), Path("/usr/local/opt"),
            home / ".local" / "bin", home / "llama.cpp", home / "Downloads",
            home / "opt", home,
        ]
    seen, out = set(), []
    for r in roots:
        try:
            key = str(r).lower()
        except Exception:  # noqa: BLE001
            continue
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _scan_for_binary(root: Path, names: Iterable[str], max_depth: int,
                     deadline: float, results: List[Path]) -> None:
    if time.time() > deadline:
        return
    try:
        entries = list(os.scandir(root))
    except (PermissionError, OSError):
        return
    subdirs: List[Path] = []
    for entry in entries:
        if time.time() > deadline:
            return
        try:
            if entry.is_file():
                if entry.name in names:
                    results.append(Path(entry.path))
            elif entry.is_dir(follow_symlinks=False):
                low = entry.name.lower()
                if low in _SKIP_DIRS or low.startswith("."):
                    continue
                subdirs.append(Path(entry.path))
        except OSError:
            continue
    if max_depth <= 0:
        return
    # Ordner mit "llama"/"bin" im Namen zuerst
    subdirs.sort(key=lambda p: (0 if ("llama" in p.name.lower() or p.name.lower() in
                                      ("bin", "build", "tools", "release")) else 1, p.name.lower()))
    for sub in subdirs:
        _scan_for_binary(sub, names, max_depth - 1, deadline, results)


def _binary_score(path: Path) -> int:
    """Höher ist besser: GPU-Builds bevorzugen, danach Aktualität."""
    text = str(path).lower()
    score = 0
    for token, points in (("cuda", 60), ("hip", 55), ("rocm", 55), ("vulkan", 40),
                          ("metal", 40), ("sycl", 35), ("blas", 10), ("avx512", 8),
                          ("cpu", -10), ("openblas", 8)):
        if token in text:
            score += points
    if "llama.cpp" in text or "llama-cpp" in text:
        score += 15
    try:
        score += min(20, int((path.stat().st_mtime - 1_600_000_000) / (86400 * 120)))
    except OSError:
        pass
    return score


def find_llama_server(time_budget: float = 12.0) -> List[Dict[str, Any]]:
    """Alle gefundenen llama-server-Binaries, bestes zuerst."""
    found: List[Path] = []
    for name in BIN_NAMES:
        which = shutil.which(name)
        if which:
            found.append(Path(which))
    env_bin = os.environ.get("LLAMA_SERVER")
    if env_bin and Path(env_bin).exists():
        found.append(Path(env_bin))

    deadline = time.time() + time_budget
    for root in _binary_candidates_roots():
        if time.time() > deadline:
            break
        try:
            if not root.exists():
                continue
        except OSError:
            continue
        depth = 2 if str(root) in ("C:\\", "D:\\", str(Path.home())) else 4
        _scan_for_binary(root, set(BIN_NAMES), depth, deadline, found)

    uniq: Dict[str, Path] = {}
    for p in found:
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        uniq.setdefault(key, p)

    out = []
    for p in sorted(uniq.values(), key=_binary_score, reverse=True):
        out.append({"path": str(p), "version": "", "score": _binary_score(p)})
    return out[:12]


def probe_binary(path: str) -> Dict[str, Any]:
    """Version + unterstützte Flags ermitteln (macht den Start versionsfest)."""
    rc, out = run_cmd([path, "--version"], timeout=20)
    version = ""
    for line in out.splitlines():
        if "version" in line.lower() or "build" in line.lower():
            version = line.strip()
            break
    rc_h, help_text = run_cmd([path, "--help"], timeout=25)
    flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", help_text))
    fa_needs_value = False
    for line in help_text.splitlines():
        if "--flash-attn" in line:
            tail = line.split("--flash-attn", 1)[1]
            if re.match(r"\s*[\[{<]", tail) or "on|off" in tail.replace(" ", ""):
                fa_needs_value = True
            break
    return {
        "path": path,
        "version": version or ("gefunden" if rc == 0 or rc_h == 0 else "unbekannt"),
        "flags": sorted(flags),
        "flash_attn_value": fa_needs_value,
        "ok": bool(flags) or rc == 0,
        "help_len": len(help_text),
    }


# ---------------------------------------------------------------------------
# Modelle finden
# ---------------------------------------------------------------------------

def default_model_dirs() -> List[Path]:
    home = Path.home()
    cands = [
        home / "models", home / "Models", home / "gguf", home / "GGUF",
        home / ".cache" / "llama.cpp",
        home / ".cache" / "huggingface" / "hub",
        home / ".lmstudio" / "models",
        home / "AppData" / "Local" / "nomic.ai" / "GPT4All",
        home / "Downloads",
    ]
    if IS_WIN:
        for letter in "CDEFGH":
            root = Path("%s:\\" % letter)
            try:
                if not root.exists():
                    continue
            except OSError:
                continue
            cands += [root / "Lokal_Modelle", root / "Models", root / "models",
                      root / "gguf", root / "LLM", root / "AI" / "models"]
    else:
        cands += [Path("/opt/models"), Path("/srv/models"), Path("/mnt/models")]
    out = []
    for c in cands:
        try:
            if c.exists() and c.is_dir():
                out.append(c)
        except OSError:
            continue
    return out


def scan_models(dirs: Iterable[Path], time_budget: float = 20.0) -> List[Dict[str, Any]]:
    deadline = time.time() + time_budget
    results: Dict[str, Dict[str, Any]] = {}
    for base in dirs:
        if time.time() > deadline:
            break
        try:
            if not base.exists():
                continue
        except OSError:
            continue
        for root, dirnames, filenames in os.walk(base):
            if time.time() > deadline:
                break
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in _SKIP_DIRS and not d.startswith(".")][:60]
            if root.count(os.sep) - str(base).count(os.sep) > 5:
                dirnames[:] = []
            for fn in filenames:
                if not fn.lower().endswith(".gguf"):
                    continue
                p = Path(root) / fn
                if not is_first_shard(p):
                    continue
                try:
                    size = sum(sp.stat().st_size for sp in shard_files(p))
                except OSError:
                    continue
                key = str(p).lower()
                if key not in results:
                    results[key] = {
                        "path": str(p),
                        "name": p.stem,
                        "dir": str(p.parent),
                        "size_bytes": size,
                        "shards": len(shard_files(p)),
                    }
    return sorted(results.values(), key=lambda m: m["name"].lower())


# ---------------------------------------------------------------------------
# Planer - hier fällt die eigentliche Entscheidung
# ---------------------------------------------------------------------------

def de_num(value: int) -> str:
    """Zahl mit deutschem Tausenderpunkt."""
    return "{:,}".format(int(value)).replace(",", ".")


KV_BYTES = {"f16": 2.0, "q8_0": 34.0 / 32.0, "q5_1": 24.0 / 32.0, "q4_0": 18.0 / 32.0}

MIN_GOOD_CTX = 4096   # darunter ist ein Kontextfenster im Alltag unbrauchbar

CTX_LADDER = [131072, 98304, 65536, 49152, 32768, 24576, 16384,
              12288, 8192, 6144, 4096, 3072, 2048]

PROFILES = {
    "sweetspot": {"label": "Sweetspot", "ctx_cap": 32768, "reserve_factor": 1.0,
                  "desc": "Alle Layer auf die GPU, dann so viel Kontext wie sinnvoll passt."},
    "speed":     {"label": "Maximale Geschwindigkeit", "ctx_cap": 8192, "reserve_factor": 1.0,
                  "desc": "Kurzer Kontext, dafür garantiert alles auf der GPU."},
    "context":   {"label": "Maximaler Kontext", "ctx_cap": 1_000_000, "reserve_factor": 0.9,
                  "desc": "Nutzt den vollen Trainingskontext, notfalls mit KV-Quantisierung."},
    "safe":      {"label": "Sparsam", "ctx_cap": 16384, "reserve_factor": 1.8,
                  "desc": "Größerer Sicherheitspuffer – für Rechner, die nebenbei noch anderes tun."},
}


@dataclass
class Plan:
    ngl: int = 0
    n_layer: int = 0
    ctx: int = 4096
    kv_type: str = "f16"
    threads: int = 4
    threads_batch: int = 4
    batch: int = 2048
    ubatch: int = 512
    flash_attn: bool = False
    n_cpu_moe: int = 0
    tensor_split: str = ""
    main_gpu: int = 0
    parallel: int = 1
    weights_gpu_mb: float = 0.0
    weights_cpu_mb: float = 0.0
    kv_gpu_mb: float = 0.0
    kv_cpu_mb: float = 0.0
    overhead_mb: float = 0.0
    budget_mb: float = 0.0
    vram_total_mb: float = 0.0
    devices: List[Dict[str, Any]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    mode: str = "gpu"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_reserve_mb(gpu: Gpu, ubatch: int, n_embd: int, n_ff: int,
                        n_vocab: int, factor: float) -> float:
    """Backend-Kontext + Rechenpuffer + Fragmentierung."""
    backend_ctx = 400.0 if gpu.backend == "cuda" else 250.0
    act = ubatch * max(n_embd, 1) * 4 * 2 / MB
    ffn = ubatch * max(n_ff, n_embd) * 2 * 2 / MB
    logits = max(n_vocab, 32000) * 4 * 8 / MB
    compute = max(160.0, act + ffn + logits)
    frag = gpu.total_mb * 0.03
    return (backend_ctx + compute + frag) * factor


def build_plan(model: ModelInfo, hw: Hardware, profile: str = "sweetspot",
               overrides: Optional[Dict[str, Any]] = None,
               reserve_extra_mb: float = 0.0,
               caps: Optional[Dict[str, Any]] = None) -> Plan:
    """Berechnet den Speicherplan. Reine Funktion – gut testbar."""
    overrides = overrides or {}
    caps = caps or {}
    prof = PROFILES.get(profile, PROFILES["sweetspot"])
    plan = Plan()
    plan.n_layer = model.n_layer

    has_fa = caps.get("flash_attn", True)
    plan.flash_attn = bool(has_fa)

    # --- Threads -----------------------------------------------------------
    phys = max(1, hw.physical_cores or (hw.logical_cores // 2) or 4)
    gpu_mode = bool(hw.gpus)
    plan.threads = min(phys, 8) if gpu_mode else max(1, phys - (1 if phys > 8 else 0))
    plan.threads_batch = phys

    # --- Batchgrößen -----------------------------------------------------
    if gpu_mode:
        plan.batch, plan.ubatch = 2048, 512
    else:
        plan.batch, plan.ubatch = 512, 128

    layer_bytes = model.layer_bytes or []
    total_weights_mb = model.size_bytes / MB
    overhead_mb = model.overhead_bytes / MB

    # --- Budget ------------------------------------------------------------
    devices: List[Dict[str, Any]] = []
    budget_mb = 0.0
    for gpu in hw.gpus:
        reserve = _compute_reserve_mb(gpu, plan.ubatch, model.n_embd, model.n_ff,
                                      model.n_vocab, prof["reserve_factor"])
        reserve += reserve_extra_mb
        usable = max(0.0, gpu.free_mb - reserve)
        if usable < 512:
            usable = 0.0
        devices.append({"index": gpu.index, "name": gpu.name, "total_mb": gpu.total_mb,
                        "free_mb": gpu.free_mb, "reserve_mb": round(reserve, 1),
                        "usable_mb": round(usable, 1), "backend": gpu.backend,
                        "weights_mb": 0.0, "kv_mb": 0.0})
        budget_mb += usable
    plan.devices = devices
    plan.budget_mb = budget_mb
    plan.vram_total_mb = sum(g.total_mb for g in hw.gpus)

    if not hw.gpus:
        plan.mode = "cpu"
        plan.reasons.append("Keine nutzbare GPU gefunden – Modell läuft auf der CPU.")

    kv_per_token_f16 = model.kv_bytes_per_token(KV_BYTES["f16"])
    if model.recurrent and kv_per_token_f16 <= 0:
        kv_per_token_f16 = model.n_layer * model.n_embd * 4.0
    per_layer_kv_f16 = kv_per_token_f16 / max(1, model.n_layer)

    ctx_cap = min(prof["ctx_cap"], model.n_ctx_train or prof["ctx_cap"])
    if model.n_ctx_train and model.n_ctx_train < 2048:
        ctx_cap = model.n_ctx_train
    ladder = [c for c in CTX_LADDER if c <= ctx_cap] or [min(2048, ctx_cap or 2048)]

    def kv_mb(ctx: int, layers: int, kv_type: str) -> float:
        scale = KV_BYTES[kv_type] / KV_BYTES["f16"]
        return per_layer_kv_f16 * layers * ctx * scale / MB

    # ---------------- CPU-Modus -------------------------------------------
    if plan.mode == "cpu":
        ram_budget = max(1024.0, hw.ram_free_mb * 0.85 - 1024)
        plan.ngl = 0
        chosen = ladder[-1]
        for ctx in ladder:
            if total_weights_mb + kv_mb(ctx, model.n_layer, "f16") <= ram_budget:
                chosen = ctx
                break
        plan.ctx = chosen
        plan.kv_type = "f16"
        plan.flash_attn = False
        plan.weights_cpu_mb = total_weights_mb
        plan.kv_cpu_mb = kv_mb(chosen, model.n_layer, "f16")
        plan.batch, plan.ubatch = 512, 128
        plan.reasons.append("%d %s (physische Kerne), Kontext %s Token."
                            % (plan.threads, "Thread" if plan.threads == 1 else "Threads",
                               de_num(chosen)))
        if total_weights_mb > ram_budget:
            plan.warnings.append("Modell ist größer als der freie Arbeitsspeicher – es wird sehr langsam.")
        return plan

    # ---------------- GPU-Modus -------------------------------------------
    # Reihenfolge der Strategien, jeweils von der besten zur schlechtesten:
    #   1. alles auf die GPU, KV in f16
    #   2. alles auf die GPU, KV quantisiert     (minimaler Qualitätsverlust)
    #   3. MoE: nur die Expertengewichte auf die CPU  (Attention bleibt schnell)
    #   4. ganze Layer auf die CPU                    (kostet am meisten Tempo)
    # Erst wenn keine Strategie mit brauchbarem Kontext klappt, wird der
    # Kontext unter MIN_GOOD_CTX gesenkt. Ein 2048-Token-Fenster ist im Alltag
    # unbrauchbar - dann lieber Layer auslagern.
    kv_alt = "q8_0" if has_fa else "f16"

    def full_fit(lad: List[int], kv_type: str) -> Optional[int]:
        for ctx in lad:
            if total_weights_mb + kv_mb(ctx, model.n_layer, kv_type) <= budget_mb:
                return ctx
        return None

    def moe_fit(lad: List[int], kv_type: str) -> Optional[Tuple[int, int, float]]:
        if not (model.is_moe and caps.get("n_cpu_moe", False)):
            return None
        for ctx in lad:
            need = total_weights_mb + kv_mb(ctx, model.n_layer, kv_type)
            moved, n_cpu = 0.0, 0
            # llama.cpp legt die Experten der ERSTEN N Layer auf die CPU
            for i in range(model.n_layer):
                if need - moved <= budget_mb:
                    break
                if model.expert_bytes[i] <= 0:
                    continue
                moved += model.expert_bytes[i] / MB
                n_cpu = i + 1
            if need - moved <= budget_mb and n_cpu < model.n_layer:
                return ctx, n_cpu, moved
        return None

    def partial_fit(lad: List[int], kv_type: str) -> Optional[Tuple[int, int]]:
        best_ngl, best_ctx = 0, lad[-1]
        scale = KV_BYTES[kv_type] / KV_BYTES["f16"]
        for ctx in lad:
            used, ngl = 0.0, 0
            # llama.cpp lädt die letzten N Layer auf die GPU
            for i in range(model.n_layer - 1, -1, -1):
                cost = layer_bytes[i] / MB + per_layer_kv_f16 * ctx * scale / MB
                if used + cost > budget_mb:
                    break
                used += cost
                ngl += 1
            if ngl > best_ngl:
                best_ngl, best_ctx = ngl, ctx
            if ngl >= model.n_layer:
                break
        return (best_ngl, best_ctx) if best_ngl > 0 else None

    for floor in (MIN_GOOD_CTX, 0):
        lad = [c for c in ladder if c >= floor]
        if not lad:
            continue

        ctx_hit = full_fit(lad, "f16")
        if ctx_hit is not None:
            plan.ngl = model.n_layer + 1      # +1 = Output-Layer mit auf die GPU
            plan.ctx = ctx_hit
            plan.kv_type = "f16"
            plan.weights_gpu_mb = total_weights_mb
            plan.kv_gpu_mb = kv_mb(ctx_hit, model.n_layer, "f16")
            plan.reasons.append(
                "Alle %d Layer passen in den VRAM: %.1f GB Gewichte plus %.1f GB "
                "KV-Cache für %s Token." % (model.n_layer, total_weights_mb / 1024,
                                            plan.kv_gpu_mb / 1024, de_num(ctx_hit)))
            _finish_gpu(plan, model, hw, devices, has_fa)
            return plan

        if has_fa:
            ctx_hit = full_fit(lad, "q8_0")
            if ctx_hit is not None:
                plan.ngl = model.n_layer + 1
                plan.ctx = ctx_hit
                plan.kv_type = "q8_0"
                plan.weights_gpu_mb = total_weights_mb
                plan.kv_gpu_mb = kv_mb(ctx_hit, model.n_layer, "q8_0")
                plan.reasons.append(
                    "KV-Cache auf q8_0 quantisiert - dadurch bleiben alle %d Layer "
                    "auf der GPU, was deutlich mehr bringt als der minimale "
                    "Qualitätsverlust kostet." % model.n_layer)
                _finish_gpu(plan, model, hw, devices, has_fa)
                return plan

        hit = moe_fit(lad, kv_alt)
        if hit is not None:
            ctx_hit, n_cpu, moved = hit
            plan.ngl = model.n_layer + 1
            plan.n_cpu_moe = n_cpu
            plan.ctx = ctx_hit
            plan.kv_type = kv_alt
            plan.weights_gpu_mb = total_weights_mb - moved
            plan.weights_cpu_mb = moved
            plan.kv_gpu_mb = kv_mb(ctx_hit, model.n_layer, kv_alt)
            plan.reasons.append(
                "Mixture-of-Experts: Attention aller %d Layer bleibt auf der GPU, "
                "die Expertengewichte von %d Layern (%.1f GB) rechnet die CPU. "
                "Das ist schneller, als ganze Layer auszulagern." %
                (model.n_layer, n_cpu, moved / 1024))
            _finish_gpu(plan, model, hw, devices, has_fa)
            return plan

        hit = partial_fit(lad, kv_alt)
        if hit is not None:
            best_ngl, best_ctx = hit
            plan.ngl = best_ngl
            plan.ctx = best_ctx
            plan.kv_type = kv_alt
            gpu_weights = sum(layer_bytes[model.n_layer - best_ngl:]) / MB
            plan.weights_gpu_mb = gpu_weights
            plan.weights_cpu_mb = max(0.0, total_weights_mb - gpu_weights)
            plan.kv_gpu_mb = kv_mb(best_ctx, best_ngl, kv_alt)
            plan.kv_cpu_mb = kv_mb(best_ctx, model.n_layer - best_ngl, "f16")
            plan.mode = "hybrid"
            plan.threads = max(1, phys - (1 if phys > 8 else 0))
            plan.reasons.append(
                "Modell ist größer als der freie VRAM: %d von %d Layern liegen "
                "auf der GPU, der Rest auf der CPU. Kontext %s Token."
                % (best_ngl, model.n_layer, de_num(best_ctx)))
            plan.warnings.append(
                "Teilweise Auslagerung kostet spürbar Tempo. Ein kleineres Quant "
                "wäre hier die wirksamste Verbesserung.")
            _finish_gpu(plan, model, hw, devices, has_fa)
            return plan

    # Nicht einmal ein einzelner Layer passt.
    plan.mode = "cpu"
    plan.ngl = 0
    plan.ctx = ladder[-1]
    plan.kv_type = "f16"
    plan.flash_attn = False
    plan.weights_cpu_mb = total_weights_mb
    plan.kv_cpu_mb = kv_mb(plan.ctx, model.n_layer, "f16")
    plan.threads = max(1, phys - (1 if phys > 8 else 0))
    plan.reasons.append("Selbst ein einzelner Layer passt nicht in den freien VRAM - "
                        "das Modell läuft komplett auf der CPU.")
    plan.warnings.append("Ein kleineres Quant oder ein kleineres Modell wäre hier "
                         "die richtige Wahl.")
    _finish_gpu(plan, model, hw, devices, False)
    return plan


def _finish_gpu(plan: Plan, model: ModelInfo, hw: Hardware,
                devices: List[Dict[str, Any]], has_fa: bool) -> None:
    """Verteilung auf mehrere GPUs + Feinschliff."""
    usable = [d["usable_mb"] for d in devices]
    total_usable = sum(usable) or 1.0
    load = plan.weights_gpu_mb + plan.kv_gpu_mb
    for d, u in zip(devices, usable):
        share = u / total_usable
        d["weights_mb"] = round(plan.weights_gpu_mb * share, 1)
        d["kv_mb"] = round(plan.kv_gpu_mb * share, 1)
        d["used_mb"] = round(load * share, 1)

    if len(devices) > 1:
        parts = [max(0.0, u / total_usable) for u in usable]
        plan.tensor_split = ",".join("%.3f" % p for p in parts)
        biggest = max(range(len(usable)), key=lambda i: usable[i])
        plan.main_gpu = devices[biggest]["index"]
        plan.reasons.append(
            "%d GPUs erkannt – Layer werden im Verhältnis %s verteilt (nach freiem VRAM)."
            % (len(devices), plan.tensor_split))

    if has_fa:
        plan.reasons.append("Flash Attention aktiv.")
    if plan.kv_type != "f16":
        plan.reasons.append("KV-Cache-Typ: %s." % plan.kv_type)
    if model.n_ctx_train and plan.ctx >= model.n_ctx_train:
        plan.reasons.append("Kontext entspricht dem Trainingsmaximum des Modells (%s Token)."
                            % de_num(model.n_ctx_train))
    plan.overhead_mb = sum(d["reserve_mb"] for d in devices)


# ---------------------------------------------------------------------------
# Kommandozeile bauen
# ---------------------------------------------------------------------------

def build_command(binary: str, model: ModelInfo, plan: Plan, port: int,
                  caps: Dict[str, Any], host: str = "127.0.0.1",
                  jinja: bool = True, extra: str = "") -> List[str]:
    flags = set(caps.get("flags") or [])

    def has(flag: str) -> bool:
        return (not flags) or (flag in flags)

    args: List[str] = [binary, "-m", model.path, "--host", host, "--port", str(port)]
    args += ["-c", str(plan.ctx)]
    args += ["-ngl", str(plan.ngl)]
    if has("--threads"):
        args += ["-t", str(plan.threads)]
    if has("--threads-batch"):
        args += ["-tb", str(plan.threads_batch)]
    if has("--batch-size"):
        args += ["-b", str(plan.batch)]
    if has("--ubatch-size"):
        args += ["-ub", str(plan.ubatch)]
    if plan.flash_attn and has("--flash-attn"):
        if caps.get("flash_attn_value"):
            args += ["--flash-attn", "on"]
        else:
            args += ["--flash-attn"]
    if plan.kv_type != "f16" and has("--cache-type-k"):
        args += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]
    if plan.n_cpu_moe and has("--n-cpu-moe"):
        args += ["--n-cpu-moe", str(plan.n_cpu_moe)]
    if plan.tensor_split and has("--tensor-split"):
        args += ["--tensor-split", plan.tensor_split]
        if has("--main-gpu"):
            args += ["--main-gpu", str(plan.main_gpu)]
    if has("--parallel"):
        args += ["--parallel", str(plan.parallel)]
    if jinja and model.has_chat_template and has("--jinja"):
        args += ["--jinja"]
    if has("--alias"):
        args += ["--alias", Path(model.path).stem]
    if extra.strip():
        args += _split_args(extra)
    return args


def _split_args(text: str) -> List[str]:
    import shlex
    try:
        return shlex.split(text, posix=not IS_WIN)
    except ValueError:
        return text.split()


def quote_for_shell(args: List[str]) -> str:
    import shlex
    out = []
    for a in args:
        if not IS_WIN:
            out.append(shlex.quote(a))
        elif a and (" " in a or '"' in a):
            out.append('"%s"' % a.replace('"', '\\"'))
        else:
            out.append(a or '""')
    return " ".join(out)


# ---------------------------------------------------------------------------
# Serverprozess
# ---------------------------------------------------------------------------

ARG_ERROR_PATTERNS = [
    re.compile(r"error while handling argument \"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"invalid argument:?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"unknown argument:?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"unrecognized (?:argument|option):?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"error:\s*invalid parameter for argument:?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
]
OOM_PATTERNS = re.compile(
    r"(out of memory|cudaMalloc failed|failed to allocate|ggml_backend_cuda_buffer_type_alloc"
    r"|MTLBuffer|hipMalloc failed|unable to allocate backend buffer)", re.I)
TEMPLATE_ERROR = re.compile(r"(chat template|jinja|minja|failed to parse template)", re.I)
READY_PATTERNS = re.compile(r"(server is listening|HTTP server listening|starting the main loop)", re.I)

VALUE_FLAGS = {
    "-m", "-c", "-ngl", "-t", "-tb", "-b", "-ub", "--host", "--port", "-ctk", "-ctv",
    "--n-cpu-moe", "--tensor-split", "--main-gpu", "--parallel", "--alias",
    "--cache-type-k", "--cache-type-v", "--threads", "--threads-batch",
    "--batch-size", "--ubatch-size", "--n-gpu-layers", "--ctx-size", "--model",
}
FLAG_ALIASES = {
    "--flash-attn": {"--flash-attn", "-fa"}, "-fa": {"--flash-attn", "-fa"},
    "--cache-type-k": {"-ctk", "--cache-type-k"}, "-ctk": {"-ctk", "--cache-type-k"},
    "--cache-type-v": {"-ctv", "--cache-type-v"}, "-ctv": {"-ctv", "--cache-type-v"},
    "--threads-batch": {"-tb", "--threads-batch"}, "-tb": {"-tb", "--threads-batch"},
    "--n-cpu-moe": {"--n-cpu-moe", "-ncmoe"}, "--jinja": {"--jinja"},
    "--tensor-split": {"-ts", "--tensor-split"}, "--main-gpu": {"-mg", "--main-gpu"},
    "--alias": {"-a", "--alias"}, "--parallel": {"-np", "--parallel"},
}


def strip_flag(args: List[str], flag: str) -> List[str]:
    """Entfernt ein Flag (samt Wert) aus der Argumentliste."""
    targets = FLAG_ALIASES.get(flag, {flag})
    out: List[str] = []
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a in targets:
            if a in VALUE_FLAGS or a in ("--flash-attn", "-fa"):
                nxt = args[i + 1] if i + 1 < len(args) else ""
                if nxt and not nxt.startswith("-"):
                    skip = True
            continue
        out.append(a)
    return out


class ServerProcess:
    """Startet und überwacht llama-server. Repariert typische Startfehler selbst."""

    MAX_ATTEMPTS = 5

    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.lines: deque = deque(maxlen=4000)
        self.seq = 0
        self.lock = threading.Lock()
        self.state = "idle"          # idle | starting | ready | error | stopped
        self.message = ""
        self.args: List[str] = []
        self.port = 0
        self.host = "127.0.0.1"
        self.started_at = 0.0
        self.plan: Optional[Plan] = None
        self.model: Optional[ModelInfo] = None
        self._attempt = 0
        self._retry_ctx: Dict[str, Any] = {}

    # -- Logpuffer ------------------------------------------------------
    def add_line(self, text: str, kind: str = "server") -> None:
        with self.lock:
            self.seq += 1
            self.lines.append({"id": self.seq, "t": time.strftime("%H:%M:%S"),
                               "text": text.rstrip(), "kind": kind})

    def logs_since(self, since: int) -> List[Dict[str, Any]]:
        with self.lock:
            return [l for l in self.lines if l["id"] > since]

    def clear(self) -> None:
        with self.lock:
            self.lines.clear()

    # -- Steuerung ------------------------------------------------------
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, args: List[str], port: int, host: str, plan: Plan,
              model: ModelInfo, retry_ctx: Optional[Dict[str, Any]] = None) -> None:
        if self.is_running():
            raise RuntimeError("Es läuft bereits ein Server. Erst stoppen.")
        self.args = list(args)
        self.port = port
        self.host = host
        self.plan = plan
        self.model = model
        self.state = "starting"
        self.message = "Server startet ..."
        self.started_at = time.time()
        self._retry_ctx = retry_ctx or self._retry_ctx or {}
        self._attempt = self._retry_ctx.get("attempt", 0)
        self.add_line(quote_for_shell(args), kind="cmd")
        env = dict(os.environ)
        env.setdefault("GGML_LOG_LEVEL", "info")
        try:
            self.proc = subprocess.Popen(
                args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1, universal_newlines=True, errors="replace",
                env=env, creationflags=_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW,
                cwd=str(Path(args[0]).parent) if Path(args[0]).parent.exists() else None,
            )
        except FileNotFoundError:
            self.state = "error"
            self.message = "llama-server nicht gefunden: %s" % args[0]
            self.add_line(self.message, kind="error")
            return
        except Exception as exc:  # noqa: BLE001
            self.state = "error"
            self.message = "Start fehlgeschlagen: %s" % exc
            self.add_line(self.message, kind="error")
            return

        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._watch_health, daemon=True).start()

    def _pump(self) -> None:
        proc = self.proc
        if not proc or not proc.stdout:
            return
        collected: List[str] = []
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            kind = "server"
            low = line.lower()
            if "error" in low or "failed" in low or "assert" in low:
                kind = "error"
            elif "warn" in low:
                kind = "warn"
            self.add_line(line, kind=kind)
            collected.append(line)
            if len(collected) > 400:
                collected = collected[-400:]
            if READY_PATTERNS.search(line) and self.state == "starting":
                self.state = "ready"
                self.message = "Server läuft"
        rc = proc.wait()
        tail = "\n".join(collected)
        if self.state in ("stopping", "stopped"):
            self.state = "stopped"
            self.message = "Server gestoppt"
            return
        if rc != 0 or self.state != "ready":
            self._handle_failure(rc, tail)
        else:
            self.state = "stopped"
            self.message = "Server beendet (Code %d)" % rc

    def _handle_failure(self, rc: int, tail: str) -> None:
        """Selbstheilung: unbekannte Flags entfernen, bei OOM kleiner planen."""
        self.state = "error"
        self.message = "Server beendet mit Code %d" % rc

        if self._attempt >= self.MAX_ATTEMPTS:
            self.add_line("Automatische Korrektur aufgegeben nach %d Versuchen."
                          % self._attempt, kind="error")
            return

        for pattern in ARG_ERROR_PATTERNS:
            m = pattern.search(tail)
            if m:
                flag = m.group(1)
                new_args = strip_flag(self.args, flag)
                if new_args != self.args:
                    self.add_line(
                        "Dein llama.cpp-Build kennt '%s' nicht – Option entfernt, neuer Versuch."
                        % flag, kind="fix")
                    self._restart_with(new_args)
                    return

        if TEMPLATE_ERROR.search(tail) and "--jinja" in self.args:
            self.add_line("Chat-Template macht Probleme – starte ohne --jinja.", kind="fix")
            self._restart_with(strip_flag(self.args, "--jinja"))
            return

        if OOM_PATTERNS.search(tail):
            cb = self._retry_ctx.get("replan")
            if callable(cb):
                self.add_line("Zu wenig Speicher – Plan wird mit größerem Puffer neu berechnet.",
                              kind="fix")
                self._attempt += 1
                threading.Thread(target=cb, args=(self._attempt,), daemon=True).start()
                return

        self.add_line("Start fehlgeschlagen. Details stehen oben im Protokoll.", kind="error")

    def _restart_with(self, args: List[str]) -> None:
        self._attempt += 1
        ctx = dict(self._retry_ctx)
        ctx["attempt"] = self._attempt
        self.proc = None
        time.sleep(0.4)
        try:
            self.start(args, self.port, self.host, self.plan, self.model, retry_ctx=ctx)
        except Exception as exc:  # noqa: BLE001
            self.add_line("Neustart fehlgeschlagen: %s" % exc, kind="error")

    def _watch_health(self) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = "http://127.0.0.1:%d/health" % self.port
        deadline = time.time() + 1800
        while time.time() < deadline:
            if not self.is_running():
                return
            if self.state == "ready":
                return
            try:
                with opener.open(url, timeout=2) as resp:
                    if resp.status == 200:
                        self.state = "ready"
                        self.message = "Server läuft"
                        self.add_line("Bereit: http://127.0.0.1:%d" % self.port, kind="ok")
                        return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)

    def stop(self, timeout: float = 12.0) -> None:
        proc = self.proc
        if not proc or proc.poll() is not None:
            self.state = "stopped"
            return
        self.state = "stopping"
        self.add_line("Server wird gestoppt ...", kind="info")
        try:
            if IS_WIN:
                proc.terminate()
            else:
                proc.terminate()
            proc.wait(timeout=timeout)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self.state = "stopped"
        self.message = "Server gestoppt"


SERVER = ServerProcess()


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def free_port(start: int = 8080, host: str = "127.0.0.1") -> int:
    for port in range(start, start + 60):
        if port_is_free(port, host):
            return port
    return start


# ---------------------------------------------------------------------------
# Anwendungszustand
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hardware: Optional[Hardware] = None
        self.binaries: List[Dict[str, Any]] = []
        self.caps: Dict[str, Any] = {}
        self.models: List[Dict[str, Any]] = []
        self.model: Optional[ModelInfo] = None
        self.plan: Optional[Plan] = None
        self.model_error = ""
        self.scan = {"binary": "idle", "models": "idle"}
        self.notice = ""
        self.reserve_extra_mb = 0.0

    # -- Hardware -------------------------------------------------------
    def refresh_hardware(self) -> Hardware:
        self.hardware = detect_hardware()
        return self.hardware

    # -- Binary ---------------------------------------------------------
    def scan_binaries(self) -> None:
        self.scan["binary"] = "running"
        try:
            saved = CONFIG.get("llama_server_path") or ""
            found = []
            if saved and Path(saved).exists():
                found.append({"path": saved, "version": "", "score": 999})
            for entry in find_llama_server():
                if not any(e["path"].lower() == entry["path"].lower() for e in found):
                    found.append(entry)
            self.binaries = found
            if found:
                self.select_binary(found[0]["path"], persist=not saved)
            else:
                self.caps = {}
        except Exception as exc:  # noqa: BLE001
            log_debug("scan_binaries: %s\n%s" % (exc, traceback.format_exc()))
        finally:
            self.scan["binary"] = "done"

    def select_binary(self, path: str, persist: bool = True) -> Dict[str, Any]:
        caps = probe_binary(path)
        flags = set(caps.get("flags") or [])
        caps["flash_attn"] = ("--flash-attn" in flags) if flags else True
        caps["n_cpu_moe"] = "--n-cpu-moe" in flags
        self.caps = caps
        for entry in self.binaries:
            if entry["path"] == path:
                entry["version"] = caps.get("version", "")
        if persist:
            CONFIG.set("llama_server_path", path)
            CONFIG.save()
        return caps

    # -- Modelle --------------------------------------------------------
    def model_dirs(self) -> List[Path]:
        dirs = [Path(d) for d in (CONFIG.get("model_dirs") or [])]
        if not dirs:
            dirs = default_model_dirs()
        return dirs

    def scan_models(self) -> None:
        self.scan["models"] = "running"
        try:
            self.models = scan_models(self.model_dirs())
        except Exception as exc:  # noqa: BLE001
            log_debug("scan_models: %s" % exc)
        finally:
            self.scan["models"] = "done"

    def select_model(self, path: str) -> None:
        p = Path(path)
        self.model_error = ""
        self.plan = None
        if not p.exists():
            self.model = None
            self.model_error = "Datei nicht gefunden: %s" % path
            return
        try:
            self.model = read_model_cached(p)
        except GGUFError as exc:
            self.model = None
            self.model_error = "GGUF konnte nicht gelesen werden: %s" % exc
            return
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.model_error = "Fehler beim Lesen: %s" % exc
            return
        CONFIG.set("last_model", str(p))
        CONFIG.save()
        known = {m["path"].lower() for m in self.models}
        if str(p).lower() not in known:
            try:
                size = sum(sp.stat().st_size for sp in shard_files(p))
            except OSError:
                size = 0
            self.models.insert(0, {"path": str(p), "name": p.stem, "dir": str(p.parent),
                                   "size_bytes": size, "shards": len(shard_files(p))})
        self.replan()

    def replan(self, reserve_extra_mb: Optional[float] = None) -> Optional[Plan]:
        if reserve_extra_mb is not None:
            self.reserve_extra_mb = reserve_extra_mb
        if not self.model:
            self.plan = None
            return None
        if not self.hardware:
            self.refresh_hardware()
        plan = build_plan(
            self.model, self.hardware,
            profile=CONFIG.get("profile", "sweetspot"),
            reserve_extra_mb=self.reserve_extra_mb + float(CONFIG.get("reserve_override_mb") or 0),
            caps=self.caps,
        )
        manual = CONFIG.get("manual") or {}
        applied = []

        def as_int(key, lo, hi):
            raw = manual.get(key)
            if raw in (None, ""):
                return None
            try:
                return max(lo, min(hi, int(str(raw).strip())))
            except (TypeError, ValueError):
                plan.warnings.append("'%s' ist keine gültige Zahl – Wert wird ignoriert." % raw)
                return None

        val = as_int("ctx", 256, 4_000_000)
        if val is not None:
            plan.ctx = val
            applied.append("Kontext")
        val = as_int("ngl", 0, 9999)
        if val is not None:
            plan.ngl = val
            applied.append("GPU-Layer")
        val = as_int("threads", 1, 512)
        if val is not None:
            plan.threads = val
            applied.append("Threads")
        if manual.get("kv_type") in KV_BYTES:
            plan.kv_type = str(manual["kv_type"])
            applied.append("KV-Typ")
        if applied:
            plan.warnings.append("Manuell gesetzt: %s - der Speicherplan stimmt "
                                 "dann eventuell nicht mehr." % ", ".join(applied))
        self.plan = plan
        return plan

    def command(self, port: int) -> List[str]:
        if not (self.model and self.plan and self.caps.get("path")):
            return []
        host = "0.0.0.0" if CONFIG.get("expose_lan") else "127.0.0.1"
        return build_command(self.caps["path"], self.model, self.plan, port,
                             self.caps, host=host,
                             jinja=bool(CONFIG.get("jinja", True)),
                             extra=str(CONFIG.get("extra_args") or ""))

    def snapshot(self) -> Dict[str, Any]:
        hw = self.hardware.to_dict() if self.hardware else None
        port = int(CONFIG.get("port") or 8080)
        return {
            "version": APP_VERSION,
            "platform": platform.system(),
            "hardware": hw,
            "binaries": self.binaries,
            "binary": self.caps.get("path", ""),
            "binary_version": self.caps.get("version", ""),
            "caps": {"flash_attn": self.caps.get("flash_attn", False),
                     "n_cpu_moe": self.caps.get("n_cpu_moe", False),
                     "known_flags": len(self.caps.get("flags") or [])},
            "models": self.models,
            "model": self.model.to_dict() if self.model else None,
            "model_error": self.model_error,
            "plan": self.plan.to_dict() if self.plan else None,
            "command": self.command(port),
            "command_text": quote_for_shell(self.command(port)),
            "scan": dict(self.scan),
            "model_dirs": [str(d) for d in self.model_dirs()],
            "config": {
                "port": port,
                "profile": CONFIG.get("profile", "sweetspot"),
                "expose_lan": bool(CONFIG.get("expose_lan")),
                "jinja": bool(CONFIG.get("jinja", True)),
                "extra_args": CONFIG.get("extra_args", ""),
                "manual": CONFIG.get("manual") or {},
                "last_model": CONFIG.get("last_model", ""),
            },
            "profiles": {k: {"label": v["label"], "desc": v["desc"]} for k, v in PROFILES.items()},
            "server": {
                "state": SERVER.state,
                "message": SERVER.message,
                "running": SERVER.is_running(),
                "port": SERVER.port,
                "url": "http://127.0.0.1:%d" % SERVER.port if SERVER.port else "",
                "uptime": int(time.time() - SERVER.started_at) if SERVER.is_running() else 0,
            },
            "notice": self.notice,
        }


STATE = AppState()


def start_server_flow(reserve_extra_mb: float = 0.0) -> Dict[str, Any]:
    """Plan bauen und Server starten. Wird bei OOM mit größerem Puffer wiederholt."""
    if not STATE.model:
        return {"ok": False, "error": "Kein Modell gewählt."}
    if not STATE.caps.get("path"):
        return {"ok": False, "error": "llama-server wurde nicht gefunden. Pfad unter "
                                      "Feineinstellung eintragen."}
    STATE.refresh_hardware()
    STATE.replan(reserve_extra_mb=reserve_extra_mb)
    port = int(CONFIG.get("port") or 8080)
    host = "0.0.0.0" if CONFIG.get("expose_lan") else "127.0.0.1"
    if not port_is_free(port, "127.0.0.1"):
        alt = free_port(port + 1)
        return {"ok": False, "error": "Port %d ist belegt. Frei wäre zum Beispiel %d."
                                      % (port, alt), "suggest_port": alt}
    args = STATE.command(port)
    if not args:
        return {"ok": False, "error": "Kommando konnte nicht gebaut werden."}

    def replan_and_retry(attempt: int) -> None:
        extra = 1536.0 * attempt
        SERVER.add_line("Neuer Versuch mit %.1f GB zusätzlichem Puffer." % (extra / 1024),
                        kind="fix")
        time.sleep(1.0)
        STATE.refresh_hardware()
        STATE.replan(reserve_extra_mb=extra)
        new_args = STATE.command(port)
        SERVER.proc = None
        SERVER.start(new_args, port, host, STATE.plan, STATE.model,
                     retry_ctx={"attempt": attempt, "replan": replan_and_retry})

    SERVER.clear()
    SERVER.start(args, port, host, STATE.plan, STATE.model,
                 retry_ctx={"attempt": 0, "replan": replan_and_retry})
    return {"ok": True}


# ---------------------------------------------------------------------------
# Dateibrowser (serverseitig - der Browser kennt keine echten Pfade)
# ---------------------------------------------------------------------------

def list_drives() -> List[Dict[str, str]]:
    out = []
    if IS_WIN:
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            root = "%s:\\" % letter
            try:
                if os.path.exists(root):
                    out.append({"name": root, "path": root})
            except OSError:
                continue
    else:
        out.append({"name": "/", "path": "/"})
        out.append({"name": "~", "path": str(Path.home())})
    return out


def browse(path: str) -> Dict[str, Any]:
    target = Path(path).expanduser() if path else Path.home()
    if not target.exists():
        target = Path.home()
    dirs, files = [], []
    try:
        for entry in sorted(os.scandir(target), key=lambda e: e.name.lower()):
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.startswith("."):
                        continue
                    dirs.append({"name": entry.name, "path": entry.path})
                elif entry.name.lower().endswith(".gguf"):
                    p = Path(entry.path)
                    if not is_first_shard(p):
                        continue
                    files.append({"name": entry.name, "path": entry.path,
                                  "size_bytes": entry.stat().st_size})
            except OSError:
                continue
    except PermissionError:
        return {"path": str(target), "error": "Kein Zugriff auf diesen Ordner.",
                "dirs": [], "files": [], "drives": list_drives(), "parent": str(target.parent)}
    except OSError as exc:
        return {"path": str(target), "error": str(exc), "dirs": [], "files": [],
                "drives": list_drives(), "parent": str(target.parent)}
    parent = str(target.parent) if target.parent != target else ""
    return {"path": str(target), "parent": parent, "dirs": dirs[:500],
            "files": files[:500], "drives": list_drives(), "error": ""}


def native_pick(kind: str = "file") -> str:
    """Systemdialog in einem Unterprozess – fällt still aus, wenn tkinter fehlt."""
    code = (
        "import sys\n"
        "try:\n"
        "    import tkinter as tk\n"
        "    from tkinter import filedialog\n"
        "except Exception:\n"
        "    sys.exit(0)\n"
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)\n"
        "kind = sys.argv[1]\n"
        "if kind == 'dir':\n"
        "    res = filedialog.askdirectory(title='Ordner mit GGUF-Modellen wählen')\n"
        "else:\n"
        "    res = filedialog.askopenfilename(title='GGUF-Modell wählen',\n"
        "        filetypes=[('GGUF', '*.gguf'), ('Alle Dateien', '*.*')])\n"
        "sys.stdout.write(res or '')\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code, kind],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=300, creationflags=_CREATE_NO_WINDOW)
        return proc.stdout.decode("utf-8", errors="replace").strip()
    except Exception as exc:  # noqa: BLE001
        log_debug("native_pick: %s" % exc)
        return ""


# ---------------------------------------------------------------------------
# HTTP-Schicht
# ---------------------------------------------------------------------------

SESSION_TOKEN = ""


class Handler(BaseHTTPRequestHandler):
    server_version = "%s/%s" % (APP_NAME, APP_VERSION)
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        log_debug("http %s" % (fmt % args))

    # -- Hilfen ---------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, data: Any, code: int = 200) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _authorized(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "[::1]", "::1"):
            return False
        origin = self.headers.get("Origin")
        if origin and not re.match(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", origin):
            return False
        return self.headers.get("X-Autopilot-Token") == SESSION_TOKEN

    def _body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    # -- Routen ---------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)

        if path in ("/", "/index.html"):
            html = UI_HTML.replace("__TOKEN__", SESSION_TOKEN)
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        if not path.startswith("/api/"):
            self._send(404, b"not found", "text/plain")
            return
        if not self._authorized():
            self._json({"error": "nicht autorisiert"}, 403)
            return

        try:
            if path == "/api/state":
                self._json(STATE.snapshot())
            elif path == "/api/logs":
                since = int(params.get("since", "0") or 0)
                self._json({"lines": SERVER.logs_since(since), "seq": SERVER.seq,
                            "server": {"state": SERVER.state, "running": SERVER.is_running(),
                                       "port": SERVER.port, "message": SERVER.message}})
            elif path == "/api/browse":
                raw = urllib.parse.unquote(params.get("path", ""))
                self._json(browse(raw))
            else:
                self._json({"error": "unbekannter Endpunkt"}, 404)
        except Exception as exc:  # noqa: BLE001
            log_debug(traceback.format_exc())
            self._json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if not self._authorized():
            self._json({"error": "nicht autorisiert"}, 403)
            return
        body = self._body()
        try:
            self._json(self._dispatch(path, body))
        except Exception as exc:  # noqa: BLE001
            log_debug(traceback.format_exc())
            self._json({"ok": False, "error": str(exc)}, 500)

    def _dispatch(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if path == "/api/select_model":
            STATE.select_model(str(body.get("path", "")))
            return {"ok": not STATE.model_error, "error": STATE.model_error,
                    "state": STATE.snapshot()}

        if path == "/api/settings":
            for key in ("profile", "extra_args"):
                if key in body:
                    CONFIG.set(key, str(body[key]))
            if "port" in body:
                try:
                    CONFIG.set("port", max(1, min(65535, int(body["port"]))))
                except (TypeError, ValueError):
                    pass
            for key in ("expose_lan", "jinja"):
                if key in body:
                    CONFIG.set(key, bool(body[key]))
            if "manual" in body and isinstance(body["manual"], dict):
                cleaned = {k: v for k, v in body["manual"].items() if v not in ("", None)}
                CONFIG.set("manual", cleaned)
            if "binary" in body and body["binary"]:
                STATE.select_binary(str(body["binary"]))
            CONFIG.save()
            STATE.replan(reserve_extra_mb=0.0)
            return {"ok": True, "state": STATE.snapshot()}

        if path == "/api/rescan":
            what = str(body.get("what", "all"))
            if what in ("all", "hardware"):
                STATE.refresh_hardware()
            if what in ("all", "binary"):
                threading.Thread(target=STATE.scan_binaries, daemon=True).start()
            if what in ("all", "models"):
                threading.Thread(target=STATE.scan_models, daemon=True).start()
            STATE.replan()
            return {"ok": True}

        if path == "/api/add_dir":
            raw = str(body.get("path", "")).strip()
            if not raw or not Path(raw).exists():
                return {"ok": False, "error": "Ordner existiert nicht."}
            dirs = list(CONFIG.get("model_dirs") or [])
            if not dirs:
                dirs = [str(d) for d in default_model_dirs()]
            if raw not in dirs:
                dirs.append(raw)
            CONFIG.set("model_dirs", dirs)
            CONFIG.save()
            threading.Thread(target=STATE.scan_models, daemon=True).start()
            return {"ok": True}

        if path == "/api/remove_dir":
            raw = str(body.get("path", ""))
            dirs = [d for d in (CONFIG.get("model_dirs") or
                                [str(x) for x in default_model_dirs()]) if d != raw]
            CONFIG.set("model_dirs", dirs)
            CONFIG.save()
            threading.Thread(target=STATE.scan_models, daemon=True).start()
            return {"ok": True}

        if path == "/api/pick":
            kind = "dir" if body.get("kind") == "dir" else "file"
            result = native_pick(kind)
            return {"ok": bool(result), "path": result}

        if path == "/api/start":
            return start_server_flow()

        if path == "/api/stop":
            SERVER.stop()
            return {"ok": True}

        if path == "/api/open":
            url = str(body.get("url", ""))
            if re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", url):
                webbrowser.open(url)
                return {"ok": True}
            return {"ok": False, "error": "Nur lokale Adressen."}

        return {"ok": False, "error": "unbekannter Endpunkt"}


# ---------------------------------------------------------------------------
# Oberflaeche
# ---------------------------------------------------------------------------

UI_HTML = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llama-autopilot</title>
<style>
:root{
  --bg:#0a1316; --panel:#0f1f26; --panel2:#142a33; --line:#22414c; --line-soft:#193440;
  --text:#ece6d8; --dim:#82a0a9; --dimmer:#5b7780;
  --amber:#f0a63c; --cyan:#4fbdd0; --violet:#9d8ada;
  --ok:#6fd08c; --warn:#e8b84b; --err:#e2685f;
  --empty:#16323a;
  --mono:ui-monospace,"SF Mono","Cascadia Mono","JetBrains Mono",Menlo,Consolas,"Liberation Mono",monospace;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  background:var(--bg); color:var(--text); font-family:var(--mono);
  font-size:14px; line-height:1.5; -webkit-font-smoothing:antialiased;
  padding:0 20px 80px;
}
.wrap{max-width:1000px;margin:0 auto}
a{color:var(--cyan)}
button,input,select,textarea{font-family:inherit;font-size:inherit;color:inherit}
:focus-visible{outline:2px solid var(--amber);outline-offset:2px}

/* ---- Kopfzeile ---- */
header{
  display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;
  padding:26px 0 14px;border-bottom:1px solid var(--line);margin-bottom:28px;
}
h1{
  margin:0;font-size:15px;font-weight:600;letter-spacing:.34em;text-transform:uppercase;
}
h1 .dot{color:var(--amber)}
.tagline{font-family:var(--sans);color:var(--dim);font-size:13px;letter-spacing:0}
.statusrail{margin-left:auto;display:flex;align-items:center;gap:10px;font-size:12px;
  letter-spacing:.1em;text-transform:uppercase;color:var(--dim)}
.led{width:9px;height:9px;border-radius:50%;background:var(--dimmer);flex:none}
.led.starting{background:var(--amber);animation:pulse 1.1s ease-in-out infinite}
.led.ready{background:var(--ok);box-shadow:0 0 0 3px rgba(111,208,140,.15)}
.led.error{background:var(--err)}
@keyframes pulse{0%,100%{opacity:.35}50%{opacity:1}}

/* ---- Bausteine ---- */
section{margin-bottom:26px;animation:rise .45s cubic-bezier(.2,.7,.2,1) both}
section:nth-of-type(2){animation-delay:.05s}
section:nth-of-type(3){animation-delay:.1s}
section:nth-of-type(4){animation-delay:.15s}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.label{font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--dim);
  margin:0 0 10px;display:flex;align-items:center;gap:10px}
.label::after{content:"";flex:1;height:1px;background:var(--line-soft)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:3px;padding:16px 18px}

/* ---- Modellauswahl ---- */
.picker{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap}
.pickbtn{
  flex:1;min-width:260px;text-align:left;background:var(--panel);border:1px solid var(--line);
  border-radius:3px;padding:13px 16px;cursor:pointer;transition:border-color .15s,background .15s;
}
.pickbtn:hover{border-color:var(--cyan);background:var(--panel2)}
.pickbtn .name{font-size:15px;color:var(--text);word-break:break-all}
.pickbtn .name.none{color:var(--dimmer)}
.pickbtn .meta{font-size:12px;color:var(--dim);margin-top:5px}
.ghost{background:transparent;border:1px solid var(--line);border-radius:3px;padding:0 16px;
  color:var(--dim);cursor:pointer;transition:.15s;white-space:nowrap}
.ghost:hover{border-color:var(--cyan);color:var(--text)}
.specs{display:flex;flex-wrap:wrap;gap:0 22px;margin-top:12px;font-size:12px;color:var(--dim)}
.specs b{color:var(--text);font-weight:600}

/* ---- Startzeile ---- */
.runrow{display:flex;gap:14px;align-items:flex-end;flex-wrap:wrap}
.field{display:flex;flex-direction:column;gap:6px}
.field span{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--dim)}
input[type=text],input[type=number],select,textarea{
  background:var(--bg);border:1px solid var(--line);border-radius:3px;padding:10px 12px;
}
input[type=number]{width:110px}
.go{
  background:var(--amber);color:#12212a;border:none;border-radius:3px;font-weight:700;
  padding:12px 30px;cursor:pointer;letter-spacing:.1em;text-transform:uppercase;font-size:13px;
  transition:filter .15s,transform .05s;
}
.go:hover{filter:brightness(1.08)}
.go:active{transform:translateY(1px)}
.go[disabled]{opacity:.4;cursor:not-allowed}
.go.stop{background:transparent;border:1px solid var(--err);color:var(--err)}
.hint{font-size:12px;color:var(--dim);font-family:var(--sans)}
.hint.err{color:var(--err)}

/* ---- Speicherplan (Kernstueck) ---- */
.device{margin-bottom:22px}
.device:last-child{margin-bottom:0}
.devhead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;
  font-size:13px;margin-bottom:14px;flex-wrap:wrap}
.devhead .amt{color:var(--dim);font-size:12px}
.ruler{position:relative;height:15px;margin-bottom:3px}
.tick{position:absolute;top:0;transform:translateX(-50%);font-size:10px;color:var(--dimmer);
  letter-spacing:.04em;white-space:nowrap}
.tick i{display:block;width:1px;height:5px;background:var(--line);margin:2px auto 0}
.tick.edge-l{transform:none}
.tick.edge-l i{margin-left:0}
.tick.edge-r{transform:translateX(-100%)}
.tick.edge-r i{margin-right:0;margin-left:auto}
.bar{display:flex;height:26px;background:var(--empty);border:1px solid var(--line);
  border-radius:2px;overflow:hidden}
.seg{transition:width .55s cubic-bezier(.2,.7,.2,1);min-width:0}
.seg.w{background:var(--amber)}
.seg.kv{background:var(--cyan)}
.seg.res{background:var(--violet);opacity:.5}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin-top:11px;font-size:12px;color:var(--dim)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:7px;
  vertical-align:baseline}
.legend b{color:var(--text);font-weight:600}
.why{font-family:var(--sans);font-size:13.5px;line-height:1.65;color:var(--text);
  border-left:2px solid var(--amber);padding:2px 0 2px 14px;margin-top:20px}
.why p{margin:0 0 7px}
.why p:last-child{margin:0}
.why .warn{color:var(--warn)}
.settings{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.chip{border:1px solid var(--line-soft);border-radius:2px;padding:4px 10px;font-size:11.5px;
  color:var(--dim)}
.chip b{color:var(--text);font-weight:600}

/* ---- Feineinstellung ---- */
details{border:1px solid var(--line);border-radius:3px;background:var(--panel)}
summary{padding:12px 16px;cursor:pointer;font-size:11px;letter-spacing:.2em;
  text-transform:uppercase;color:var(--dim);list-style:none}
summary::-webkit-details-marker{display:none}
summary::before{content:"+ ";color:var(--amber)}
details[open] summary::before{content:"- "}
summary:hover{color:var(--text)}
.adv{padding:4px 16px 18px;border-top:1px solid var(--line-soft)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:14px 0}
.grid .field span{margin-bottom:0}
.grid input,.grid select{width:100%}
.cmd{background:var(--bg);border:1px solid var(--line-soft);border-radius:3px;padding:12px;
  font-size:12px;color:var(--dim);word-break:break-all;white-space:pre-wrap;line-height:1.7}
.togglerow{display:flex;gap:22px;flex-wrap:wrap;margin:12px 0;font-size:13px;color:var(--dim)}
label.tg{display:flex;align-items:center;gap:8px;cursor:pointer}
.dirlist{display:flex;flex-wrap:wrap;gap:7px;margin-top:8px}
.dirchip{border:1px solid var(--line-soft);border-radius:2px;padding:4px 8px;font-size:11.5px;
  color:var(--dim);display:flex;gap:8px;align-items:center}
.dirchip button{background:none;border:none;color:var(--dimmer);cursor:pointer;padding:0}
.dirchip button:hover{color:var(--err)}

/* ---- Protokoll ---- */
.log{background:#070f12;border:1px solid var(--line);border-radius:3px;height:250px;
  overflow-y:auto;padding:10px 12px;font-size:12px;line-height:1.65;resize:vertical}
.log div{white-space:pre-wrap;word-break:break-word}
.log .t{color:var(--dimmer);margin-right:9px}
.log .server{color:#a9c2c9}
.log .error{color:var(--err)}
.log .warn{color:var(--warn)}
.log .cmd{color:var(--amber);background:none;border:none;padding:0}
.log .fix{color:var(--cyan)}
.log .ok{color:var(--ok)}
.log .info{color:var(--dim)}
.log .empty{color:var(--dimmer)}

/* ---- Modal ---- */
.mask{position:fixed;inset:0;background:rgba(4,10,12,.78);display:none;z-index:50;
  padding:5vh 16px;overflow-y:auto}
.mask.on{display:block}
.modal{max-width:760px;margin:0 auto;background:var(--panel);border:1px solid var(--line);
  border-radius:4px}
.modal h2{margin:0;padding:16px 18px;font-size:11px;letter-spacing:.2em;text-transform:uppercase;
  color:var(--dim);border-bottom:1px solid var(--line-soft);display:flex;gap:12px;align-items:center}
.modal h2 button{margin-left:auto}
.modalbody{padding:16px 18px}
.search{width:100%;margin-bottom:12px}
.list{max-height:46vh;overflow-y:auto;border:1px solid var(--line-soft);border-radius:3px}
.row{display:block;width:100%;text-align:left;background:none;border:none;
  border-bottom:1px solid var(--line-soft);padding:10px 13px;cursor:pointer}
.row:last-child{border-bottom:none}
.row:hover,.row:focus{background:var(--panel2)}
.row .n{color:var(--text);word-break:break-all}
.row .d{color:var(--dimmer);font-size:11.5px;margin-top:3px;word-break:break-all}
.row .s{color:var(--cyan);font-size:11.5px}
.crumbs{font-size:12px;color:var(--dim);margin-bottom:10px;word-break:break-all}
.empty{color:var(--dimmer);padding:18px 13px;font-family:var(--sans)}
.spin{display:inline-block;width:9px;color:var(--amber)}

@media (max-width:620px){
  body{padding:0 14px 60px}
  h1{letter-spacing:.2em}
  .statusrail{margin-left:0;width:100%}
}
@media (prefers-reduced-motion:reduce){
  *{animation:none!important;transition:none!important}
}
</style>
</head>
<body>
<div class="wrap">

<header>
  <h1>llama<span class="dot">·</span>autopilot</h1>
  <span class="tagline">Modell wählen, Port wählen, starten.</span>
  <div class="statusrail">
    <span class="led" id="led"></span>
    <span id="statusText">bereit</span>
  </div>
</header>

<section>
  <p class="label">Modell</p>
  <div class="picker">
    <button class="pickbtn" id="pickBtn">
      <div class="name none" id="modelName">Kein Modell gewählt</div>
      <div class="meta" id="modelPath">Klicken zum Auswählen<span class="spin" id="scanSpin"></span></div>
    </button>
    <button class="ghost" id="browseBtn">Datei suchen …</button>
  </div>
  <div class="specs" id="modelSpecs"></div>
  <div class="hint err" id="modelError" style="display:none"></div>
</section>

<section>
  <p class="label">Start</p>
  <div class="runrow">
    <label class="field">
      <span>Port</span>
      <input type="number" id="port" min="1" max="65535" value="8080">
    </label>
    <button class="go" id="startBtn" disabled>Server starten</button>
    <div class="hint" id="runHint"></div>
  </div>
</section>

<section>
  <p class="label">Speicherplan</p>
  <div class="card" id="planCard">
    <div class="empty" style="padding:6px 0">Sobald ein Modell gewählt ist, steht hier, was wohin geladen wird.</div>
  </div>
</section>

<section>
  <details id="advanced">
    <summary>Feineinstellung</summary>
    <div class="adv">
      <div class="grid">
        <label class="field"><span>Profil</span>
          <select id="profile"></select></label>
        <label class="field"><span>llama-server</span>
          <select id="binary"></select></label>
        <label class="field"><span>Kontext (leer = automatisch)</span>
          <input type="text" id="mCtx" placeholder="auto"></label>
        <label class="field"><span>GPU-Layer (leer = automatisch)</span>
          <input type="text" id="mNgl" placeholder="auto"></label>
        <label class="field"><span>Threads (leer = automatisch)</span>
          <input type="text" id="mThreads" placeholder="auto"></label>
        <label class="field"><span>KV-Cache</span>
          <select id="mKv">
            <option value="">automatisch</option>
            <option value="f16">f16</option>
            <option value="q8_0">q8_0</option>
            <option value="q4_0">q4_0</option>
          </select></label>
      </div>
      <label class="field"><span>Zusätzliche Argumente</span>
        <input type="text" id="extraArgs" placeholder="z. B. --no-mmap"></label>
      <div class="togglerow">
        <label class="tg"><input type="checkbox" id="jinja"> Chat-Template des Modells verwenden (--jinja)</label>
        <label class="tg"><input type="checkbox" id="lan"> Im lokalen Netzwerk erreichbar</label>
      </div>
      <p class="label" style="margin-top:20px">Suchordner für Modelle</p>
      <div class="dirlist" id="dirList"></div>
      <button class="ghost" id="addDirBtn" style="margin-top:10px;padding:7px 14px">Ordner hinzufügen</button>
      <button class="ghost" id="rescanBtn" style="margin-top:10px;padding:7px 14px">Neu suchen</button>
      <p class="label" style="margin-top:20px">Kommando</p>
      <div class="cmd" id="cmdText">—</div>
      <button class="ghost" id="copyBtn" style="margin-top:10px;padding:7px 14px">Kommando kopieren</button>
    </div>
  </details>
</section>

<section>
  <p class="label">Protokoll</p>
  <div class="log" id="log"><div class="empty">Noch nichts passiert.</div></div>
</section>

</div>

<div class="mask" id="mask">
  <div class="modal">
    <h2 id="modalTitle">Modell wählen<button class="ghost" id="closeModal" style="padding:5px 12px">Schließen</button></h2>
    <div class="modalbody">
      <div id="crumbs" class="crumbs"></div>
      <input type="text" class="search" id="search" placeholder="Filtern …">
      <div class="list" id="list"></div>
    </div>
  </div>
</div>

<script>
const TOKEN = "__TOKEN__";
let S = null, logSeq = 0, mode = "models", browsePath = "", pickTarget = "model";

const $ = (id) => document.getElementById(id);

async function api(path, body) {
  const opt = { headers: { "X-Autopilot-Token": TOKEN, "Content-Type": "application/json" } };
  if (body !== undefined) { opt.method = "POST"; opt.body = JSON.stringify(body); }
  const res = await fetch(path, opt);
  if (!res.ok) { let msg = res.status; try { msg = (await res.json()).error || msg; } catch (e) {} throw new Error(msg); }
  return res.json();
}

const gb = (mb) => (mb / 1024).toFixed(mb / 1024 >= 10 ? 1 : 2) + " GB";
const gbBytes = (b) => (b / 1073741824).toFixed(b / 1073741824 >= 10 ? 1 : 2) + " GB";
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------- Zustand rendern ---------- */
function render(s) {
  S = s;
  const sv = s.server;
  const led = $("led");
  led.className = "led " + (sv.state === "ready" ? "ready" : sv.state === "starting" ? "starting" : sv.state === "error" ? "error" : "");
  $("statusText").textContent =
    sv.state === "ready" ? "läuft auf Port " + sv.port :
    sv.state === "starting" ? "startet …" :
    sv.state === "error" ? "Start fehlgeschlagen" :
    sv.state === "stopped" ? "gestoppt" : "bereit";

  // Modell
  const m = s.model;
  $("modelName").textContent = m ? m.name : "Kein Modell gewählt";
  $("modelName").className = "name" + (m ? "" : " none");
  const scanning = s.scan.models === "running";
  $("scanSpin").textContent = scanning ? " ·suche·" : "";
  $("modelPath").firstChild.nodeValue = m ? m.path : (s.models.length ? s.models.length + " Modelle gefunden – klicken zum Auswählen" : "Klicken zum Auswählen");

  const specs = $("modelSpecs");
  if (m) {
    const bits = [
      ["Größe", gbBytes(m.size_bytes) + (m.shards > 1 ? " · " + m.shards + " Teile" : "")],
      ["Quant", m.quant], ["Layer", m.n_layer], ["Architektur", m.arch],
      ["Trainingskontext", m.n_ctx_train ? m.n_ctx_train.toLocaleString("de-DE") : "?"],
    ];
    if (m.is_moe) bits.push(["Experten", m.n_expert + " (" + m.n_expert_used + " aktiv)"]);
    specs.innerHTML = bits.map(b => "<span>" + b[0] + " <b>" + esc(b[1]) + "</b></span>").join("");
  } else specs.innerHTML = "";
  $("modelError").style.display = s.model_error ? "block" : "none";
  $("modelError").textContent = s.model_error || "";

  // Start
  if (document.activeElement !== $("port")) $("port").value = s.config.port;
  const btn = $("startBtn");
  const running = sv.running;
  btn.textContent = running ? "Server stoppen" : "Server starten";
  btn.className = "go" + (running ? " stop" : "");
  btn.disabled = !running && (!m || !s.binary);
  let hint = "";
  if (!s.binary) hint = s.scan.binary === "running" ? "llama-server wird gesucht …" : "llama-server nicht gefunden – Pfad unter Feineinstellung wählen.";
  else if (sv.state === "ready") hint = '<a href="#" id="openUi">Weboberfläche öffnen</a> · ' + esc(sv.url);
  else if (m && s.plan) hint = "Startet mit " + s.plan.ctx.toLocaleString("de-DE") + " Token Kontext.";
  $("runHint").innerHTML = hint;
  $("runHint").className = "hint" + (!s.binary && s.scan.binary !== "running" ? " err" : "");
  const openUi = $("openUi");
  if (openUi) openUi.onclick = (e) => { e.preventDefault(); api("/api/open", { url: sv.url }); };

  renderPlan(s);

  // Feineinstellung
  const prof = $("profile");
  if (prof.options.length !== Object.keys(s.profiles).length) {
    prof.innerHTML = Object.entries(s.profiles).map(([k, v]) => '<option value="' + k + '">' + esc(v.label) + "</option>").join("");
  }
  prof.value = s.config.profile;
  const bin = $("binary");
  const binKey = s.binaries.map(b => b.path).join("|");
  if (bin.dataset.key !== binKey) {
    bin.dataset.key = binKey;
    bin.innerHTML = s.binaries.map(b => '<option value="' + esc(b.path) + '">' + esc(b.path) + "</option>").join("")
      || '<option value="">nichts gefunden</option>';
  }
  if (s.binary) bin.value = s.binary;
  if (document.activeElement !== $("extraArgs")) $("extraArgs").value = s.config.extra_args || "";
  $("jinja").checked = !!s.config.jinja;
  $("lan").checked = !!s.config.expose_lan;
  const man = s.config.manual || {};
  [["mCtx", "ctx"], ["mNgl", "ngl"], ["mThreads", "threads"]].forEach(([id, key]) => {
    if (document.activeElement !== $(id)) $(id).value = man[key] != null ? man[key] : "";
  });
  $("mKv").value = man.kv_type || "";
  $("dirList").innerHTML = s.model_dirs.map(d =>
    '<span class="dirchip">' + esc(d) + '<button data-dir="' + esc(d) + '" title="Entfernen">×</button></span>').join("");
  $("dirList").querySelectorAll("button").forEach(b => {
    b.onclick = () => api("/api/remove_dir", { path: b.dataset.dir }).then(refresh);
  });
  $("cmdText").textContent = s.command_text || "—";
}

/* ---------- Speicherplan ---------- */
function renderPlan(s) {
  const card = $("planCard");
  const p = s.plan, m = s.model;
  if (!p || !m) {
    card.innerHTML = '<div class="empty" style="padding:6px 0">Sobald ein Modell gewählt ist, steht hier, was wohin geladen wird.</div>';
    return;
  }
  let html = "";
  if (p.devices && p.devices.length) {
    p.devices.forEach(d => {
      const total = d.total_mb || 1;
      const used = (d.total_mb - d.free_mb);
      const seg = (v) => Math.max(0, Math.min(100, v / total * 100));
      html += '<div class="device">'
        + '<div class="devhead"><span><b>' + esc(d.name) + "</b></span>"
        + '<span class="amt">' + gb(d.weights_mb + d.kv_mb) + " geplant · "
        + gb(d.free_mb) + " frei · " + gb(total) + " gesamt</span></div>"
        + ruler(total)
        + '<div class="bar">'
        + '<div class="seg w" style="width:' + seg(d.weights_mb) + '%"></div>'
        + '<div class="seg kv" style="width:' + seg(d.kv_mb) + '%"></div>'
        + '<div class="seg res" style="width:' + seg(d.reserve_mb + used) + '%"></div>'
        + "</div>"
        + '<div class="legend">'
        + item("var(--amber)", "Gewichte", gb(d.weights_mb))
        + item("var(--cyan)", "KV-Cache", gb(d.kv_mb))
        + item("var(--violet)", "Puffer + belegt", gb(d.reserve_mb + used))
        + item("var(--empty)", "frei", gb(Math.max(0, total - used - d.reserve_mb - d.weights_mb - d.kv_mb)))
        + "</div></div>";
    });
  }
  if (p.weights_cpu_mb > 1 || p.mode === "cpu") {
    const ram = s.hardware ? s.hardware.ram_total_mb : 0;
    html += '<div class="device"><div class="devhead"><span><b>Arbeitsspeicher (CPU)</b></span>'
      + '<span class="amt">' + gb(p.weights_cpu_mb + p.kv_cpu_mb) + " von " + gb(ram) + "</span></div>"
      + ruler(ram)
      + '<div class="bar"><div class="seg w" style="width:' + (p.weights_cpu_mb / (ram || 1) * 100) + '%"></div>'
      + '<div class="seg kv" style="width:' + (p.kv_cpu_mb / (ram || 1) * 100) + '%"></div></div>'
      + '<div class="legend">' + item("var(--amber)", "Gewichte", gb(p.weights_cpu_mb))
      + item("var(--cyan)", "KV-Cache", gb(p.kv_cpu_mb)) + "</div></div>";
  }

  html += '<div class="why">' + p.reasons.map(r => "<p>" + esc(r) + "</p>").join("")
    + p.warnings.map(w => '<p class="warn">' + esc(w) + "</p>").join("")
    + (m.notes || []).map(n => '<p class="warn">' + esc(n) + "</p>").join("") + "</div>";

  const chips = [
    ["Kontext", p.ctx.toLocaleString("de-DE")],
    ["GPU-Layer", p.ngl > m.n_layer ? "alle " + m.n_layer : p.ngl + " / " + m.n_layer],
    ["KV-Cache", p.kv_type],
    ["Threads", p.threads],
    ["Batch", p.batch + " / " + p.ubatch],
  ];
  if (p.flash_attn) chips.push(["Flash Attention", "an"]);
  if (p.n_cpu_moe) chips.push(["Experten auf CPU", p.n_cpu_moe + " Layer"]);
  if (p.tensor_split) chips.push(["Verteilung", p.tensor_split]);
  html += '<div class="settings">' + chips.map(c => '<span class="chip">' + c[0] + " <b>" + esc(c[1]) + "</b></span>").join("") + "</div>";
  card.innerHTML = html;
}

function item(color, name, value) {
  return '<span><i style="background:' + color + '"></i>' + name + " <b>" + value + "</b></span>";
}

function ruler(totalMb) {
  const totalGb = totalMb / 1024;
  if (!totalGb || totalGb < 1) return '<div class="ruler"></div>';
  let step = 4;
  if (totalGb > 100) step = 32; else if (totalGb > 48) step = 16; else if (totalGb > 20) step = 8;
  let out = '<div class="ruler"><span class="tick edge-l" style="left:0">0<i></i></span>';
  for (let g = step; g < totalGb - step * 0.4; g += step) {
    out += '<span class="tick" style="left:' + (g / totalGb * 100) + '%">' + g + "<i></i></span>";
  }
  out += '<span class="tick edge-r" style="left:100%">' + Math.round(totalGb * 10) / 10
       + ' GB<i></i></span></div>';
  return out;
}

/* ---------- Protokoll ---------- */
async function pollLogs() {
  try {
    const r = await api("/api/logs?since=" + logSeq);
    if (r.lines && r.lines.length) {
      const box = $("log");
      if (box.querySelector(".empty")) box.innerHTML = "";
      const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
      r.lines.forEach(l => {
        logSeq = Math.max(logSeq, l.id);
        const d = document.createElement("div");
        d.className = l.kind;
        d.innerHTML = '<span class="t">' + l.t + "</span>" + esc(l.text);
        box.appendChild(d);
      });
      while (box.childNodes.length > 1200) box.removeChild(box.firstChild);
      if (atBottom) box.scrollTop = box.scrollHeight;
    }
    if (S && r.server && r.server.state !== S.server.state) refresh();
  } catch (e) { /* still weiter */ }
}

/* ---------- Auswahl-Dialog ---------- */
function openModal(kind) {
  mode = kind;
  $("mask").classList.add("on");
  $("search").value = "";
  $("modalTitle").firstChild.nodeValue = kind === "models" ? "Modell wählen" :
    (pickTarget === "dir" ? "Ordner wählen" : "GGUF-Datei suchen");
  if (kind === "models") { $("crumbs").textContent = ""; renderModels(""); $("search").focus(); }
  else loadBrowse(browsePath || (S && S.model ? S.model.path.replace(/[\\\/][^\\\/]*$/, "") : ""));
}

function closeModal() { $("mask").classList.remove("on"); }

function renderModels(filter) {
  const f = filter.toLowerCase();
  const items = (S.models || []).filter(m => m.name.toLowerCase().includes(f) || m.path.toLowerCase().includes(f));
  const list = $("list");
  if (!items.length) {
    list.innerHTML = '<div class="empty">' + (S.scan.models === "running"
      ? "Es wird noch gesucht …"
      : "Keine GGUF-Dateien gefunden. Über „Datei suchen …“ einen Ordner öffnen oder unter Feineinstellung einen Suchordner ergänzen.") + "</div>";
    return;
  }
  list.innerHTML = items.slice(0, 400).map(m =>
    '<button class="row" data-path="' + esc(m.path) + '"><div class="n">' + esc(m.name)
    + ' <span class="s">' + gbBytes(m.size_bytes) + "</span></div>"
    + '<div class="d">' + esc(m.dir) + "</div></button>").join("");
  list.querySelectorAll(".row").forEach(r => r.onclick = () => choose(r.dataset.path));
}

async function loadBrowse(path) {
  const r = await api("/api/browse?path=" + encodeURIComponent(path || ""));
  browsePath = r.path;
  $("crumbs").textContent = r.path + (r.error ? "  —  " + r.error : "");
  const list = $("list");
  let html = "";
  if (pickTarget === "dir") {
    html += '<button class="row" data-use="' + esc(r.path) + '"><div class="n" style="color:var(--amber)">Diesen Ordner verwenden</div><div class="d">' + esc(r.path) + "</div></button>";
  }
  (r.drives || []).forEach(d => { html += '<button class="row" data-dir="' + esc(d.path) + '"><div class="n">' + esc(d.name) + "</div></button>"; });
  if (r.parent) html += '<button class="row" data-dir="' + esc(r.parent) + '"><div class="n">.. übergeordneter Ordner</div></button>';
  (r.dirs || []).forEach(d => { html += '<button class="row" data-dir="' + esc(d.path) + '"><div class="n">' + esc(d.name) + "/</div></button>"; });
  if (pickTarget !== "dir") (r.files || []).forEach(f => {
    html += '<button class="row" data-path="' + esc(f.path) + '"><div class="n">' + esc(f.name)
      + ' <span class="s">' + gbBytes(f.size_bytes) + "</span></div></button>";
  });
  list.innerHTML = html || '<div class="empty">Leerer Ordner.</div>';
  list.querySelectorAll("[data-dir]").forEach(b => b.onclick = () => loadBrowse(b.dataset.dir));
  list.querySelectorAll("[data-path]").forEach(b => b.onclick = () => choose(b.dataset.path));
  list.querySelectorAll("[data-use]").forEach(b => b.onclick = async () => {
    await api("/api/add_dir", { path: b.dataset.use }); closeModal(); refresh();
  });
}

async function choose(path) {
  closeModal();
  $("modelName").textContent = "wird gelesen …";
  const r = await api("/api/select_model", { path });
  render(r.state);
}

/* ---------- Einstellungen speichern ---------- */
let saveTimer = null;
function saveSettings(extra) {
  clearTimeout(saveTimer);
  const payload = Object.assign({
    port: parseInt($("port").value || "8080", 10),
    profile: $("profile").value,
    extra_args: $("extraArgs").value,
    jinja: $("jinja").checked,
    expose_lan: $("lan").checked,
    manual: {
      ctx: $("mCtx").value.trim(), ngl: $("mNgl").value.trim(),
      threads: $("mThreads").value.trim(), kv_type: $("mKv").value,
    },
  }, extra || {});
  saveTimer = setTimeout(() => api("/api/settings", payload).then(r => render(r.state)).catch(() => {}), 250);
}

async function refresh() {
  try { render(await api("/api/state")); } catch (e) {}
}

/* ---------- Ereignisse ---------- */
$("pickBtn").onclick = () => openModal("models");
$("browseBtn").onclick = async () => {
  pickTarget = "model";
  try {
    const r = await api("/api/pick", { kind: "file" });
    if (r.ok && r.path) { choose(r.path); return; }
  } catch (e) {}
  openModal("browse");
};
$("addDirBtn").onclick = async () => {
  pickTarget = "dir";
  try {
    const r = await api("/api/pick", { kind: "dir" });
    if (r.ok && r.path) { await api("/api/add_dir", { path: r.path }); refresh(); return; }
  } catch (e) {}
  openModal("browse");
};
$("rescanBtn").onclick = () => api("/api/rescan", { what: "all" }).then(() => setTimeout(refresh, 400));
$("closeModal").onclick = closeModal;
$("mask").onclick = (e) => { if (e.target === $("mask")) closeModal(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
$("search").oninput = (e) => { if (mode === "models") renderModels(e.target.value); };
$("copyBtn").onclick = () => {
  const t = $("cmdText").textContent;
  navigator.clipboard ? navigator.clipboard.writeText(t) : null;
  $("copyBtn").textContent = "kopiert";
  setTimeout(() => $("copyBtn").textContent = "Kommando kopieren", 1400);
};
["port", "extraArgs", "mCtx", "mNgl", "mThreads"].forEach(id => $(id).oninput = () => saveSettings());
["profile", "mKv", "jinja", "lan"].forEach(id => $(id).onchange = () => saveSettings());
$("binary").onchange = () => saveSettings({ binary: $("binary").value });

$("startBtn").onclick = async () => {
  const btn = $("startBtn");
  btn.disabled = true;
  try {
    if (S && S.server.running) { await api("/api/stop", {}); }
    else {
      const r = await api("/api/start", {});
      if (!r.ok) {
        $("runHint").className = "hint err";
        $("runHint").textContent = r.error || "Start fehlgeschlagen.";
        if (r.suggest_port) $("port").value = r.suggest_port;
      }
    }
  } catch (e) {
    $("runHint").className = "hint err";
    $("runHint").textContent = String(e.message || e);
  }
  btn.disabled = false;
  refresh();
};

function tick() {
  const busy = S && (S.server.running || S.server.state === "starting");
  pollLogs();
  setTimeout(tick, busy ? 900 : 3000);
}
refresh();
setInterval(refresh, 3000);
tick();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------

BANNER = r"""
  llama-autopilot %s
  --------------------------------------------------
"""


def bootstrap() -> None:
    """Hardware, Binary und Modelle im Hintergrund einsammeln."""
    STATE.refresh_hardware()

    def work() -> None:
        STATE.scan_binaries()
        STATE.scan_models()
        last = CONFIG.get("last_model") or ""
        if last and Path(last).exists() and not STATE.model:
            STATE.select_model(last)
        elif STATE.model:
            STATE.replan()

    threading.Thread(target=work, daemon=True).start()


def parse_args(argv: List[str]) -> Dict[str, Any]:
    opts: Dict[str, Any] = {"ui_port": 8777, "browser": True, "model": "", "port": 0}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--ui-port", "-u") and i + 1 < len(argv):
            opts["ui_port"] = int(argv[i + 1]); i += 1
        elif a in ("--port", "-p") and i + 1 < len(argv):
            opts["port"] = int(argv[i + 1]); i += 1
        elif a in ("--model", "-m") and i + 1 < len(argv):
            opts["model"] = argv[i + 1]; i += 1
        elif a in ("--no-browser", "-n"):
            opts["browser"] = False
        elif a in ("--help", "-h"):
            print(__doc__)
            print("Optionen:")
            print("  -m, --model PFAD     GGUF-Datei direkt vorauswählen")
            print("  -p, --port N         Port für llama-server (Standard 8080)")
            print("  -u, --ui-port N      Port für diese Oberfläche (Standard 8777)")
            print("  -n, --no-browser     Browser nicht automatisch öffnen")
            sys.exit(0)
        i += 1
    return opts


def main() -> int:
    global SESSION_TOKEN
    opts = parse_args(sys.argv[1:])
    SESSION_TOKEN = os.urandom(24).hex()

    if opts["port"]:
        CONFIG.set("port", opts["port"])
        CONFIG.save()

    sys.stdout.write(BANNER % APP_VERSION)
    bootstrap()

    if opts["model"]:
        threading.Thread(target=STATE.select_model, args=(opts["model"],), daemon=True).start()

    ui_port = opts["ui_port"]
    if not port_is_free(ui_port):
        ui_port = free_port(ui_port + 1)

    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", ui_port), Handler)
    except OSError as exc:
        sys.stderr.write("  Oberfläche konnte nicht starten: %s\n" % exc)
        return 1
    httpd.daemon_threads = True

    url = "http://127.0.0.1:%d/?t=%s" % (ui_port, SESSION_TOKEN[:8])
    sys.stdout.write("  Oberfläche:  http://127.0.0.1:%d\n" % ui_port)
    sys.stdout.write("  Konfiguration: %s\n" % (config_dir() / "config.json"))
    sys.stdout.write("  Beenden mit Strg+C\n\n")
    sys.stdout.flush()

    if opts["browser"]:
        threading.Timer(0.6, lambda: webbrowser.open("http://127.0.0.1:%d" % ui_port)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        sys.stdout.write("\n  Beende ...\n")
    finally:
        if SERVER.is_running():
            SERVER.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
