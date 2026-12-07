"""Executing generated code in Windows Sandbox, one bundle per micro-dataset.

The target machine has Windows Sandbox, so that is what this project uses.
Docker stays available for whoever wants it, but nothing here requires it: a
research prototype should not force a container runtime onto a machine that
already ships a disposable VM.

The shape follows the production path in the EvoGenesis App Creator rather than
inventing a second, incompatible sandbox:

    bundle  ->  .wsb  ->  Windows Sandbox  ->  result.json  ->  host intake

Three mapped folders and no network::

    input\\    read-only   the host-owned runner, the programs, the cases,
                          the run manifest, the runtime expectation
    runtime\\  read-only   a verified embedded CPython
    output\\   read-write  nothing but result artifacts

What the input folder must never contain is as much of the design as what it
does: no API keys, no model weights, no run history, no teacher configuration,
no writable project directory.  :func:`audit_bundle` checks that, and it is not
advisory -- a bundle that fails the audit is not launched.

**One sandbox per micro-dataset.**  Starting a Windows Sandbox costs seconds of
VM boot; doing that per training example would cost more than the training.  The
whole round's candidate set goes in as one batch, optionally split into a few
fixed batches.

**Everything is bound.**  The result carries the bundle id and the digest of
each program it ran.  On intake the host checks that the result belongs to the
run it prepared, that the digests match the examples it sent, and that no result
is missing.  An example whose result is absent is rejected -- never accepted on
the grounds that nothing said otherwise.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .backends import ExecutionBackend, ExecutionLimits, RawExecution

__all__ = ["SandboxBundle", "ExampleResult", "BatchOutcome", "WindowsSandboxBackend",
           "RestrictedHostBackend", "build_bundle", "write_wsb", "audit_bundle",
           "intake_results", "verify_runtime", "INNER_RUNNER", "FORBIDDEN_NAMES",
           "RESULT_FILE", "PREFLIGHT_FILE", "MANIFEST_FILE", "SANDBOX_MODES"]

SANDBOX_MODES = ("windows_sandbox", "restricted_host")

MANIFEST_FILE = "run_manifest.json"
RUNTIME_EXPECTATION_FILE = "runtime_expectation.json"
RESULT_FILE = "result.json"
#: Written by the logon command before the batch starts: guest OS build,
#: application-control state, runtime copy and interpreter launch.  When no
#: result.json appears this file is what tells a timeout from a policy block.
PREFLIGHT_FILE = "preflight.json"
RUNNER_FILE = "inner_runner.py"

#: Names that must never appear anywhere under the input folder.  The check is
#: on the *bundle*, before it is mounted, because once the folder is mapped the
#: sandbox can read all of it.
FORBIDDEN_NAMES = (
    ".env", "credentials", "secrets", "id_rsa", "id_ed25519", "teachers.yaml",
    "history.sqlite", "adapter_model.safetensors", "pytorch_model.bin",
    "model.safetensors", "preregistration.json", "experiment.json",
)
FORBIDDEN_SUFFIXES = (".pem", ".key", ".pfx", ".gguf", ".safetensors", ".bin",
                      ".ckpt", ".pt", ".sqlite", ".env")
#: Substrings in file *contents* that mean a secret slipped into the bundle.
SECRET_MARKERS = ("api_key", "apikey", "authorization:", "bearer ", "secret_key",
                  "password=", "-----begin private key-----")


# --------------------------------------------------------------------------
# the inner runner: host-owned, never model-generated
# --------------------------------------------------------------------------

INNER_RUNNER = r'''"""Runs inside Windows Sandbox.  Written by the host, hashed into the manifest.

Order of business, and the order matters:

1. copy the read-only runtime onto the sandbox's own disk, because a mapped
   folder is not a place to execute an interpreter from;
2. prove the runtime is the one the host expects -- digest first, then that it
   can actually import;
3. only then run any program from the input folder;
4. write one result.json into the output folder, bound to the run manifest.

Nothing here trusts a program it runs.  Each one is a separate child process
with its own timeout, and a child that hangs is killed and recorded as a
timeout rather than being waited on.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

INPUT = "C:\\sandbox\\input"
RUNTIME = "C:\\sandbox\\runtime"
OUTPUT = "C:\\sandbox\\output"
LOCAL_RUNTIME = "C:\\local_runtime"
LOCAL_WORK = "C:\\local_work"


def digest_tree(root):
    entries = {}
    for base, _dirs, files in os.walk(root):
        for name in sorted(files):
            path = os.path.join(base, name)
            relative = os.path.relpath(path, root).replace("\\", "/")
            hasher = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(block)
            entries[relative] = hasher.hexdigest()
    return entries


def combined(entries):
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True).encode("utf-8")).hexdigest()


def main():
    started = time.time()
    report = {"schema": "cooperative-distillation-sandbox-result-v1",
              "runtime": {}, "examples": [], "errors": []}
    try:
        manifest = json.load(open(os.path.join(INPUT, "run_manifest.json"),
                                  encoding="utf-8"))
        expectation = json.load(open(os.path.join(INPUT, "runtime_expectation.json"),
                                     encoding="utf-8"))
    except Exception as exc:
        report["errors"].append("cannot read the manifest: %r" % (exc,))
        _write(report)
        return 2

    report["bundle_id"] = manifest.get("bundle_id")
    report["manifest_digest"] = manifest.get("manifest_digest")

    # 1. the runtime is copied out of the read-only mount before it is used
    try:
        if os.path.isdir(LOCAL_RUNTIME):
            shutil.rmtree(LOCAL_RUNTIME, ignore_errors=True)
        shutil.copytree(RUNTIME, LOCAL_RUNTIME)
        os.makedirs(LOCAL_WORK, exist_ok=True)
    except Exception as exc:
        report["errors"].append("cannot stage the runtime: %r" % (exc,))
        _write(report)
        return 2

    # 2. identity, then capability
    entries = digest_tree(LOCAL_RUNTIME)
    actual = combined(entries)
    expected = expectation.get("runtime_digest")
    report["runtime"] = {"digest": actual, "expected": expected,
                         "files": len(entries),
                         "digest_matches": bool(expected) and actual == expected}
    interpreter = os.path.join(LOCAL_RUNTIME, expectation.get("interpreter")
                               or "python.exe")
    report["runtime"]["interpreter"] = interpreter
    if not report["runtime"]["digest_matches"]:
        report["errors"].append(
            "runtime digest mismatch: expected %s, found %s" % (expected, actual))
        _write(report)
        return 3
    try:
        probe = subprocess.run(
            [interpreter, "-I", "-S", "-c",
             "import json,sys,ast,math; print(json.dumps({'v': sys.version}))"],
            capture_output=True, text=True, timeout=120)
        report["runtime"]["import_ok"] = probe.returncode == 0
        report["runtime"]["probe"] = (probe.stdout or probe.stderr or "")[:400]
    except Exception as exc:
        report["runtime"]["import_ok"] = False
        report["runtime"]["probe"] = repr(exc)
    if not report["runtime"].get("import_ok"):
        report["errors"].append("the runtime could not import the standard library")
        _write(report)
        return 3

    # 3. every program, one child each, one timeout each
    harness = os.path.join(INPUT, "programs", "_harness.py")
    for example in manifest.get("examples", []):
        report["examples"].append(run_one(interpreter, harness, example))

    report["seconds"] = round(time.time() - started, 2)
    report["completed"] = True
    _write(report)
    return 0


def run_one(interpreter, harness, example):
    example_id = example.get("example_id")
    row = {"example_id": example_id, "syntax_valid": False, "tests_run": 0,
           "tests_passed": 0, "timeout": False, "exit_code": None,
           "accepted": False, "program_digest": example.get("program_digest"),
           "case_digest": example.get("case_digest")}
    program = os.path.join(INPUT, "programs", "%s.py" % example_id)
    cases = os.path.join(INPUT, "cases", "%s.json" % example_id)
    work = os.path.join(LOCAL_WORK, str(example_id))
    try:
        os.makedirs(work, exist_ok=True)
        shutil.copyfile(program, os.path.join(work, "solution.py"))
        shutil.copyfile(harness, os.path.join(work, "_harness.py"))
        source = open(program, encoding="utf-8").read()
    except Exception as exc:
        row["detail"] = "cannot stage the example: %r" % (exc,)
        return row

    row["program_digest_actual"] = hashlib.sha256(
        source.encode("utf-8")).hexdigest()
    try:
        import ast as _ast
        _ast.parse(source)
        row["syntax_valid"] = True
    except SyntaxError as exc:
        row["detail"] = "syntax error: %s" % exc
        return row

    spec = open(cases, encoding="utf-8").read()
    timeout = float(example.get("timeout_seconds") or 10.0)
    try:
        proc = subprocess.run([interpreter, "-I", "-S", "_harness.py", spec],
                              cwd=work, capture_output=True, text=True,
                              timeout=timeout)
        row["exit_code"] = proc.returncode
        payload = _last_json(proc.stdout)
        if payload is None:
            row["detail"] = "the harness produced no parseable result"
            row["stderr"] = (proc.stderr or "")[:600]
            return row
        results = payload.get("results", [])
        row["tests_run"] = len(results)
        row["tests_passed"] = sum(1 for r in results if r.get("passed"))
        row["import_ok"] = bool(payload.get("import_ok"))
        row["failed_tests"] = [r.get("id") for r in results if not r.get("passed")]
        row["accepted"] = bool(
            row["import_ok"] and row["tests_run"] > 0
            and row["tests_passed"] == row["tests_run"])
    except subprocess.TimeoutExpired:
        row["timeout"] = True
        row["detail"] = "exceeded %.1f s" % timeout
    except Exception as exc:
        row["detail"] = "runner error: %r" % (exc,)
    return row


def _last_json(text):
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def _write(report):
    try:
        os.makedirs(OUTPUT, exist_ok=True)
        with open(os.path.join(OUTPUT, "result.json"), "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(main())
'''


# --------------------------------------------------------------------------
# digests
# --------------------------------------------------------------------------

def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def digest_tree(root: Path) -> Dict[str, str]:
    """Per-file SHA-256 of a directory, keyed by forward-slash relative path."""
    entries: Dict[str, str] = {}
    if not root.is_dir():
        return entries
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(block)
        entries[path.relative_to(root).as_posix()] = hasher.hexdigest()
    return entries


def combined_digest(entries: Mapping[str, str]) -> str:
    return _sha256_text(json.dumps(dict(entries), sort_keys=True))


# --------------------------------------------------------------------------
# runtime verification
# --------------------------------------------------------------------------

def verify_runtime(runtime_dir: str | Path, *, expected_digest: str = "",
                   interpreter: str = "python.exe",
                   require_signature: bool = False) -> Dict[str, Any]:
    """Is this the embedded CPython the run was registered against?

    Two independent questions, kept apart on purpose.  The digest answers "is
    this the same tree of bytes"; Authenticode answers "did Microsoft sign this
    executable".  Only the first is available off Windows, and a report that
    conflated them would claim more than it checked.
    """
    root = Path(runtime_dir)
    out: Dict[str, Any] = {"runtime_dir": str(root), "interpreter": interpreter,
                           "present": root.is_dir()}
    if not root.is_dir():
        # Same shape as the normal return: callers read "problems" and
        # "signature" unconditionally, so a missing directory must not turn
        # the availability check itself into a KeyError.
        out.update({"ok": False, "interpreter_present": False,
                    "digest_matches": False,
                    "signature": {"checked": False, "status": "not checked",
                                  "note": "no runtime directory to check"},
                    "problems": ["the runtime directory does not exist: %s" % root],
                    "reason": "the runtime directory does not exist"})
        return out
    entries = digest_tree(root)
    digest = combined_digest(entries)
    out.update({"files": len(entries), "runtime_digest": digest,
                "expected_digest": expected_digest or None,
                "digest_matches": (not expected_digest) or digest == expected_digest})
    executable = root / interpreter
    out["interpreter_present"] = executable.is_file()

    signature = {"checked": False, "status": "not checked",
                 "note": "Authenticode can only be checked on Windows"}
    if os.name == "nt" and executable.is_file():
        signature = _authenticode(executable)
    out["signature"] = signature
    problems: List[str] = []
    if not out["digest_matches"]:
        problems.append("runtime digest %s does not match the expected %s"
                        % (digest[:16], str(expected_digest)[:16]))
    if not out["interpreter_present"]:
        problems.append("%s is not in the runtime directory" % interpreter)
    if require_signature and signature.get("status") != "Valid":
        problems.append("the interpreter is not validly signed (%s)"
                        % signature.get("status"))
    out["problems"] = problems
    out["ok"] = not problems
    return out


def _authenticode(executable: Path) -> Dict[str, Any]:   # pragma: no cover - Windows
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        # PATH is not always complete (service accounts, stripped-down
        # shells); Windows PowerShell has a fixed home, use it directly.
        candidate = Path(os.environ.get("SystemRoot", r"C:\Windows")) / \
            "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if candidate.is_file():
            shell = str(candidate)
    if not shell:
        return {"checked": False, "status": "unavailable",
                "note": "no powershell or pwsh found (PATH and SystemRoot)"}
    try:
        proc = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-Command",
             "(Get-AuthenticodeSignature -FilePath '%s' | "
             "Select-Object -Property Status,SignerCertificate | "
             "ConvertTo-Json -Compress)" % executable],
            capture_output=True, text=True, timeout=120)
        payload = json.loads(proc.stdout or "{}")
        return {"checked": True, "status": str(payload.get("Status", "Unknown")),
                "raw": (proc.stdout or "")[:400]}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"checked": False, "status": "error", "note": repr(exc)}


# --------------------------------------------------------------------------
# the bundle
# --------------------------------------------------------------------------

@dataclass
class SandboxBundle:
    """An immutable input folder, a writable output folder, and a .wsb."""

    root: Path
    bundle_id: str
    manifest: Dict[str, Any]
    examples: List[Dict[str, Any]] = field(default_factory=list)
    runtime_dir: str = ""
    wsb_path: Optional[Path] = None

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    def as_dict(self) -> Dict[str, Any]:
        return {"bundle_id": self.bundle_id, "root": str(self.root),
                "input_dir": str(self.input_dir), "output_dir": str(self.output_dir),
                "runtime_dir": self.runtime_dir,
                "wsb": str(self.wsb_path) if self.wsb_path else None,
                "examples": len(self.examples),
                "manifest_digest": self.manifest.get("manifest_digest")}


def build_bundle(examples: Sequence[Mapping[str, Any]], *,
                 harness: str, runtime_dir: str | Path = "",
                 runtime_digest: str = "", interpreter: str = "python.exe",
                 timeout_seconds: float = 10.0, root: Optional[Path] = None,
                 bundle_id: str = "") -> SandboxBundle:
    """Lay out one micro-dataset as a sandbox input folder.

    ``examples`` are ``{example_id, code, entry_point, tests}``.  Each becomes a
    program file and a case file, and both are digested into the manifest so the
    result can be tied back to exactly what was sent.
    """
    base = Path(root or tempfile.mkdtemp(prefix="cdist_wsb_"))
    input_dir, output_dir = base / "input", base / "output"
    (input_dir / "programs").mkdir(parents=True, exist_ok=True)
    (input_dir / "cases").mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    (input_dir / "programs" / "_harness.py").write_text(harness, encoding="utf-8")
    (input_dir / RUNNER_FILE).write_text(INNER_RUNNER, encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    for example in examples:
        example_id = str(example.get("example_id") or "").strip()
        if not example_id or "/" in example_id or "\\" in example_id \
                or example_id in (".", ".."):
            raise ValueError("unusable example_id: %r" % example.get("example_id"))
        code = str(example.get("code") or "")
        cases = list(example.get("tests") or [])
        spec = json.dumps({"entry_point": example.get("entry_point") or "",
                           "tests": cases}, sort_keys=True)
        (input_dir / "programs" / ("%s.py" % example_id)).write_text(
            code, encoding="utf-8")
        (input_dir / "cases" / ("%s.json" % example_id)).write_text(
            spec, encoding="utf-8")
        rows.append({
            "example_id": example_id,
            "entry_point": example.get("entry_point") or "",
            "program_digest": _sha256_text(code),
            "case_digest": _sha256_text(spec),
            "required_tests": len(cases),
            "timeout_seconds": float(example.get("timeout_seconds")
                                     or timeout_seconds),
        })

    identifier = bundle_id or ("bundle-%s" % _sha256_text(
        json.dumps(rows, sort_keys=True))[:16])
    manifest: Dict[str, Any] = {
        "schema": "cooperative-distillation-sandbox-manifest-v1",
        "bundle_id": identifier,
        "examples": rows,
        "runner_digest": _sha256_text(INNER_RUNNER),
        "harness_digest": _sha256_text(harness),
        "interpreter": interpreter,
        "timeout_seconds": float(timeout_seconds),
        "note": ("one sandbox run per micro-dataset; every example below is "
                 "executed by the host-owned runner inside that one run"),
    }
    manifest["manifest_digest"] = _sha256_text(
        json.dumps({k: v for k, v in manifest.items() if k != "manifest_digest"},
                   sort_keys=True))
    (input_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    expectation = {"runtime_digest": runtime_digest, "interpreter": interpreter,
                   "note": ("the inner runner refuses to execute anything if the "
                            "runtime it finds does not match this digest")}
    (input_dir / RUNTIME_EXPECTATION_FILE).write_text(
        json.dumps(expectation, indent=2, sort_keys=True), encoding="utf-8")

    return SandboxBundle(root=base, bundle_id=identifier, manifest=manifest,
                         examples=rows, runtime_dir=str(runtime_dir or ""))


def audit_bundle(bundle: SandboxBundle) -> Dict[str, Any]:
    """Refuse to mount an input folder that carries more than it should.

    A mapped folder is readable in full by whatever runs in the sandbox.  The
    point of the audit is that the decision about what crosses that boundary is
    made once, explicitly, on a directory nobody else writes to.
    """
    problems: List[str] = []
    allowed_top = {"programs", "cases", MANIFEST_FILE, RUNTIME_EXPECTATION_FILE,
                   RUNNER_FILE}
    input_dir = bundle.input_dir
    for path in sorted(input_dir.rglob("*")):
        relative = path.relative_to(input_dir)
        if relative.parts and relative.parts[0] not in allowed_top:
            problems.append("unexpected entry in the input folder: %s" % relative)
        if not path.is_file():
            continue
        name = path.name.lower()
        if name in FORBIDDEN_NAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append("forbidden file in the input folder: %s" % relative)
            continue
        if path.stat().st_size > 4 * 1024 * 1024:
            problems.append("suspiciously large file in the input folder: %s"
                            % relative)
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:                          # pragma: no cover - defensive
            continue
        # the inner runner legitimately mentions none of these; a program that
        # does is carrying a credential into the sandbox
        for marker in SECRET_MARKERS:
            if marker in text and path.name != RUNNER_FILE:
                problems.append("possible credential in %s (%r)" % (relative, marker))
                break

    if not (input_dir / MANIFEST_FILE).is_file():
        problems.append("the run manifest is missing")
    if bundle.output_dir.exists() and any(bundle.output_dir.iterdir()):
        problems.append("the output folder is not empty before the run")
    return {"ok": not problems, "problems": problems,
            "input_dir": str(input_dir), "examples": len(bundle.examples)}


# --------------------------------------------------------------------------
# the .wsb configuration
# --------------------------------------------------------------------------

def _xml_escape(text: str) -> str:
    """Escape a string for XML character data.

    The previous logon command put a raw ``&`` into the .wsb, which is not
    well-formed XML; a strict parser then drops the whole LogonCommand and the
    sandbox boots without ever running the batch.  Every dynamic part of the
    document goes through here now.
    """
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _logon_command(interpreter: str) -> str:
    """The PowerShell the sandbox runs at logon.

    Before the batch itself starts, a preflight record lands in the output
    folder: guest build, application-control state, whether the runtime copy
    worked, and whether the interpreter can start at all.  On machines whose
    Windows Sandbox enforces user-mode code integrity (WDAC) an unsigned
    interpreter is blocked by policy -- the preflight is what makes the host
    report that cause instead of a bare timeout.  The batch only runs when the
    preflight says the interpreter works.

    The command deliberately contains no double quotes: every path is
    single-quoted, JSON is produced with ConvertTo-Json, and the whole string
    is XML-escaped when the document is written.
    """
    return (
        "& { "
        "$pf = [ordered]@{ preflight = 1 }; "
        "$pf.os_build = [Environment]::OSVersion.Version.Build; "
        "try { $dg = Get-CimInstance -Namespace root\\Microsoft\\Windows\\DeviceGuard "
        "-ClassName Win32_DeviceGuard -ErrorAction Stop; "
        "$pf.usermode_ci = $dg.UsermodeCodeIntegrityPolicyEnforcementStatus } "
        "catch { $pf.usermode_ci = -1 }; "
        "try { Copy-Item -Recurse -Force 'C:\\sandbox\\runtime' 'C:\\local_runtime'; "
        "$pf.runtime_copied = $true } "
        "catch { $pf.runtime_copied = $false; $pf.copy_error = $_.Exception.Message }; "
        "if ($pf.runtime_copied) { "
        "try { & 'C:\\local_runtime\\%s' --version *> $null; "
        "$pf.interpreter_ok = ($LASTEXITCODE -eq 0); $pf.interpreter_exit = $LASTEXITCODE } "
        "catch { $pf.interpreter_ok = $false; $pf.interpreter_error = $_.Exception.Message } }; "
        "($pf | ConvertTo-Json -Compress) | "
        "Set-Content 'C:\\sandbox\\output\\%s'; "
        "if ($pf.runtime_copied -and $pf.interpreter_ok) { "
        "& 'C:\\local_runtime\\%s' 'C:\\sandbox\\input\\%s' } }"
        % (interpreter, PREFLIGHT_FILE, interpreter, RUNNER_FILE))


def write_wsb(bundle: SandboxBundle, *, runtime_dir: str | Path = "",
              memory_mb: int = 2048, path: Optional[Path] = None) -> Path:
    """The sandbox configuration: no network, two read-only mounts, one writable."""
    runtime = str(runtime_dir or bundle.runtime_dir or "")
    interpreter = bundle.manifest.get("interpreter", "python.exe")
    # The runtime is mapped read-only, so it is copied onto the sandbox's own
    # disk first and the interpreter is started from there.  Everything after
    # that point is the host-owned inner runner's business.
    logon = ("powershell -NoProfile -ExecutionPolicy Bypass -Command \"%s\""
             % _xml_escape(_logon_command(interpreter)))

    lines = [
        "<Configuration>",
        "  <VGpu>Disable</VGpu>",
        # the requirement, in the one place that enforces it
        "  <Networking>Disable</Networking>",
        "  <AudioInput>Disable</AudioInput>",
        "  <VideoInput>Disable</VideoInput>",
        "  <ProtectedClient>Enable</ProtectedClient>",
        "  <ClipboardRedirection>Disable</ClipboardRedirection>",
        "  <PrinterRedirection>Disable</PrinterRedirection>",
        "  <MemoryInMB>%d</MemoryInMB>" % int(memory_mb),
        "  <MappedFolders>",
        "    <MappedFolder>",
        "      <HostFolder>%s</HostFolder>" % _windows_path(bundle.input_dir),
        "      <SandboxFolder>C:\\sandbox\\input</SandboxFolder>",
        "      <ReadOnly>true</ReadOnly>",
        "    </MappedFolder>",
    ]
    if runtime:
        lines += [
            "    <MappedFolder>",
            "      <HostFolder>%s</HostFolder>" % _windows_path(Path(runtime)),
            "      <SandboxFolder>C:\\sandbox\\runtime</SandboxFolder>",
            "      <ReadOnly>true</ReadOnly>",
            "    </MappedFolder>",
        ]
    lines += [
        "    <MappedFolder>",
        "      <HostFolder>%s</HostFolder>" % _windows_path(bundle.output_dir),
        "      <SandboxFolder>C:\\sandbox\\output</SandboxFolder>",
        "      <ReadOnly>false</ReadOnly>",
        "    </MappedFolder>",
        "  </MappedFolders>",
        "  <LogonCommand>",
        "    <Command>%s</Command>" % logon,
        "  </LogonCommand>",
        "</Configuration>",
        "",
    ]
    target = Path(path or (bundle.root / ("%s.wsb" % bundle.bundle_id)))
    target.write_text("\n".join(lines), encoding="utf-8")
    bundle.wsb_path = target
    return target


def _windows_path(path: Path) -> str:
    """A host path as Windows spells it, so the .wsb is readable off Windows too."""
    text = str(path)
    if os.name == "nt":                          # pragma: no cover - Windows
        return str(PureWindowsPath(path))
    return text.replace("/", "\\")


# --------------------------------------------------------------------------
# intake
# --------------------------------------------------------------------------

@dataclass
class ExampleResult:
    example_id: str
    accepted: bool
    syntax_valid: bool = False
    tests_run: int = 0
    tests_passed: int = 0
    timeout: bool = False
    exit_code: Optional[int] = None
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"example_id": self.example_id, "syntax_valid": self.syntax_valid,
                "tests_run": self.tests_run, "tests_passed": self.tests_passed,
                "timeout": self.timeout, "exit_code": self.exit_code,
                "accepted": self.accepted, "reasons": self.reasons}


@dataclass
class BatchOutcome:
    bundle_id: str
    ok: bool
    results: List[ExampleResult] = field(default_factory=list)
    runtime: Dict[str, Any] = field(default_factory=dict)
    problems: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def accepted_ids(self) -> List[str]:
        return [r.example_id for r in self.results if r.accepted]

    def as_dict(self) -> Dict[str, Any]:
        return {"bundle_id": self.bundle_id, "ok": self.ok,
                "runtime": self.runtime, "problems": self.problems,
                "accepted": self.accepted_ids,
                "rejected": [r.example_id for r in self.results if not r.accepted],
                "examples": [r.as_dict() for r in self.results]}


def _read_preflight(output_dir: Path) -> Tuple[Dict[str, Any], Optional[str]]:
    """Read the logon command's preflight record, if the sandbox wrote one.

    Returns the parsed record and, when the record shows the batch never had a
    chance to run, a problem sentence naming the actual cause.  An enforced
    user-mode code-integrity policy (WDAC) in the guest blocks unsigned
    interpreters outright; that is a platform restriction, reported as such.
    """
    path = Path(output_dir) / PREFLIGHT_FILE
    if not path.is_file():
        return {}, None
    try:
        preflight = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, ("the sandbox wrote a %s that is unreadable" % PREFLIGHT_FILE)
    if preflight.get("runtime_copied") is False:
        return preflight, ("the sandbox booted, but copying the runtime onto the "
                           "guest disk failed: %s"
                           % (preflight.get("copy_error") or "no reason recorded"))
    if preflight.get("interpreter_ok") is False:
        detail = str(preflight.get("interpreter_error") or "no reason recorded")
        if preflight.get("usermode_ci") == 2:
            return preflight, (
                "the sandbox booted and the preflight ran, but the guest's "
                "application-control policy (user-mode code integrity is "
                "enforced inside Windows Sandbox on this machine) blocked the "
                "unsigned interpreter: %s. Use a signed runtime or a host whose "
                "sandbox policy allows it" % detail)
        return preflight, ("the sandbox booted and the preflight ran, but the "
                           "interpreter would not start: %s" % detail)
    return preflight, None


def intake_results(bundle: SandboxBundle, result_path: Optional[Path] = None
                   ) -> BatchOutcome:
    """Take the sandbox's word for nothing that can be checked.

    An example is accepted only if the run finished, the runtime was the
    expected one, the result belongs to *this* bundle, the digests match what
    was sent, the code parsed, every required test passed and nothing timed out.
    A missing result rejects every example in the batch: silence is not consent.
    """
    path = Path(result_path or (bundle.output_dir / RESULT_FILE))
    expected = {row["example_id"]: row for row in bundle.examples}
    problems: List[str] = []

    if not path.is_file():
        preflight, cause = _read_preflight(bundle.output_dir)
        missing = ("no %s in the output folder: the sandbox run produced no "
                   "result, so nothing from this batch may be accepted"
                   % RESULT_FILE)
        return BatchOutcome(
            bundle_id=bundle.bundle_id, ok=False,
            problems=[cause or missing],
            results=[ExampleResult(example_id=eid, accepted=False,
                                   reasons=["no sandbox result"])
                     for eid in expected],
            raw={"preflight": preflight} if preflight else {})
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return BatchOutcome(
            bundle_id=bundle.bundle_id, ok=False,
            problems=["the result file is unreadable (%s)" % exc],
            results=[ExampleResult(example_id=eid, accepted=False,
                                   reasons=["unreadable sandbox result"])
                     for eid in expected])

    if str(payload.get("bundle_id")) != bundle.bundle_id:
        problems.append("the result belongs to bundle %r, not to %r"
                        % (payload.get("bundle_id"), bundle.bundle_id))
    if str(payload.get("manifest_digest")) != bundle.manifest["manifest_digest"]:
        problems.append("the result was produced against a different manifest")
    if not payload.get("completed"):
        problems.append("the sandbox run did not complete: %s"
                        % "; ".join(payload.get("errors") or ["no reason given"]))
    runtime = dict(payload.get("runtime") or {})
    if not runtime.get("digest_matches"):
        problems.append("the sandbox used a runtime the host did not register")
    if not runtime.get("import_ok"):
        problems.append("the sandbox runtime could not import the standard library")

    batch_ok = not problems
    seen: Dict[str, Dict[str, Any]] = {}
    for row in payload.get("examples") or []:
        seen[str(row.get("example_id"))] = dict(row)

    results: List[ExampleResult] = []
    for example_id, sent in expected.items():
        row = seen.get(example_id)
        reasons: List[str] = []
        if row is None:
            results.append(ExampleResult(example_id=example_id, accepted=False,
                                         reasons=["no result for this example"]))
            continue
        if not batch_ok:
            reasons.append("the batch itself is not valid")
        if str(row.get("program_digest")) != sent["program_digest"]:
            reasons.append("the program that ran is not the one that was sent")
        if row.get("program_digest_actual") and \
                str(row["program_digest_actual"]) != sent["program_digest"]:
            reasons.append("the program changed between bundling and execution")
        if str(row.get("case_digest")) != sent["case_digest"]:
            reasons.append("the test cases that ran are not the ones that were sent")
        if row.get("timeout"):
            reasons.append("the example exceeded its time limit")
        if not row.get("syntax_valid"):
            reasons.append("the code is not syntactically valid")
        tests_run = int(row.get("tests_run") or 0)
        tests_passed = int(row.get("tests_passed") or 0)
        if tests_run < int(sent["required_tests"]):
            reasons.append("only %d of %d required checks ran"
                           % (tests_run, sent["required_tests"]))
        if tests_run == 0 or tests_passed != tests_run:
            reasons.append("%d of %d checks passed" % (tests_passed, tests_run))
        results.append(ExampleResult(
            example_id=example_id, accepted=not reasons,
            syntax_valid=bool(row.get("syntax_valid")), tests_run=tests_run,
            tests_passed=tests_passed, timeout=bool(row.get("timeout")),
            exit_code=row.get("exit_code"), reasons=reasons))

    unexpected = sorted(set(seen) - set(expected))
    if unexpected:
        problems.append("the result reports examples that were never sent: %s"
                        % ", ".join(unexpected[:5]))
        batch_ok = False
        for result in results:
            if result.accepted:
                result.accepted = False
                result.reasons.append("the batch reported unsent examples")

    return BatchOutcome(bundle_id=bundle.bundle_id, ok=batch_ok, results=results,
                        runtime=runtime, problems=problems, raw=payload)


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------

class WindowsSandboxBackend(ExecutionBackend):
    """One Windows Sandbox per micro-dataset, no network, verified runtime."""

    name = "windows_sandbox"
    security_level = "isolated"
    safe_for_real_runs = True

    def __init__(self, *, runtime_dir: str = "", runtime_digest: str = "",
                 interpreter: str = "python.exe", memory_mb: int = 2048,
                 executable: str = "WindowsSandbox.exe",
                 poll_seconds: float = 2.0, boot_grace_seconds: float = 180.0,
                 require_signature: bool = False,
                 keep_bundle: bool = False) -> None:
        self.runtime_dir = runtime_dir
        self.runtime_digest = runtime_digest
        self.interpreter = interpreter
        self.memory_mb = int(memory_mb)
        self.executable = executable
        self.poll_seconds = float(poll_seconds)
        self.boot_grace_seconds = float(boot_grace_seconds)
        self.require_signature = bool(require_signature)
        self.keep_bundle = bool(keep_bundle)

    def available(self) -> Dict[str, Any]:
        if os.name != "nt":
            return {"available": False,
                    "reason": ("Windows Sandbox runs only on Windows; this is %s. "
                               "Bundles can still be built and validated here, "
                               "but not launched." % os.name)}
        if shutil.which(self.executable) is None:   # pragma: no cover - Windows
            return {"available": False,
                    "reason": ("%s was not found. Enable the Windows Sandbox "
                               "feature (Windows Features -> Windows Sandbox)."
                               % self.executable)}
        if not self.runtime_dir:                    # pragma: no cover - Windows
            return {"available": False,
                    "reason": ("execution.runtime_dir is not set: the sandbox "
                               "needs an embedded CPython to mount read-only")}
        check = verify_runtime(self.runtime_dir,
                               expected_digest=self.runtime_digest,
                               interpreter=self.interpreter,
                               require_signature=self.require_signature)
        if not check["ok"]:                         # pragma: no cover - Windows
            return {"available": False,
                    "reason": "; ".join(check["problems"]), "runtime": check}
        return {"available": True, "reason": "", "runtime": check}

    # ------------------------------------------------------------- the batch
    def run_batch(self, examples: Sequence[Mapping[str, Any]], *, harness: str,
                  limits: Optional[ExecutionLimits] = None,
                  bundle_id: str = "") -> Tuple[SandboxBundle, BatchOutcome]:
        """Build one bundle, launch one sandbox, take the results back."""
        limits = limits or ExecutionLimits()
        bundle = build_bundle(examples, harness=harness,
                              runtime_dir=self.runtime_dir,
                              runtime_digest=self.runtime_digest,
                              interpreter=self.interpreter,
                              timeout_seconds=limits.timeout_seconds,
                              bundle_id=bundle_id)
        audit = audit_bundle(bundle)
        if not audit["ok"]:
            return bundle, BatchOutcome(
                bundle_id=bundle.bundle_id, ok=False,
                problems=["the bundle was refused before it was mounted: %s"
                          % "; ".join(audit["problems"])],
                results=[ExampleResult(example_id=row["example_id"], accepted=False,
                                       reasons=["bundle refused"])
                         for row in bundle.examples])
        write_wsb(bundle, runtime_dir=self.runtime_dir, memory_mb=self.memory_mb)

        state = self.available()
        if not state.get("available"):
            return bundle, BatchOutcome(
                bundle_id=bundle.bundle_id, ok=False,
                problems=["Windows Sandbox was not launched: %s"
                          % state.get("reason")],
                results=[ExampleResult(example_id=row["example_id"], accepted=False,
                                       reasons=["sandbox unavailable"])
                         for row in bundle.examples])
        self._launch(bundle, limits)               # pragma: no cover - Windows
        return bundle, intake_results(bundle)      # pragma: no cover - Windows

    def _launch(self, bundle: SandboxBundle,
                limits: ExecutionLimits) -> None:   # pragma: no cover - Windows
        budget = (self.boot_grace_seconds
                  + limits.timeout_seconds * max(1, len(bundle.examples)))
        proc = subprocess.Popen([self.executable, str(bundle.wsb_path)],
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        target = bundle.output_dir / RESULT_FILE
        preflight = bundle.output_dir / PREFLIGHT_FILE
        deadline = time.monotonic() + budget
        while time.monotonic() < deadline:
            if target.is_file():
                time.sleep(1.0)                    # let the write settle
                break
            if preflight.is_file():
                # a preflight that already knows the batch can never start
                # ends the wait now instead of after the whole budget
                _pf, cause = _read_preflight(bundle.output_dir)
                if cause is not None:
                    break
            time.sleep(self.poll_seconds)
        try:
            proc.terminate()
            proc.wait(timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass

    # ------------------------------------------------------- single execution
    def run_python(self, files: Mapping[str, str], command: Sequence[str],
                   limits: ExecutionLimits) -> RawExecution:
        """A single execution is a batch of one -- and it says so.

        This exists so the backend satisfies the same interface as the others.
        It is not the path a round should take: booting one sandbox per example
        would cost more than the training it is checking.
        """
        return RawExecution(
            returncode=None, stdout="", stderr="", backend=self.name,
            security_level=self.security_level,
            error=("the Windows Sandbox backend executes a whole micro-dataset "
                   "per run; call run_batch(examples) instead of running one "
                   "program at a time"))


class RestrictedHostBackend(ExecutionBackend):
    """The host, with limits and a warning.  Explicitly opted into, or refused."""

    name = "restricted_host"
    security_level = "none"
    safe_for_real_runs = False

    WARNING = (
        "restricted_host executes model-generated code under your own user "
        "account. The subprocess is hardened -- no network variables, resource "
        "limits, its own process group -- but it is not a security boundary. Use "
        "it only for code you already trust, and only with an explicit "
        "acknowledgement."
    )

    def __init__(self, *, acknowledged: bool = False, **kwargs: Any) -> None:
        from .backends import HostExecutionBackend
        self.acknowledged = bool(acknowledged)
        self._inner = HostExecutionBackend(**kwargs)

    def available(self) -> Dict[str, Any]:
        if not self.acknowledged:
            return {"available": False,
                    "reason": ("restricted_host needs an explicit "
                               "acknowledgement: pass "
                               "--allow-unsafe-host-execution"),
                    "warning": self.WARNING}
        return {"available": True, "reason": "", "warning": self.WARNING}

    def run_python(self, files: Mapping[str, str], command: Sequence[str],
                   limits: ExecutionLimits) -> RawExecution:
        if not self.acknowledged:
            return RawExecution(returncode=None, stdout="", stderr="",
                                backend=self.name,
                                security_level=self.security_level,
                                error=self.WARNING)
        raw = self._inner.run_python(files, command, limits)
        raw.backend = self.name
        raw.security_level = self.security_level
        return raw
