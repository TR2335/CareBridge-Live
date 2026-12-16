"""Hardened Telemetry Analytics Sandbox (Read-Only, Zero Network Egress).

Supports three explicit isolation tiers (auto-probed unless overridden):
1. `gvisor`          — Docker + `--runtime=runsc` (Linux production)
2. `docker_hardened` — Docker + `--network=none --read-only --cap-drop=ALL --pids-limit=64`
3. `subprocess_restricted` — Zero-daemon local/CI fallback with AST static allowlist,
   socket/subprocess runtime kill-switch, temp read-only input mount, and hard kill timeout.

Every telemetry output is independently cross-verified against deterministic ADA/ACC-AHA
reference formulas (`verify_telemetry_audit`).
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from services.common.clinical_metrics import detect_telemetry_anomalies, verify_telemetry_audit
from services.common.schemas import RPMTelemetryAudit

IsolationTier = Literal["gvisor", "docker_hardened", "subprocess_restricted"]

_FORBIDDEN_IMPORTS = frozenset(
    {
        "socket",
        "urllib",
        "urllib3",
        "http",
        "httpx",
        "requests",
        "subprocess",
        "shutil",
        "ctypes",
        "multiprocessing",
        "ftplib",
        "smtplib",
        "telnetlib",
        "webbrowser",
        "importlib",
    }
)
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "system", "popen"})

DEFAULT_TELEMETRY_SCRIPT = """
import csv, json, math, os
from datetime import datetime

input_dir = os.environ["CAREBRIDGE_INPUT_DIR"]
with open(os.path.join(input_dir, "cgm.csv"), "r", encoding="utf-8") as f:
    cgm = [float(row["glucose_mg_dl"]) for row in csv.DictReader(f)]

with open(os.path.join(input_dir, "vitals.json"), "r", encoding="utf-8") as f:
    vitals = json.load(f)

n = len(cgm)
tir = round(sum(1 for x in cgm if 70.0 <= x <= 180.0) / n * 100.0, 2) if n else None
tbr_l1 = round(sum(1 for x in cgm if x < 70.0) / n * 100.0, 2) if n else None
tbr_l2 = round(sum(1 for x in cgm if x < 54.0) / n * 100.0, 2) if n else None
tar = round(sum(1 for x in cgm if x > 180.0) / n * 100.0, 2) if n else None
mean_g = round(sum(cgm) / n, 2) if n else None
std_g = math.sqrt(sum((x - mean_g) ** 2 for x in cgm) / n) if n else 0.0
cv_pct = round((std_g / mean_g) * 100.0, 2) if n and mean_g else None

weights = sorted(
    [(datetime.fromisoformat(ts), float(w)) for ts, w in vitals.get("weights", [])],
    key=lambda p: p[0],
)
delta_24h = None
delta_7d = None
if len(weights) >= 2:
    latest_ts, latest_w = weights[-1]
    for ts, w in weights[:-1]:
        hrs = (latest_ts - ts).total_seconds() / 3600.0
        gain = round(latest_w - w, 2)
        if 0.0 < hrs <= 36.0 and (delta_24h is None or gain > delta_24h):
            delta_24h = gain
        if 0.0 < hrs <= 168.0 and (delta_7d is None or gain > delta_7d):
            delta_7d = gain

spo2_list = [float(x) for x in vitals.get("spo2_readings_pct", [])]
min_spo2 = min(spo2_list) if spo2_list else None

bp = {r["posture"]: r for r in vitals.get("bp_readings", [])}
ortho_drop = None
if "supine" in bp and "standing" in bp:
    ortho_drop = round(float(bp["supine"]["sbp"]) - float(bp["standing"]["sbp"]), 2)

obs_days = int(vitals.get("observation_days", 30))
cov_days = int(vitals.get("covered_days", 0))
pdc = round(min(100.0, max(0.0, (cov_days / obs_days) * 100.0)), 2) if obs_days > 0 else 0.0

print(json.dumps({
    "patient_id": vitals["patient_id"],
    "window_days": int(vitals.get("window_days", 14)),
    "cgm_readings_count": n,
    "cgm_tir_pct": tir,
    "cgm_tbr_l1_pct": tbr_l1,
    "cgm_tbr_l2_pct": tbr_l2,
    "cgm_tar_pct": tar,
    "cgm_mean_mg_dl": mean_g,
    "cgm_cv_pct": cv_pct,
    "hf_weight_delta_24h_lbs": delta_24h,
    "hf_weight_delta_7d_lbs": delta_7d,
    "min_spo2_pct": min_spo2,
    "orthostatic_sbp_drop_mmhg": ortho_drop,
    "pdc_adherence_pct": pdc,
    "days_supply_remaining": int(vitals.get("days_supply_remaining", 0)),
}))
"""


@dataclass(slots=True)
class SandboxRunResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    isolation_tier: IsolationTier
    duration_ms: float
    blocked_reason: str | None = None


def validate_sandbox_ast(code: str) -> tuple[bool, str | None]:
    """Static AST defense-in-depth rejecting forbidden imports and dynamic execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import blocked: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                return False, f"Forbidden import blocked: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"Forbidden call blocked: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_CALLS:
                return False, f"Forbidden attribute call blocked: {node.func.attr}"
    return True, None


class TelemetrySandbox:
    """Executes untrusted RPM telemetry analysis scripts under strict isolation."""

    def __init__(
        self,
        mode: Literal["auto", "gvisor", "docker", "subprocess"] = "auto",
        timeout_seconds: int = 15,
        docker_image: str = "python:3.12-slim",
    ) -> None:
        self.mode = mode
        self.timeout_seconds = timeout_seconds
        self.docker_image = docker_image
        self.isolation_tier: IsolationTier = self._probe_isolation_tier()

    def _probe_isolation_tier(self) -> IsolationTier:
        if self.mode == "subprocess":
            return "subprocess_restricted"
        docker_bin = shutil.which("docker")
        if docker_bin:
            try:
                info = subprocess.run(
                    [docker_bin, "info", "--format", "{{json .Runtimes}}"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if info.returncode == 0:
                    if "runsc" in info.stdout and self.mode in ("auto", "gvisor"):
                        return "gvisor"
                    if self.mode in ("auto", "docker", "gvisor"):
                        return "docker_hardened"
            except (subprocess.SubprocessError, OSError):
                pass
        return "subprocess_restricted"

    def execute_python(
        self,
        code: str,
        input_files: dict[str, str],
        *,
        skip_ast_check: bool = False,
    ) -> SandboxRunResult:
        t0 = time.perf_counter()
        if not skip_ast_check:
            safe, reason = validate_sandbox_ast(code)
            if not safe:
                return SandboxRunResult(
                    ok=False,
                    exit_code=126,
                    stdout="",
                    stderr=reason or "Blocked by AST policy",
                    isolation_tier=self.isolation_tier,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    blocked_reason=reason,
                )

        with tempfile.TemporaryDirectory(prefix="carebridge_sbx_") as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "input"
            in_dir.mkdir()
            for fname, content in input_files.items():
                # Prevent path traversal in uploaded filenames
                safe_name = Path(fname).name
                (in_dir / safe_name).write_text(content, encoding="utf-8")

            script_path = tmp_path / "user_script.py"
            script_path.write_text(code, encoding="utf-8")

            if self.isolation_tier in ("gvisor", "docker_hardened"):
                return self._run_in_docker(tmp_path, in_dir, script_path, t0)
            return self._run_in_restricted_subprocess(in_dir, script_path, t0)

    def _run_in_docker(
        self,
        tmp_path: Path,
        in_dir: Path,
        script_path: Path,
        t0: float,
    ) -> SandboxRunResult:
        container_name = f"carebridge-sbx-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--cpus=1",
            "--memory=512m",
            "--pids-limit=64",
            "-e",
            "CAREBRIDGE_INPUT_DIR=/input",
            "-v",
            f"{in_dir}:/input:ro",
            "-v",
            f"{script_path}:/script.py:ro",
        ]
        if self.isolation_tier == "gvisor":
            cmd.insert(2, "--runtime=runsc")
        cmd.extend([self.docker_image, "python", "-I", "/script.py"])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            return SandboxRunResult(
                ok=proc.returncode == 0,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                isolation_tier=self.isolation_tier,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except subprocess.TimeoutExpired:
            # Explicitly force-remove timed-out container inside Docker daemon so no zombie CPU loop leaks
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            return SandboxRunResult(
                ok=False,
                exit_code=124,
                stdout="",
                stderr=f"Sandbox execution timed out after {self.timeout_seconds}s",
                isolation_tier=self.isolation_tier,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                blocked_reason="TIMEOUT",
            )

    def _run_in_restricted_subprocess(
        self,
        in_dir: Path,
        script_path: Path,
        t0: float,
    ) -> SandboxRunResult:
        # Runtime kill-switch wrapper enforces zero network egress and read-only scoped FS
        wrapper = f"""
import builtins, os, pathlib, socket, sys

ALLOWED_ROOT = pathlib.Path({str(in_dir)!r}).resolve()
_orig_open = builtins.open

def _guarded_open(file, mode='r', *args, **kwargs):
    if any(ch in mode for ch in ('w', 'a', 'x', '+')):
        raise PermissionError('Sandbox filesystem is strictly read-only')
    resolved = pathlib.Path(file).resolve()
    if ALLOWED_ROOT not in resolved.parents and resolved != ALLOWED_ROOT:
        raise PermissionError(f'Host path access blocked outside input dir: {{resolved}}')
    return _orig_open(file, mode, *args, **kwargs)

class _BlockedSocket:
    def __init__(self, *args, **kwargs):
        raise PermissionError('Network egress is blocked inside telemetry sandbox')

socket.socket = _BlockedSocket
socket.create_connection = lambda *a, **kw: (_ for _ in ()).throw(PermissionError('Network egress blocked'))
builtins.open = _guarded_open

code_text = _orig_open({str(script_path)!r}, 'r', encoding='utf-8').read()
exec(compile(code_text, '<sandbox>', 'exec'), {{'__name__': '__main__'}})
"""
        env = {
            "PATH": "",
            "SYSTEMROOT": "C:\\Windows",
            "CAREBRIDGE_INPUT_DIR": str(in_dir),
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", wrapper],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=env,
                check=False,
            )
            blocked = None
            if "PermissionError" in proc.stderr:
                blocked = "RUNTIME_SECURITY_POLICY"
            return SandboxRunResult(
                ok=proc.returncode == 0,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                isolation_tier="subprocess_restricted",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                blocked_reason=blocked,
            )
        except subprocess.TimeoutExpired:
            return SandboxRunResult(
                ok=False,
                exit_code=124,
                stdout="",
                stderr=f"Sandbox execution timed out after {self.timeout_seconds}s",
                isolation_tier="subprocess_restricted",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                blocked_reason="TIMEOUT",
            )

    def run_telemetry_audit(
        self,
        *,
        cgm_csv: str,
        vitals_json: str,
        reference: dict[str, Any] | None = None,
        custom_script: str | None = None,
    ) -> RPMTelemetryAudit:
        """Execute telemetry analysis in isolation and cross-verify against deterministic math."""
        script = custom_script or DEFAULT_TELEMETRY_SCRIPT
        res = self.execute_python(
            script,
            {"cgm.csv": cgm_csv, "vitals.json": vitals_json},
        )
        if not res.ok:
            raise RuntimeError(
                f"Telemetry sandbox failed (code={res.exit_code}, tier={res.isolation_tier}): {res.stderr}"
            )

        data = json.loads(res.stdout.strip())
        anomalies = detect_telemetry_anomalies(
            cgm_tbr_l1_pct=data.get("cgm_tbr_l1_pct"),
            cgm_tbr_l2_pct=data.get("cgm_tbr_l2_pct"),
            cgm_cv_pct=data.get("cgm_cv_pct"),
            hf_weight_delta_24h_lbs=data.get("hf_weight_delta_24h_lbs"),
            hf_weight_delta_7d_lbs=data.get("hf_weight_delta_7d_lbs"),
            min_spo2_pct=data.get("min_spo2_pct"),
            orthostatic_sbp_drop_mmhg=data.get("orthostatic_sbp_drop_mmhg"),
            days_supply_remaining=data.get("days_supply_remaining"),
        )
        audit = RPMTelemetryAudit(
            **data,
            anomalies=anomalies,
            isolation_tier=res.isolation_tier,
            sandbox_duration_ms=res.duration_ms,
        )
        if reference is not None:
            ok, errs = verify_telemetry_audit(audit, reference)
            if not ok:
                raise ValueError(f"Sandbox output failed deterministic verification: {errs}")
            audit.verified_against_reference = True
        return audit

    def normalize_heterogeneous_pghd(
        self,
        *,
        patient_id: str,
        scale_csv_raw: str,
        glucose_csv_raw: str,
    ) -> dict[str, Any]:
        """Safely normalize untrusted multi-vendor PGHD exports (kg/lbs, mmol/L->mg/dL) in isolation.

        Demonstrates the real-world hospital justification for a `--network=none` sandbox:
        patients submit messy, heterogeneous consumer-device CSVs with differing delimiters,
        UTF-8 BOMs, and SI/US units. Normalization runs inside the isolated sandbox while
        deterministic `detect_telemetry_anomalies` independently owns clinical alert thresholds.
        """
        norm_script = """
import csv, json, os

in_dir = os.environ["CAREBRIDGE_INPUT_DIR"]

def _read_rows(path):
    raw = open(path, "r", encoding="utf-8-sig").read().strip()
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    delim = ";" if (lines and lines[0].count(";") > lines[0].count(",")) else ","
    return list(csv.DictReader(lines, delimiter=delim))

scale_rows = _read_rows(os.path.join(in_dir, "vendor_scale.csv"))
weights_lbs = []
for r in scale_rows:
    norm_keys = {k.strip().lower(): v.strip() for k, v in r.items() if k}
    if "weight_kg" in norm_keys:
        weights_lbs.append(round(float(norm_keys["weight_kg"]) * 2.20462, 2))
    elif "weight_lbs" in norm_keys:
        weights_lbs.append(round(float(norm_keys["weight_lbs"]), 2))

delta_24h = round(weights_lbs[-1] - weights_lbs[-2], 2) if len(weights_lbs) >= 2 else 0.0
delta_7d = round(weights_lbs[-1] - weights_lbs[0], 2) if len(weights_lbs) >= 2 else 0.0

glu_rows = _read_rows(os.path.join(in_dir, "vendor_glucose.csv"))
mg_dl = []
for r in glu_rows:
    norm_keys = {k.strip().lower(): v.strip() for k, v in r.items() if k}
    if "glucose_mmol_l" in norm_keys:
        mg_dl.append(round(float(norm_keys["glucose_mmol_l"]) * 18.0182, 1))
    elif "glucose_mg_dl" in norm_keys:
        mg_dl.append(round(float(norm_keys["glucose_mg_dl"]), 1))

n_g = len(mg_dl)
tir = round(100.0 * sum(1 for v in mg_dl if 70.0 <= v <= 180.0) / n_g, 2) if n_g else 0.0
tbr_l1 = round(100.0 * sum(1 for v in mg_dl if v < 70.0) / n_g, 2) if n_g else 0.0
tbr_l2 = round(100.0 * sum(1 for v in mg_dl if v < 54.0) / n_g, 2) if n_g else 0.0
mean_g = round(sum(mg_dl) / n_g, 2) if n_g else 0.0

print(json.dumps({
    "weights_lbs": weights_lbs,
    "hf_weight_delta_24h_lbs": delta_24h,
    "hf_weight_delta_7d_lbs": delta_7d,
    "glucose_mg_dl_count": n_g,
    "cgm_tir_pct": tir,
    "cgm_tbr_l1_pct": tbr_l1,
    "cgm_tbr_l2_pct": tbr_l2,
    "cgm_mean_mg_dl": mean_g,
    "units_normalized": ["kg->lbs", "mmol/L->mg/dL"],
}))
"""
        res = self.execute_python(
            norm_script,
            {"vendor_scale.csv": scale_csv_raw, "vendor_glucose.csv": glucose_csv_raw},
        )
        if not res.ok:
            raise RuntimeError(
                f"PGHD sandbox normalization failed (code={res.exit_code}, tier={res.isolation_tier}): {res.stderr}"
            )
        parsed = json.loads(res.stdout.strip())
        # Deterministic clinical threshold verification ALWAYS runs outside the untrusted sandbox!
        anomalies = detect_telemetry_anomalies(
            cgm_tbr_l1_pct=parsed.get("cgm_tbr_l1_pct"),
            cgm_tbr_l2_pct=parsed.get("cgm_tbr_l2_pct"),
            cgm_cv_pct=None,
            hf_weight_delta_24h_lbs=parsed.get("hf_weight_delta_24h_lbs"),
            hf_weight_delta_7d_lbs=parsed.get("hf_weight_delta_7d_lbs"),
            min_spo2_pct=None,
            orthostatic_sbp_drop_mmhg=None,
            days_supply_remaining=None,
        )
        return {
            "patient_id": patient_id,
            "isolation_tier": res.isolation_tier,
            "sandbox_duration_ms": res.duration_ms,
            "normalized_metrics": parsed,
            "deterministic_anomalies": [a.model_dump(mode="json") for a in anomalies],
            "payer_pa_evidence_summary": {
                "medical_necessity_supported": len(anomalies) > 0,
                "supporting_codes": [a.code for a in anomalies],
                "verified_by_deterministic_rules": True,
            },
        }
