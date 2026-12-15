#!/usr/bin/env python3
"""Preflight check of the development machine (task T01).

Measures the facts the environment decision depends on (OS, CPU, RAM, disk,
Python, Git, NVIDIA GPU and driver, WSL), checks them against the project's
requirements, prints a report and can save it as JSON.

Standard library only, so it runs before any project dependency exists:

    python scripts/preflight.py                               # print the report
    python scripts/preflight.py --save environment/preflight  # also write JSON
    python scripts/preflight.py --ci                          # CI smoke test

Exit code: 0 when no check FAILs (always 0 with --ci), 1 otherwise.

Privacy: the report holds no host name, user name or home-directory path, so
the JSON is safe to commit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parent.parent

# Requirements. Reasons and sources: docs/decisions/0006-python-and-os-environment.md
RECOMMENDED_PYTHON = (3, 12)  # CARLA 0.9.16 wheels: 3.10-3.12; ROS 2 Jazzy: 3.12
MIN_PYTHON = (3, 10)  # pyproject.toml requires-python
MAX_CARLA_0916_PYTHON = (3, 12)
MIN_RAM_GIB = 16.0
MIN_DISK_FREE_GIB = 30.0  # below this even the core plus a venv gets tight
RECOMMENDED_DISK_FREE_GIB = 100.0  # blueprint p. 10: reserve about 100 GB for recordings
MIN_NVIDIA_DRIVER = 570  # first driver branch with Blackwell (RTX 50) support
MIN_CUDA_DRIVER_API = (12, 8)  # first CUDA version with native Blackwell support
MIN_VRAM_MIB = 7600  # "8 GB" cards report about 8150 MiB

PACKAGES_OF_INTEREST = ("numpy", "pytest", "ruff", "sentinel-x", "carla", "torch")
NVIDIA_FIELDS = (
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "temperature.gpu",
    "power.draw",
    "pstate",
    "compute_cap",
)

PASS, WARN, FAIL, SKIP, INFO = "PASS", "WARN", "FAIL", "SKIP", "INFO"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


# --------------------------------------------------------------------------- helpers


def decode_output(raw: bytes) -> str:
    """Decode command output. ``wsl.exe`` writes UTF-16LE unless WSL_UTF8=1 is set."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if len(raw) >= 4 and raw[1:4:2] == b"\x00\x00":  # ASCII text stored as UTF-16LE
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def run(cmd: Sequence[str], timeout: float = 30.0) -> tuple[int, str, str] | None:
    """Run a command; return (exit code, stdout, stderr), or None if it cannot start."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    env = dict(os.environ, WSL_UTF8="1")
    try:
        proc = subprocess.run(
            [exe, *cmd[1:]], capture_output=True, timeout=timeout, env=env, cwd=REPO_ROOT
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.returncode, decode_output(proc.stdout), decode_output(proc.stderr)


def gib(n_bytes: float | None) -> float | None:
    return None if n_bytes is None else round(n_bytes / 2**30, 1)


def parse_version(text: str | None, parts: int = 2) -> tuple[int, ...] | None:
    """'12.8' -> (12, 8); '580.97' -> (580, 97); None or garbage -> None."""
    if not text:
        return None
    match = re.match(r"\s*(\d+(?:\.\d+)*)", text)
    if not match:
        return None
    numbers = [int(x) for x in match.group(1).split(".")]
    return tuple((numbers + [0] * parts)[:parts])


# --------------------------------------------------------------------------- parsers


def parse_windows_build(version: str) -> int | None:
    """platform.version() on Windows looks like '10.0.26100'."""
    fields = version.split(".")
    return int(fields[2]) if len(fields) >= 3 and fields[2].isdigit() else None


def parse_os_release(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def parse_meminfo(text: str) -> tuple[int | None, int | None]:
    """Total and available RAM in bytes from /proc/meminfo."""
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        fields = rest.split()
        if fields and fields[0].isdigit():
            values[key] = int(fields[0]) * 1024  # the kernel reports kB
    return values.get("MemTotal"), values.get("MemAvailable")


def parse_nvidia_csv(text: str, fields: Sequence[str]) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits``."""
    gpus = []
    for line in text.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(fields):
            continue
        gpu: dict[str, Any] = {}
        for key, cell in zip(fields, cells, strict=True):
            if not cell or cell.startswith("[") or cell.upper() in {"N/A", "NOT SUPPORTED"}:
                gpu[key] = None
            elif key in {"memory.total", "memory.used", "temperature.gpu"}:
                gpu[key] = int(float(cell))
            elif key == "power.draw":
                gpu[key] = float(cell)
            else:
                gpu[key] = cell
        gpus.append(gpu)
    return gpus


def parse_cuda_version(nvidia_smi_text: str) -> str | None:
    # Older drivers print "CUDA Version: 13.0"; drivers 6xx+ print "CUDA UMD Version: 13.4".
    match = re.search(r"CUDA (?:UMD )?Version:?\s*([0-9]+\.[0-9]+)", nvidia_smi_text)
    return match.group(1) if match else None


def parse_wsl_list(text: str) -> list[dict[str, Any]]:
    """Parse ``wsl --list --verbose``: NAME, STATE, VERSION; '*' marks the default."""
    distros = []
    for line in text.splitlines():
        line = line.replace("\x00", "").rstrip()
        if not line.strip() or line.strip().upper().startswith("NAME"):
            continue
        is_default = line.lstrip().startswith("*")
        fields = line.replace("*", " ", 1).split()
        if len(fields) >= 3 and fields[-1].isdigit():
            distros.append(
                {
                    "name": " ".join(fields[:-2]),
                    "state": fields[-2],
                    "version": int(fields[-1]),
                    "default": is_default,
                }
            )
    return distros


# --------------------------------------------------------------------------- collectors


def collect_os() -> dict[str, Any]:
    system = platform.system()
    info: dict[str, Any] = {
        "system": system,
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
    }
    if system == "Windows":
        build = parse_windows_build(platform.version())
        edition = platform.win32_edition() or ""
        info["windows_build"] = build
        info["edition"] = edition
        if "Server" in edition:
            info["name"] = f"Windows Server (build {build})"
        elif build and build >= 22000:
            info["name"] = f"Windows 11 (build {build})"
        else:
            info["name"] = f"Windows 10 or older (build {build})"
    elif system == "Linux":
        os_release = Path("/etc/os-release")
        info["name"] = parse_os_release(os_release.read_text()) if os_release.exists() else None
        info["wsl"] = "microsoft" in platform.release().lower()
    elif system == "Darwin":
        info["name"] = f"macOS {platform.mac_ver()[0]}"
    return info


def _cpu_model() -> str:
    system = platform.system()
    if system == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif system == "Darwin":
        result = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if result and result[0] == 0:
            return result[1].strip()
    return platform.processor() or "unknown"


def collect_cpu() -> dict[str, Any]:
    return {"model": _cpu_model(), "logical_cores": os.cpu_count()}


def collect_memory() -> dict[str, Any]:
    total = available = None
    system = platform.system()
    if system == "Windows":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            total, available = status.ullTotalPhys, status.ullAvailPhys
    elif system == "Linux":
        try:
            total, available = parse_meminfo(Path("/proc/meminfo").read_text())
        except OSError:
            pass
    elif system == "Darwin":
        result = run(["sysctl", "-n", "hw.memsize"])
        if result and result[0] == 0 and result[1].strip().isdigit():
            total = int(result[1].strip())
    return {"total_gib": gib(total), "available_gib": gib(available)}


def collect_disk() -> dict[str, Any]:
    usage = shutil.disk_usage(REPO_ROOT)
    return {
        "checked": f"drive holding the repository ({REPO_ROOT.anchor or '/'})",
        "total_gib": gib(usage.total),
        "free_gib": gib(usage.free),
    }


def collect_python() -> dict[str, Any]:
    packages = {}
    for name in PACKAGES_OF_INTEREST:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    pip = run([sys.executable, "-m", "pip", "--version"])
    pip_version = None
    if pip and pip[0] == 0:
        match = re.match(r"pip (\S+)", pip[1])
        pip_version = match.group(1) if match else None
    return {
        "version": platform.python_version(),
        "version_info": list(sys.version_info[:3]),
        "implementation": platform.python_implementation(),
        "bits": 64 if sys.maxsize > 2**32 else 32,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "pip": pip_version,
        "packages": packages,
    }


def collect_git() -> dict[str, Any]:
    version = run(["git", "--version"])
    if version is None or version[0] != 0:
        return {"available": False}
    info: dict[str, Any] = {"available": True, "version": version[1].strip()}
    head = run(["git", "rev-parse", "--short", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    if head and head[0] == 0:
        info["commit"] = head[1].strip()
        info["dirty"] = bool(status and status[1].strip())
    return info


def collect_gpu() -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "reason": "nvidia-smi not found on PATH"}
    fields = list(NVIDIA_FIELDS)
    query = run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    if query and query[0] != 0:  # older drivers do not know compute_cap
        fields.remove("compute_cap")
        query = run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
        )
    if not query or query[0] != 0:
        reason = (query[2] or query[1]).strip() if query else "nvidia-smi did not run"
        return {"available": False, "reason": reason[:300]}
    header = run(["nvidia-smi"])
    return {
        "available": True,
        "gpus": parse_nvidia_csv(query[1], fields),
        "cuda_driver_api": parse_cuda_version(header[1]) if header else None,
    }


def collect_wsl() -> dict[str, Any] | None:
    if platform.system() != "Windows":
        return None
    result = run(["wsl", "--list", "--verbose"])
    if result is None:
        return {"available": False, "distros": [], "message": "wsl.exe not found"}
    code, out, err = result
    if code != 0:  # WSL feature off, or no distribution installed yet
        first_line = (out.strip() or err.strip()).splitlines()[:1]
        return {"available": False, "distros": [], "message": " ".join(first_line)[:200]}
    return {"available": True, "distros": parse_wsl_list(out)}


def collect_windows_long_paths() -> bool | None:
    if platform.system() != "Windows":
        return None
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        )
        return bool(winreg.QueryValueEx(key, "LongPathsEnabled")[0])
    except OSError:
        return False


def collect_torch() -> dict[str, Any] | None:
    """Only reported if PyTorch is already installed; T01 does not install it."""
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch

        info: dict[str, Any] = {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        if info["cuda_available"]:
            major, minor = torch.cuda.get_device_capability(0)
            info["device"] = torch.cuda.get_device_name(0)
            info["capability"] = f"{major}.{minor}"
            info["arch_list"] = torch.cuda.get_arch_list()
        return info
    except Exception as exc:  # report, never crash the preflight
        return {"error": repr(exc)[:300]}


def collect() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": "scripts/preflight.py",
        "os": collect_os(),
        "cpu": collect_cpu(),
        "memory": collect_memory(),
        "disk": collect_disk(),
        "python": collect_python(),
        "git": collect_git(),
        "gpu": collect_gpu(),
        "wsl": collect_wsl(),
        "windows_long_paths": collect_windows_long_paths(),
        "torch": collect_torch(),
    }


# --------------------------------------------------------------------------- checks


def check_python(version: tuple[int, ...]) -> Check:
    v = version[:2]
    text = ".".join(map(str, version))
    if v < MIN_PYTHON:
        return Check("python_version", FAIL, f"{text}: the package needs 3.10 or newer")
    if v == RECOMMENDED_PYTHON:
        return Check("python_version", PASS, f"{text}: recommended version")
    if v > MAX_CARLA_0916_PYTHON:
        return Check(
            "python_version", WARN, f"{text}: core works, but CARLA 0.9.16 has no wheel; use 3.12"
        )
    return Check("python_version", WARN, f"{text}: core works; 3.12 recommended (ROS 2 Jazzy)")


def check_ram(total_gib: float | None) -> Check:
    if total_gib is None:
        return Check("ram", SKIP, "could not read total RAM")
    status = PASS if total_gib >= MIN_RAM_GIB else WARN
    return Check("ram", status, f"{total_gib} GiB total (need {MIN_RAM_GIB:.0f})")


def check_disk(free_gib: float) -> Check:
    if free_gib < MIN_DISK_FREE_GIB:
        status = FAIL
    elif free_gib < RECOMMENDED_DISK_FREE_GIB:
        status = WARN
    else:
        status = PASS
    return Check("disk_free", status, f"{free_gib} GiB free (want {RECOMMENDED_DISK_FREE_GIB:.0f})")


def check_driver(driver: str | None) -> Check:
    version = parse_version(driver, 1)
    if version is None:
        return Check("nvidia_driver", FAIL, "driver version unknown")
    status = PASS if version[0] >= MIN_NVIDIA_DRIVER else FAIL
    return Check("nvidia_driver", status, f"{driver} (need R{MIN_NVIDIA_DRIVER}+ for RTX 50)")


def check_cuda(cuda: str | None) -> Check:
    version = parse_version(cuda, 2)
    if version is None:
        return Check("cuda_driver_api", FAIL, "CUDA version not shown by nvidia-smi")
    status = PASS if version >= MIN_CUDA_DRIVER_API else FAIL
    return Check("cuda_driver_api", status, f"driver supports CUDA {cuda} (need 12.8+)")


def check_vram(total_mib: int | None) -> Check:
    if total_mib is None:
        return Check("vram", WARN, "VRAM size not reported")
    status = PASS if total_mib >= MIN_VRAM_MIB else WARN
    return Check("vram", status, f"{total_mib} MiB")


def evaluate(report: dict[str, Any], ci: bool = False) -> list[Check]:
    checks = [Check("os", INFO, str(report["os"].get("name") or report["os"]["system"]))]
    py = report["python"]
    checks.append(check_python(tuple(py["version_info"])))
    checks.append(
        Check("python_64bit", PASS if py["bits"] == 64 else FAIL, f"{py['bits']}-bit interpreter")
    )
    checks.append(
        Check(
            "virtualenv",
            PASS if py["in_virtualenv"] else WARN,
            "running inside a venv" if py["in_virtualenv"] else "not inside a venv",
        )
    )
    checks.append(check_ram(report["memory"]["total_gib"]))
    checks.append(check_disk(report["disk"]["free_gib"]))
    git = report["git"]
    checks.append(
        Check("git", PASS if git["available"] else FAIL, git.get("version", "git not found"))
    )

    gpu = report["gpu"]
    if not gpu["available"]:
        status = SKIP if ci else FAIL
        detail = f"{gpu['reason']} (GPU tasks blocked; CPU core unaffected)"
        checks.append(Check("nvidia_gpu", status, detail))
    else:
        first = gpu["gpus"][0] if gpu["gpus"] else {}
        name = first.get("name", "unknown")
        cap = first.get("compute_cap")
        checks.append(Check("nvidia_gpu", PASS, f"{name}, compute capability {cap or 'n/a'}"))
        checks.append(check_driver(first.get("driver_version")))
        checks.append(check_cuda(gpu.get("cuda_driver_api")))
        checks.append(check_vram(first.get("memory.total")))

    if report["windows_long_paths"] is not None:
        enabled = report["windows_long_paths"]
        checks.append(
            Check(
                "windows_long_paths",
                PASS if enabled else WARN,
                "enabled" if enabled else "disabled; enable before ROS 2 or C++ builds",
            )
        )
    if report["wsl"] is not None:
        wsl = report["wsl"]
        listed = ", ".join(f"{d['name']} (WSL{d['version']})" for d in wsl["distros"])
        detail = f"distributions: {listed}" if listed else f"none ({wsl.get('message', '')})"
        checks.append(Check("wsl", INFO, detail))
    if report["torch"] is not None:
        checks.append(Check("torch", INFO, json.dumps(report["torch"])[:200]))
    return checks


# --------------------------------------------------------------------------- output


def format_report(report: dict[str, Any], checks: Sequence[Check]) -> str:
    cpu, mem, disk, py = report["cpu"], report["memory"], report["disk"], report["python"]
    lines = [
        "SENTINEL-X preflight",
        "=" * 72,
        f"OS      : {report['os'].get('name')} ({report['os']['system']} "
        f"{report['os']['release']}, {report['os']['machine']})",
        f"CPU     : {cpu['model']}, {cpu['logical_cores']} logical cores",
        f"RAM     : {mem['total_gib']} GiB total, {mem['available_gib']} GiB available",
        f"Disk    : {disk['free_gib']} of {disk['total_gib']} GiB free on {disk['checked']}",
        f"Python  : {py['version']} {py['implementation']} {py['bits']}-bit, "
        f"venv={py['in_virtualenv']}, pip {py['pip']}",
    ]
    gpu = report["gpu"]
    if gpu["available"]:
        for g in gpu["gpus"]:
            lines.append(
                f"GPU     : {g.get('name')}, {g.get('memory.total')} MiB, driver "
                f"{g.get('driver_version')}, CUDA {gpu.get('cuda_driver_api')}, "
                f"{g.get('temperature.gpu')} C, {g.get('power.draw')} W, {g.get('pstate')}"
            )
    else:
        lines.append(f"GPU     : none visible ({gpu['reason']})")
    lines += ["-" * 72, f"{'STATUS':<7} {'CHECK':<20} DETAIL"]
    lines += [f"{c.status:<7} {c.name:<20} {c.detail}" for c in checks]
    counts = Counter(c.status for c in checks)
    lines += [
        "-" * 72,
        " | ".join(f"{s} {counts.get(s, 0)}" for s in (PASS, WARN, FAIL, SKIP, INFO)),
    ]
    return "\n".join(lines)


def save(report: dict[str, Any], checks: Sequence[Check], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = report["created_utc"].replace("-", "").replace(":", "").replace("T", "-").rstrip("Z")
    path = directory / f"preflight-{report['os']['system'].lower()}-{stamp}.json"
    payload = dict(report, checks=[asdict(c) for c in checks])
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--save", type=Path, metavar="DIR", help="write the report as JSON here")
    parser.add_argument(
        "--ci", action="store_true", help="smoke-test mode: no GPU expected, exit code always 0"
    )
    args = parser.parse_args(argv)

    report = collect()
    checks = evaluate(report, ci=args.ci)
    print(format_report(report, checks))
    if args.save:
        path = save(report, checks, args.save).resolve()
        shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        print(f"saved {shown.as_posix()}")
    failed = [c for c in checks if c.status == FAIL]
    return 0 if args.ci or not failed else 1


if __name__ == "__main__":
    sys.exit(main())
