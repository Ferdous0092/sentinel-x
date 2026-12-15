"""Tests for scripts/preflight.py (task T01).

The parsers are tested with captured outputs, so these tests need no GPU and
no Windows machine. The last tests run the real collectors on whatever
machine runs pytest (Linux and Windows in CI).
"""

import getpass
import json
import platform

import preflight
import pytest

NVIDIA_LINE = "NVIDIA GeForce RTX 5060 Laptop GPU, 580.97, 8151, 412, 46, [N/A], P8, 12.0"
NVIDIA_HEADER = """
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.97                 Driver Version: 580.97         CUDA Version: 13.0     |
+-----------------------------------------------------------------------------------------+
"""
WSL_LIST = (
    "  NAME            STATE           VERSION\r\n"
    "* Ubuntu-24.04    Stopped         2\r\n"
    "  docker-desktop  Running         2\r\n"
)


def test_decode_utf16_output_from_wsl():
    raw = WSL_LIST.encode("utf-16-le")
    assert preflight.decode_output(raw) == WSL_LIST
    assert preflight.decode_output(b"\xff\xfe" + raw) == WSL_LIST


def test_decode_plain_utf8():
    assert preflight.decode_output(b"Caf\xc3\xa9 GPU\n") == "Caf\u00e9 GPU\n"


def test_parse_wsl_list():
    distros = preflight.parse_wsl_list(WSL_LIST)
    assert distros == [
        {"name": "Ubuntu-24.04", "state": "Stopped", "version": 2, "default": True},
        {"name": "docker-desktop", "state": "Running", "version": 2, "default": False},
    ]


def test_parse_nvidia_csv_types_and_missing_values():
    (gpu,) = preflight.parse_nvidia_csv(NVIDIA_LINE, preflight.NVIDIA_FIELDS)
    assert gpu["name"] == "NVIDIA GeForce RTX 5060 Laptop GPU"
    assert gpu["driver_version"] == "580.97"
    assert gpu["memory.total"] == 8151
    assert gpu["temperature.gpu"] == 46
    assert gpu["power.draw"] is None  # laptops often report [N/A]
    assert gpu["compute_cap"] == "12.0"


def test_parse_cuda_version_from_header():
    assert preflight.parse_cuda_version(NVIDIA_HEADER) == "13.0"
    assert preflight.parse_cuda_version("no header here") is None


def test_parse_cuda_version_new_header_format():
    # Header printed by NVIDIA driver 617.71 (seen on the RTX 5060 laptop, Dec 2026).
    header = "| NVIDIA-SMI 617.71   KMD Version: 617.71   CUDA UMD Version: 13.4 |"
    assert preflight.parse_cuda_version(header) == "13.4"


def test_parse_meminfo():
    text = "MemTotal:       32617264 kB\nMemFree:  1000 kB\nMemAvailable:   28000000 kB\n"
    assert preflight.parse_meminfo(text) == (32617264 * 1024, 28000000 * 1024)


@pytest.mark.parametrize(
    ("version", "build"), [("10.0.26100", 26100), ("10.0.19045", 19045), ("10.0", None)]
)
def test_parse_windows_build(version, build):
    assert preflight.parse_windows_build(version) == build


def test_parse_os_release():
    text = 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\n'
    assert preflight.parse_os_release(text) == "Ubuntu 24.04.1 LTS"


@pytest.mark.parametrize(
    ("version", "status"),
    [
        ((3, 9, 18), "FAIL"),
        ((3, 10, 11), "WARN"),
        ((3, 12, 8), "PASS"),
        ((3, 13, 1), "WARN"),
    ],
)
def test_check_python(version, status):
    assert preflight.check_python(version).status == status


@pytest.mark.parametrize(
    ("driver", "status"),
    [("566.36", "FAIL"), ("570.86", "PASS"), ("580.97", "PASS"), (None, "FAIL")],
)
def test_check_driver(driver, status):
    assert preflight.check_driver(driver).status == status


@pytest.mark.parametrize(
    ("cuda", "status"), [("12.6", "FAIL"), ("12.8", "PASS"), ("13.0", "PASS"), (None, "FAIL")]
)
def test_check_cuda(cuda, status):
    assert preflight.check_cuda(cuda).status == status


@pytest.mark.parametrize(("free", "status"), [(12.0, "FAIL"), (60.0, "WARN"), (420.0, "PASS")])
def test_check_disk(free, status):
    assert preflight.check_disk(free).status == status


def test_collect_runs_on_this_machine_and_is_json_safe():
    report = preflight.collect()
    text = json.dumps(report)
    for key in ("os", "cpu", "memory", "disk", "python", "git", "gpu"):
        assert key in report
    assert report["cpu"]["logical_cores"] >= 1
    assert report["disk"]["free_gib"] > 0
    # Privacy: nothing that identifies the machine or the user.
    for secret in (platform.node(), getpass.getuser()):
        if len(secret) >= 4:
            assert secret not in text


def test_main_ci_mode_saves_json_and_exits_zero(tmp_path, capsys):
    assert preflight.main(["--ci", "--save", str(tmp_path)]) == 0
    (saved,) = tmp_path.glob("preflight-*.json")
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["schema_version"] == preflight.SCHEMA_VERSION
    assert {c["status"] for c in data["checks"]} <= {"PASS", "WARN", "FAIL", "SKIP", "INFO"}
    assert "SENTINEL-X preflight" in capsys.readouterr().out
