"""A1 / ADR-0003: no operational tracker module may touch ground truth.

Truth enters only through sentinel_x.oracle (for the single-target
baselines) and the evaluation code. This test reads the source of every
module on the operational path and fails if any of them mentions the truth
record type or imports the oracle.
"""

import importlib
import inspect

import pytest

OPERATIONAL = [
    "sentinel_x.ekf",
    "sentinel_x.fixed_lag",
    "sentinel_x.fault_isolation",
    "sentinel_x.association",
    "sentinel_x.mot",
    "sentinel_x.lidar_detection",
]


@pytest.mark.parametrize("name", OPERATIONAL)
def test_module_never_sees_truth(name):
    source = inspect.getsource(importlib.import_module(name))
    assert "TruthRecord" not in source
    assert "sentinel_x.oracle" not in source
    assert "true_capture_time" not in source
