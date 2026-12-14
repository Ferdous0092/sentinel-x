import numpy as np
import pytest

from sentinel_x.sim import ScenarioConfig, SensorConfig, TargetConfig


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def _make_config(**overrides) -> ScenarioConfig:
    """A tiny, noise-free scenario. Tests switch on only the effect they check."""
    sensor_kwargs = overrides.pop("sensor", {})
    sensor = SensorConfig(
        **{
            "sensor_id": "s",
            "model": "position",
            "rate_hz": 10.0,
            "noise_std": (0.0, 0.0),
            **sensor_kwargs,
        }
    )
    target = overrides.pop(
        "target", TargetConfig(1, (0.0, 0.0, 10.0, 0.0), accel_noise_density=0.0)
    )
    return ScenarioConfig(
        **{"duration": 2.0, "targets": (target,), "sensors": (sensor,), **overrides}
    )


@pytest.fixture
def make_config():
    """Factory fixture: ``make_config(sensor={...}, faults=(...), ...)``."""
    return _make_config
