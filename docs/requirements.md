# Requirements and traceability

Each requirement names the evidence that shows it is met. Status is updated
in the same commit as the evidence.

| ID | Requirement | Evidence | Status |
|----|-------------|----------|--------|
| REQ-01 | Software only; no physical sensor or board needed | Fresh clone + `pip install -e ".[dev]"` + `pytest` passes on Linux and Windows CI and in the Docker image | Met |
| REQ-02 | Correct coordinate and time conventions | Transform, sign and timestamp tests (`tests/test_events.py`, `tests/test_carla_sensors.py`); radar velocity sign checked against truth (`docs/results/t15a-radar-detector.md`) | Met |
| REQ-03 | Delayed observations handled with bounded history | Chronological-equivalence test and measured lag trade-off (`tests/test_fixed_lag.py`, README result 1) | Met for the lag budget; a hard buffer capacity is open (audit A9) |
| REQ-04 | Calibrated uncertainty without oracle inputs | NEES on the synthetic study; held-out coverage on CARLA data | Partly met: NEES only with oracle association |
| REQ-05 | Warning reliability at matched operating points | Paired miss vs false-warning curves for a downstream warning | Open (see `roadmap.md`, Later) |
| REQ-06 | Computation delay and workload measured | Stage-by-stage timing (`docs/results/v03b-speed.md`), ROS 2 callback times (`docs/results/v03c-ros2-docker.md`) | Met for replay on one laptop; live sensor path not measured |
| REQ-07 | Licenses, dependencies and provenance documented | `LICENSE`, `THIRD_PARTY_NOTICES.md`, `environment/`, run manifests in `docs/results/` | Met |
| REQ-08 | No ground truth in the operational path | `tests/test_truth_isolation.py`; oracle association only in the labelled synthetic study | Met |
| REQ-09 | Ports give the same result as the reference | C++ and ROS 2 parity with the Python tracker (`docs/results/v03a-cpp-parity.md`, `v03c-ros2-docker.md`), C++ fixture test in CI | Met |

## Evaluation rules

- Settings are chosen on dev seeds (1, 4, 5) by a rule written down before
  the comparison runs.
- Each test set is recorded with fresh seeds after the setting is frozen and
  scored once. Used test seeds are listed in `src/sentinel_x/seeds.py`, and
  the example scripts refuse them for tuning.
- Comparisons between two methods are paired (same runs) and report in how
  many runs one is better.
