"""Run the default scenario and print what the fusion node would receive.

    python examples/inspect_scenario.py

Shows per-sensor counts, latency and out-of-sequence rates, then repeats the
run with a 40 ms clock fault on the lidar to show its effect on timestamps.
"""

import numpy as np

from sentinel_x.sim import ClockOffsetFault, default_scenario, out_of_sequence_mask, simulate


def summarize(title, result):
    print(f"\n== {title} ==")
    ms = result.measurements
    oosm = out_of_sequence_mask(ms)
    sensors = np.array([m.sensor_id for m in ms])
    print(f"{'sensor':<8}{'count':>7}{'latency ms':>12}{'OOSM %':>9}{'|stamp err| ms':>16}")
    for sid in dict.fromkeys(sensors):  # unique, in order of first arrival
        sel = sensors == sid
        sub = [m for m in ms if m.sensor_id == sid]
        lat = np.mean([m.latency for m in sub]) * 1e3
        stamp_err = np.mean([abs(m.t_stamp - m.true_time) for m in sub]) * 1e3
        print(f"{sid:<8}{sel.sum():>7}{lat:>12.1f}{100 * oosm[sel].mean():>9.1f}{stamp_err:>16.2f}")
    print(f"total {len(ms)} measurements, {100 * oosm.mean():.1f} % out of sequence")


def main():
    summarize("clean", simulate(default_scenario(seed=0)))
    fault = ClockOffsetFault("lidar", t_start=5.0, t_end=15.0, offset=0.04)
    summarize(
        "lidar clock +40 ms from t=5 s to 15 s", simulate(default_scenario(seed=0, faults=(fault,)))
    )


if __name__ == "__main__":
    main()
