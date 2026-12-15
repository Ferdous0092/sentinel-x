"""Turn a simulation into tracker events, save them, and read them back (T02).

Run from the repository root:

    python examples/export_events.py

Writes results/events-seed0.jsonl (results/ is git-ignored).
"""

from pathlib import Path

from sentinel_x.events import from_simulation, read_jsonl, validate_stream, write_jsonl
from sentinel_x.sim import default_scenario, simulate

result = simulate(default_scenario(seed=0))
events, truth = from_simulation(result)
validate_stream(events)

out = Path("results") / "events-seed0.jsonl"
out.parent.mkdir(exist_ok=True)
n = write_jsonl(out, events)
back = read_jsonl(out)

print(f"{n} events written to {out.as_posix()} ({out.stat().st_size / 1024:.0f} KiB)")
print(f"read back identical: {back == events}")
print(f"truth records kept separately: {len(truth)}")
print()
print("sensor  seq  capture_ns   arrival_ns   apparent latency ms")
for e in events[:5]:
    print(
        f"{e.sensor_id:<7} {e.sequence_id:<4} {e.capture_time_ns:<12} "
        f"{e.arrival_time_ns:<12} {e.apparent_latency_ns / 1e6:.3f}"
    )
