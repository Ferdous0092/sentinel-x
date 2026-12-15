#!/usr/bin/env python3
"""Record CARLA traffic around a fixed point to CSV (task T08).

Runs with the CARLA client venv, NOT the project venv (the project core
never depends on CARLA, ADR-0001/0006):

    C:\\carla\\CarlaUE4.exe -quality-level=Low          (server, first window)
    C:\\carla\\venv\\Scripts\\python scripts\\carla_record.py --out data\\carla\\town10_seed1.csv

What it does:

1. Switches the server to synchronous mode with a fixed time step, so the
   simulation advances only when this script says so and every run with the
   same seed spawns the same traffic.
2. Spawns ``--vehicles`` cars with autopilot at the spawn points closest to
   a fixed "roadside unit" location (spawn point ``--rig``), so traffic
   passes near it.
3. Records every car's position and velocity at every tick, relative to the
   rig, and writes a CSV plus a small JSON file describing the run.
4. Always restores the server's previous settings and removes its cars,
   even after an error or Ctrl+C.

Coordinates: CARLA uses a LEFT-handed frame (x forward, y right). The
project uses a right-handed frame (x east, y north-ish, counter-clockwise
angles), so y and vy are negated here, once, at the edge.

The CSV goes to data/, which Git ignores (ADR-0001: no raw data in Git).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

try:
    import carla
except ImportError:  # pragma: no cover - only on machines without CARLA
    sys.exit(
        "The 'carla' package is missing. Run this script with the CARLA venv:\n"
        "  C:\\carla\\venv\\Scripts\\python scripts\\carla_record.py ..."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, required=True, help="output CSV path, e.g. data/carla/run.csv"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000, help="Traffic Manager port")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--vehicles", type=int, default=30)
    p.add_argument("--rig", type=int, default=0, help="index of the spawn point used as the rig")
    p.add_argument("--duration", type=float, default=30.0, help="seconds recorded")
    p.add_argument("--warmup", type=float, default=3.0, help="seconds simulated before recording")
    p.add_argument("--dt", type=float, default=0.02, help="fixed simulation step in seconds")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    print(f"connected: server {client.get_server_version()}, map {world.get_map().name}")

    original_settings = world.get_settings()
    tm = client.get_trafficmanager(args.tm_port)
    actor_ids: list[int] = []
    rows: list[tuple] = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.dt
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)
        tm.set_global_distance_to_leading_vehicle(2.5)

        spawn_points = world.get_map().get_spawn_points()
        rig = spawn_points[args.rig].location
        nearest = sorted(spawn_points, key=lambda sp: sp.location.distance(rig))
        blueprints = [
            bp
            for bp in world.get_blueprint_library().filter("vehicle.*")
            if bp.has_attribute("number_of_wheels")
            and int(bp.get_attribute("number_of_wheels")) == 4
        ]
        blueprints.sort(key=lambda bp: bp.id)  # same order every run -> same choices

        batch = []
        for sp in nearest[: args.vehicles]:
            bp = rng.choice(blueprints)
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "autopilot")
            batch.append(
                carla.command.SpawnActor(bp, sp).then(
                    carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())
                )
            )
        for response in client.apply_batch_sync(batch, True):
            if not response.error:
                actor_ids.append(response.actor_id)
        print(
            f"spawned {len(actor_ids)} of {args.vehicles} vehicles near rig {args.rig} "
            f"({rig.x:.1f}, {rig.y:.1f})"
        )
        if not actor_ids:
            raise RuntimeError("no vehicle could be spawned")
        types = {a.id: a.type_id for a in world.get_actors(actor_ids)}

        for _ in range(round(args.warmup / args.dt)):
            world.tick()

        n_ticks = round(args.duration / args.dt)
        t0 = None
        started = time.perf_counter()
        for k in range(n_ticks):
            world.tick()
            snap = world.get_snapshot()
            t_sim = snap.timestamp.elapsed_seconds
            t0 = t_sim if t0 is None else t0
            for aid in actor_ids:
                a = snap.find(aid)
                if a is None:
                    continue
                tf = a.get_transform()
                v = a.get_velocity()
                rows.append(
                    (
                        round(t_sim - t0, 6),
                        aid,
                        types[aid],
                        round(tf.location.x - rig.x, 4),
                        round(-(tf.location.y - rig.y), 4),  # left- to right-handed
                        round(v.x, 4),
                        round(-v.y, 4),
                        round(-tf.rotation.yaw, 3),
                    )
                )
            if (k + 1) % round(5.0 / args.dt) == 0:
                print(f"  recorded {(k + 1) * args.dt:5.1f} s of {args.duration:.0f} s")
        wall = time.perf_counter() - started
    finally:
        if actor_ids:
            client.apply_batch_sync([carla.command.DestroyActor(i) for i in actor_ids], True)
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        print("server settings restored, vehicles removed")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "actor_id", "type_id", "x_m", "y_m", "vx_mps", "vy_mps", "yaw_deg"])
        w.writerows(rows)
    meta = {
        "carla_server": client.get_server_version(),
        "map": world.get_map().name,
        "seed": args.seed,
        "vehicles_spawned": len(actor_ids),
        "rig_spawn_index": args.rig,
        "rig_location_carla": [rig.x, rig.y, rig.z],
        "dt_s": args.dt,
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "frame": "right-handed, origin at rig, y = -y_carla",
        "rows": len(rows),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    speeds = [math.hypot(r[5], r[6]) for r in rows]
    print(
        f"wrote {len(rows)} rows to {args.out.as_posix()} "
        f"(mean speed {sum(speeds) / len(speeds):.1f} m/s, {wall:.0f} s wall time)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
