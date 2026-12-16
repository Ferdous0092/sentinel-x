#!/usr/bin/env python3
"""Record camera, lidar and radar from a roadside pole in CARLA (task T11).

Runs with the CARLA client venv, NOT the project venv (ADR-0001/0006):

    C:\\carla\\CarlaUE4.exe -quality-level=Low          (server, first window)
    C:\\carla\\venv\\Scripts\\python scripts\\carla_record_sensors.py --out data\\carla\\run1

A "roadside unit" (RSU) is a pole next to the road with sensors on it. Here
the pole stands at spawn point ``--rig`` (the same place as T08), and the
sensors sit ``--height`` metres up, looking along the road:

* lidar: 32 channels, 360 degrees, one full turn per tick,
* radar: 60 x 10 degrees field of view, facing along the road,
* cameras: RGB, tilted down 12 deg. ``--cameras 4`` (default since T14)
  mounts four 90 deg cameras (front, right, back, left), so together they
  see all around, like the lidar; ``--cameras 1`` is the single T11 camera.

Every sensor fires on every tick (``--dt`` = 0.05 s, 20 Hz), so all data of a
tick belongs to the same instant. Lower sensor rates are made later by
skipping frames, which keeps this script simple and exactly synchronous.

Output folder (inside data/, which Git ignores):

    truth.csv          every car at every tick, rig frame, same columns as T08
                       (so sentinel_x.carla_replay can read it too)
    frames/000000.npz  per tick: t_s, lidar (N, 4) x y z intensity in the
                       LIDAR frame, radar (M, 4) depth azimuth altitude
                       velocity in the RADAR frame (raw, as CARLA gives them)
    camera/000000.png  every --camera-every-th tick (front camera)
    camera_right/, camera_back/, camera_left/   the same, with --cameras 4
    meta.json          map, seed, rig, sensor settings, each sensor's 4x4
                       sensor-to-world matrix, camera intrinsics, and the
                       bounding-box size of every car

Raw sensor data stays in the sensor frames on purpose: converting to the rig
frame happens in the project code (sentinel_x.carla_sensors), where it is
tested. Only truth.csv is converted here, exactly like T08 (y negated).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import random
import sys
import time
from pathlib import Path

import numpy as np

try:
    import carla
except ImportError:  # pragma: no cover - only on machines without CARLA
    sys.exit(
        "The 'carla' package is missing. Run this script with the CARLA venv:\n"
        "  C:\\carla\\venv\\Scripts\\python scripts\\carla_record_sensors.py ..."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="output folder, e.g. data/carla/run1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000, help="Traffic Manager port")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--vehicles",
        type=int,
        default=30,
        help="number of cars; 0 records the empty street (lidar background, T12)",
    )
    p.add_argument("--rig", type=int, default=0, help="index of the spawn point used as the pole")
    p.add_argument("--height", type=float, default=4.0, help="sensor height above the road (m)")
    p.add_argument("--yaw", type=float, default=0.0, help="extra yaw of camera/radar (deg)")
    p.add_argument("--duration", type=float, default=30.0, help="seconds recorded")
    p.add_argument("--warmup", type=float, default=3.0, help="seconds simulated before recording")
    p.add_argument("--dt", type=float, default=0.05, help="fixed simulation step in seconds")
    p.add_argument("--camera-every", type=int, default=2, help="save every n-th camera image")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--image-height", type=int, default=540)
    p.add_argument("--fov", type=float, default=90.0, help="camera horizontal field of view")
    p.add_argument(
        "--cameras",
        type=int,
        choices=(1, 4),
        default=4,
        help="1 = one camera facing --yaw (T11); 4 = front, right, back, left: 360 deg (T14)",
    )
    return p.parse_args(argv)


def lidar_blueprint(library, dt: float):
    bp = library.find("sensor.lidar.ray_cast")
    for key, value in {
        "channels": "32",
        "range": "80",
        "points_per_second": "600000",
        "rotation_frequency": str(1.0 / dt),  # one full turn per tick
        "upper_fov": "5",
        "lower_fov": "-35",  # mounted high, so mostly look down
        "sensor_tick": "0.0",
    }.items():
        bp.set_attribute(key, value)
    return bp


def radar_blueprint(library):
    bp = library.find("sensor.other.radar")
    for key, value in {
        "horizontal_fov": "60",
        "vertical_fov": "10",
        "range": "100",
        "points_per_second": "6000",
        "sensor_tick": "0.0",
    }.items():
        bp.set_attribute(key, value)
    return bp


def camera_blueprint(library, args):
    bp = library.find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(args.width))
    bp.set_attribute("image_size_y", str(args.image_height))
    bp.set_attribute("fov", str(args.fov))
    bp.set_attribute("sensor_tick", "0.0")
    return bp


# camera name -> extra yaw (deg). CARLA yaw turns clockwise seen from above,
# so +90 looks to the RIGHT of the front camera. "camera" keeps the T11 name.
CAMERA_NAMES = ("camera", "camera_right", "camera_back", "camera_left")
CAMERA_YAW = {"camera": 0.0, "camera_right": 90.0, "camera_back": 180.0, "camera_left": 270.0}


def matrix(transform) -> list[list[float]]:
    return [[float(v) for v in row] for row in transform.get_matrix()]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    cameras = CAMERA_NAMES[: args.cameras]
    for name in cameras:
        (args.out / name).mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    print(f"connected: server {client.get_server_version()}, map {world.get_map().name}")

    original_settings = world.get_settings()
    tm = client.get_trafficmanager(args.tm_port)
    actor_ids: list[int] = []
    sensors: dict[str, object] = {}
    queues: dict[str, queue.Queue] = {}
    rows: list[tuple] = []
    meta: dict = {}
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.dt
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)
        tm.set_global_distance_to_leading_vehicle(2.5)

        spawn_points = world.get_map().get_spawn_points()
        rig_tf = spawn_points[args.rig]
        rig = rig_tf.location
        nearest = sorted(spawn_points, key=lambda sp: sp.location.distance(rig))
        library = world.get_blueprint_library()
        blueprints = [
            bp
            for bp in library.filter("vehicle.*")
            if bp.has_attribute("number_of_wheels")
            and int(bp.get_attribute("number_of_wheels")) == 4
        ]
        blueprints.sort(key=lambda bp: bp.id)

        # --- sensors on the pole (static: spawned without a parent) ---------
        top = carla.Location(rig.x, rig.y, rig.z + args.height)
        look = rig_tf.rotation.yaw + args.yaw
        mounts = {
            "lidar": (lidar_blueprint(library, args.dt), carla.Rotation(yaw=look)),
            "radar": (radar_blueprint(library), carla.Rotation(pitch=-5.0, yaw=look)),
        }
        for name in cameras:
            mounts[name] = (
                camera_blueprint(library, args),
                carla.Rotation(pitch=-12.0, yaw=look + CAMERA_YAW[name]),
            )
        for name, (bp, rot) in mounts.items():
            actor = world.spawn_actor(bp, carla.Transform(top, rot))
            q: queue.Queue = queue.Queue()
            actor.listen(q.put)
            sensors[name], queues[name] = actor, q

        # --- traffic ---------------------------------------------------------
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
        for response in client.apply_batch_sync(batch, True) if batch else []:
            if not response.error:
                actor_ids.append(response.actor_id)
        print(
            f"spawned {len(actor_ids)} of {args.vehicles} vehicles and {len(sensors)} sensors "
            f"at rig {args.rig} ({rig.x:.1f}, {rig.y:.1f}), {args.height:.1f} m up, "
            f"facing {look:.0f} deg"
        )
        if args.vehicles > 0 and not actor_ids:
            raise RuntimeError("no vehicle could be spawned")
        actors = {a.id: a for a in world.get_actors(actor_ids)} if actor_ids else {}

        for _ in range(round(args.warmup / args.dt)):
            frame = world.tick()
            for q in queues.values():  # throw away warm-up data
                while not q.empty():
                    q.get_nowait()

        f = args.fov
        focal = args.width / (2.0 * math.tan(math.radians(f) / 2.0))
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
            "camera_every": args.camera_every,
            "cameras": list(cameras),
            "frame": "truth.csv: right-handed, origin at rig (road level), y = -y_carla",
            "sensors": {
                name: {
                    "type": actor.type_id,
                    "attributes": dict(actor.attributes),
                    "sensor_to_world": matrix(actor.get_transform()),
                }
                for name, actor in sensors.items()
            },
            "camera_intrinsics": {
                "width": args.width,
                "height": args.image_height,
                "fov_deg": args.fov,
                "K": [[focal, 0.0, args.width / 2], [0.0, focal, args.image_height / 2], [0, 0, 1]],
            },
            "vehicles": {
                str(aid): {
                    "type_id": a.type_id,
                    "extent_m": [
                        a.bounding_box.extent.x,
                        a.bounding_box.extent.y,
                        a.bounding_box.extent.z,
                    ],
                    "box_center_m": [
                        a.bounding_box.location.x,
                        a.bounding_box.location.y,
                        a.bounding_box.location.z,
                    ],
                }  # fmt: skip
                for aid, a in actors.items()
            },
        }

        n_ticks = round(args.duration / args.dt)
        t0 = None
        started = time.perf_counter()
        for k in range(n_ticks):
            frame = world.tick()
            data = {}
            for name, q in queues.items():
                item = q.get(timeout=10.0)
                while item.frame < frame:  # stale data from an earlier tick
                    item = q.get(timeout=10.0)
                data[name] = item
            snap = world.get_snapshot()
            t_sim = snap.timestamp.elapsed_seconds
            t0 = t_sim if t0 is None else t0
            t_rel = round(t_sim - t0, 6)

            lidar = np.frombuffer(data["lidar"].raw_data, dtype=np.float32).reshape(-1, 4)
            radar_raw = np.frombuffer(data["radar"].raw_data, dtype=np.float32).reshape(-1, 4)
            # CARLA order is [velocity, altitude, azimuth, depth]; store a clear order
            radar = radar_raw[:, [3, 2, 1, 0]].copy()  # depth, azimuth, altitude, velocity
            np.savez_compressed(
                args.out / "frames" / f"{k:06d}.npz",
                t_s=np.float64(t_rel),
                lidar=lidar,
                radar=radar,
            )
            if k % args.camera_every == 0:
                for name in cameras:
                    data[name].save_to_disk(str(args.out / name / f"{k:06d}.png"))

            for aid in actor_ids:
                a = snap.find(aid)
                if a is None:
                    continue
                tf = a.get_transform()
                v = a.get_velocity()
                rows.append(
                    (
                        t_rel,
                        aid,
                        actors[aid].type_id,
                        round(tf.location.x - rig.x, 4),
                        round(-(tf.location.y - rig.y), 4),
                        round(v.x, 4),
                        round(-v.y, 4),
                        round(-tf.rotation.yaw, 3),
                    )
                )
            if (k + 1) % round(5.0 / args.dt) == 0:
                print(
                    f"  recorded {(k + 1) * args.dt:5.1f} s of {args.duration:.0f} s "
                    f"(last frame: {len(lidar)} lidar points, {len(radar)} radar detections)"
                )
        wall = time.perf_counter() - started
    finally:
        for actor in sensors.values():
            actor.stop()
            actor.destroy()
        if actor_ids:
            client.apply_batch_sync([carla.command.DestroyActor(i) for i in actor_ids], True)
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        print("server settings restored, sensors and vehicles removed")

    with (args.out / "truth.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["t_s", "actor_id", "type_id", "x_m", "y_m", "vx_mps", "vy_mps", "yaw_deg"])
        w.writerows(rows)
    meta["rows"] = len(rows)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {n_ticks} frames, "
        f"{sum(len(list((args.out / c).glob('*.png'))) for c in cameras)} images and "
        f"{len(rows)} truth rows to {args.out.as_posix()} ({wall:.0f} s wall time)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
