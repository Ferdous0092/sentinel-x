"""Multi-target tracking without oracle association.

The tracker receives a time and an array of detected positions per frame
and decides itself which detection belongs to which car:

1. **Predict** every track to the frame time (constant velocity, as before).
2. **Gate and score.** For each track/detection pair compute the
   Mahalanobis distance d^2 = y^T S^-1 y (how many "sigmas" apart they are,
   taking both uncertainties into account). Pairs above the gate (chi-square,
   2 degrees of freedom, 99 %: 9.21) are impossible.
3. **Assign** with the Hungarian algorithm: the one-to-one pairing with the
   smallest total d^2 (:func:`sentinel_x.association.hungarian`).
4. **Update** matched tracks with their detection (the EKF update from T04).
5. **Manage tracks.** An unmatched detection starts a tentative track. It
   becomes confirmed after ``confirm_hits`` hits, and is dropped if it
   misses twice before that (most false alarms never come back). A confirmed
   track survives ``max_misses`` missed frames by coasting on its
   prediction, which bridges short occlusions, then it is deleted.

Two options, tuned on the dev runs (docs/results/t13c-tracker-tuning.md):

* ``report_misses``: only report confirmed tracks that missed at most
  ``report_misses`` frames (1 = detected in the current or the previous
  frame). A track may coast for a long time internally (to find its car again
  after an occlusion) without being shown as a car where there is none.
* ``second_gate_m``: a second, looser matching round. Detections left over
  after the normal (Mahalanobis) match may join a confirmed track that got
  nothing, if they are within this many metres of its prediction, before a
  new track is born from them. A track that coasted for a while has drifted,
  so the strict gate often misses its own car when it comes back.

Measurement noise is not a circle: a roadside lidar is worse along the line
of sight (it sees only the near side of a car) than sideways. R is therefore
built in the radial/sideways directions of each detection and rotated, with
the standard deviations measured on the lidar detections of dev run 1. The
measured radial bias (detections sit too close to the pole) is corrected by
moving each detection outwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sentinel_x.association import hungarian
from sentinel_x.ekf import predict, update

H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])


@dataclass(frozen=True)
class MotConfig:
    q: float = 1.0
    gate: float = 9.21  # chi-square, 2 dof, 99 %
    confirm_hits: int = 3
    tentative_misses: int = 2
    max_misses: int = 15  # 1.5 s of internal coasting to find the car again (first version: 5)
    init_velocity_std: float = 10.0
    radial_std: float = 0.45
    sideways_std: float = 0.30
    radial_bias: float = 0.4  # detections are this much too close to the sensor
    report_misses: int | None = 1  # None = report every confirmed track
    second_gate_m: float | None = 3.0  # None = no second matching round


@dataclass
class MotTrack:
    track_id: int
    t: float
    x: np.ndarray
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    history: list[tuple[float, np.ndarray, bool]] = field(default_factory=list)  # t, x, matched
    #: index of the detection used in the latest step, None if the track coasted
    last_detection: int | None = None


class MultiTargetTracker:
    """Multi-target tracker; see the module docstring.

    ``keep_history`` stores every state of every track (for plots and
    diagnosis), ``keep_finished`` keeps deleted tracks in ``finished``. Both
    grow with run length: a long-running node (ROS 2) sets them to False so
    memory stays bounded. They do not change the tracking itself.
    """

    def __init__(
        self,
        config: MotConfig | None = None,
        *,
        keep_history: bool = True,
        keep_finished: bool = True,
    ) -> None:
        self.config = config or MotConfig()
        self.keep_history = keep_history
        self.keep_finished = keep_finished
        self.tracks: list[MotTrack] = []
        self.finished: list[MotTrack] = []
        self._next_id = 1

    def measurement(
        self, z: np.ndarray, radial_std: float | None = None, radial_bias: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bias-corrected position and its R, rotated to the line of sight.

        ``radial_std`` / ``radial_bias`` override the lidar values from the
        config for one detection (a camera-only detection from fusion, whose range
        is much less certain than a lidar one).
        """
        c = self.config
        std = c.radial_std if radial_std is None else radial_std
        bias = c.radial_bias if radial_bias is None else radial_bias
        r = float(np.hypot(*z))
        u = z / r if r > 1e-6 else np.array([1.0, 0.0])
        z_corr = z + bias * u
        rot = np.array([[u[0], -u[1]], [u[1], u[0]]])
        R = rot @ np.diag([std**2, c.sideways_std**2]) @ rot.T
        return z_corr, R

    def step(self, t: float, detections: np.ndarray, noise=None) -> list[MotTrack]:
        """Process one frame of (K, 2) detections at time ``t``; return confirmed tracks.

        ``noise``: optional list with one entry per detection, either None
        (lidar values from the config) or (radial_std, radial_bias).
        """
        c = self.config
        dets = np.asarray(detections, dtype=float).reshape(-1, 2)
        noise = [None] * len(dets) if noise is None else list(noise)
        if len(noise) != len(dets):
            raise ValueError("noise needs one entry per detection")
        meas = [
            self.measurement(z) if n is None else self.measurement(z, *n)
            for z, n in zip(dets, noise, strict=True)
        ]

        for trk in self.tracks:
            trk.x, trk.P = predict(trk.x, trk.P, t - trk.t, c.q)
            trk.t = t

        cost = np.full((len(self.tracks), len(dets)), np.inf)
        for i, trk in enumerate(self.tracks):
            for j, (z, R) in enumerate(meas):
                y = z - trk.x[:2]
                S = trk.P[:2, :2] + R
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 <= c.gate:
                    cost[i, j] = d2
        pairs = list(hungarian(cost))
        if c.second_gate_m is not None:
            pairs += self._second_round(pairs, meas)

        matched_tracks = {i for i, _ in pairs}
        matched_dets = {j for _, j in pairs}
        for i, j in pairs:
            trk = self.tracks[i]
            z, R = meas[j]
            trk.x, trk.P, _ = update(trk.x, trk.P, z, trk.x[:2], H, R)
            trk.hits += 1
            trk.misses = 0
            trk.last_detection = j
            if trk.hits >= c.confirm_hits:
                trk.confirmed = True
        survivors = []
        for i, trk in enumerate(self.tracks):
            if i not in matched_tracks:
                trk.misses += 1
                trk.last_detection = None
            if self.keep_history:
                trk.history.append((t, trk.x.copy(), i in matched_tracks))
            limit = c.max_misses if trk.confirmed else c.tentative_misses
            if trk.misses < limit:
                survivors.append(trk)
            elif self.keep_finished:
                self.finished.append(trk)
        self.tracks = survivors

        for j, (z, R) in enumerate(meas):
            if j in matched_dets:
                continue
            P0 = np.zeros((4, 4))
            P0[:2, :2] = R
            P0[2:, 2:] = np.eye(2) * c.init_velocity_std**2
            trk = MotTrack(self._next_id, t, np.array([z[0], z[1], 0.0, 0.0]), P0, last_detection=j)
            if self.keep_history:
                trk.history.append((t, trk.x.copy(), True))
            self._next_id += 1
            self.tracks.append(trk)
        limit = c.report_misses
        return [
            trk for trk in self.tracks if trk.confirmed and (limit is None or trk.misses <= limit)
        ]

    def _second_round(self, pairs, meas) -> list[tuple[int, int]]:
        """Leftover detections vs confirmed tracks that got nothing, by distance in metres."""
        used_t = {i for i, _ in pairs}
        used_d = {j for _, j in pairs}
        rows = [i for i, t in enumerate(self.tracks) if t.confirmed and i not in used_t]
        cols = [j for j in range(len(meas)) if j not in used_d]
        if not rows or not cols:
            return []
        cost = np.full((len(rows), len(cols)), np.inf)
        for a, i in enumerate(rows):
            for b, j in enumerate(cols):
                d = float(np.linalg.norm(meas[j][0] - self.tracks[i].x[:2]))
                if d <= self.config.second_gate_m:
                    cost[a, b] = d
        return [(rows[a], cols[b]) for a, b in hungarian(cost)]

    @property
    def all_tracks(self) -> list[MotTrack]:
        return self.finished + self.tracks


@dataclass
class ClearMot:
    """CLEAR MOT metrics (Bernardin and Stiefelhagen, 2008), accumulated per frame.

    Truth objects and hypotheses (confirmed tracks) are matched one-to-one
    within ``threshold`` metres. A truth object keeps its previous track if
    that track is still within the threshold; the rest are assigned with the
    Hungarian algorithm on distance.

    * FN: truth objects with no track (missed cars)
    * FP: tracks with no truth object (ghosts)
    * IDSW: a truth object's track differs from the last track it was matched
      to (also after a gap in which it was missed)
    * MOTA = 1 - (FN + FP + IDSW) / number of truth objects (1 is perfect;
      it can be negative)
    * MOTP: mean distance of the matched pairs (m)

    Identity metrics (Ristani et al., 2016), from the same updates:

    * Each truth car is paired with at most one track for the whole run (and
      each track with at most one car), choosing the pairing that maximises
      the number of frames in which the pair is within ``threshold``
      (IDTP). Frames where a car is covered by any other track do not count.
    * IDF1 = 2 IDTP / (truth car-frames + reported track-frames)
    * IDR = IDTP / truth car-frames, IDP = IDTP / reported track-frames
    * Unlike IDSW, which only counts the moment of a switch, IDF1 measures
      for how long each car kept its main track: a car that switches once
      halfway scores IDSW 1 but only 50 % identity recall.
    """

    threshold: float = 2.0
    gt: int = 0
    fn: int = 0
    fp: int = 0
    idsw: int = 0
    matches: int = 0
    distance_sum: float = 0.0
    hyp: int = 0
    _last: dict[int, int] = field(default_factory=dict)
    _together: dict[tuple[int, int], int] = field(default_factory=dict)

    def update(self, gt_ids, gt_pos, hyp_ids, hyp_pos) -> dict[int, int]:
        """Score one frame; returns the pairing {truth id: track id}."""
        gt_pos = np.asarray(gt_pos, dtype=float).reshape(-1, 2)
        hyp_pos = np.asarray(hyp_pos, dtype=float).reshape(-1, 2)
        gt_ids, hyp_ids = list(gt_ids), list(hyp_ids)
        dist = np.linalg.norm(gt_pos[:, None, :] - hyp_pos[None, :, :], axis=2)
        pairs: dict[int, int] = {}
        for g, gid in enumerate(gt_ids):  # keep last frame's pairing if still valid
            prev = self._last.get(gid)
            if prev in hyp_ids:
                h = hyp_ids.index(prev)
                if dist[g, h] <= self.threshold and h not in pairs.values():
                    pairs[g] = h
        cost = np.where(dist <= self.threshold, dist, np.inf)
        cost[list(pairs), :] = np.inf
        cost[:, list(pairs.values())] = np.inf
        for g, h in hungarian(cost):
            pairs[g] = h
        for g, h in pairs.items():
            gid, hid = gt_ids[g], hyp_ids[h]
            if gid in self._last and self._last[gid] != hid:
                self.idsw += 1
            self._last[gid] = hid
            self.distance_sum += float(dist[g, h])
        for g, h in zip(*np.nonzero(dist <= self.threshold), strict=True):
            key = (gt_ids[g], hyp_ids[h])
            self._together[key] = self._together.get(key, 0) + 1
        self.gt += len(gt_ids)
        self.hyp += len(hyp_ids)
        self.matches += len(pairs)
        self.fn += len(gt_ids) - len(pairs)
        self.fp += len(hyp_ids) - len(pairs)
        return {gt_ids[g]: hyp_ids[h] for g, h in pairs.items()}

    @property
    def mota(self) -> float:
        return 1.0 - (self.fn + self.fp + self.idsw) / self.gt if self.gt else float("nan")

    @property
    def motp(self) -> float:
        return self.distance_sum / self.matches if self.matches else float("nan")

    @property
    def recall(self) -> float:
        return self.matches / self.gt if self.gt else float("nan")

    def identity_pairs(self) -> dict[int, int]:
        """The whole-run pairing {truth id: track id} that maximises IDTP."""
        if not self._together:
            return {}
        gts = sorted({g for g, _ in self._together})
        hyps = sorted({h for _, h in self._together})
        cost = np.full((len(gts), len(hyps)), np.inf)
        for (g, h), n in self._together.items():
            cost[gts.index(g), hyps.index(h)] = -n  # most frames together = lowest cost
        return {gts[r]: hyps[c] for r, c in hungarian(cost)}

    @property
    def idtp(self) -> int:
        return sum(self._together[p] for p in self.identity_pairs().items())

    @property
    def idf1(self) -> float:
        total = self.gt + self.hyp
        return 2 * self.idtp / total if total else float("nan")

    @property
    def idr(self) -> float:
        return self.idtp / self.gt if self.gt else float("nan")

    @property
    def idp(self) -> float:
        return self.idtp / self.hyp if self.hyp else float("nan")
