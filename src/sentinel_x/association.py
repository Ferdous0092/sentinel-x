"""Optimal assignment (Hungarian algorithm) for data association (T13).

Given a cost matrix C (rows = tracks, columns = detections), find the
one-to-one pairing with the smallest total cost. Pairs that are not allowed
(outside the gate) have cost ``inf`` and are never returned.

Written out in numpy instead of importing SciPy, so the core keeps a single
dependency and every line can be explained. It is the classic O(n^3)
shortest-augmenting-path version with row and column potentials (Kuhn 1955,
Munkres 1957; this form follows Jonker and Volgenant). For the tens of
objects a roadside unit sees, that is far below a millisecond.
"""

from __future__ import annotations

import numpy as np


def hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost pairs (row, col) of a rectangular cost matrix.

    ``inf`` entries are forbidden. Rows or columns that cannot be paired
    with a finite cost are left out, so the result can be shorter than
    ``min(n_rows, n_cols)``.
    """
    c = np.asarray(cost, dtype=float)
    if c.ndim != 2:
        raise ValueError("cost must be a 2-D matrix")
    n_rows, n_cols = c.shape
    if n_rows == 0 or n_cols == 0:
        return []
    finite = np.isfinite(c)
    if not finite.any():
        return []
    # Square matrix: forbidden and padding cells get a cost larger than any
    # finite solution, so they are only used when nothing else is possible.
    big = (np.abs(c[finite]).max() + 1.0) * (n_rows + n_cols + 1)
    n = max(n_rows, n_cols)
    a = np.full((n, n), big)
    a[:n_rows, :n_cols] = np.where(finite, c, big)

    INF = np.inf
    u = np.zeros(n + 1)  # row potentials (1-based, index 0 is a helper)
    v = np.zeros(n + 1)  # column potentials
    p = np.zeros(n + 1, dtype=int)  # p[j] = row matched to column j (0 = none)
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = a[i0 - 1] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            candidates = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(candidates)) + 1
            delta = candidates[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:  # flip the augmenting path
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    pairs = []
    for j in range(1, n + 1):
        i = p[j] - 1
        col = j - 1
        if i < n_rows and col < n_cols and finite[i, col]:
            pairs.append((int(i), int(col)))
    pairs.sort()
    return pairs
