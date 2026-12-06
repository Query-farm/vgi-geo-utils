# Copyright 2026 Query Farm LLC - https://query.farm

"""Polyline simplification algorithms operating on coordinate sequences.

Every algorithm here is a *point-elimination* algorithm: it never invents new
vertices, it only chooses a subset of the input vertices to keep. Each function
therefore takes an ``(N, 2)`` array of XY coordinates and returns a sorted
1-D ``int`` array of the indices to keep (always including the first and last
vertex). Working in index space lets the caller rebuild the geometry from the
*original* coordinates, preserving any Z/M values that were dropped from the 2-D
view used for the distance math.

Implemented algorithms:

- :func:`visvalingam_whyatt` — area-based, https://en.wikipedia.org/wiki/Visvalingam%E2%80%93Whyatt_algorithm
- :func:`reumann_witkam`     — moving-line corridor
- :func:`opheim`            — Reumann-Witkam with min/max radial bounds
- :func:`lang`              — fixed look-ahead window
- :func:`zhao_saalfeld`     — expanding-sleeve fitting

The Reumann-Witkam, Opheim and Lang variants follow the definitions used by the
``psimpl`` reference library (https://psimpl.sourceforge.net/), which is the most
widely cited concrete formulation of these otherwise loosely specified methods.
"""

from __future__ import annotations

import heapq

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "lang",
    "opheim",
    "reumann_witkam",
    "visvalingam_whyatt",
    "zhao_saalfeld",
]


def _as_xy(coords: NDArray[np.float64]) -> NDArray[np.float64]:
    """Coerce input to a contiguous ``(N, 2)`` float64 array (XY only)."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"expected an (N, >=2) coordinate array, got shape {arr.shape}")
    return np.ascontiguousarray(arr[:, :2])


def _perp_distance_to_line(
    points: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Perpendicular distance from each row of ``points`` to the *infinite* line a→b.

    When ``a == b`` the "line" degenerates to a point and the Euclidean distance
    to that point is returned instead.
    """
    ab = b - a
    denom = float(np.hypot(ab[0], ab[1]))
    ap = points - a
    if denom == 0.0:
        return np.hypot(ap[:, 0], ap[:, 1])
    # 2-D cross product magnitude / |ab|
    cross: NDArray[np.float64] = np.abs(ap[:, 0] * ab[1] - ap[:, 1] * ab[0])
    return cross / denom


def _seg_distance(points: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Perpendicular distance from each row of ``points`` to the *segment* a-b.

    Unlike :func:`_perp_distance_to_line`, points whose projection falls beyond
    an endpoint measure distance to that endpoint. This is the standard
    point-to-segment distance used by Lang / sleeve-style algorithms.
    """
    ab = b - a
    denom = float(ab[0] * ab[0] + ab[1] * ab[1])
    ap = points - a
    if denom == 0.0:
        return np.hypot(ap[:, 0], ap[:, 1])
    t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / denom, 0.0, 1.0)
    proj = a + np.outer(t, ab)
    return np.hypot(points[:, 0] - proj[:, 0], points[:, 1] - proj[:, 1])


def visvalingam_whyatt(
    coords: NDArray[np.float64],
    area_threshold: float,
    *,
    min_points: int = 2,
) -> NDArray[np.int64]:
    """Visvalingam-Whyatt simplification by effective (triangular) area.

    Repeatedly removes the vertex with the smallest *effective area* — the area
    of the triangle formed with its two current neighbours — until the smallest
    remaining effective area is ``>= area_threshold`` (or only ``min_points``
    vertices remain). To keep the measure monotone, a removed vertex's area
    propagates upward as a floor for its neighbours, so a point is never
    eliminated "before" a less significant one.

    Args:
        coords: ``(N, >=2)`` coordinate array.
        area_threshold: Minimum effective area to keep a vertex. ``<= 0`` keeps
            every vertex.
        min_points: Minimum number of vertices to retain (>= 2).

    Returns:
        Sorted indices of the retained vertices.

    """
    pts = _as_xy(coords)
    n = len(pts)
    min_points = max(2, min_points)
    if n <= min_points or area_threshold <= 0.0:
        return np.arange(n, dtype=np.int64)

    prev = np.arange(-1, n - 1)
    nxt = np.arange(1, n + 1)
    alive = np.ones(n, dtype=bool)

    def triangle_area(i: int) -> float:
        p, c, q = pts[prev[i]], pts[i], pts[nxt[i]]
        return 0.5 * abs(float((c[0] - p[0]) * (q[1] - p[1]) - (q[0] - p[0]) * (c[1] - p[1])))

    # Lazy-deletion heap of (area, index, version).
    version = np.zeros(n, dtype=np.int64)
    heap: list[tuple[float, int, int]] = []
    for i in range(1, n - 1):
        heapq.heappush(heap, (triangle_area(i), i, 0))

    remaining = n
    last_area = 0.0
    while heap and remaining > min_points:
        area, i, ver = heapq.heappop(heap)
        if not alive[i] or ver != version[i]:
            continue
        if area >= area_threshold:
            break
        # Monotone areas: a vertex can't be "more significant" than one already removed.
        last_area = max(last_area, area)
        alive[i] = False
        remaining -= 1
        p, q = int(prev[i]), int(nxt[i])
        nxt[p] = q
        prev[q] = p
        for nb in (p, q):
            if 0 < nb < n - 1 and alive[nb]:
                version[nb] += 1
                heapq.heappush(heap, (max(triangle_area(nb), last_area), nb, int(version[nb])))

    return np.flatnonzero(alive).astype(np.int64)


def reumann_witkam(coords: NDArray[np.float64], tolerance: float) -> NDArray[np.int64]:
    """Reumann-Witkam simplification.

    A line is anchored through the current key vertex and the vertex following
    it, defining a corridor of half-width ``tolerance``. Successive vertices are
    discarded while they fall inside the corridor; the first vertex that leaves
    it terminates the run, the vertex just before it becomes the new key, and a
    fresh corridor is anchored.

    Args:
        coords: ``(N, >=2)`` coordinate array.
        tolerance: Corridor half-width (perpendicular distance). ``<= 0`` keeps
            every vertex.

    Returns:
        Sorted indices of the retained vertices.

    """
    pts = _as_xy(coords)
    n = len(pts)
    if n <= 2 or tolerance <= 0.0:
        return np.arange(n, dtype=np.int64)

    keep = [0]
    key = 0
    while key < n - 1:
        a = pts[key]
        b = pts[key + 1]
        j = key + 2
        while j < n and _perp_distance_to_line(pts[j : j + 1], a, b)[0] <= tolerance:
            j += 1
        if j >= n:
            break
        keep.append(j - 1)
        key = j - 1
    keep.append(n - 1)
    return np.array(sorted(set(keep)), dtype=np.int64)


def opheim(coords: NDArray[np.float64], min_tol: float, max_tol: float) -> NDArray[np.int64]:
    """Opheim simplification.

    A constrained Reumann-Witkam: from each key vertex a ray direction is fixed
    by the first vertex farther than ``min_tol`` (radial) from the key. The run
    is then extended while vertices stay within ``min_tol`` *perpendicular*
    distance of the ray **and** within ``max_tol`` *radial* distance of the key;
    the last such vertex becomes the next key.

    Args:
        coords: ``(N, >=2)`` coordinate array.
        min_tol: Perpendicular corridor half-width / radial dead-zone used to fix
            the ray direction.
        max_tol: Maximum radial distance of a vertex from the key.

    Returns:
        Sorted indices of the retained vertices.

    """
    pts = _as_xy(coords)
    n = len(pts)
    if n <= 2 or min_tol <= 0.0 or max_tol <= 0.0:
        return np.arange(n, dtype=np.int64)

    keep = [0]
    key = 0
    while key < n - 1:
        a = pts[key]
        # Fix the ray direction: first vertex farther than min_tol from the key.
        j = key + 1
        while j < n - 1 and float(np.hypot(*(pts[j] - a))) < min_tol:
            j += 1
        b = pts[j]
        # Extend while within the perpendicular corridor AND the radial bound.
        i = j
        while i < n:
            radial = float(np.hypot(*(pts[i] - a)))
            perp = _perp_distance_to_line(pts[i : i + 1], a, b)[0]
            if radial >= max_tol or perp >= min_tol:
                break
            i += 1
        new_key = i - 1
        if new_key <= key:
            new_key = key + 1
        keep.append(new_key)
        key = new_key
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return np.array(sorted(set(keep)), dtype=np.int64)


def lang(coords: NDArray[np.float64], tolerance: float, look_ahead: int = 8) -> NDArray[np.int64]:
    """Lang simplification.

    For each key vertex, a search segment is drawn to the vertex ``look_ahead``
    positions away. The far end is retracted one vertex at a time until every
    intermediate vertex lies within ``tolerance`` of the segment; that far end
    becomes the next key. The process repeats from there.

    Args:
        coords: ``(N, >=2)`` coordinate array.
        tolerance: Maximum perpendicular distance of intermediate vertices.
        look_ahead: Size of the look-ahead window (>= 1).

    Returns:
        Sorted indices of the retained vertices.

    """
    pts = _as_xy(coords)
    n = len(pts)
    look_ahead = max(1, int(look_ahead))
    if n <= 2 or tolerance <= 0.0:
        return np.arange(n, dtype=np.int64)

    keep = [0]
    key = 0
    while key < n - 1:
        far = min(key + look_ahead, n - 1)
        while far > key + 1:
            middle = pts[key + 1 : far]
            if np.all(_seg_distance(middle, pts[key], pts[far]) <= tolerance):
                break
            far -= 1
        keep.append(far)
        key = far
    return np.array(sorted(set(keep)), dtype=np.int64)


def zhao_saalfeld(coords: NDArray[np.float64], tolerance: float) -> NDArray[np.int64]:
    """Zhao-Saalfeld sleeve-fitting simplification.

    Like Lang but with no fixed window: from an anchor the run is extended one
    vertex at a time as long as *all* vertices in the run stay within
    ``tolerance`` of the line from the anchor to the current candidate (the
    "sleeve"). When a vertex would burst the sleeve, the previous vertex is
    emitted as the new anchor.

    Args:
        coords: ``(N, >=2)`` coordinate array.
        tolerance: Sleeve half-width (perpendicular distance).

    Returns:
        Sorted indices of the retained vertices.

    """
    pts = _as_xy(coords)
    n = len(pts)
    if n <= 2 or tolerance <= 0.0:
        return np.arange(n, dtype=np.int64)

    keep = [0]
    anchor = 0
    i = 2
    while i < n:
        middle = pts[anchor + 1 : i]
        if np.all(_perp_distance_to_line(middle, pts[anchor], pts[i]) <= tolerance):
            i += 1
        else:
            keep.append(i - 1)
            anchor = i - 1
            i = anchor + 2
    keep.append(n - 1)
    return np.array(sorted(set(keep)), dtype=np.int64)
