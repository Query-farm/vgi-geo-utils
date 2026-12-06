"""Unit tests for the pure-coordinate simplification algorithms."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from geo_utils_worker import simplify as g

Fn = Callable[[NDArray[np.float64]], NDArray[np.int64]]

ALGORITHMS: list[tuple[str, Fn]] = [
    ("vw", lambda c: g.visvalingam_whyatt(c, 0.5)),
    ("reumann_witkam", lambda c: g.reumann_witkam(c, 0.5)),
    ("opheim", lambda c: g.opheim(c, 0.3, 3.0)),
    ("lang", lambda c: g.lang(c, 0.5, 4)),
    ("zhao_saalfeld", lambda c: g.zhao_saalfeld(c, 0.5)),
]

# A near-straight zig-zag with a single sharp spike at index 5.
SPIKE_LINE = np.array(
    [(0, 0), (1, 0.1), (2, -0.1), (3, 0.05), (4, 0), (5, 3), (6, 0), (7, 0.1), (8, 0)],
    dtype=float,
)


@pytest.mark.parametrize(("name", "fn"), ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
def test_endpoints_preserved(name: str, fn: Fn) -> None:
    keep = fn(SPIKE_LINE)
    assert keep[0] == 0
    assert keep[-1] == len(SPIKE_LINE) - 1


@pytest.mark.parametrize(("name", "fn"), ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
def test_indices_sorted_unique(name: str, fn: Fn) -> None:
    keep = fn(SPIKE_LINE)
    assert list(keep) == sorted(set(keep.tolist()))


@pytest.mark.parametrize(("name", "fn"), ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
def test_spike_survives(name: str, fn: Fn) -> None:
    # The one significant vertex (the spike) must never be removed.
    assert 5 in fn(SPIKE_LINE).tolist()


@pytest.mark.parametrize(("name", "fn"), ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
def test_actually_simplifies(name: str, fn: Fn) -> None:
    assert len(fn(SPIKE_LINE)) < len(SPIKE_LINE)


@pytest.mark.parametrize(("name", "fn"), ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_degenerate_inputs(name: str, fn: Fn, n: int) -> None:
    pts = np.arange(2 * n, dtype=float).reshape(n, 2)
    keep = fn(pts)
    assert len(keep) <= max(n, 0)
    if n >= 1:
        assert keep[0] == 0
        assert keep[-1] == n - 1


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("vw", lambda c: g.visvalingam_whyatt(c, 0.01)),
        ("reumann_witkam", lambda c: g.reumann_witkam(c, 0.01)),
        ("zhao_saalfeld", lambda c: g.zhao_saalfeld(c, 0.01)),
    ],
)
def test_collinear_collapses_to_endpoints(name: str, fn: Fn) -> None:
    coll = np.array([(i, 0.0) for i in range(10)], dtype=float)
    assert fn(coll).tolist() == [0, 9]


def test_lang_window_bound() -> None:
    # Lang keeps at least one vertex per look_ahead window even when collinear.
    coll = np.array([(i, 0.0) for i in range(10)], dtype=float)
    keep = g.lang(coll, 0.01, look_ahead=5)
    # 0 -> 5 -> 9
    assert keep.tolist() == [0, 5, 9]


def test_vw_min_points() -> None:
    line = np.array([(0, 0), (1, 5), (2, 0), (3, 5), (4, 0)], dtype=float)
    # An enormous threshold would remove everything, but min_points floors it.
    keep = g.visvalingam_whyatt(line, area_threshold=1e9, min_points=3)
    assert len(keep) == 3
    assert keep[0] == 0
    assert keep[-1] == 4


def test_zero_tolerance_keeps_all() -> None:
    line = SPIKE_LINE
    assert g.visvalingam_whyatt(line, 0.0).tolist() == list(range(len(line)))
    assert g.reumann_witkam(line, 0.0).tolist() == list(range(len(line)))
    assert g.lang(line, 0.0, 4).tolist() == list(range(len(line)))
    assert g.zhao_saalfeld(line, 0.0).tolist() == list(range(len(line)))


def test_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        g.visvalingam_whyatt(np.array([1.0, 2.0, 3.0]), 1.0)


def test_higher_dim_uses_xy_only() -> None:
    # Z is ignored for the distance math; indices come from XY.
    line3d = np.array([(0, 0, 9), (1, 0.1, 0), (2, 0, 9), (3, 5, 0), (4, 0, 9)], dtype=float)
    keep = g.visvalingam_whyatt(line3d, 0.5)
    assert keep[0] == 0
    assert keep[-1] == 4
    assert 3 in keep.tolist()  # the spike


def test_negative_tolerance_keeps_all() -> None:
    n = len(SPIKE_LINE)
    assert g.visvalingam_whyatt(SPIKE_LINE, -1.0).tolist() == list(range(n))
    assert g.opheim(SPIKE_LINE, -1.0, 3.0).tolist() == list(range(n))
    assert g.opheim(SPIKE_LINE, 0.3, 0.0).tolist() == list(range(n))


def test_infinite_tolerance_keeps_only_endpoints() -> None:
    inf = float("inf")
    last = len(SPIKE_LINE) - 1
    assert g.visvalingam_whyatt(SPIKE_LINE, inf).tolist() == [0, last]
    assert g.reumann_witkam(SPIKE_LINE, inf).tolist() == [0, last]
    assert g.zhao_saalfeld(SPIKE_LINE, inf).tolist() == [0, last]
    assert g.lang(SPIKE_LINE, inf, look_ahead=100).tolist() == [0, last]


def test_lang_look_ahead_below_one_acts_as_one() -> None:
    n = len(SPIKE_LINE)
    assert g.lang(SPIKE_LINE, 10.0, look_ahead=0).tolist() == list(range(n))
    assert g.lang(SPIKE_LINE, 10.0, look_ahead=-5).tolist() == list(range(n))


def test_repeated_points_collapse() -> None:
    dup = np.array([(0, 0), (0, 0), (0, 0), (1, 0), (1, 0), (2, 0)], dtype=float)
    fns: list[Fn] = [
        lambda c: g.visvalingam_whyatt(c, 0.01),
        lambda c: g.reumann_witkam(c, 0.01),
        lambda c: g.zhao_saalfeld(c, 0.01),
        lambda c: g.lang(c, 0.01, 10),
    ]
    for fn in fns:
        keep = fn(dup).tolist()
        assert keep[0] == 0
        assert keep[-1] == len(dup) - 1


def test_vw_vertex_count_monotone() -> None:
    rng = np.random.default_rng(7)
    walk = np.cumsum(rng.normal(size=(500, 2)), axis=0)
    counts = [len(g.visvalingam_whyatt(walk, t)) for t in (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 500
