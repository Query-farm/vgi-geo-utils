"""WKB codec tests, cross-checked against shapely/GEOS as an independent oracle."""

from __future__ import annotations

import struct

import numpy as np
import pytest
import shapely

from geo_utils_worker import simplify
from geo_utils_worker.wkb import Simplifier, WkbError, dumps, loads, simplify_geometry, simplify_wkb

ROUND_TRIP_WKT = [
    "POINT (1 2)",
    "POINT Z (1 2 3)",
    "POINT M (1 2 4)",
    "POINT ZM (1 2 3 4)",
    "POINT EMPTY",
    "LINESTRING (0 0, 1 1, 2 0)",
    "LINESTRING ZM (0 0 1 2, 1 1 3 4)",
    "LINESTRING EMPTY",
    "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 1))",
    "POLYGON EMPTY",
    "MULTIPOINT ((0 0), (1 1))",
    "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3, 4 2))",
    "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((5 5, 6 5, 6 6, 5 5)))",
    "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (0 0, 1 1), GEOMETRYCOLLECTION (POINT (3 3)))",
    "GEOMETRYCOLLECTION EMPTY",
]


def _iso(wkt: str) -> bytes:
    return bytes(shapely.to_wkb(shapely.from_wkt(wkt), flavor="iso"))


def _wkt(data: bytes) -> str:
    return str(shapely.from_wkb(data).wkt)


@pytest.mark.parametrize("wkt", ROUND_TRIP_WKT)
def test_round_trip_is_byte_exact_iso(wkt: str) -> None:
    data = _iso(wkt)
    assert dumps(loads(data)) == data


@pytest.mark.parametrize("wkt", ROUND_TRIP_WKT)
def test_reads_big_endian(wkt: str) -> None:
    big = bytes(shapely.to_wkb(shapely.from_wkt(wkt), flavor="iso", byte_order=0))
    assert dumps(loads(big)) == _iso(wkt)


def test_reads_ewkb_flags_and_drops_srid() -> None:
    geom = shapely.set_srid(shapely.from_wkt("LINESTRING Z (0 0 1, 1 1 2)"), 4326)
    ewkb = bytes(shapely.to_wkb(geom, flavor="extended", include_srid=True))
    assert struct.unpack("<I", ewkb[1:5])[0] & 0x20000000  # really EWKB with SRID
    assert dumps(loads(ewkb)) == _iso("LINESTRING Z (0 0 1, 1 1 2)")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "truncated"),
        (b"\x07\x01\x00\x00\x00", "byte-order"),
        (struct.pack("<BI", 1, 8), "unsupported"),  # CIRCULARSTRING
        (struct.pack("<BI", 1, 4002), "unsupported"),
        (struct.pack("<BII", 1, 2, 5) + b"\x00" * 16, "truncated"),
        (struct.pack("<BII", 1, 2, 0xFFFFFFFF), "truncated"),
        (_iso("POINT (1 2)") + b"\x00", "trailing"),
    ],
)
def test_malformed_wkb_raises(data: bytes, message: str) -> None:
    with pytest.raises(WkbError, match=message):
        loads(data)


def test_deep_nesting_rejected() -> None:
    data = _iso("POINT (1 2)")
    for _ in range(70):
        data = struct.pack("<BII", 1, 7, 1) + data
    with pytest.raises(WkbError, match="deeply"):
        loads(data)


def _vw(tol: float) -> Simplifier:
    return lambda xy: simplify.visvalingam_whyatt(xy, tol)


def test_polygon_ring_stays_closed_and_valid() -> None:
    out = shapely.from_wkb(simplify_wkb(_iso("POLYGON ((0 0, 1 0.05, 2 0, 2 2, 0 2, 0 0))"), _vw(0.5)))
    assert out.wkt == "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"
    assert out.is_valid


def test_collapsed_hole_is_dropped_shell_kept() -> None:
    wkt = "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (4 4, 4.1 4, 4.1 4.1, 4 4))"
    assert _wkt(simplify_wkb(_iso(wkt), _vw(1.0))) == "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"


def test_collapsed_lone_polygon_becomes_empty() -> None:
    assert _wkt(simplify_wkb(_iso("POLYGON ((0 0, 1 0, 1 1, 0 0))"), _vw(10.0))) == "POLYGON EMPTY"


def test_multipolygon_drops_collapsed_parts_only() -> None:
    mp = "MULTIPOLYGON (((0 0, 10 0, 10 10, 0 10, 0 0)), ((20 20, 20.02 20, 20.02 20.02, 20 20.02, 20 20)))"
    out = shapely.from_wkb(simplify_wkb(_iso(mp), _vw(1.0)))
    assert isinstance(out, shapely.MultiPolygon)
    assert len(out.geoms) == 1


def test_multipolygon_all_collapsed_is_empty_multipolygon() -> None:
    mp = "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((5 5, 6 5, 6 6, 5 5)))"
    assert _wkt(simplify_wkb(_iso(mp), _vw(100.0))) == "MULTIPOLYGON EMPTY"


def test_collection_simplifies_members_and_drops_collapsed() -> None:
    gc = "GEOMETRYCOLLECTION (POINT (9 9), LINESTRING (0 0, 1 0.01, 2 0), POLYGON ((0 0, 1 0, 1 1, 0 0)))"
    assert _wkt(simplify_wkb(_iso(gc), _vw(5.0))) == "GEOMETRYCOLLECTION (POINT (9 9), LINESTRING (0 0, 2 0))"


@pytest.mark.parametrize("wkt", ["POINT (1 2)", "MULTIPOINT ((0 0), (0.001 0))", "LINESTRING EMPTY", "POINT EMPTY"])
def test_points_and_empties_pass_through(wkt: str) -> None:
    data = _iso(wkt)
    assert simplify_wkb(data, _vw(1e9)) == data


def test_two_point_line_untouched() -> None:
    data = _iso("LINESTRING (0 0, 1 1)")
    assert simplify_wkb(data, _vw(1e9)) == data


def test_malformed_ring_passed_through() -> None:
    # Fewer than 4 coordinates is not a valid ring; leave it alone rather than guess.
    data = struct.pack("<BII", 1, 3, 1) + struct.pack("<I", 2) + struct.pack("<4d", 0, 0, 1, 1)
    assert simplify_wkb(data, _vw(1e9)) == data


def test_zm_ordinates_preserved_exactly() -> None:
    wkt = "LINESTRING ZM (0 0 10 100, 1 0.1 11 101, 2 -0.1 12 102, 3 5 13 103, 4 0 14 104)"
    out = loads(simplify_wkb(_iso(wkt), _vw(0.5)))
    assert out.has_z and out.has_m
    assert isinstance(out.payload, np.ndarray)
    full = np.array([[0, 0, 10, 100], [1, 0.1, 11, 101], [2, -0.1, 12, 102], [3, 5, 13, 103], [4, 0, 14, 104]])
    keep = simplify.visvalingam_whyatt(full[:, :2], 0.5)
    assert len(keep) < len(full)
    assert out.payload.tolist() == full[keep].tolist()


def test_m_only_polygon_preserved() -> None:
    wkt = "POLYGON M ((0 0 1, 1 0.05 2, 2 0 3, 2 2 4, 0 2 5, 0 0 1))"
    out = loads(simplify_wkb(_iso(wkt), _vw(0.5)))
    assert out.has_m and not out.has_z
    assert isinstance(out.payload, list)
    ring = out.payload[0]
    assert isinstance(ring, np.ndarray)
    assert ring.tolist() == [[0, 0, 1], [2, 0, 3], [2, 2, 4], [0, 2, 5], [0, 0, 1]]


def test_simplify_geometry_keeps_kind_and_dims() -> None:
    geom = loads(_iso("MULTILINESTRING Z ((0 0 1, 1 0.01 2, 2 0 3), (0 0 0, 5 5 5))"))
    out = simplify_geometry(geom, _vw(1.0))
    assert (out.kind, out.has_z, out.has_m) == (geom.kind, True, False)


def test_vertex_count_monotone_in_tolerance() -> None:
    wkt = "POLYGON ((0 0, 1 0.05, 2 0, 3 0.1, 4 0, 5 5, 6 0.1, 7 0, 8 0.05, 8 8, 0 8, 0 0))"
    data = _iso(wkt)
    counts = [
        int(shapely.get_num_coordinates(shapely.from_wkb(simplify_wkb(data, _vw(t)))))
        for t in (1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    ]
    assert counts == sorted(counts, reverse=True), counts
