# Copyright 2026 Query Farm LLC - https://query.farm

"""A small WKB codec and the geometry-level simplification dispatch.

DuckDB hands a worker ``GEOMETRY`` values as WKB (Well-Known Binary). This
module parses WKB into a light tree of numpy coordinate arrays, applies a
point-elimination simplifier to every line and ring, and writes ISO WKB back.

It deliberately avoids GEOS/shapely: every ordinate (X, Y and any Z and M) is
copied through untouched from the input, because the simplifiers only pick
which vertex *indices* to keep. Reading accepts both byte orders and both ISO
(``1000``/``2000``/``3000`` dimension offsets) and EWKB (high-bit flags, with
an optional SRID, which is dropped) type codes. Writing is always
little-endian ISO WKB, the form DuckDB itself produces.

Collapse rules (they make the vertex count monotone in the tolerance):

* a polygon ring that keeps fewer than 3 distinct vertices is dropped; if the
  exterior ring drops, the whole polygon drops;
* a line keeps at least its two end vertices, so it never collapses;
* multi-geometries and collections lose the members that dropped; a top-level
  polygon that drops becomes ``POLYGON EMPTY``.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Geometry",
    "Simplifier",
    "WkbError",
    "dumps",
    "loads",
    "simplify_geometry",
    "simplify_wkb",
]

POINT, LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON, COLLECTION = range(1, 8)
_KIND_NAMES = {
    POINT: "POINT",
    LINESTRING: "LINESTRING",
    POLYGON: "POLYGON",
    MULTIPOINT: "MULTIPOINT",
    MULTILINESTRING: "MULTILINESTRING",
    MULTIPOLYGON: "MULTIPOLYGON",
    COLLECTION: "GEOMETRYCOLLECTION",
}
_EWKB_Z, _EWKB_M, _EWKB_SRID = 0x80000000, 0x40000000, 0x20000000
_MAX_DEPTH = 64

# Maps an (N, 2) XY array to the sorted indices of the vertices to keep.
Simplifier = Callable[[NDArray[np.float64]], NDArray[np.int64]]
Coords = NDArray[np.float64]
Endian = Literal["<", ">"]


class WkbError(ValueError):
    """Raised for malformed or unsupported WKB input."""


@dataclass(frozen=True, slots=True)
class Geometry:
    """One parsed geometry.

    ``payload`` depends on ``kind``: an ``(ndim,)`` array for a point (all NaN
    when empty), an ``(N, ndim)`` array for a linestring, a list of ``(N, ndim)``
    ring arrays for a polygon, and a list of :class:`Geometry` for the
    multi-geometries and collections.
    """

    kind: int
    has_z: bool
    has_m: bool
    payload: Coords | list[Coords] | list[Geometry]

    @property
    def ndim(self) -> int:
        """Number of ordinates per vertex (2, 3 or 4)."""
        return 2 + int(self.has_z) + int(self.has_m)

    @property
    def is_empty(self) -> bool:
        """True for an empty geometry (``POINT EMPTY``, ``LINESTRING EMPTY`` ...)."""
        if self.kind == POINT:
            assert isinstance(self.payload, np.ndarray)
            return bool(np.all(np.isnan(self.payload)))
        return len(self.payload) == 0


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise WkbError("truncated WKB")
        chunk = self.data[self.pos : end]
        self.pos = end
        return chunk

    def uint32(self, endian: Endian) -> int:
        value: int = struct.unpack(endian + "I", self.take(4))[0]
        return value

    def coords(self, endian: Endian, count: int, ndim: int) -> Coords:
        if count > (len(self.data) - self.pos) // (8 * ndim):
            raise WkbError("truncated WKB")
        raw = self.take(8 * ndim * count)
        arr = np.frombuffer(raw, dtype=np.dtype("float64").newbyteorder(endian))
        return arr.astype(np.float64).reshape(count, ndim)


def _read(reader: _Reader, depth: int) -> Geometry:
    if depth > _MAX_DEPTH:
        raise WkbError("WKB nested too deeply")
    order = reader.take(1)[0]
    if order not in (0, 1):
        raise WkbError(f"invalid WKB byte-order marker {order}")
    endian: Endian = "<" if order == 1 else ">"
    code = reader.uint32(endian)
    has_z = bool(code & _EWKB_Z)
    has_m = bool(code & _EWKB_M)
    if code & _EWKB_SRID:
        reader.uint32(endian)  # SRID: DuckDB keeps the CRS on the column type, not in the value
    code &= 0x0FFFFFFF
    kind, dims = code % 1000, code // 1000
    if dims > 3:
        raise WkbError(f"unsupported WKB geometry type code {code}")
    has_z = has_z or dims in (1, 3)
    has_m = has_m or dims in (2, 3)
    if kind not in _KIND_NAMES:
        raise WkbError(f"unsupported WKB geometry type {kind}: only points, lines, polygons and their collections")
    ndim = 2 + int(has_z) + int(has_m)

    payload: Coords | list[Coords] | list[Geometry]
    if kind == POINT:
        payload = reader.coords(endian, 1, ndim)[0]
    elif kind == LINESTRING:
        payload = reader.coords(endian, reader.uint32(endian), ndim)
    elif kind == POLYGON:
        payload = [reader.coords(endian, reader.uint32(endian), ndim) for _ in range(reader.uint32(endian))]
    else:
        payload = [_read(reader, depth + 1) for _ in range(reader.uint32(endian))]
    return Geometry(kind, has_z, has_m, payload)


def loads(data: bytes) -> Geometry:
    """Parse one WKB value.

    Args:
        data: WKB bytes (ISO or EWKB, either byte order).

    Returns:
        The parsed geometry.

    Raises:
        WkbError: The bytes are not a supported WKB geometry.

    """
    reader = _Reader(data)
    geom = _read(reader, 0)
    if reader.pos != len(data):
        raise WkbError("trailing bytes after WKB geometry")
    return geom


def _write(geom: Geometry, out: list[bytes]) -> None:
    dims = int(geom.has_z) + 2 * int(geom.has_m)
    out.append(struct.pack("<BI", 1, geom.kind + 1000 * dims))
    if geom.kind == POINT:
        assert isinstance(geom.payload, np.ndarray)
        out.append(np.ascontiguousarray(geom.payload, dtype="<f8").tobytes())
    elif geom.kind == LINESTRING:
        assert isinstance(geom.payload, np.ndarray)
        out.append(struct.pack("<I", len(geom.payload)))
        out.append(np.ascontiguousarray(geom.payload, dtype="<f8").tobytes())
    elif geom.kind == POLYGON:
        rings = geom.payload
        out.append(struct.pack("<I", len(rings)))
        for ring in rings:
            assert isinstance(ring, np.ndarray)
            out.append(struct.pack("<I", len(ring)))
            out.append(np.ascontiguousarray(ring, dtype="<f8").tobytes())
    else:
        parts = geom.payload
        out.append(struct.pack("<I", len(parts)))
        for part in parts:
            assert isinstance(part, Geometry)
            _write(part, out)


def dumps(geom: Geometry) -> bytes:
    """Serialize a geometry as little-endian ISO WKB.

    Args:
        geom: The geometry to write.

    Returns:
        The WKB bytes.

    """
    out: list[bytes] = []
    _write(geom, out)
    return b"".join(out)


def _simplify_line(coords: Coords, simplify: Simplifier) -> Coords:
    if len(coords) <= 2:
        return coords
    return coords[simplify(coords[:, :2])]


def _simplify_ring(coords: Coords, simplify: Simplifier) -> Coords | None:
    """Simplify a closed ring and keep it closed; ``None`` when it collapses.

    A ring needs 4 coordinates (3 distinct + the closing one). Even a triangle
    goes through the simplifier, so a ring smaller than the tolerance drops
    instead of lingering as a speck. Malformed rings (fewer than 4 coordinates)
    are passed through untouched.
    """
    if len(coords) < 4:
        return coords
    open_coords = coords[:-1]
    keep = simplify(open_coords[:, :2])
    if len(keep) < 3:
        return None
    kept = open_coords[keep]
    return np.vstack([kept, kept[:1]])


def _simplify_part(geom: Geometry, simplify: Simplifier) -> Geometry | None:
    """Simplify one geometry; ``None`` when it collapses away entirely."""
    if geom.is_empty or geom.kind in (POINT, MULTIPOINT):
        return geom
    if geom.kind == LINESTRING:
        assert isinstance(geom.payload, np.ndarray)
        return Geometry(geom.kind, geom.has_z, geom.has_m, _simplify_line(geom.payload, simplify))
    if geom.kind == POLYGON:
        rings = geom.payload
        assert isinstance(rings[0], np.ndarray)
        shell = _simplify_ring(rings[0], simplify)
        if shell is None:
            return None
        kept_rings: list[Coords] = [shell]
        for ring in rings[1:]:
            assert isinstance(ring, np.ndarray)
            hole = _simplify_ring(ring, simplify)
            if hole is not None:
                kept_rings.append(hole)
        return Geometry(geom.kind, geom.has_z, geom.has_m, kept_rings)
    parts: list[Geometry] = []
    for part in geom.payload:
        assert isinstance(part, Geometry)
        simplified = _simplify_part(part, simplify)
        if simplified is not None:
            parts.append(simplified)
    return Geometry(geom.kind, geom.has_z, geom.has_m, parts)


def simplify_geometry(geom: Geometry, simplify: Simplifier) -> Geometry:
    """Simplify every line and ring of a geometry with ``simplify``.

    Args:
        geom: The parsed geometry.
        simplify: Maps an ``(N, 2)`` XY array to the sorted indices to keep.

    Returns:
        A geometry of the same kind and dimensions. A polygon whose exterior
        collapses comes back as ``POLYGON EMPTY``.

    """
    result = _simplify_part(geom, simplify)
    if result is None:
        empty: list[Coords] = []
        return Geometry(geom.kind, geom.has_z, geom.has_m, empty)
    return result


def simplify_wkb(data: bytes, simplify: Simplifier) -> bytes:
    """Parse, simplify and re-encode one WKB value.

    Args:
        data: Input WKB.
        simplify: Maps an ``(N, 2)`` XY array to the sorted indices to keep.

    Returns:
        The simplified geometry as ISO WKB.

    """
    return dumps(simplify_geometry(loads(data), simplify))
