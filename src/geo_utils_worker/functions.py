# Copyright 2026 Query Farm LLC - https://query.farm

"""The five polyline-simplification scalar functions.

Each takes a ``GEOMETRY`` and one or two tolerances and returns a simplified
``GEOMETRY`` of the same kind. DuckDB sends ``GEOMETRY`` as WKB in an Arrow
``binary`` column tagged with the ``geoarrow.wkb`` extension; declaring the
input and the result with that extension type is what makes DuckDB see
``GEOMETRY`` on both sides instead of ``BLOB``.

Tolerances are ordinary per-row arguments, not constants: a literal is just a
constant column, while a column reference lets one query sweep many
tolerances (``FROM shapes CROSS JOIN (VALUES (0.1), (1.0)) t(tol)``).
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Callable
from typing import Annotated, Any, cast

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from vgi.arguments import Param, Returns
from vgi.metadata import FunctionExample
from vgi.scalar_function import ScalarFunction

from . import simplify
from .meta import object_tags
from .wkb import WkbError, simplify_wkb


class GeoArrowWkbType(pa.ExtensionType):
    """The ``geoarrow.wkb`` Arrow extension type: WKB bytes that DuckDB reads as GEOMETRY."""

    def __init__(self) -> None:
        """Create the type over ``binary`` storage."""
        super().__init__(pa.binary(), "geoarrow.wkb")

    def __arrow_ext_serialize__(self) -> bytes:
        """Serialize the (empty) type parameters."""
        return b"{}"

    def __hash__(self) -> int:
        """Hash by extension name; the SDK caches batches keyed on schemas that contain this type."""
        return hash(self.extension_name)

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type: pa.DataType, serialized: bytes) -> GeoArrowWkbType:
        """Rebuild the type; CRS metadata on the input is not needed by the simplifiers."""
        return cls()


def _register_wkb_type() -> GeoArrowWkbType:
    wkb_type = GeoArrowWkbType()
    # Another module in this process may have registered geoarrow.wkb already.
    with contextlib.suppress(pa.ArrowKeyError):
        pa.register_extension_type(wkb_type)  # type: ignore[arg-type]  # stubs only know PyExtensionType
    return wkb_type


WKB_TYPE = _register_wkb_type()

_GEOM_DOC = "Line or polygon shape to simplify; points pass through unchanged and NULL gives NULL."

AlgorithmFn = Callable[..., NDArray[np.int64]]


def _check_tolerance(name: str, value: float) -> None:
    if math.isnan(value):
        raise ValueError(f"{name} must be a number, not NaN")


def apply_simplifier(
    geom: pa.Array[Any], algorithm: AlgorithmFn, params: dict[str, pa.Array[Any]], *, float_params: tuple[str, ...]
) -> pa.Array[Any]:
    """Simplify every geometry in a WKB column.

    Args:
        geom: WKB column (plain ``binary`` or a ``geoarrow.wkb`` extension array).
        algorithm: ``algorithm(xy, *row_params)`` returns the indices to keep.
        params: The per-row parameter columns, in the algorithm's argument order.
        float_params: Names of parameters that must not be NaN.

    Returns:
        A ``geoarrow.wkb`` extension array. A NULL geometry or a NULL parameter
        gives NULL for that row.

    Raises:
        ValueError: A geometry is not valid WKB, or a tolerance is NaN.

    """
    storage = geom.storage if isinstance(geom, pa.ExtensionArray) else geom
    values = cast("list[bytes | None]", storage.to_pylist())
    columns = {name: col.to_pylist() for name, col in params.items()}
    out: list[bytes | None] = []
    for i, data in enumerate(values):
        row: list[Any] = [columns[name][i] for name in params]
        if data is None or any(v is None for v in row):
            out.append(None)
            continue
        for name, value in zip(params, row, strict=True):
            if name in float_params:
                _check_tolerance(name, value)
        try:
            out.append(simplify_wkb(data, _bind(algorithm, row)))
        except WkbError as exc:
            raise ValueError(f"row {i}: {exc}") from exc
    return pa.ExtensionArray.from_storage(WKB_TYPE, pa.array(out, type=pa.binary()))


def _bind(algorithm: AlgorithmFn, row: list[Any]) -> Callable[[NDArray[np.float64]], NDArray[np.int64]]:
    def run(xy: NDArray[np.float64]) -> NDArray[np.int64]:
        return algorithm(xy, *row)

    return run


_SHARED_DOC_MD = (
    "Point-elimination only: output vertices are a subset of the input, so Z and M values are kept. "
    "Polygon rings are simplified independently and stay closed; a ring that falls below three "
    "vertices is dropped, and a polygon whose exterior drops disappears (a lone polygon becomes "
    "`POLYGON EMPTY`). Points pass through; NULL in, NULL out. Distances are planar, in the "
    "geometry's own units."
)

_SHARED_DOC_LLM = (
    "Works on LINESTRING, MULTILINESTRING, POLYGON, MULTIPOLYGON and GEOMETRYCOLLECTION; POINT and "
    "MULTIPOINT pass through unchanged. It only drops vertices, never moves them, so Z/M ordinates "
    "survive. Polygon rings are simplified separately and kept closed; rings that collapse below 3 "
    "vertices are removed, and a polygon whose outer ring collapses is removed (a standalone polygon "
    "becomes POLYGON EMPTY). Tolerances are planar distances in the coordinates' own units (degrees "
    "for lon/lat data); a tolerance <= 0 returns the input unchanged. The result is GEOMETRY; count "
    "vertices with ST_NPoints (spatial extension) or render with ST_AsText."
)

_LINE = "'LINESTRING(0 0, 1 0.1, 2 -0.1, 3 0.05, 4 0, 5 3, 6 0, 7 0.1, 8 0)'::GEOMETRY"


class SimplifyVW(ScalarFunction):
    """``simplify_vw(geom, area_tolerance)``: Visvalingam-Whyatt simplification."""

    class Meta:
        """Function metadata surfaced to DuckDB, agents and vgi-lint."""

        name = "simplify_vw"
        description = (
            "Simplify a GEOMETRY with Visvalingam-Whyatt: repeatedly drop the vertex whose triangle with "
            "its neighbours has the smallest area, until every remaining triangle is at least area_tolerance."
        )
        tags = object_tags(
            title="Visvalingam-Whyatt Simplification",
            category="simplification",
            keywords="visvalingam, whyatt, vw, effective area, simplify, generalize, polyline, cartography",
            doc_llm=(
                "Visvalingam-Whyatt simplification by effective area. Each interior vertex's significance is "
                "the area of the triangle it forms with its two neighbours; the least significant vertex is "
                "removed and its neighbours re-scored, until the smallest area is >= `area_tolerance` (in "
                "squared coordinate units). Areas are kept monotone, so a vertex is never removed before a "
                "less significant one. Good for cartographic generalization of coastlines and borders: it "
                "keeps visually important shapes and drops small wiggles. " + _SHARED_DOC_LLM
            ),
            doc_md=(
                "## simplify_vw(geom, area_tolerance)\n\n"
                "[Visvalingam-Whyatt](https://en.wikipedia.org/wiki/Visvalingam%E2%80%93Whyatt_algorithm) "
                "simplification: drop the vertex with the smallest *effective area* (the triangle it makes "
                "with its neighbours) until every remaining area is at least `area_tolerance`.\n\n" + _SHARED_DOC_MD
            ),
        )
        examples = [
            FunctionExample(
                sql=f"SELECT ST_AsText(geo_utils.main.simplify_vw({_LINE}, 0.5)) AS simplified",
                description="Drop low-area wiggles from a linestring and keep the spike at (5 3)",
            ),
            FunctionExample(
                sql=(
                    "SELECT tol, ST_AsText(geo_utils.main.simplify_vw("
                    "'POLYGON((0 0, 1 0.05, 2 0, 2 2, 0 2, 0 0))'::GEOMETRY, tol)) AS simplified "
                    "FROM (VALUES (0.01), (0.5), (5.0)) AS t(tol) ORDER BY tol"
                ),
                description="Sweep three tolerances over one polygon; the largest collapses it to POLYGON EMPTY",
            ),
        ]

    @classmethod
    def compute(
        cls,
        geom: Annotated[pa.Array[Any], Param(doc=_GEOM_DOC, arrow_type=WKB_TYPE)],
        area_tolerance: Annotated[
            pa.DoubleArray,
            Param(doc="Smallest triangle area (squared coordinate units) a vertex needs to survive; <= 0 keeps all"),
        ],
    ) -> Annotated[pa.Array[Any], Returns(arrow_type=WKB_TYPE)]:
        """Return the Visvalingam-Whyatt simplification of every row."""
        return apply_simplifier(
            geom,
            simplify.visvalingam_whyatt,
            {"area_tolerance": area_tolerance},
            float_params=("area_tolerance",),
        )


class SimplifyReumannWitkam(ScalarFunction):
    """``simplify_reumann_witkam(geom, tolerance)``: Reumann-Witkam simplification."""

    class Meta:
        """Function metadata surfaced to DuckDB, agents and vgi-lint."""

        name = "simplify_reumann_witkam"
        description = (
            "Simplify a GEOMETRY with Reumann-Witkam: slide a corridor of half-width tolerance along the line "
            "and keep only the vertices where the line leaves the corridor."
        )
        tags = object_tags(
            title="Reumann-Witkam Simplification",
            category="simplification",
            keywords="reumann, witkam, corridor, strip, simplify, generalize, polyline, gps track",
            doc_llm=(
                "Reumann-Witkam simplification. A line through the current key vertex and the next vertex "
                "defines a corridor of half-width `tolerance`; following vertices inside the corridor are "
                "dropped, and the vertex before the first one outside becomes the next key. Single pass, very "
                "fast, good for thinning dense GPS tracks and digitized lines with long straight runs. "
                + _SHARED_DOC_LLM
            ),
            doc_md=(
                "## simplify_reumann_witkam(geom, tolerance)\n\n"
                "Reumann-Witkam simplification: a corridor of half-width `tolerance` is anchored on the "
                "current key vertex and the next one; vertices inside it are dropped, and the last vertex "
                "before the line leaves it becomes the next key.\n\n" + _SHARED_DOC_MD
            ),
        )
        examples = [
            FunctionExample(
                sql=(
                    "SELECT ST_AsText(geo_utils.main.simplify_reumann_witkam("
                    "'LINESTRING(0 0, 1 0.1, 2 0, 3 0.1, 4 0)'::GEOMETRY, 0.5)) AS simplified"
                ),
                description="Collapse a nearly straight linestring to its end points",
            ),
        ]

    @classmethod
    def compute(
        cls,
        geom: Annotated[pa.Array[Any], Param(doc=_GEOM_DOC, arrow_type=WKB_TYPE)],
        tolerance: Annotated[
            pa.DoubleArray, Param(doc="Corridor half-width, a perpendicular distance; <= 0 keeps every vertex")
        ],
    ) -> Annotated[pa.Array[Any], Returns(arrow_type=WKB_TYPE)]:
        """Return the Reumann-Witkam simplification of every row."""
        return apply_simplifier(geom, simplify.reumann_witkam, {"tolerance": tolerance}, float_params=("tolerance",))


class SimplifyOpheim(ScalarFunction):
    """``simplify_opheim(geom, min_tolerance, max_tolerance)``: Opheim simplification."""

    class Meta:
        """Function metadata surfaced to DuckDB, agents and vgi-lint."""

        name = "simplify_opheim"
        description = (
            "Simplify a GEOMETRY with Opheim: a Reumann-Witkam corridor of half-width min_tolerance that also "
            "ends once a vertex is max_tolerance away from the key vertex."
        )
        tags = object_tags(
            title="Opheim Simplification",
            category="simplification",
            keywords="opheim, corridor, radial distance, simplify, generalize, polyline, bounded",
            doc_llm=(
                "Opheim simplification, a constrained Reumann-Witkam. From each key vertex the ray direction is "
                "fixed by the first vertex farther than `min_tolerance`; the run continues while vertices stay "
                "within `min_tolerance` of the ray (perpendicular) and closer than `max_tolerance` to the key "
                "(radial). The last vertex of the run becomes the next key. `max_tolerance` caps segment "
                "length, so long gentle curves keep regular vertices. Either tolerance <= 0 returns the input. "
                + _SHARED_DOC_LLM
            ),
            doc_md=(
                "## simplify_opheim(geom, min_tolerance, max_tolerance)\n\n"
                "Opheim simplification: Reumann-Witkam with a perpendicular corridor of `min_tolerance` and a "
                "radial cap of `max_tolerance` from the key vertex, so no output segment grows much longer "
                "than `max_tolerance`.\n\n" + _SHARED_DOC_MD
            ),
        )
        examples = [
            FunctionExample(
                sql=(
                    "SELECT ST_AsText(geo_utils.main.simplify_opheim("
                    "'LINESTRING(0 0, 1 0.1, 2 0, 5 0.1, 10 0)'::GEOMETRY, 0.5, 4.0)) AS simplified"
                ),
                description="Simplify with a 0.5 corridor while capping segments at 4 units",
            ),
        ]

    @classmethod
    def compute(
        cls,
        geom: Annotated[pa.Array[Any], Param(doc=_GEOM_DOC, arrow_type=WKB_TYPE)],
        min_tolerance: Annotated[
            pa.DoubleArray, Param(doc="Perpendicular corridor half-width and radial dead zone for the ray direction")
        ],
        max_tolerance: Annotated[
            pa.DoubleArray, Param(doc="Largest radial distance from the key vertex before a new key is forced")
        ],
    ) -> Annotated[pa.Array[Any], Returns(arrow_type=WKB_TYPE)]:
        """Return the Opheim simplification of every row."""
        return apply_simplifier(
            geom,
            simplify.opheim,
            {"min_tolerance": min_tolerance, "max_tolerance": max_tolerance},
            float_params=("min_tolerance", "max_tolerance"),
        )


class SimplifyLang(ScalarFunction):
    """``simplify_lang(geom, tolerance, look_ahead)``: Lang simplification."""

    class Meta:
        """Function metadata surfaced to DuckDB, agents and vgi-lint."""

        name = "simplify_lang"
        description = (
            "Simplify a GEOMETRY with Lang: from each key vertex look up to look_ahead vertices ahead and keep "
            "the farthest one whose intermediate vertices all lie within tolerance of the chord."
        )
        tags = object_tags(
            title="Lang Simplification",
            category="simplification",
            keywords="lang, look ahead, window, chord, simplify, generalize, polyline",
            doc_llm=(
                "Lang simplification with a fixed look-ahead window. From each key vertex a chord is drawn to "
                "the vertex `look_ahead` positions ahead; the far end steps back one vertex at a time until "
                "every vertex in between is within `tolerance` of the chord (point-to-segment distance), and "
                "that end becomes the next key. A small window limits how far one segment can reach; values "
                "below 1 act as 1. " + _SHARED_DOC_LLM
            ),
            doc_md=(
                "## simplify_lang(geom, tolerance, look_ahead)\n\n"
                "Lang simplification: from each key vertex, take the farthest vertex within `look_ahead` "
                "steps whose intermediate vertices all lie within `tolerance` of the chord.\n\n" + _SHARED_DOC_MD
            ),
        )
        examples = [
            FunctionExample(
                sql=(
                    "SELECT ST_AsText(geo_utils.main.simplify_lang("
                    "'LINESTRING(0 0, 1 0.1, 2 0, 3 0.1, 4 0)'::GEOMETRY, 0.5, 2)) AS simplified"
                ),
                description="Simplify with a look-ahead of 2 vertices, so each segment spans at most 2 steps",
            ),
        ]

    @classmethod
    def compute(
        cls,
        geom: Annotated[pa.Array[Any], Param(doc=_GEOM_DOC, arrow_type=WKB_TYPE)],
        tolerance: Annotated[
            pa.DoubleArray, Param(doc="Largest allowed distance from a skipped vertex to the chord; <= 0 keeps all")
        ],
        look_ahead: Annotated[
            pa.Int64Array, Param(doc="How many vertices ahead the search chord may reach; values below 1 act as 1")
        ],
    ) -> Annotated[pa.Array[Any], Returns(arrow_type=WKB_TYPE)]:
        """Return the Lang simplification of every row."""
        return apply_simplifier(
            geom,
            simplify.lang,
            {"tolerance": tolerance, "look_ahead": look_ahead},
            float_params=("tolerance",),
        )


class SimplifyZhaoSaalfeld(ScalarFunction):
    """``simplify_zhao_saalfeld(geom, tolerance)``: Zhao-Saalfeld sleeve-fitting simplification."""

    class Meta:
        """Function metadata surfaced to DuckDB, agents and vgi-lint."""

        name = "simplify_zhao_saalfeld"
        description = (
            "Simplify a GEOMETRY with Zhao-Saalfeld sleeve fitting: extend each segment while every skipped "
            "vertex stays within tolerance of it, then start a new segment."
        )
        tags = object_tags(
            title="Zhao-Saalfeld Sleeve Simplification",
            category="simplification",
            keywords="zhao, saalfeld, sleeve fitting, simplify, generalize, polyline, streaming",
            doc_llm=(
                "Zhao-Saalfeld (sleeve-fitting) simplification. From an anchor vertex the segment is extended one "
                "vertex at a time as long as all skipped vertices stay within `tolerance` of the line from the "
                "anchor to the candidate (the sleeve); when the next vertex would burst the sleeve, the previous "
                "vertex becomes the new anchor. Like Lang without a window limit; a good streaming choice. "
                + _SHARED_DOC_LLM
            ),
            doc_md=(
                "## simplify_zhao_saalfeld(geom, tolerance)\n\n"
                "Zhao-Saalfeld sleeve fitting: grow each segment until a skipped vertex would fall more than "
                "`tolerance` from it, then start the next segment from the last vertex that fit.\n\n" + _SHARED_DOC_MD
            ),
        )
        examples = [
            FunctionExample(
                sql=(
                    "SELECT ST_AsText(geo_utils.main.simplify_zhao_saalfeld("
                    "'LINESTRING Z (0 0 10, 1 0.1 11, 2 0 12, 3 2 13, 4 0 14)'::GEOMETRY, 0.5)) AS simplified"
                ),
                description="Simplify a 3D linestring; the kept vertices keep their Z values",
            ),
        ]

    @classmethod
    def compute(
        cls,
        geom: Annotated[pa.Array[Any], Param(doc=_GEOM_DOC, arrow_type=WKB_TYPE)],
        tolerance: Annotated[
            pa.DoubleArray, Param(doc="Sleeve half-width, a perpendicular distance; <= 0 keeps every vertex")
        ],
    ) -> Annotated[pa.Array[Any], Returns(arrow_type=WKB_TYPE)]:
        """Return the Zhao-Saalfeld simplification of every row."""
        return apply_simplifier(geom, simplify.zhao_saalfeld, {"tolerance": tolerance}, float_params=("tolerance",))


FUNCTIONS: list[type[ScalarFunction]] = [
    SimplifyVW,
    SimplifyReumannWitkam,
    SimplifyOpheim,
    SimplifyLang,
    SimplifyZhaoSaalfeld,
]


# The first example of every function doubles as a guaranteed-runnable
# executable example: vgi-lint runs it and compares the output with this WKT.
_EXPECTED_FIRST_EXAMPLE = {
    "simplify_vw": "LINESTRING (0 0, 4 0, 5 3, 6 0, 8 0)",
    "simplify_reumann_witkam": "LINESTRING (0 0, 4 0)",
    "simplify_opheim": "LINESTRING (0 0, 2 0, 5 0.1, 10 0)",
    "simplify_lang": "LINESTRING (0 0, 2 0, 4 0)",
    "simplify_zhao_saalfeld": "LINESTRING Z (0 0 10, 2 0 12, 3 2 13, 4 0 14)",
}


def _stamp_executable_examples() -> None:
    for fn in FUNCTIONS:
        meta = cast(Any, fn).Meta
        first = meta.examples[0]
        meta.tags = {
            **meta.tags,
            "vgi.executable_examples": json.dumps(
                [
                    {
                        "description": first.description,
                        "sql": first.sql,
                        "expected_result": [{"simplified": _EXPECTED_FIRST_EXAMPLE[meta.name]}],
                    }
                ]
            ),
        }


_stamp_executable_examples()
