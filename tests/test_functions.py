"""Scalar-function tests: ``compute()`` on Arrow arrays, plus catalog wiring.

The DuckDB round trip (GEOMETRY in, GEOMETRY out) is covered by test/sql.
"""

from __future__ import annotations

from typing import Any, cast

import pyarrow as pa
import pytest
import shapely
from vgi.client import Client

from geo_utils_worker import functions as f
from geo_utils_worker.worker import GeoUtilsWorker

SPIKE = "LINESTRING (0 0, 1 0.1, 2 -0.1, 3 0.05, 4 0, 5 3, 6 0, 7 0.1, 8 0)"

CASES: list[tuple[type[Any], dict[str, Any]]] = [
    (f.SimplifyVW, {"area_tolerance": 0.5}),
    (f.SimplifyReumannWitkam, {"tolerance": 0.5}),
    (f.SimplifyOpheim, {"min_tolerance": 0.3, "max_tolerance": 3.0}),
    (f.SimplifyLang, {"tolerance": 0.5, "look_ahead": 4}),
    (f.SimplifyZhaoSaalfeld, {"tolerance": 0.5}),
]


def _wkb(*wkts: str | None) -> pa.Array[Any]:
    storage = pa.array(
        [None if w is None else shapely.to_wkb(shapely.from_wkt(w), flavor="iso") for w in wkts], type=pa.binary()
    )
    return pa.ExtensionArray.from_storage(f.WKB_TYPE, storage)


def _decode(result: pa.Array[Any]) -> list[str | None]:
    assert isinstance(result, pa.ExtensionArray)
    return [None if b is None else shapely.from_wkb(b).wkt for b in result.storage.to_pylist()]


def _call(cls: type[Any], geoms: pa.Array[Any], **params: Any) -> pa.Array[Any]:
    n = len(geoms)
    cols = {
        k: pa.array(v if isinstance(v, list) else [v] * n, type=pa.int64() if k == "look_ahead" else pa.float64())
        for k, v in params.items()
    }
    result: pa.Array[Any] = cls.compute(geoms, **cols)
    return result


def test_catalog_exposes_the_five_functions() -> None:
    names = {cast(Any, fn).Meta.name for fn in GeoUtilsWorker.catalog.schemas[0].functions}
    assert names == {
        "simplify_vw",
        "simplify_reumann_witkam",
        "simplify_opheim",
        "simplify_lang",
        "simplify_zhao_saalfeld",
    }


@pytest.mark.parametrize(("cls", "params"), CASES, ids=[c[0].Meta.name for c in CASES])
def test_output_is_geoarrow_wkb_and_simplified(cls: type[Any], params: dict[str, Any]) -> None:
    out = _call(cls, _wkb(SPIKE), **params)
    assert isinstance(out.type, f.GeoArrowWkbType)
    geom = shapely.from_wkt(_decode(out)[0])
    assert isinstance(geom, shapely.LineString)
    assert 2 <= shapely.get_num_coordinates(geom) < 9
    assert (5.0, 3.0) in list(geom.coords)


@pytest.mark.parametrize(("cls", "params"), CASES, ids=[c[0].Meta.name for c in CASES])
def test_null_geometry_and_null_params(cls: type[Any], params: dict[str, Any]) -> None:
    out = _call(cls, _wkb(None, SPIKE), **params)
    assert _decode(out)[0] is None
    assert _decode(out)[1] is not None
    first = next(iter(params))
    nulled = {**params, first: [None, params[first]]}
    assert _decode(_call(cls, _wkb(SPIKE, SPIKE), **nulled))[0] is None


@pytest.mark.parametrize(("cls", "params"), CASES, ids=[c[0].Meta.name for c in CASES])
def test_empty_batch(cls: type[Any], params: dict[str, Any]) -> None:
    out = _call(cls, _wkb(), **{k: [] for k in params})
    assert len(out) == 0
    assert isinstance(out.type, f.GeoArrowWkbType)


def test_vw_exact_result() -> None:
    assert _decode(_call(f.SimplifyVW, _wkb(SPIKE), area_tolerance=0.5)) == ["LINESTRING (0 0, 4 0, 5 3, 6 0, 8 0)"]


def test_tolerances_vary_per_row() -> None:
    poly = "POLYGON ((0 0, 1 0.05, 2 0, 2 2, 0 2, 0 0))"
    out = _decode(_call(f.SimplifyVW, _wkb(poly, poly, poly), area_tolerance=[0.01, 0.5, 5.0]))
    assert out == [
        "POLYGON ((0 0, 1 0.05, 2 0, 2 2, 0 2, 0 0))",
        "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
        "POLYGON EMPTY",
    ]


def test_plain_binary_input_accepted() -> None:
    storage = cast("pa.ExtensionArray[Any]", _wkb(SPIKE)).storage
    assert _decode(_call(f.SimplifyVW, storage, area_tolerance=0.5))[0] == "LINESTRING (0 0, 4 0, 5 3, 6 0, 8 0)"


def test_nan_tolerance_rejected() -> None:
    with pytest.raises(ValueError, match="tolerance must be a number"):
        _call(f.SimplifyZhaoSaalfeld, _wkb(SPIKE), tolerance=float("nan"))


def test_invalid_wkb_reports_row() -> None:
    bad = pa.ExtensionArray.from_storage(f.WKB_TYPE, pa.array([b"\x01\x02"], type=pa.binary()))
    with pytest.raises(ValueError, match="row 0"):
        _call(f.SimplifyVW, bad, area_tolerance=1.0)


def test_z_preserved_through_compute() -> None:
    out = _decode(
        _call(f.SimplifyZhaoSaalfeld, _wkb("LINESTRING Z (0 0 10, 1 0.1 11, 2 0 12, 3 2 13, 4 0 14)"), tolerance=0.5)
    )
    assert out == ["LINESTRING Z (0 0 10, 2 0 12, 3 2 13, 4 0 14)"]


def test_extension_type_hashable_and_equal() -> None:
    assert hash(f.GeoArrowWkbType()) == hash(f.WKB_TYPE)
    assert f.GeoArrowWkbType() == f.WKB_TYPE


def test_worker_subprocess_advertises_catalog(client: Client) -> None:
    assert [c.name for c in client.catalogs()] == ["geo_utils"]
