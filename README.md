<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Simplify Lines & Polygons with Visvalingam-Whyatt, Reumann-Witkam & More in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-geo-utils/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-geo-utils/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-geo-utils/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-geo-utils?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/geo-utils/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-0BSD-blue" alt="License: 0BSD"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-geo-utils</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

DuckDB's spatial extension ships one line simplifier, Douglas-Peucker (`ST_Simplify`). This
worker adds five more as scalar functions on `GEOMETRY`:
[Visvalingam-Whyatt](https://en.wikipedia.org/wiki/Visvalingam%E2%80%93Whyatt_algorithm)
(`simplify_vw`), Reumann-Witkam (`simplify_reumann_witkam`), Opheim (`simplify_opheim`),
Lang (`simplify_lang`) and Zhao-Saalfeld (`simplify_zhao_saalfeld`). Use them to generalize
coastlines and borders for maps, thin dense GPS tracks, or shrink geometry before export.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/geo-utils/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'geo_utils' AS geo_utils (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-geo-utils@v0.1.0 vgi-geo-utils-worker'
);

-- Drop low-area wiggles from a linestring and keep the spike at (5 3)
SELECT ST_AsText(geo_utils.main.simplify_vw(
  'LINESTRING(0 0, 1 0.1, 2 -0.1, 3 0.05, 4 0, 5 3, 6 0, 7 0.1, 8 0)'::GEOMETRY,
  0.5
)) AS simplified;

-- Sweep three tolerances over one polygon; the largest collapses it to POLYGON EMPTY
SELECT tol,
  ST_AsText(geo_utils.main.simplify_vw(
    'POLYGON((0 0, 1 0.05, 2 0, 2 2, 0 2, 0 0))'::GEOMETRY,
    tol
  )) AS simplified
FROM (VALUES (0.01), (0.5), (5.0)) AS t(tol)
ORDER BY tol;

-- Simplify a 3D linestring; the kept vertices keep their Z values
SELECT ST_AsText(geo_utils.main.simplify_zhao_saalfeld(
  'LINESTRING Z (0 0 10, 1 0.1 11, 2 0 12, 3 2 13, 4 0 14)'::GEOMETRY,
  0.5
)) AS simplified;
```

## How the algorithms behave

| Function | Algorithm | Tolerance arguments |
| --- | --- | --- |
| `simplify_vw(geom, area_tolerance)` | Visvalingam-Whyatt | smallest triangle area a vertex needs to survive |
| `simplify_reumann_witkam(geom, tolerance)` | Reumann-Witkam | corridor half-width |
| `simplify_opheim(geom, min_tolerance, max_tolerance)` | Opheim | corridor half-width, radial cap from the key vertex |
| `simplify_lang(geom, tolerance, look_ahead)` | Lang | distance to the chord, look-ahead window in vertices |
| `simplify_zhao_saalfeld(geom, tolerance)` | Zhao-Saalfeld | sleeve half-width |

- **Point elimination only.** Output vertices are a subset of the input, so `Z` and `M`
  ordinates are carried through exactly.
- **Lines** keep their two end points, so they never collapse.
- **Polygons**: each ring (exterior and holes) is simplified on its own and stays closed.
  A ring left with fewer than three distinct vertices is dropped. A hole that drops just
  disappears; if the exterior drops, the polygon is removed (a lone `POLYGON` becomes
  `POLYGON EMPTY`). Because collapsed rings drop instead of reverting to full detail, the
  vertex count never grows as the tolerance grows.
- **Multi-geometries and collections** lose only the members that collapse.
- **Points, multipoints and empty geometries** pass through unchanged. NULL in, NULL out.
- **Units**: distances and areas are planar, in the geometry's own coordinate units
  (degrees for lon/lat data). A tolerance `<= 0` returns the input unchanged; NaN is an
  error. `look_ahead` values below 1 act as 1.
- Tolerances are ordinary per-row arguments, so a join against a table of tolerances renders
  several simplification levels in one query.

Visvalingam-Whyatt uses the standard effective-area formulation with the monotone-area fix.
Reumann-Witkam, Opheim and Lang follow the definitions in the
[psimpl](https://psimpl.sourceforge.net/) reference library. Zhao-Saalfeld is the
expanding-sleeve variant. Its cost grows with the square of the longest run of vertices
that fits inside one sleeve (about a second for a perfectly straight 20,000-vertex run), so
for very long, nearly straight lines prefer Reumann-Witkam or Lang.

## Documentation

- **[Orchard: Simplify Lines & Polygons in DuckDB](https://query.farm/products/orchard/connectors/geo-utils/)**: every function, with examples you can run, and setup for each way to run the worker (release, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/geo-utils/#catalog): the full list of functions with their arguments.
- [Notebooks](notebooks/README.md): a worked comparison of all five algorithms on a real Overture Maps coastline.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make check   # everything CI runs: lint, unit tests, SQL tests, metadata lint
```

## Support

Report bugs and ask questions in [GitHub issues](https://github.com/Query-farm/vgi-geo-utils/issues).

## License

0BSD, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
