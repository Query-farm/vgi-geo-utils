# Changelog

## 0.1.1 (2026-12-06)

- Dependency updates:
  - Bump the actions group with 4 updates (#1)
  - Bump the python group with 2 updates (#2)

## 0.1.0 (2026-12-06)

First release, ported from the June 2026 prototype onto the VGI starter template (v1.4.1).

- Five scalar simplifiers on `GEOMETRY`: `simplify_vw`, `simplify_reumann_witkam`,
  `simplify_opheim`, `simplify_lang`, `simplify_zhao_saalfeld`.
- Own WKB codec (no GEOS/shapely at runtime): reads ISO and EWKB in either byte order,
  writes ISO WKB, and carries Z and M through exactly.
- Collapsed members of geometry collections are dropped, as in multi-geometries.
- NaN tolerances raise an error; malformed WKB reports the failing row.
- `notebooks/01_coastline_simplification.ipynb`: the five algorithms on a real Overture Maps
  coastline, via the Cloudflare-hosted Overture worker (output-free; `make notebook` runs it).
- Full discovery metadata (vgi-lint 100 at `fail_on = "info"`), executable examples and
  agent test tasks.

Targets: vgi-python 0.55 · VGI protocol 3.4 · Haybarn 2.0.1rc3 · vgi-lint-check 2.x (unpinned)
