# vgi-geo-utils notebooks

[01 · Five ways to simplify a coastline](01_coastline_simplification.ipynb) pulls one detailed
barrier island on Virginia's Eastern Shore from the Overture Maps `base.land` theme and compares
the five simplifiers by vertex budget, shape and tolerance sweep, all inside DuckDB.

The notebooks are committed **without outputs**, to keep the repository small. Run them to see
the charts. They are not part of `make check` or CI, because they read live data over the network.

## Run

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/), plus internet access: the `vgi` and
`spatial` extensions download on first use, the
[Overture Maps worker](https://github.com/Query-farm/vgi-overture-maps-typescript) is attached at
`https://overture.vgi.query.farm`, and your DuckDB then reads a few megabytes of Overture GeoParquet
from the public `s3://overturemaps-us-west-2` bucket.

```sh
cd notebooks
uv sync --locked
uv run --locked python execute.py        # executed copies land in notebooks/output/ (gitignored)
```

Or open the notebook interactively with this environment's kernel
(`uv run --locked python -m ipykernel install --user --name vgi-geo-utils-notebooks`), then
Restart Kernel and Run All. From the repository root, `make notebook` builds the worker and runs
`execute.py` against that local build.

By default the notebook starts the geo_utils worker from the pinned release
(`uvx --from git+https://github.com/Query-farm/vgi-geo-utils@v0.1.0 vgi-geo-utils-worker`).
Set `GEO_UTILS_LOCATION` to use something else, such as a local build:

```sh
GEO_UTILS_LOCATION="$PWD/../.venv/bin/vgi-geo-utils-worker" uv run --locked python execute.py
```

## Data and attribution

Map data © [Overture Maps Foundation](https://overturemaps.org), see
[attribution](https://docs.overturemaps.org/attribution/). The base land theme is derived from
OpenStreetMap (ODbL). Overture keeps only recent releases, and the Overture worker pins one; if a
release is retired, the land polygon chosen (and so the vertex counts) can change between runs.
