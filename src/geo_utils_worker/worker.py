"""Assemble the functions into a catalog and run the worker.

The functions live in ``functions.py``; to add one, write the class there and
append it to ``FUNCTIONS``.

Run it:

    vgi-geo-utils-worker                      # stdio: what DuckDB launches by default
    vgi-geo-utils-worker --http --port 8000   # HTTP: for Docker / hosted deploys
    vgi-geo-utils-worker --help

Attach it from DuckDB:

    ATTACH 'geo_utils' (TYPE vgi, LOCATION '/abs/path/to/.venv/bin/vgi-geo-utils-worker');
"""

from __future__ import annotations

import json
from typing import Any

from vgi import Worker
from vgi.catalog import Catalog, Schema

from .functions import FUNCTIONS as SIMPLIFIERS
from .meta import (
    CATALOG_COMMENT,
    CATALOG_NAME,
    CATALOG_TAGS,
    SCHEMA_CATEGORIES,
    SCHEMA_COMMENT,
    SCHEMA_DOC_LLM,
    SCHEMA_DOC_MD,
    SOURCE_URL,
    keywords_array,
)

FUNCTIONS: list[type[Any]] = list(SIMPLIFIERS)


def _stamp_example_queries(functions: list[type[Any]]) -> list[dict[str, str]]:
    """Publish each function's examples as ``vgi.example_queries`` (with descriptions).

    Overloads share one SQL name, so their examples are merged per name.
    Returns every example, for the schema-level list.
    """
    by_name: dict[str, list[dict[str, str]]] = {}
    for fn in functions:
        bucket = by_name.setdefault(fn.Meta.name, [])
        for ex in getattr(fn.Meta, "examples", []):
            entry = {"description": ex.description, "sql": ex.sql}
            if entry not in bucket:
                bucket.append(entry)
    for fn in functions:
        fn.Meta.tags = {**fn.Meta.tags, "vgi.example_queries": json.dumps(by_name[fn.Meta.name])}
    return [entry for entries in by_name.values() for entry in entries]


_ALL_EXAMPLES = _stamp_example_queries(FUNCTIONS)


class GeoUtilsWorker(Worker):
    """The worker process: one catalog, one ``main`` schema."""

    catalog = Catalog(
        name=CATALOG_NAME,
        comment=CATALOG_COMMENT,
        source_url=SOURCE_URL,
        tags=CATALOG_TAGS,
        schemas=[
            Schema(
                path=["main"],
                comment=SCHEMA_COMMENT,
                functions=FUNCTIONS,
                tags={
                    "vgi.title": "Line Simplification Functions",
                    "domain": "geospatial",
                    "vgi.keywords": keywords_array(
                        "simplify, polyline, geometry, generalization, visvalingam, douglas-peucker alternative"
                    ),
                    "vgi.doc_llm": SCHEMA_DOC_LLM,
                    "vgi.doc_md": SCHEMA_DOC_MD,
                    "vgi.categories": json.dumps(SCHEMA_CATEGORIES),
                    "vgi.example_queries": json.dumps(_ALL_EXAMPLES),
                },
            )
        ],
    )


def main() -> None:
    """Console-script entry point: parse ``--http`` / ``--unix`` / logging flags and serve."""
    GeoUtilsWorker.main()


if __name__ == "__main__":
    main()
