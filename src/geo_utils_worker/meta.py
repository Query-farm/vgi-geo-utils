"""Discovery metadata: the one file to edit when you rename or extend the worker.

DuckDB, coding agents and the ``vgi-lint`` metadata checker all read these
tags. Keep every object documented and ``make lint`` stays at 100.

* Catalog-level tags (title, license, author, links, long description) live in
  ``CATALOG_TAGS`` below.
* Every function and table carries ``object_tags(...)``: a title, a category
  from ``SCHEMA_CATEGORIES``, search keywords, and LLM- and human-facing docs.
"""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa

CATALOG_NAME = "geo_utils"

SOURCE_URL = "https://github.com/Query-farm/vgi-geo-utils"

# Categories group functions in docs and agent tools. Every object's
# ``vgi.category`` must name one of these.
SCHEMA_CATEGORIES = [
    {
        "name": "simplification",
        "title": "Line Simplification",
        "description": "Point-elimination algorithms that reduce the vertex count of lines and polygons.",
    },
]


def keywords_array(keywords: str) -> str:
    """Turn ``"a, b, c"`` into the JSON array string ``vgi.keywords`` requires."""
    return json.dumps([k.strip() for k in keywords.split(",") if k.strip()])


def object_tags(*, title: str, category: str, keywords: str, doc_llm: str, doc_md: str) -> dict[str, str]:
    """Build the standard per-object discovery tags."""
    if category not in {c["name"] for c in SCHEMA_CATEGORIES}:
        raise ValueError(f"unknown category {category!r}; add it to SCHEMA_CATEGORIES")
    return {
        "vgi.title": title,
        "vgi.category": category,
        "vgi.keywords": keywords_array(keywords),
        "vgi.doc_llm": doc_llm,
        "vgi.doc_md": doc_md,
    }


def column(name: str, type_: pa.DataType, comment: str, *, nullable: bool = True) -> pa.Field[Any]:
    """Build an Arrow field whose ``comment`` shows up in DuckDB's ``DESCRIBE`` and agent tools."""
    return pa.field(name, type_, nullable=nullable, metadata={b"comment": comment.encode()})


CATALOG_DOC_LLM = (
    "Polyline simplification for DuckDB GEOMETRY values. DuckDB's spatial extension ships only "
    "Douglas-Peucker (ST_Simplify); this worker adds five other classic point-elimination algorithms: "
    "Visvalingam-Whyatt (area-based, the usual choice for cartographic generalization), Reumann-Witkam and "
    "Opheim (fast corridor-based single passes, good for dense GPS tracks), and Lang and Zhao-Saalfeld "
    "(chord and sleeve fitting). Every function is a scalar: a geometry plus one or two tolerances in, a "
    "geometry of the same kind with fewer vertices out. Vertices are only dropped, never moved, so Z and M "
    "values survive; polygon rings stay closed and rings that collapse are removed, which keeps the vertex "
    "count monotone in the tolerance. Tolerances are planar in the geometry's own units and can come from a "
    "column, so one query can compare several simplification levels. Reach for it to generalize coastlines "
    "and borders for maps, thin GPS tracks, or shrink geometry before export."
)

CATALOG_DOC_MD = (
    "# Polyline simplification for DuckDB\n\n"
    "**Classic line-simplification algorithms as DuckDB scalar functions on `GEOMETRY`.** DuckDB's "
    "spatial extension ships Douglas-Peucker (`ST_Simplify`); this worker adds the alternatives "
    "cartographers reach for when Douglas-Peucker's spiky output isn't what they want: "
    "[Visvalingam-Whyatt](https://en.wikipedia.org/wiki/Visvalingam%E2%80%93Whyatt_algorithm) "
    "effective-area elimination, the Reumann-Witkam and Opheim corridor methods, Lang's look-ahead "
    "window and Zhao-Saalfeld sleeve fitting. The corridor and window variants follow the definitions "
    "in the [psimpl](https://psimpl.sourceforge.net/) reference library.\n\n"
    "All of them only *drop* vertices, so `Z`/`M` ordinates are preserved. Polygon rings are simplified "
    "independently and stay closed; rings that collapse are removed, which keeps the vertex count "
    "monotone in the tolerance. Distances are planar in the geometry's own units (degrees for lon/lat)."
)

# The catalog comment is the one-line description directories show: one plain
# paragraph, no Markdown, no function list. The long overview is CATALOG_DOC_MD.
CATALOG_COMMENT = (
    "Polyline simplification for DuckDB GEOMETRY: Visvalingam-Whyatt, Reumann-Witkam, Opheim, Lang and "
    "Zhao-Saalfeld point-elimination algorithms that keep Z/M values and polygon rings closed."
)

SCHEMA_COMMENT = "Scalar functions that simplify lines and polygons by dropping vertices, one per classic algorithm."

SCHEMA_DOC_LLM = (
    "The `main` schema holds the scalar simplifiers, one per algorithm. Each takes the geometry first and "
    "then its tolerances, positionally (scalars have no named arguments), and returns a geometry of the same "
    "kind. Build input with `'LINESTRING(...)'::GEOMETRY` and show output with `ST_AsText(...)`; both are "
    "built into DuckDB, so the spatial extension is optional. Tolerances are per-row values, so joining a "
    "table of tolerances produces several simplification levels in one query."
)

SCHEMA_DOC_MD = (
    "## main\n\n"
    "Scalar line simplifiers over `GEOMETRY`, one per algorithm:\n\n"
    "- **Area-based:** Visvalingam-Whyatt.\n"
    "- **Corridor-based:** Reumann-Witkam and Opheim.\n"
    "- **Chord/sleeve-based:** Lang and Zhao-Saalfeld."
)

AGENT_TEST_TASKS = [
    {
        "name": "vw_simplify_line",
        "prompt": (
            "Using the geo_utils worker, simplify LINESTRING(0 0, 1 0.1, 2 -0.1, 3 0.05, 4 0, 5 3, 6 0, 7 0.1, 8 0) "
            "with Visvalingam-Whyatt at an area tolerance of 0.5 and return the result as WKT."
        ),
    },
    {
        "name": "zhao_saalfeld_vertex_count",
        "prompt": (
            "Using the geo_utils worker, how many vertices are left after Zhao-Saalfeld sleeve simplification "
            "of LINESTRING(0 0, 1 0.1, 2 0, 3 0.1, 4 0, 5 3, 6 0) with a tolerance of 0.5?"
        ),
    },
    {
        "name": "reumann_witkam_corridor",
        "prompt": (
            "Using the geo_utils worker, simplify LINESTRING(0 0, 1 0.1, 2 0, 3 0.1, 4 0) with the Reumann-Witkam "
            "corridor algorithm at tolerance 0.5 and return the WKT."
        ),
    },
    {
        "name": "opheim_capped",
        "prompt": (
            "Using the geo_utils worker, simplify LINESTRING(0 0, 1 0.1, 2 0, 5 0.1, 10 0) with Opheim using a "
            "minimum tolerance of 0.5 and a maximum tolerance of 4. Return the WKT."
        ),
    },
    {
        "name": "lang_window",
        "prompt": (
            "Using the geo_utils worker, simplify LINESTRING(0 0, 1 0.1, 2 0, 3 0.1, 4 0) with the Lang algorithm, "
            "tolerance 0.5 and a look-ahead window of 2 vertices. Give the WKT."
        ),
    },
]

CATALOG_TAGS = {
    "vgi.title": "Polyline Simplification",
    "vgi.subtitle": "Visvalingam-Whyatt, Reumann-Witkam, Opheim, Lang and Zhao-Saalfeld on GEOMETRY.",
    "vgi.doc_llm": CATALOG_DOC_LLM,
    "vgi.doc_md": CATALOG_DOC_MD,
    "vgi.source_url": SOURCE_URL,
    "vgi.icon_url": "https://query.farm/media-kit/products/vgi/vgi-logo.png",
    "vgi.license": "0BSD",
    "vgi.author": "Query.Farm",
    "vgi.copyright": "Copyright 2026 Query Farm LLC - https://query.farm",
    "vgi.keywords": keywords_array(
        "line simplification, polyline, geometry, gis, cartography, generalization, visvalingam, "
        "reumann-witkam, opheim, lang, zhao-saalfeld, duckdb"
    ),
    "vgi.doc_links": json.dumps(
        [
            {
                "title": "Visvalingam-Whyatt algorithm",
                "url": "https://en.wikipedia.org/wiki/Visvalingam%E2%80%93Whyatt_algorithm",
            },
            {"title": "psimpl reference implementations", "url": "https://psimpl.sourceforge.net/"},
        ]
    ),
    "vgi.support_contact": f"{SOURCE_URL}/issues",
    "vgi.support_policy_url": f"{SOURCE_URL}#support",
    # Public analyst tasks for `vgi-lint simulate`; private graders live in vgi-agent-tests.yaml.
    "vgi.agent_test_tasks": json.dumps(AGENT_TEST_TASKS),
}
