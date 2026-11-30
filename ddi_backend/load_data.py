#!/usr/bin/env python3

"""Load the DDI and HPO JSON files into a local SQLite database.
Run from the repository root:
    python -m ddi_backend.load_data load
    python -m ddi_backend.load_data stats
    python -m ddi_backend.load_data drug warfarin
    python -m ddi_backend.load_data hpo bleeding
Only the Python standard library is used.
"""
import argparse
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DB = ROOT / "medications.db"

def first_existing(path_candidates, fallback):
    """Return the first existing path, or the fallback if none exist."""
    for path in path_candidates:
        if path.exists():
            return path
    return fallback


DATA_DIR = ROOT / "data"

DEFAULT_DDI = first_existing(
    [
        DATA_DIR / "DDI_Database.json",
        DATA_DIR / "DDI Database.json",
        ROOT / "DDI_Database.json",
        ROOT / "DDI Database.json",
    ],
    DATA_DIR / "DDI_Database.json",
)

DEFAULT_HPO = first_existing(
    [
        DATA_DIR / "hp.json",
        DATA_DIR / "HP.json",
        ROOT / "hp.json",
        ROOT / "HP.json",
    ],
    DATA_DIR / "hp.json",
)


DDI_SCHEMA = """
DROP TABLE IF EXISTS interactions;
DROP TABLE IF EXISTS drugs;

CREATE TABLE drugs (
    drug_id INTEGER PRIMARY KEY,
    name    TEXT NOT NULL UNIQUE COLLATE NOCASE
);

CREATE TABLE interactions (
    interaction_id    INTEGER PRIMARY KEY,
    drug_a_id         INTEGER NOT NULL REFERENCES drugs(drug_id),
    drug_b_id         INTEGER NOT NULL REFERENCES drugs(drug_id),
    severity          TEXT NOT NULL CHECK (severity IN ('Major', 'Moderate', 'Minor')),
    mechanism         TEXT,
    effect            TEXT,
    safer_alternative TEXT,
    rationale         TEXT,
    reference         TEXT
);

CREATE INDEX idx_interactions_a ON interactions(drug_a_id);
CREATE INDEX idx_interactions_b ON interactions(drug_b_id);
"""


HPO_SCHEMA = """
DROP TABLE IF EXISTS hpo_edges;
DROP TABLE IF EXISTS hpo_synonyms;
DROP TABLE IF EXISTS hpo_terms;

CREATE TABLE hpo_terms (
    hp_id       TEXT PRIMARY KEY,
    label       TEXT NOT NULL,
    definition  TEXT,
    comment     TEXT,
    is_obsolete INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE hpo_synonyms (
    synonym_id   INTEGER PRIMARY KEY,
    hp_id        TEXT NOT NULL REFERENCES hpo_terms(hp_id),
    synonym      TEXT NOT NULL,
    scope        TEXT,
    synonym_type TEXT
);

CREATE TABLE hpo_edges (
    child_id  TEXT NOT NULL REFERENCES hpo_terms(hp_id),
    parent_id TEXT NOT NULL REFERENCES hpo_terms(hp_id),
    PRIMARY KEY (child_id, parent_id)
);

CREATE INDEX idx_hpo_synonyms_hp ON hpo_synonyms(hp_id);
CREATE INDEX idx_hpo_edges_parent ON hpo_edges(parent_id);
"""

SYNONYM_SCOPE = {
    "hasExactSynonym": "exact",
    "hasRelatedSynonym": "related",
    "hasBroadSynonym": "broad",
    "hasNarrowSynonym": "narrow",
}






# ---------------------------------------------------------------------------
# Database and JSON helpers
# ---------------------------------------------------------------------------
def connect(db_path):
    """Open a SQLite connection with foreign-key enforcement enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def read_json(path):
    """Read UTF-8 JSON and raise a useful error if it cannot be read."""
    path = Path(path)

    try:
        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path.name}: invalid JSON at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{path.name}: file is not valid UTF-8: {error}"
        ) from error


def require_object(value, location):
    """Require a JSON object."""
    if not isinstance(value, dict):
        raise ValueError(f"{location}: expected an object")


def require_list(value, location):
    """Require a JSON list."""
    if not isinstance(value, list):
        raise ValueError(f"{location}: expected a list")


def require_text(value, location):
    """Require a non-empty string and return its trimmed value."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: expected a non-empty string")
    return value.strip()


def optional_text(value, location):
    """Allow a string or null for an optional text field."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{location}: expected a string or null")
    return value.strip() or None


def execute_schema(conn, schema):
    """Execute individual schema statements without implicit script commits."""
    for statement in schema.split(";"):
        statement = statement.strip()
        if statement:
            conn.execute(statement)


@contextmanager
def transaction(conn):
    """Use a transaction, or a savepoint if a transaction is already active."""
    if conn.in_transaction:
        savepoint = "load_data_savepoint"
        conn.execute(f"SAVEPOINT {savepoint}")
        try:
            yield
        except Exception:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            raise
        else:
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
    else:
        conn.execute("BEGIN")
        try:
            yield
        except Exception:
            conn.rollback()
            raise
        else:
            conn.commit()


def hp_id_from_iri(iri):
    """Convert an HPO IRI such as .../HP_0000002 to HP:0000002."""
    return iri.rsplit("/", 1)[-1].replace("_", ":", 1)





# ---------------------------------------------------------------------------
# DDI validation and loading
# ---------------------------------------------------------------------------
def validate_ddi(data, path):
    """Validate the DDI JSON structure and fields before changing the database."""
    filename = Path(path).name
    require_object(data, f"{filename}: top level")

    buckets = data.get("drug_interactions")
    require_object(buckets, f"{filename}: 'drug_interactions'")

    allowed_severities = {"major", "moderate", "minor"}

    for bucket_name, rows in buckets.items():
        if not isinstance(bucket_name, str):
            raise ValueError(
                f"{filename}: severity bucket names must be strings"
            )

        if bucket_name.lower() not in allowed_severities:
            raise ValueError(
                f"{filename}: unknown severity bucket {bucket_name!r}"
            )

        require_list(rows, f"{filename}: bucket {bucket_name!r}")

        for index, row in enumerate(rows):
            location = f"{filename}: {bucket_name}[{index}]"
            require_object(row, location)

            for field in ("drug_a", "drug_b", "severity"):
                if field not in row:
                    raise ValueError(
                        f"{location}: missing required field {field!r}"
                    )

            require_text(row["drug_a"], f"{location}.drug_a")
            require_text(row["drug_b"], f"{location}.drug_b")

            severity = require_text(
                row["severity"], f"{location}.severity"
            ).capitalize()

            if severity not in {"Major", "Moderate", "Minor"}:
                raise ValueError(
                    f"{location}.severity: expected Major, Moderate, "
                    f"or Minor; got {row['severity']!r}"
                )

            for field in (
                "mechanism",
                "effect",
                "Safer_alternative",
                "rationale",
                "reference",
            ):
                if field in row:
                    optional_text(row[field], f"{location}.{field}")

    return buckets


def load_ddi(conn, path):
    """Load DDI_Database.json. Return (interaction_count, drug_count)."""
    path = Path(path)
    data = read_json(path)
    buckets = validate_ddi(data, path)

    drug_ids = {}

    def get_drug_id(name):
        name = name.strip()
        key = name.casefold()

        if key not in drug_ids:
            cursor = conn.execute(
                "INSERT INTO drugs (name) VALUES (?)",
                (name,),
            )
            drug_ids[key] = cursor.lastrowid

        return drug_ids[key]

    count = 0

    with transaction(conn):
        execute_schema(conn, DDI_SCHEMA)

        for rows in buckets.values():
            for row in rows:
                severity = row["severity"].strip().capitalize()

                conn.execute(
                    """INSERT INTO interactions
                       (drug_a_id, drug_b_id, severity, mechanism, effect,
                        safer_alternative, rationale, reference)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        get_drug_id(row["drug_a"].strip()),
                        get_drug_id(row["drug_b"].strip()),
                        severity,
                        optional_text(row.get("mechanism"), "mechanism"),
                        optional_text(row.get("effect"), "effect"),
                        optional_text(
                            row.get("Safer_alternative"),
                            "Safer_alternative",
                        ),
                        optional_text(row.get("rationale"), "rationale"),
                        optional_text(row.get("reference"), "reference"),
                    ),
                )
                count += 1

    return count, len(drug_ids)






# ---------------------------------------------------------------------------
# HPO validation and loading
# ---------------------------------------------------------------------------
def validate_hpo(data, path):
    """Validate the HPO JSON structure and fields before changing the database."""
    filename = Path(path).name
    require_object(data, f"{filename}: top level")

    graphs = data.get("graphs")
    require_list(graphs, f"{filename}: 'graphs'")

    if not graphs:
        raise ValueError(f"{filename}: 'graphs' must contain a graph")

    graph = graphs[0]
    require_object(graph, f"{filename}: graphs[0]")

    nodes = graph.get("nodes")
    edges = graph.get("edges")

    require_list(nodes, f"{filename}: graphs[0].nodes")
    require_list(edges, f"{filename}: graphs[0].edges")

    for index, node in enumerate(nodes):
        location = f"{filename}: nodes[{index}]"
        require_object(node, location)

        # Only HP CLASS nodes are loaded as HPO terms.
        if node.get("type") != "CLASS":
            continue

        node_id = require_text(node.get("id"), f"{location}.id")
        if "/HP_" not in node_id:
            continue

        meta = node.get("meta", {})
        require_object(meta, f"{location}.meta")

        if "lbl" in node:
            require_text(node["lbl"], f"{location}.lbl")

        if "definition" in meta and meta["definition"] is not None:
            definition = meta["definition"]
            require_object(definition, f"{location}.meta.definition")
            if "val" in definition:
                optional_text(
                    definition["val"],
                    f"{location}.meta.definition.val",
                )

        if "comments" in meta:
            require_list(meta["comments"], f"{location}.meta.comments")
            for comment_index, comment in enumerate(meta["comments"]):
                require_text(
                    comment,
                    f"{location}.meta.comments[{comment_index}]",
                )

        if "synonyms" in meta:
            require_list(meta["synonyms"], f"{location}.meta.synonyms")
            for synonym_index, synonym in enumerate(meta["synonyms"]):
                synonym_location = (
                    f"{location}.meta.synonyms[{synonym_index}]"
                )
                require_object(synonym, synonym_location)
                require_text(
                    synonym.get("val"),
                    f"{synonym_location}.val",
                )

    for index, edge in enumerate(edges):
        location = f"{filename}: edges[{index}]"
        require_object(edge, location)

        if edge.get("pred") == "is_a":
            require_text(edge.get("sub"), f"{location}.sub")
            require_text(edge.get("obj"), f"{location}.obj")

    return graph


def load_hpo(conn, path):
    """Load hp.json. Return counts for terms, synonyms, edges, and skipped edges."""
    path = Path(path)
    data = read_json(path)
    graph = validate_hpo(data, path)
    nodes, edges = graph["nodes"], graph["edges"]

    terms = []
    synonyms = []

    for node in nodes:
        if node.get("type") != "CLASS" or "/HP_" not in node.get("id", ""):
            continue

        hp_id = hp_id_from_iri(node["id"])
        meta = node.get("meta", {})
        definition = meta.get("definition") or {}

        terms.append((
            hp_id,
            node.get("lbl", ""),
            definition.get("val"),
            "\n".join(meta.get("comments", [])) or None,
            1 if meta.get("deprecated") else 0,
        ))

        for synonym in meta.get("synonyms", []):
            synonyms.append((
                hp_id,
                synonym["val"],
                SYNONYM_SCOPE.get(
                    synonym.get("pred"),
                    synonym.get("pred"),
                ),
                (synonym.get("synonymType") or "").rsplit("#", 1)[-1] or None,
            ))

    term_ids = {term[0] for term in terms}
    edge_rows = []
    skipped_edges = 0

    for edge in edges:
        if edge.get("pred") != "is_a":
            continue

        child = hp_id_from_iri(edge["sub"])
        parent = hp_id_from_iri(edge["obj"])

        if child in term_ids and parent in term_ids:
            edge_rows.append((child, parent))
        else:
            skipped_edges += 1

    with transaction(conn):
        execute_schema(conn, HPO_SCHEMA)

        conn.executemany(
            "INSERT INTO hpo_terms VALUES (?, ?, ?, ?, ?)",
            terms,
        )
        conn.executemany(
            """INSERT INTO hpo_synonyms
               (hp_id, synonym, scope, synonym_type)
               VALUES (?, ?, ?, ?)""",
            synonyms,
        )
        conn.executemany(
            "INSERT OR IGNORE INTO hpo_edges VALUES (?, ?)",
            edge_rows,
        )

    edge_count = conn.execute(
        "SELECT COUNT(*) FROM hpo_edges"
    ).fetchone()[0]

    return {
        "terms": len(terms),
        "synonyms": len(synonyms),
        "edges": edge_count,
        "skipped_edges": skipped_edges,
    }





# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
def find_repeated_pairs(conn):
    """Return pairs listed in more than one interaction row, in either order."""
    return conn.execute(
        """SELECT d1.name, d2.name, p.severities
           FROM (
               SELECT MIN(drug_a_id, drug_b_id) AS lo,
                      MAX(drug_a_id, drug_b_id) AS hi,
                      COUNT(*) AS n,
                      GROUP_CONCAT(severity, ' / ') AS severities
               FROM interactions
               GROUP BY lo, hi
               HAVING n > 1
           ) AS p
           JOIN drugs d1 ON d1.drug_id = p.lo
           JOIN drugs d2 ON d2.drug_id = p.hi
           ORDER BY d1.name, d2.name"""
    ).fetchall()


def find_interactions(conn, name):
    """Return interactions where either drug name contains name."""
    like = f"%{name}%"

    return conn.execute(
        """SELECT i.severity, a.name, b.name, i.effect, i.safer_alternative
           FROM interactions i
           JOIN drugs a ON a.drug_id = i.drug_a_id
           JOIN drugs b ON b.drug_id = i.drug_b_id
           WHERE a.name LIKE ? OR b.name LIKE ?
           ORDER BY CASE i.severity
                        WHEN 'Major' THEN 1
                        WHEN 'Moderate' THEN 2
                        ELSE 3
                    END,
                    a.name, b.name""",
        (like, like),
    ).fetchall()


def search_hpo(conn, text, limit=15):
    """Return non-obsolete HPO terms matching a label or synonym."""
    if limit < 1:
        raise ValueError("HPO result limit must be at least 1")

    like = f"%{text}%"

    return conn.execute(
        """SELECT DISTINCT t.hp_id, t.label
           FROM hpo_terms t
           LEFT JOIN hpo_synonyms s ON s.hp_id = t.hp_id
           WHERE t.is_obsolete = 0
             AND (t.label LIKE ? OR s.synonym LIKE ?)
           ORDER BY t.label
           LIMIT ?""",
        (like, like, limit),
    ).fetchall()


def table_names(conn):
    """Return the names of user-created tables in the database."""
    return [
        row[0]
        for row in conn.execute(
            """SELECT name
               FROM sqlite_master
               WHERE type = 'table'
                 AND name NOT LIKE 'sqlite_%'
               ORDER BY name"""
        )
    ]





# ---------------------------------------------------------------------------
# Command line commands
# ---------------------------------------------------------------------------
def cmd_load(args):
    """Validate requested inputs, then load them in one transaction."""
    # Parse and validate every requested file before opening/changing the DB.
    ddi_buckets = None
    hpo_graph = None

    if args.only in (None, "ddi"):
        ddi_buckets = validate_ddi(read_json(args.ddi), args.ddi)

    if args.only in (None, "hpo"):
        hpo_graph = validate_hpo(read_json(args.hpo), args.hpo)

    conn = connect(args.db)

    try:
        #Outer transaction makes a combined DDI + HPO load all-or-nothing.
        with transaction(conn):
            if ddi_buckets is not None:
                n_interactions, n_drugs = load_ddi(conn, args.ddi)
                print(
                    f"DDI: loaded {n_interactions} interactions across "
                    f"{n_drugs} drugs  ({Path(args.ddi).name})"
                )

            if hpo_graph is not None:
                counts = load_hpo(conn, args.hpo)
                print(
                    f"HPO: loaded {counts['terms']:,} terms, "
                    f"{counts['synonyms']:,} synonyms, "
                    f"{counts['edges']:,} is_a edges  "
                    f"({Path(args.hpo).name})"
                )

                if counts["skipped_edges"]:
                    print(
                        f"     note: skipped {counts['skipped_edges']} "
                        "edges that point outside the HP terms"
                    )

        print(f"Database: {args.db}")
        return 0
    finally:
        conn.close()


def cmd_stats(args):
    conn = connect(args.db)

    try:
        tables = table_names(conn)
        print("Row counts")

        for table in tables:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            print(f"  {table:<14}{count:>9,}")

        if "interactions" in tables:
            print("\nInteractions by severity")

            for severity, count in conn.execute(
                """SELECT severity, COUNT(*)
                   FROM interactions
                   GROUP BY severity
                   ORDER BY COUNT(*) DESC"""
            ):
                print(f"  {severity:<10}{count:>5}")

            repeated = find_repeated_pairs(conn)
            print(
                f"\nData check: drug pairs listed more than once: "
                f"{len(repeated)}"
            )

            for drug_a, drug_b, severities in repeated:
                print(f"  {drug_a} + {drug_b}: {severities}")

        if "hpo_terms" in tables:
            obsolete = conn.execute(
                "SELECT COUNT(*) FROM hpo_terms WHERE is_obsolete = 1"
            ).fetchone()[0]
            print(f"\nHPO: {obsolete} of the terms are marked obsolete")

        return 0
    finally:
        conn.close()


def cmd_drug(args):
    conn = connect(args.db)

    try:
        rows = find_interactions(conn, args.name)

        if not rows:
            print(f"No interactions found for '{args.name}'.")
            return 1

        print(f"{len(rows)} interaction(s) matching '{args.name}':")

        for severity, drug_a, drug_b, effect, alternative in rows:
            print(f"\n  [{severity}] {drug_a} + {drug_b}")
            print(f"      effect: {effect}")
            print(f"      safer alternative: {alternative}")

        return 0
    finally:
        conn.close()


def cmd_hpo(args):
    conn = connect(args.db)

    try:
        rows = search_hpo(conn, args.text, args.limit)

        if not rows:
            print(f"No HPO terms found for '{args.text}'.")
            return 1

        for hp_id, label in rows:
            print(f"{hp_id}  {label}")

        return 0
    finally:
        conn.close()






# ---------------------------------------------------------------------------
# Argument parser and entry point
# ---------------------------------------------------------------------------
def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="SQLite file (default: medications.db in the repository root)",
    )

    parser = argparse.ArgumentParser(
        description="Load DDI + HPO JSON files into SQLite."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_load = subparsers.add_parser(
        "load",
        parents=[common],
        help="read the JSON files and rebuild the database",
    )
    parser_load.add_argument(
        "--ddi",
        type=Path,
        default=DEFAULT_DDI,
        help="path to DDI_Database.json",
    )
    parser_load.add_argument(
        "--hpo",
        type=Path,
        default=DEFAULT_HPO,
        help="path to hp.json",
    )
    parser_load.add_argument(
        "--only",
        choices=["ddi", "hpo"],
        help="load just one of the two files",
    )
    parser_load.set_defaults(func=cmd_load)

    parser_stats = subparsers.add_parser(
        "stats",
        parents=[common],
        help="row counts and data-quality checks",
    )
    parser_stats.set_defaults(func=cmd_stats)

    parser_drug = subparsers.add_parser(
        "drug",
        parents=[common],
        help="show interactions for a drug name",
    )
    parser_drug.add_argument("name")
    parser_drug.set_defaults(func=cmd_drug)

    parser_hpo = subparsers.add_parser(
        "hpo",
        parents=[common],
        help="search HPO terms and synonyms",
    )
    parser_hpo.add_argument("text")
    parser_hpo.add_argument("-n", "--limit", type=int, default=15)
    parser_hpo.set_defaults(func=cmd_hpo)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.command != "load" and not Path(args.db).exists():
        print(
            f"{args.db} does not exist yet. Run: "
            "python -m ddi_backend.load_data load"
        )
        return 1

    try:
        return args.func(args)
    except BrokenPipeError:
        # A downstream command such as `head` closed the output pipe.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
