#!/usr/bin/env python3
"""
SQLInspect XML -> CSV parser for ADempiere LSS analysis.

Dependencies:
    pip install "sqlglot>=25,<30" "pandas>=2.0"

The parser deliberately does not guess the owner of an unqualified column in a
multi-table scope. Such columns are written to sqlinspect_unresolved.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import traceback
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import traverse_scope

STATUSES = {"EXTRACTED", "PARTIAL", "UNRESOLVED", "PARSE_ERROR"}
PLACEHOLDER_RE = re.compile(r"\{\{\s*(na|question)\s*\}\}", re.I)
DYNAMIC_PREFIX = "SQLI_DYNAMIC_IDENTIFIER"


def child_text(node: ET.Element, tag: str) -> str:
    child = node.find(tag)
    return (child.text or "").strip() if child is not None else ""


def get_callstack(query: ET.Element) -> dict[str, str]:
    stack = query.find("CallStack")
    first = stack.find("Call") if stack is not None else None
    if first is None:
        return {"method_name": "", "method_line": "", "call_line": ""}
    method = first.get("method", "")
    # Keep the complete Java method signature as well as a readable method name.
    name = method.rsplit(".", 1)[-1] if method else ""
    name = name.split("(", 1)[0]
    return {
        "method_name": name,
        "method_line": first.get("methodLine", ""),
        "call_line": first.get("callLine", ""),
    }


def query_type(sql: str) -> str:
    match = re.match(r"\s*(?:/\*.*?\*/\s*|--[^\n]*\s*)*([A-Za-z]+)", sql, re.S)
    if not match:
        return "UNKNOWN"
    word = match.group(1).upper()
    if word == "WITH":
        # SQLGlot determines the actual statement after parsing.
        return "WITH"
    return word if word in {"SELECT", "INSERT", "UPDATE", "DELETE",
                            "CREATE", "ALTER", "DROP", "MERGE", "TRUNCATE"} else "OTHER"


def prepare_sql(sql: str) -> tuple[str, bool]:
    """Make SQLInspect value placeholders parseable without losing evidence."""
    had_placeholder = bool(PLACEHOLDER_RE.search(sql))

    def replacement(match: re.Match) -> str:
        kind = match.group(1).lower()
        return "NULL" if kind == "question" else DYNAMIC_PREFIX

    return PLACEHOLDER_RE.sub(replacement, sql), had_placeholder


def table_name(table: exp.Table) -> str:
    return table.name or table.sql()


def context_for(column: exp.Column) -> str:
    """Return a best-effort SQL clause for the column reference."""
    node: exp.Expression | None = column
    while node is not None:
        parent = node.parent
        if parent is None:
            break
        if isinstance(parent, exp.Select):
            # Direct children under Select are projections; other references
            # are normally nested under Where/Join/Group/Order nodes.
            return "SELECT"
        if isinstance(parent, exp.Where): return "WHERE"
        if isinstance(parent, exp.Join): return "JOIN_ON"
        if isinstance(parent, exp.Group): return "GROUP_BY"
        if isinstance(parent, exp.Order): return "ORDER_BY"
        if isinstance(parent, exp.Having): return "HAVING"
        if isinstance(parent, exp.Qualify): return "QUALIFY"
        if isinstance(parent, exp.Set): return "SET"
        if isinstance(parent, exp.Values): return "INSERT_VALUES"
        if isinstance(parent, exp.Returning): return "RETURNING"
        node = parent
    return "OTHER"


def extract_from_ast(tree: exp.Expression) -> tuple[set[str], dict[tuple[str, str], set[str]],
                                                        list[dict[str, str]], list[str]]:
    """Extract table/column usage using SQLGlot scopes and table aliases."""
    tables: set[str] = set()
    columns: dict[tuple[str, str], set[str]] = defaultdict(set)
    unresolved: list[dict[str, str]] = []
    notes: list[str] = []

    for table in tree.find_all(exp.Table):
        name = table_name(table)
        if name and not name.startswith(DYNAMIC_PREFIX):
            tables.add(name)

    try:
        scopes = list(traverse_scope(tree))
    except Exception as exc:
        scopes = []
        notes.append(f"Scope analysis failed: {type(exc).__name__}: {exc}")

    # A query without SELECT scopes (some DDL/DML) is still scanned below.
    if not scopes:
        scopes = []

    seen_nodes: set[int] = set()
    for scope in scopes:
        source_map: dict[str, str | None] = {}
        for alias, source in scope.sources.items():
            if isinstance(source, exp.Table):
                name = table_name(source)
                source_map[alias.lower()] = name if name and not name.startswith(DYNAMIC_PREFIX) else None
            else:
                # A derived table/CTE is not itself a physical base table.
                source_map[alias.lower()] = None

        local_tables = {v for v in source_map.values() if v}
        for col in scope.columns:
            if id(col) in seen_nodes:
                continue
            seen_nodes.add(id(col))
            cname = col.name
            qualifier = col.table
            context = context_for(col)
            if not cname or cname.startswith(DYNAMIC_PREFIX):
                unresolved.append({"kind": "DYNAMIC_COLUMN", "table_name": "",
                                   "column_name": cname, "reason": "Dynamic SQLInspect identifier"})
                continue
            if qualifier:
                owner = source_map.get(qualifier.lower())
                if owner:
                    columns[(owner, cname)].add(context)
                else:
                    unresolved.append({"kind": "UNRESOLVED_QUALIFIER", "table_name": qualifier,
                                       "column_name": cname,
                                       "reason": "Alias resolves to a derived source, CTE, or unknown table"})
            elif len(local_tables) == 1:
                columns[(next(iter(local_tables)), cname)].add(context)
            elif len(local_tables) == 0:
                unresolved.append({"kind": "UNRESOLVED_COLUMN", "table_name": "",
                                   "column_name": cname, "reason": "No physical table in this scope"})
            else:
                unresolved.append({"kind": "AMBIGUOUS_COLUMN", "table_name": "",
                                   "column_name": cname,
                                   "reason": "Unqualified column in a multi-table scope"})

    # UPDATE/DELETE/DDL may have no SELECT scope. Resolve conservatively.
    if not scopes:
        aliases = {}
        for tbl in tree.find_all(exp.Table):
            physical = table_name(tbl)
            if physical and not physical.startswith(DYNAMIC_PREFIX):
                aliases[(tbl.alias_or_name or physical).lower()] = physical
        physical_tables = set(aliases.values())
        for col in tree.find_all(exp.Column):
            cname = col.name
            if not cname or cname.startswith(DYNAMIC_PREFIX):
                continue
            if col.table and col.table.lower() in aliases:
                columns[(aliases[col.table.lower()], cname)].add(context_for(col))
            elif not col.table and len(physical_tables) == 1:
                columns[(next(iter(physical_tables)), cname)].add(context_for(col))
            elif not col.table and len(physical_tables) > 1:
                unresolved.append({"kind": "AMBIGUOUS_COLUMN", "table_name": "",
                    "column_name": cname, "reason": "Unqualified column in a multi-table statement"})

    # CREATE TABLE declarations are schema definitions.
    if isinstance(tree, exp.Create) and isinstance(tree.this, exp.Schema):
        target = tree.this.this
        if isinstance(target, exp.Table):
            tname = table_name(target)
            if tname and not tname.startswith(DYNAMIC_PREFIX):
                tables.add(tname)
                for definition in tree.this.expressions:
                    if isinstance(definition, exp.ColumnDef):
                        columns[(tname, definition.this.name)].add("DDL_CREATE")

    # INSERT target columns are not always exposed as regular scope columns.
    if isinstance(tree, exp.Insert):
        target = tree.this
        if isinstance(target, exp.Schema) and isinstance(target.this, exp.Table):
            target_name = table_name(target.this)
            if target_name and not target_name.startswith(DYNAMIC_PREFIX):
                tables.add(target_name)
                for ident in target.expressions:
                    cname = ident.name if isinstance(ident, exp.Identifier) else ident.sql()
                    if cname and not cname.startswith(DYNAMIC_PREFIX):
                        columns[(target_name, cname)].add("INSERT_TARGET")

    # UPDATE assignments: target table and left-hand SET columns.
    if isinstance(tree, exp.Update):
        target = tree.this
        if isinstance(target, exp.Table):
            tname = table_name(target)
            for assignment in tree.expressions:
                if isinstance(assignment, exp.EQ) and isinstance(assignment.this, exp.Column):
                    columns[(tname, assignment.this.name)].add("SET")
    return tables, columns, unresolved, notes


def analyze_one(item: dict[str, str], dialect: str | None = None) -> tuple[dict[str, Any], list[dict[str, str]]]:
    sql = item["sql_text"]
    raw_type = query_type(sql)
    result = {
        **item, "query_type": raw_type, "extraction_status": "UNRESOLVED",
        "tables_detected": "", "columns_detected": "", "parse_status": "",
        "_tables": set(), "_columns": {}, "_unresolved": [],
    }
    problems: list[str] = []
    if not sql or not sql.strip() or not re.search(r"\b(select|insert|update|delete|create|alter|drop|merge|truncate|with)\b", sql, re.I):
        result["parse_status"] = "No complete SQL statement found in Value"
        result["_unresolved"].append({"kind": "UNPARSEABLE_QUERY", "table_name": "",
            "column_name": "", "reason": result["parse_status"]})
        return result, []

    prepared, had_placeholder = prepare_sql(sql)
    try:
        parsed = sqlglot.parse(prepared, read=dialect, error_level=sqlglot.ErrorLevel.RAISE)
        trees = [x for x in parsed if x is not None]
        if len(trees) != 1:
            raise ParseError(f"Expected one statement, SQLGlot returned {len(trees)}")
        tree = trees[0]
        actual_type = tree.key.upper()
        if actual_type == "SCHEMA": actual_type = raw_type
        result["query_type"] = actual_type
        tables, cols, unresolved, notes = extract_from_ast(tree)
        result["_tables"] = tables
        result["_columns"] = cols
        result["_unresolved"] = unresolved
        problems.extend(notes)
        if had_placeholder:
            problems.append("SQLInspect placeholders were normalized for parsing; dynamic identifiers remain unresolved")
        if any(DYNAMIC_PREFIX in sql for sql in [prepared]):
            problems.append("Contains dynamic table/column identifier placeholder {{na}}")
        if unresolved:
            problems.append(f"{len(unresolved)} column/identifier item(s) require manual resolution")
        result["extraction_status"] = (
            "UNRESOLVED" if not tables and not cols else
            "PARTIAL" if problems or unresolved else "EXTRACTED"
        )
        result["parse_status"] = "; ".join(problems) if problems else "OK"
    except Exception as exc:
        result["extraction_status"] = "PARSE_ERROR"
        result["parse_status"] = f"{type(exc).__name__}: {exc}"
        result["_unresolved"].append({"kind": "PARSE_ERROR", "table_name": "",
            "column_name": "", "reason": result["parse_status"]})
        # Conservative fallback: retain recognizable physical table names only.
        for match in re.finditer(r"\b(?:FROM|JOIN|UPDATE|INTO|TABLE)\s+([A-Za-z][\w$#.]*)", sql, re.I):
            candidate = match.group(1)
            if "{{" not in candidate:
                result["_tables"].add(candidate)
    result["tables_detected"] = ";".join(sorted(result["_tables"], key=str.lower))
    result["columns_detected"] = ";".join(
        f"{t}.{c}" for (t, c) in sorted(result["_columns"], key=lambda x: (x[0].lower(), x[1].lower()))
    )
    return result, []


def iter_queries(xml_path: Path):
    """Streaming XML reader; clears each Query element after processing."""
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag != "Query":
            continue
        call = get_callstack(elem)
        yield {
            "query_id": elem.get("id", ""),
            "sql_text": child_text(elem, "Value"),
            "file_path": child_text(elem, "ExecFile"),
            "line": child_text(elem, "ExecLine"),
            "class_name": child_text(elem, "ExecClass"),
            "package_name": child_text(elem, "ExecPackage"),
            "method_name": call["method_name"],
            "method_line": call["method_line"],
            "call_line": call["call_line"],
            "jdbc_execution": child_text(elem, "ExecString"),
        }
        elem.clear()


def write_outputs(records: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    query_rows = []
    table_queries: dict[str, set[str]] = defaultdict(set)
    table_files: dict[str, set[str]] = defaultdict(set)
    column_queries: dict[tuple[str, str], set[str]] = defaultdict(set)
    column_files: dict[tuple[str, str], set[str]] = defaultdict(set)
    column_types: dict[tuple[str, str], set[str]] = defaultdict(set)
    column_contexts: dict[tuple[str, str], set[str]] = defaultdict(set)
    unresolved_rows = []

    for r in records:
        qid, fpath = str(r["query_id"]), str(r["file_path"])
        for table in r["_tables"]:
            table_queries[table].add(qid)
            if fpath: table_files[table].add(fpath)
        for key, contexts in r["_columns"].items():
            table, column = key
            column_queries[key].add(qid)
            if fpath: column_files[key].add(fpath)
            column_types[key].add(r["query_type"])
            column_contexts[key].update(contexts)
        for u in r["_unresolved"]:
            unresolved_rows.append({
                "query_id": qid, "sql_text": r["sql_text"], "file_path": fpath,
                "line": r["line"], **u,
            })
        query_rows.append({k: r.get(k, "") for k in [
            "query_id", "sql_text", "query_type", "extraction_status", "file_path",
            "line", "class_name", "package_name", "method_name", "method_line",
            "call_line", "jdbc_execution", "tables_detected", "columns_detected", "parse_status"
        ]})

    pd.DataFrame(query_rows, columns=[
        "query_id", "sql_text", "query_type", "extraction_status", "file_path", "line",
        "class_name", "package_name", "method_name", "method_line", "call_line",
        "jdbc_execution", "tables_detected", "columns_detected", "parse_status"
    ]).to_csv(output_dir / "sqlinspect_queries.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "table_name": t, "query_count": len(table_queries[t]),
        "source_file_count": len(table_files[t]),
        "query_ids": ";".join(sorted(table_queries[t], key=lambda x: int(x) if x.isdigit() else x))
    } for t in sorted(table_queries, key=str.lower)],
        columns=["table_name", "query_count", "source_file_count", "query_ids"]
    ).to_csv(output_dir / "sqlinspect_tables.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "table_name": t, "column_name": c, "query_count": len(column_queries[(t,c)]),
        "source_file_count": len(column_files[(t,c)]),
        "query_types": ";".join(sorted(column_types[(t,c)])),
        "usage_contexts": ";".join(sorted(column_contexts[(t,c)])),
        "query_ids": ";".join(sorted(column_queries[(t,c)], key=lambda x: int(x) if x.isdigit() else x))
    } for t, c in sorted(column_queries, key=lambda x: (x[0].lower(), x[1].lower()))],
        columns=["table_name", "column_name", "query_count", "source_file_count",
                 "query_types", "usage_contexts", "query_ids"]
    ).to_csv(output_dir / "sqlinspect_columns.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(unresolved_rows, columns=[
        "query_id", "sql_text", "file_path", "line", "kind", "table_name",
        "column_name", "reason"
    ]).to_csv(output_dir / "sqlinspect_unresolved.csv", index=False, encoding="utf-8-sig")


def run_self_tests() -> None:
    samples = [
        ("SELECT", "SELECT name FROM AD_Client WHERE AD_Client_ID = {{na}}"),
        ("SELECT", "SELECT w.Name FROM M_Warehouse w JOIN M_Locator l ON w.M_Warehouse_ID=l.M_Warehouse_ID"),
        ("SELECT", "SELECT c.name FROM C_BPartner c WHERE c.C_BPartner_ID IN (SELECT o.C_BPartner_ID FROM C_Order o WHERE o.DocStatus='CO')"),
        ("INSERT", "INSERT INTO AD_Client (Name, Value) VALUES ('Test', 'T')"),
        ("UPDATE", "UPDATE AD_Client SET Name='X' WHERE AD_Client_ID=1"),
        ("DELETE", "DELETE FROM AD_Client WHERE AD_Client_ID=1"),
    ]
    for expected, sql in samples:
        item = {"query_id": "TEST", "sql_text": sql, "file_path": "", "line": "",
                "class_name": "", "package_name": "", "method_name": "",
                "method_line": "", "call_line": "", "jdbc_execution": ""}
        row, _ = analyze_one(item)
        assert row["query_type"] == expected, (expected, row["query_type"], sql)
        assert row["extraction_status"] != "PARSE_ERROR", (sql, row["parse_status"])
    # The unqualified column must remain ambiguous in a multi-table query.
    item["sql_text"] = "SELECT Name FROM AD_Client c JOIN AD_Org o ON c.AD_Client_ID=o.AD_Client_ID"
    row, _ = analyze_one(item)
    assert any(x["kind"] == "AMBIGUOUS_COLUMN" for x in row["_unresolved"])
    print("Self-tests passed: SELECT, JOIN, subquery, INSERT, UPDATE, DELETE, ambiguity.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse SQLInspect XML into LSS-oriented CSV files.")
    parser.add_argument("xml", nargs="?", help="Path to SQLInspect XML file")
    parser.add_argument("-o", "--output-dir", default="sqlinspect_output", help="Output directory")
    parser.add_argument("--dialect", default=None, help="Optional SQLGlot dialect (e.g. oracle, postgres)")
    parser.add_argument("--self-test", action="store_true", help="Run built-in representative tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
        return 0
    if not args.xml:
        parser.error("the XML path is required unless --self-test is used")
    xml_path = Path(args.xml)
    if not xml_path.is_file():
        parser.error(f"XML file not found: {xml_path}")
    records = []
    try:
        for item in iter_queries(xml_path):
            row, _ = analyze_one(item, dialect=args.dialect)
            records.append(row)
    except ET.ParseError as exc:
        print(f"XML parsing failed: {exc}", file=sys.stderr)
        return 2
    write_outputs(records, Path(args.output_dir))
    counts = pd.Series([r["extraction_status"] for r in records]).value_counts().to_dict()
    print(f"Processed {len(records)} SQLInspect Query elements.")
    print("Statuses:", json.dumps(counts, ensure_ascii=False))
    print(f"CSV files written to: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
