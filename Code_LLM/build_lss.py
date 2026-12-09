"""
Construit un inventaire des tables/colonnes utilisées à partir de extracted_queries5.csv.
Installation : python3 -m pip install pandas sqlglot
Exécution : python3 build_lss.py extracted_queries5.csv
Sorties :
  - tables_used.csv
  - columns_used.csv
  - unresolved_columns.csv
  - query_analysis.csv
Analyse SQL Oracle (SQLGlot). Les requêtes dynamiques/partielles restent à vérifier.
"""
import sys
import re
from collections import defaultdict
import pandas as pd
import sqlglot
from sqlglot import exp

if len(sys.argv) < 2:
    raise SystemExit("Usage: python3 build_lss.py extracted_queries5.csv")

input_file = sys.argv[1]
df = pd.read_csv(input_file).fillna("")

table_rows = defaultdict(lambda: {"queries": set(), "files": set()})
column_rows = defaultdict(lambda: {"queries": set(), "files": set(), "types": set()})
unresolved = []
query_rows = []

def norm(s):
    return str(s).strip().strip('"').upper()

for idx, row in df.iterrows():
    sql = str(row.get("sql_text", "")).strip()
    status = str(row.get("extraction_status", ""))
    qtype = str(row.get("query_type", ""))
    file_path = str(row.get("file_path", ""))
    line = row.get("line", "")
    qid = idx + 1

    # Les placeholders de génération Java empêchent parfois un vrai parsing SQL.
    # On les conserve dans l'analyse mais on ne prétend pas les interpréter.
    if not sql or status in ("UNRESOLVED", "PARTIAL") or "{" in sql:
        query_rows.append({
            "query_id": qid, "file_path": file_path, "line": line,
            "query_type": qtype, "status": status,
            "parse_status": "DYNAMIC_OR_PARTIAL", "tables": "", "columns": ""
        })
        continue

    try:
        trees = sqlglot.parse(sql, read="oracle")
        trees = [t for t in trees if t is not None]
        if not trees:
            raise ValueError("SQL vide après parsing")
    except Exception as exc:
        query_rows.append({
            "query_id": qid, "file_path": file_path, "line": line,
            "query_type": qtype, "status": status,
            "parse_status": "PARSE_ERROR: " + str(exc)[:180],
            "tables": "", "columns": ""
        })
        continue

    for tree in trees:
        # Alias -> nom réel de table, y compris les tables dans les sous-requêtes.
        alias_to_table = {}
        tables_in_tree = []
        for t in tree.find_all(exp.Table):
            table_name = norm(t.name)
            if not table_name:
                continue
            tables_in_tree.append(table_name)
            alias_to_table[norm(t.alias or t.name)] = table_name
            alias_to_table[table_name] = table_name

        unique_tables = sorted(set(tables_in_tree))
        for t in unique_tables:
            table_rows[t]["queries"].add(qid)
            table_rows[t]["files"].add(file_path)

        query_cols = set()
        for c in tree.find_all(exp.Column):
            col = norm(c.name)
            qualifier = norm(c.table) if c.table else ""
            if not col or col == "*":
                continue

            # Référence qualifiée : alias.colonne ou table.colonne.
            if qualifier and qualifier in alias_to_table:
                table = alias_to_table[qualifier]
                column_rows[(table, col)]["queries"].add(qid)
                column_rows[(table, col)]["files"].add(file_path)
                column_rows[(table, col)]["types"].add(qtype)
                query_cols.add(table + "." + col)
            elif not qualifier and len(unique_tables) == 1:
                # Colonne non qualifiée dans une requête mono-table : attribution raisonnable.
                table = unique_tables[0]
                column_rows[(table, col)]["queries"].add(qid)
                column_rows[(table, col)]["files"].add(file_path)
                column_rows[(table, col)]["types"].add(qtype)
                query_cols.add(table + "." + col)
            elif not qualifier:
                # Ne pas attribuer arbitrairement une colonne non qualifiée à une table.
                unresolved.append({
                    "query_id": qid, "file_path": file_path, "line": line,
                    "query_type": qtype, "column": col,
                    "candidate_tables": ";".join(unique_tables),
                    "reason": "Colonne non qualifiée dans une requête multi-table"
                })

        query_rows.append({
            "query_id": qid, "file_path": file_path, "line": line,
            "query_type": qtype, "status": status,
            "parse_status": "PARSED",
            "tables": ";".join(unique_tables),
            "columns": ";".join(sorted(query_cols))
        })

tables_out = []
for table, data in sorted(table_rows.items()):
    tables_out.append({
        "table": table,
        "query_count": len(data["queries"]),
        "source_file_count": len(data["files"]),
        "query_ids": ";".join(map(str, sorted(data["queries"])))
    })

columns_out = []
for (table, col), data in sorted(column_rows.items()):
    columns_out.append({
        "table": table, "column": col,
        "query_count": len(data["queries"]),
        "source_file_count": len(data["files"]),
        "query_types": ";".join(sorted(data["types"])),
        "query_ids": ";".join(map(str, sorted(data["queries"])))
    })

pd.DataFrame(tables_out).to_csv("tables_used.csv", index=False)
pd.DataFrame(columns_out).to_csv("columns_used.csv", index=False)
pd.DataFrame(unresolved).to_csv("unresolved_columns.csv", index=False)
pd.DataFrame(query_rows).to_csv("query_analysis.csv", index=False)

print("Analyse terminée.")
print("Tables repérées :", len(tables_out))
print("Couples table/colonne repérés :", len(columns_out))
print("Colonnes non qualifiées à vérifier :", len(unresolved))
print("Requêtes :", len(df))
print("IMPORTANT : les requêtes dynamiques, PARTIAL/UNRESOLVED et les erreurs de parsing doivent être revues.")
