"""Parsers for converting explicit DDL, JSON, shorthand, or SQLite schemas into DatabaseSchema."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from src.models import ColumnInfo, DatabaseSchema, TableInfo


class SchemaParseError(ValueError):
    """Raised when the provided schema input cannot be parsed into valid tables/columns."""


_QUOTE_CHARS = '"`[]'
_CONSTRAINT_PREFIXES = (
    "PRIMARY KEY",
    "FOREIGN KEY",
    "UNIQUE",
    "CHECK",
    "CONSTRAINT",
    "INDEX",
    "KEY",
)


def _strip_quotes(identifier: str) -> str:
    """Remove surrounding SQL identifier quotes (` \" [ ])."""
    ident = identifier.strip()
    if len(ident) >= 2:
        if (ident[0] == '"' and ident[-1] == '"') or (ident[0] == "`" and ident[-1] == "`"):
            return ident[1:-1].strip()
        if ident[0] == "[" and ident[-1] == "]":
            return ident[1:-1].strip()
    return ident


def _normalize_table_name(raw_name: str) -> str:
    """Strip schema prefix (e.g. public.orders -> orders) and quotes."""
    parts = [p for p in raw_name.strip().split(".") if p]
    return _strip_quotes(parts[-1]) if parts else _strip_quotes(raw_name)


def _split_top_level_commas(body: str) -> list[str]:
    """Split a comma-separated DDL body while ignoring commas inside parentheses or quotes."""
    items: list[str] = []
    current: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    in_backtick = False
    i = 0

    while i < len(body):
        ch = body[i]
        prev = body[i - 1] if i > 0 else ""

        if ch == "'" and not in_double and not in_backtick and prev != "\\":
            in_single = not in_single
        elif ch == '"' and not in_single and not in_backtick and prev != "\\":
            in_double = not in_double
        elif ch == "`" and not in_single and not in_double:
            in_backtick = not in_backtick
        elif not in_single and not in_double and not in_backtick:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                item = "".join(current).strip()
                if item:
                    items.append(item)
                current = []
                i += 1
                continue

        current.append(ch)
        i += 1

    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def _strip_block_comments(sql: str) -> str:
    """Remove /* ... */ block comments from DDL."""
    return re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)


def _extract_create_table_blocks(ddl: str) -> list[tuple[str, str]]:
    """Extract (table_name, inner_body) pairs from CREATE TABLE statements."""
    cleaned = _strip_block_comments(ddl)
    pattern = re.compile(
        r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([^\s(]+)\s*\(",
        flags=re.IGNORECASE,
    )
    blocks: list[tuple[str, str]] = []
    pos = 0
    while True:
        match = pattern.search(cleaned, pos)
        if not match:
            break
        raw_table = match.group(1)
        start = match.end()
        depth = 1
        in_single = False
        in_double = False
        in_backtick = False
        i = start
        while i < len(cleaned) and depth > 0:
            ch = cleaned[i]
            prev = cleaned[i - 1] if i > 0 else ""
            if ch == "'" and not in_double and not in_backtick and prev != "\\":
                in_single = not in_single
            elif ch == '"' and not in_single and not in_backtick and prev != "\\":
                in_double = not in_double
            elif ch == "`" and not in_single and not in_double:
                in_backtick = not in_backtick
            elif not in_single and not in_double and not in_backtick:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            i += 1

        if depth != 0:
            raise SchemaParseError(f"Unbalanced parentheses in CREATE TABLE for '{raw_table}'.")
        inner = cleaned[start : i - 1]
        blocks.append((_normalize_table_name(raw_table), inner))
        pos = i
    return blocks


def _extract_data_type(rest: str) -> tuple[str, str]:
    """Extract SQL column data type (handling parenthesized precision/scale) and trailing clauses."""
    s = rest.strip()
    if not s:
        return "UNKNOWN", ""

    # Match leading type token(s) plus optional (...) and optional multi-word modifiers like DOUBLE PRECISION
    m = re.match(
        r"^([A-Za-z_][A-Za-z0-9_]*(?:\s+(?:PRECISION|VARYING|ZONE|WITH|WITHOUT|TIME))*)"
        r"(?:\s*(\([^)]*\)))?(.*)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return "UNKNOWN", s

    base_type = re.sub(r"\s+", " ", m.group(1)).upper()
    params = m.group(2) or ""
    remainder = m.group(3).strip()

    # Handle TIMESTAMP WITH/WITHOUT TIME ZONE cleanly
    tz_match = re.match(r"^((?:WITH|WITHOUT)\s+TIME\s+ZONE)\b(.*)$", remainder, flags=re.IGNORECASE | re.DOTALL)
    if tz_match:
        base_type = f"{base_type} {re.sub(r'\s+', ' ', tz_match.group(1)).upper()}"
        remainder = tz_match.group(2).strip()

    return f"{base_type}{params}", remainder


def _parse_ddl_block(table_name: str, inner: str) -> TableInfo:
    """Parse a single CREATE TABLE (...) body into TableInfo."""
    # Preserve trailing `-- comment` attached to a column line even when it appears after a comma
    normalized_lines: list[str] = []
    for line in inner.splitlines():
        if "--" in line:
            code_part, comment_part = line.split("--", 1)
            doc = comment_part.strip()
            if doc:
                stripped_code = code_part.rstrip()
                if stripped_code.endswith(","):
                    normalized_lines.append(f"{stripped_code[:-1]} \x00DOC:{doc}\x00,")
                else:
                    normalized_lines.append(f"{code_part} \x00DOC:{doc}\x00")
            else:
                normalized_lines.append(code_part)
        else:
            normalized_lines.append(line)
    joined = "\n".join(normalized_lines)

    raw_items = _split_top_level_commas(joined)
    columns: list[ColumnInfo] = []
    table_pks: set[str] = set()
    table_fks: dict[str, str] = {}

    for raw_item in raw_items:
        comment: str | None = None
        doc_matches = re.findall(r"\x00DOC:(.*?)\x00", raw_item)
        if doc_matches:
            comment = " ".join(m.strip() for m in doc_matches if m.strip()) or None
        clean_raw = re.sub(r"\x00DOC:.*?\x00", "", raw_item)
        item = " ".join(part.strip() for part in clean_raw.splitlines() if part.strip()).strip()
        if not item:
            continue

        upper_item = item.upper()

        # Table-level PRIMARY KEY (col1, col2)
        pk_match = re.match(
            r"^(?:CONSTRAINT\s+\S+\s+)?PRIMARY\s+KEY\s*\(([^)]+)\)",
            item,
            flags=re.IGNORECASE,
        )
        if pk_match:
            for col in pk_match.group(1).split(","):
                table_pks.add(_strip_quotes(col).lower())
            continue

        # Table-level FOREIGN KEY (col) REFERENCES target_table(target_col)
        fk_match = re.match(
            r"^(?:CONSTRAINT\s+\S+\s+)?FOREIGN\s+KEY\s*\(([^)]+)\)\s+REFERENCES\s+([^\s(]+)\s*\(([^)]+)\)",
            item,
            flags=re.IGNORECASE,
        )
        if fk_match:
            src_col = _strip_quotes(fk_match.group(1).split(",")[0]).lower()
            ref_tbl = _normalize_table_name(fk_match.group(2))
            ref_col = _strip_quotes(fk_match.group(3).split(",")[0])
            table_fks[src_col] = f"{ref_tbl}.{ref_col}"
            continue

        if any(upper_item.startswith(prefix) for prefix in _CONSTRAINT_PREFIXES):
            continue

        # Column definition: <col_name> <data_type> [constraints...]
        col_match = re.match(r'^("[^"]+"|`[^`]+`|\[[^\]]+\]|[^\s(]+)\s*(.*)$', item, flags=re.DOTALL)
        if not col_match:
            continue

        col_name = _strip_quotes(col_match.group(1))
        rest = col_match.group(2).strip()
        data_type, constraints_str = _extract_data_type(rest)
        upper_constraints = constraints_str.upper()

        is_pk = "PRIMARY KEY" in upper_constraints
        nullable = "NOT NULL" not in upper_constraints and not is_pk
        inline_ref_match = re.search(
            r"\bREFERENCES\s+([^\s(]+)\s*\(([^)]+)\)",
            constraints_str,
            flags=re.IGNORECASE,
        )
        ref_str = (
            f"{_normalize_table_name(inline_ref_match.group(1))}.{_strip_quotes(inline_ref_match.group(2))}"
            if inline_ref_match
            else None
        )

        columns.append(
            ColumnInfo(
                name=col_name,
                data_type=data_type,
                nullable=nullable,
                is_primary_key=is_pk,
                references=ref_str,
                description=comment,
            )
        )

    for col in columns:
        key = col.name.lower()
        if key in table_pks:
            col.is_primary_key = True
            col.nullable = False
        if key in table_fks and not col.references:
            col.references = table_fks[key]

    if not columns:
        raise SchemaParseError(f"Table '{table_name}' does not define any columns.")

    return TableInfo(name=table_name, columns=columns)


def _parse_json_schema(data: Any, dialect: str) -> DatabaseSchema:
    """Parse JSON object representations of a database schema."""
    tables: list[TableInfo] = []

    if isinstance(data, dict) and "tables" in data and isinstance(data["tables"], list):
        for raw_tbl in data["tables"]:
            if not isinstance(raw_tbl, dict) or "name" not in raw_tbl:
                raise SchemaParseError("Each entry in 'tables' must be an object with a 'name' field.")
            raw_cols = raw_tbl.get("columns", [])
            cols: list[ColumnInfo] = []
            for raw_col in raw_cols:
                if isinstance(raw_col, str):
                    cols.append(ColumnInfo(name=raw_col.strip()))
                elif isinstance(raw_col, dict) and "name" in raw_col:
                    cols.append(
                        ColumnInfo(
                            name=str(raw_col["name"]).strip(),
                            data_type=str(raw_col.get("type") or raw_col.get("data_type") or "UNKNOWN"),
                            nullable=bool(raw_col.get("nullable", True)),
                            is_primary_key=bool(raw_col.get("primary_key", raw_col.get("is_primary_key", False))),
                            references=raw_col.get("references"),
                            description=raw_col.get("description"),
                        )
                    )
                else:
                    raise SchemaParseError(f"Invalid column specification in table '{raw_tbl['name']}'.")
            tables.append(
                TableInfo(
                    name=str(raw_tbl["name"]).strip(),
                    columns=cols,
                    description=raw_tbl.get("description"),
                )
            )
    elif isinstance(data, dict):
        # Support {"users": {"id": "INT", "email": "TEXT"}} or {"users": ["id", "email"]}
        for tbl_name, raw_cols in data.items():
            cols = []
            if isinstance(raw_cols, dict):
                for col_name, col_type in raw_cols.items():
                    cols.append(ColumnInfo(name=str(col_name).strip(), data_type=str(col_type)))
            elif isinstance(raw_cols, list):
                for entry in raw_cols:
                    if isinstance(entry, str):
                        cols.append(ColumnInfo(name=entry.strip()))
                    elif isinstance(entry, dict) and "name" in entry:
                        cols.append(
                            ColumnInfo(
                                name=str(entry["name"]).strip(),
                                data_type=str(entry.get("type") or entry.get("data_type") or "UNKNOWN"),
                                is_primary_key=bool(entry.get("primary_key", False)),
                                references=entry.get("references"),
                            )
                        )
            else:
                raise SchemaParseError(f"Unsupported column format for table '{tbl_name}'.")
            tables.append(TableInfo(name=str(tbl_name).strip(), columns=cols))
    else:
        raise SchemaParseError("JSON schema must be an object.")

    if not tables or any(not tbl.columns for tbl in tables):
        raise SchemaParseError("Parsed JSON schema must contain at least one table with columns.")

    return DatabaseSchema(tables=tables, dialect=dialect)


def _parse_shorthand_schema(text: str, dialect: str) -> DatabaseSchema:
    """Parse compact notation such as 'Table users(id, name, age, city)' or 'orders(order_id INT PK, total DECIMAL)'."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        # Stop if a combined prompt includes a QUESTION: section after DATABASE CONTEXT:
        if re.match(r"^\s*QUESTION\s*:", line, flags=re.IGNORECASE):
            break
        # Strip -- comments and optional 'DATABASE CONTEXT:' header
        code_part = line.split("--", 1)[0].strip()
        if not code_part or re.match(r"^DATABASE\s+CONTEXT\s*:?$", code_part, flags=re.IGNORECASE):
            continue
        code_part = re.sub(r"^DATABASE\s+CONTEXT\s*:\s*", "", code_part, flags=re.IGNORECASE)
        code_part = re.sub(r"^Table\s+", "", code_part, flags=re.IGNORECASE)
        cleaned_lines.append(code_part)

    normalized_text = "\n".join(cleaned_lines)
    pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]+)\)")
    tables: list[TableInfo] = []
    for match in pattern.finditer(normalized_text):
        tbl_name = match.group(1).strip()
        raw_cols = _split_top_level_commas(match.group(2))
        cols: list[ColumnInfo] = []
        for raw_col in raw_cols:
            parts = raw_col.strip().split()
            if not parts:
                continue
            col_name = _strip_quotes(parts[0])
            rest_tokens = [p.upper() for p in parts[1:]]
            is_pk = "PK" in rest_tokens or ("PRIMARY" in rest_tokens and "KEY" in rest_tokens)
            type_tokens = [p for p in parts[1:] if p.upper() not in {"PK", "PRIMARY", "KEY", "NN"}]
            data_type = " ".join(type_tokens) if type_tokens else "UNKNOWN"
            cols.append(ColumnInfo(name=col_name, data_type=data_type, is_primary_key=is_pk, nullable=not is_pk))
        if cols:
            tables.append(TableInfo(name=tbl_name, columns=cols))

    if not tables:
        raise SchemaParseError(
            "Could not parse schema. Provide SQL DDL (CREATE TABLE ...), JSON schema, or Table name(col1, col2)."
        )
    return DatabaseSchema(tables=tables, dialect=dialect)


def parse_schema(raw_schema: str, dialect: str = "PostgreSQL") -> DatabaseSchema:
    """Parse raw schema text (SQL DDL, JSON, or shorthand) into a DatabaseSchema."""
    text = (raw_schema or "").strip()
    if not text:
        raise SchemaParseError("Schema input is empty. Please provide an explicit database schema.")

    if text.startswith("{"):
        try:
            parsed_json = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaParseError(f"Invalid JSON schema: {exc}") from exc
        return _parse_json_schema(parsed_json, dialect=dialect)

    ddl_blocks = _extract_create_table_blocks(text)
    if ddl_blocks:
        tables = [_parse_ddl_block(tbl_name, inner) for tbl_name, inner in ddl_blocks]
        return DatabaseSchema(tables=tables, dialect=dialect)

    return _parse_shorthand_schema(text, dialect=dialect)


def load_schema_from_sqlite(db_path: str | Path, dialect: str = "SQLite") -> DatabaseSchema:
    """Inspect a SQLite database file and extract its exact tables, columns, and foreign keys."""
    path = Path(db_path)
    if not path.exists():
        raise SchemaParseError(f"SQLite file not found: {path}")

    with sqlite3.connect(str(path)) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        table_names = [row[0] for row in cur.fetchall()]
        if not table_names:
            raise SchemaParseError(f"No user tables found in SQLite database '{path}'.")

        tables: list[TableInfo] = []
        for tbl_name in table_names:
            safe_name = tbl_name.replace('"', '""')
            cur.execute(f'PRAGMA foreign_key_list("{safe_name}")')
            fk_map = {row[3]: f"{row[2]}.{row[4]}" for row in cur.fetchall()}

            cur.execute(f'PRAGMA table_info("{safe_name}")')
            cols = [
                ColumnInfo(
                    name=row[1],
                    data_type=row[2] or "UNKNOWN",
                    nullable=not bool(row[3]),
                    is_primary_key=bool(row[5]),
                    references=fk_map.get(row[1]),
                )
                for row in cur.fetchall()
            ]
            tables.append(TableInfo(name=tbl_name, columns=cols))

    return DatabaseSchema(tables=tables, dialect=dialect)
