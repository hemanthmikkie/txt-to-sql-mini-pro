"""Deterministic post-generation SQL grounding and safety validator."""

from __future__ import annotations

import re

import sqlparse
from sqlparse import sql as sql_nodes
from sqlparse import tokens as T

from src.models import DatabaseSchema, ValidationReport

_DANGEROUS_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "REPLACE",
    "MERGE",
    "GRANT",
    "REVOKE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "EXEC",
    "EXECUTE",
    "CALL",
}

_NON_COLUMN_KEYWORDS = {
    "SELECT",
    "DISTINCT",
    "ALL",
    "FROM",
    "WHERE",
    "AND",
    "OR",
    "NOT",
    "IN",
    "IS",
    "NULL",
    "TRUE",
    "FALSE",
    "AS",
    "ON",
    "USING",
    "JOIN",
    "INNER",
    "LEFT",
    "RIGHT",
    "FULL",
    "OUTER",
    "CROSS",
    "NATURAL",
    "GROUP",
    "BY",
    "HAVING",
    "ORDER",
    "ASC",
    "DESC",
    "NULLS",
    "FIRST",
    "LAST",
    "LIMIT",
    "OFFSET",
    "FETCH",
    "NEXT",
    "ROWS",
    "ONLY",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "WITH",
    "RECURSIVE",
    "CASE",
    "WHEN",
    "THEN",
    "ELSE",
    "END",
    "CAST",
    "BETWEEN",
    "LIKE",
    "ILIKE",
    "SIMILAR",
    "TO",
    "EXISTS",
    "ANY",
    "SOME",
    "OVER",
    "PARTITION",
    "RANGE",
    "UNBOUNDED",
    "PRECEDING",
    "FOLLOWING",
    "CURRENT",
    "ROW",
    "INTERVAL",
    "EXTRACT",
    "CURRENT_DATE",
    "CURRENT_TIME",
    "CURRENT_TIMESTAMP",
    "LOCALTIME",
    "LOCALTIMESTAMP",
    "FILTER",
    "WITHIN",
    # Common date/time units used in EXTRACT / DATE_PART / INTERVAL
    "YEAR",
    "YEARS",
    "QUARTER",
    "MONTH",
    "MONTHS",
    "WEEK",
    "WEEKS",
    "DAY",
    "DAYS",
    "HOUR",
    "HOURS",
    "MINUTE",
    "MINUTES",
    "SECOND",
    "SECONDS",
    "EPOCH",
    "DOW",
    "DOY",
    # Common SQL cast target type names
    "INT",
    "INTEGER",
    "BIGINT",
    "SMALLINT",
    "NUMERIC",
    "DECIMAL",
    "FLOAT",
    "REAL",
    "DOUBLE",
    "PRECISION",
    "VARCHAR",
    "CHAR",
    "TEXT",
    "BOOLEAN",
    "BOOL",
    "DATE",
    "TIME",
    "TIMESTAMP",
    "TIMESTAMPTZ",
}

_CLAUSE_BOUNDARIES = {
    "FROM",
    "WHERE",
    "GROUP",
    "HAVING",
    "ORDER",
    "LIMIT",
    "OFFSET",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "JOIN",
    "INNER",
    "LEFT",
    "RIGHT",
    "FULL",
    "OUTER",
    "CROSS",
    "ON",
    "USING",
    "SET",
    "VALUES",
    "INTO",
    "WINDOW",
}


def _strip_quotes(name: str) -> str:
    text = name.strip()
    if len(text) >= 2:
        if (text[0] == '"' and text[-1] == '"') or (text[0] == "`" and text[-1] == "`"):
            return text[1:-1]
        if text[0] == "[" and text[-1] == "]":
            return text[1:-1]
    return text


def _extract_cte_names(sql_text: str) -> set[str]:
    """Extract CTE names defined in leading WITH [RECURSIVE] clauses."""
    ctes: set[str] = set()
    # Match WITH cte_name AS ( and subsequent , cte_name AS (
    with_match = re.match(r"^\s*WITH\s+(?:RECURSIVE\s+)?", sql_text, flags=re.IGNORECASE)
    if not with_match:
        return ctes

    for m in re.finditer(r'(?:^|\s|,)\s*("[^"]+"|`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(', sql_text, flags=re.IGNORECASE):
        ctes.add(_strip_quotes(m.group(1)).lower())
    return ctes


def _extract_select_aliases(statement: sql_nodes.Statement) -> set[str]:
    """Collect explicit output aliases from SELECT projections so ORDER BY/HAVING can reference them."""
    aliases: set[str] = set()

    def _walk(token_list: sql_nodes.TokenList) -> None:
        in_select = False
        for token in token_list.tokens:
            if token.is_whitespace or isinstance(token, sql_nodes.Comment):
                continue
            upper = token.value.strip().upper()
            if token.is_keyword and upper == "SELECT":
                in_select = True
                continue
            if in_select and token.is_keyword and upper in _CLAUSE_BOUNDARIES:
                in_select = False
                continue

            if in_select:
                if isinstance(token, sql_nodes.IdentifierList):
                    for ident in token.get_identifiers():
                        if isinstance(ident, sql_nodes.Identifier):
                            alias = ident.get_alias()
                            if alias:
                                aliases.add(_strip_quotes(alias).lower())
                elif isinstance(token, sql_nodes.Identifier):
                    alias = token.get_alias()
                    if alias:
                        aliases.add(_strip_quotes(alias).lower())

            if isinstance(token, sql_nodes.Parenthesis):
                _walk(token)

    _walk(statement)
    return aliases


def _extract_table_references(
    statement: sql_nodes.Statement, cte_names: set[str]
) -> tuple[list[str], dict[str, str]]:
    """
    Extract referenced table names from FROM/JOIN clauses and map aliases -> real table names.
    Returns (referenced_table_names, alias_to_table_map).
    """
    referenced_tables: list[str] = []
    alias_map: dict[str, str] = {}

    def _register_identifier(ident: sql_nodes.Identifier) -> None:
        # Subqueries like (SELECT ...) AS sub have a Parenthesis inside
        if any(isinstance(sub, sql_nodes.Parenthesis) for sub in ident.tokens):
            alias = ident.get_alias()
            if alias:
                alias_map[_strip_quotes(alias).lower()] = "__subquery__"
            return

        real_name = ident.get_real_name()
        if not real_name:
            return
        clean_table = _strip_quotes(real_name)
        lower_table = clean_table.lower()

        if lower_table in cte_names:
            alias = ident.get_alias()
            alias_map[lower_table] = "__cte__"
            if alias:
                alias_map[_strip_quotes(alias).lower()] = "__cte__"
            return

        referenced_tables.append(clean_table)
        alias_map[lower_table] = clean_table
        alias = ident.get_alias()
        if alias:
            alias_map[_strip_quotes(alias).lower()] = clean_table

    def _walk(token_list: sql_nodes.TokenList, in_query: bool = True) -> None:
        expect_table = False
        for token in token_list.tokens:
            if token.is_whitespace or isinstance(token, sql_nodes.Comment):
                continue

            if isinstance(token, sql_nodes.Function):
                # Only recurse into functions if they wrap a subquery (e.g., EXISTS(SELECT ...))
                if re.search(r"\bSELECT\b", token.value, flags=re.IGNORECASE):
                    _walk(token, in_query=True)
                expect_table = False
                continue

            if isinstance(token, sql_nodes.Parenthesis):
                has_subquery = bool(re.search(r"\bSELECT\b", token.value, flags=re.IGNORECASE))
                _walk(token, in_query=has_subquery)
                expect_table = False
                continue

            upper = token.value.strip().upper()
            if in_query and token.is_keyword and (upper == "FROM" or upper.endswith("JOIN")):
                expect_table = True
                continue

            if expect_table:
                if isinstance(token, sql_nodes.IdentifierList):
                    for ident in token.get_identifiers():
                        if isinstance(ident, sql_nodes.Identifier):
                            _register_identifier(ident)
                        elif isinstance(ident, sql_nodes.Parenthesis):
                            has_subquery = bool(re.search(r"\bSELECT\b", ident.value, flags=re.IGNORECASE))
                            _walk(ident, in_query=has_subquery)
                    expect_table = False
                    continue
                if isinstance(token, sql_nodes.Identifier):
                    _register_identifier(token)
                    expect_table = False
                    continue
                if token.is_keyword and upper in _CLAUSE_BOUNDARIES:
                    expect_table = False

            if isinstance(token, sql_nodes.Where):
                _walk(token, in_query=in_query)
                continue

            if isinstance(token, (sql_nodes.Identifier, sql_nodes.IdentifierList, sql_nodes.TokenList)):
                _walk(token, in_query=in_query)

    _walk(statement, in_query=True)
    return referenced_tables, alias_map


def _extract_column_references(statement: sql_nodes.Statement) -> tuple[list[tuple[str, str]], list[str]]:
    """
    Extract (qualifier, column_name) pairs and unqualified column_name references.
    Ignores string/numeric literals, function names, keywords, FROM/JOIN table slots, and AS aliases.
    """
    qualified: list[tuple[str, str]] = []
    unqualified: list[str] = []

    def _handle_identifier(tok: sql_nodes.Identifier) -> None:
        sub_tokens = [s for s in tok.tokens if not s.is_whitespace and not isinstance(s, sql_nodes.Comment)]
        # Dotted qualifier: table.col (without wrapping function calls/parentheses)
        if "." in tok.value and not any(isinstance(s, (sql_nodes.Parenthesis, sql_nodes.Function)) for s in sub_tokens):
            expr_part = tok.value.split()[0] if tok.get_alias() and " AS " not in tok.value.upper() else tok.value
            if " AS " in tok.value.upper():
                expr_part = re.split(r"\s+AS\s+", tok.value, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            parts = [p for p in expr_part.split(".") if p]
            if len(parts) >= 2:
                qual = _strip_quotes(parts[-2])
                col = _strip_quotes(parts[-1])
                qualified.append((qual, col))
                return

        # Identifier wrapping sub-expressions (e.g. SUM(x) AS total, EXTRACT(...), CTE AS (...))
        if any(isinstance(s, (sql_nodes.Function, sql_nodes.Parenthesis, sql_nodes.Operation, sql_nodes.Case)) for s in sub_tokens):
            alias = tok.get_alias()
            for s in sub_tokens:
                if isinstance(s, sql_nodes.Function):
                    # Walk only the function's arguments, never the function name itself
                    for arg in s.tokens:
                        if isinstance(arg, sql_nodes.Parenthesis):
                            _collect_from_expr(arg)
                elif isinstance(s, sql_nodes.TokenList):
                    if alias and _strip_quotes(s.value).lower() == _strip_quotes(alias).lower() and s is sub_tokens[-1]:
                        continue
                    _collect_from_expr(s)
            return

        # Simple single identifier (possibly with alias `col AS my_alias`)
        real_name = tok.get_real_name()
        if real_name:
            clean = _strip_quotes(real_name)
            if clean and clean != "*" and clean.upper() not in _NON_COLUMN_KEYWORDS:
                unqualified.append(clean)

    def _collect_from_expr(node: sql_nodes.TokenList) -> None:
        tokens = [t for t in node.tokens if not t.is_whitespace and not isinstance(t, sql_nodes.Comment)]
        idx = 0
        expect_table = False
        after_as = False

        while idx < len(tokens):
            tok = tokens[idx]
            upper = tok.value.strip().upper()

            if tok.is_keyword and (upper == "FROM" or upper.endswith("JOIN")):
                expect_table = True
                after_as = False
                idx += 1
                continue

            if tok.is_keyword and upper == "AS":
                after_as = True
                idx += 1
                continue

            if expect_table:
                if isinstance(tok, sql_nodes.Parenthesis):
                    _collect_from_expr(tok)
                    expect_table = False
                    idx += 1
                    continue
                if isinstance(tok, (sql_nodes.Identifier, sql_nodes.IdentifierList)):
                    if isinstance(tok, sql_nodes.Identifier):
                        for sub in tok.tokens:
                            if isinstance(sub, sql_nodes.Parenthesis):
                                _collect_from_expr(sub)
                    expect_table = False
                    idx += 1
                    continue
                if tok.is_keyword and upper in _CLAUSE_BOUNDARIES:
                    expect_table = False

            if after_as:
                after_as = False
                idx += 1
                continue

            if isinstance(tok, sql_nodes.Function):
                for sub in tok.tokens:
                    if isinstance(sub, sql_nodes.Parenthesis):
                        _collect_from_expr(sub)
                idx += 1
                continue

            if isinstance(tok, (sql_nodes.Parenthesis, sql_nodes.Where, sql_nodes.Comparison)):
                _collect_from_expr(tok)
                idx += 1
                continue

            if isinstance(tok, sql_nodes.IdentifierList):
                for item in tok.get_identifiers():
                    if isinstance(item, sql_nodes.Identifier):
                        _handle_identifier(item)
                    elif isinstance(item, sql_nodes.TokenList):
                        _collect_from_expr(item)
                idx += 1
                continue

            if isinstance(tok, sql_nodes.Identifier):
                _handle_identifier(tok)
                idx += 1
                continue

            if isinstance(tok, sql_nodes.TokenList):
                _collect_from_expr(tok)
                idx += 1
                continue

            if tok.ttype in (T.Name, T.Name.Placeholder):
                clean = _strip_quotes(tok.value)
                next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else None
                is_func_call = isinstance(next_tok, sql_nodes.Parenthesis)
                if (
                    not is_func_call
                    and clean
                    and clean != "*"
                    and clean.upper() not in _NON_COLUMN_KEYWORDS
                ):
                    unqualified.append(clean)

            idx += 1

    _collect_from_expr(statement)
    return qualified, unqualified


def validate_sql_against_schema(sql_query: str, schema: DatabaseSchema) -> ValidationReport:
    """
    Verify that a SQL query is read-only and references ONLY tables and columns
    explicitly declared in the given DatabaseSchema.
    """
    raw_sql = (sql_query or "").strip()
    if not raw_sql:
        return ValidationReport(
            is_valid=False,
            is_read_only=False,
            errors=["SQL query is empty."],
        )

    parsed_statements = [stmt for stmt in sqlparse.parse(raw_sql) if stmt.value.strip()]
    if len(parsed_statements) != 1:
        return ValidationReport(
            is_valid=False,
            is_read_only=False,
            errors=["Only a single SQL statement is allowed."],
        )

    stmt = parsed_statements[0]
    errors: list[str] = []
    warnings: list[str] = []

    # Check read-only safety across all keyword tokens
    is_read_only = True
    for token in stmt.flatten():
        if token.ttype in T.Keyword and token.value.strip().upper() in _DANGEROUS_KEYWORDS:
            is_read_only = False
            errors.append(f"Disallowed non-read-only SQL keyword detected: {token.value.upper()}")

    first_tok = stmt.token_first(skip_ws=True, skip_cm=True)
    first_word = first_tok.value.strip().upper() if first_tok else ""
    if first_word not in {"SELECT", "WITH"}:
        is_read_only = False
        errors.append("Only read-only SELECT (or WITH ... SELECT) queries are permitted.")

    cte_names = _extract_cte_names(raw_sql)
    select_aliases = _extract_select_aliases(stmt)
    referenced_tables, alias_map = _extract_table_references(stmt, cte_names)

    unknown_tables: list[str] = []
    valid_referenced_tables: list[str] = []
    for tbl in referenced_tables:
        if schema.has_table(tbl):
            canonical = schema.get_table(tbl)
            if canonical and canonical.name not in valid_referenced_tables:
                valid_referenced_tables.append(canonical.name)
        else:
            if tbl not in unknown_tables:
                unknown_tables.append(tbl)

    if unknown_tables:
        errors.append(f"Referenced table(s) not present in schema: {', '.join(unknown_tables)}")

    qualified_cols, unqualified_cols = _extract_column_references(stmt)
    unknown_columns: list[str] = []

    for qual, col in qualified_cols:
        if col == "*":
            continue
        qual_lower = qual.lower()
        target_table = alias_map.get(qual_lower)
        if target_table is None:
            if schema.has_table(qual):
                target_table = schema.get_table(qual).name  # type: ignore[union-attr]
            else:
                if qual not in unknown_tables:
                    unknown_tables.append(qual)
                    errors.append(f"Unknown table or alias qualifier '{qual}' for column '{qual}.{col}'.")
                continue

        if target_table in {"__cte__", "__subquery__"}:
            # Skip strict column check on derived CTE/subquery alias
            continue

        if not schema.has_column(target_table, col):
            ref = f"{target_table}.{col}"
            if ref not in unknown_columns:
                unknown_columns.append(ref)

    for col in unqualified_cols:
        lower_col = col.lower()
        if lower_col in select_aliases or lower_col in cte_names or lower_col in alias_map:
            continue

        if valid_referenced_tables:
            exists_in_referenced = any(schema.has_column(tbl, col) for tbl in valid_referenced_tables)
            if not exists_in_referenced:
                # If a CTE/subquery is used, unqualified column may belong to the derived projection
                if any(v in {"__cte__", "__subquery__"} for v in alias_map.values()):
                    warnings.append(
                        f"Column '{col}' could not be directly matched to base tables (may originate from a CTE/subquery)."
                    )
                elif col not in unknown_columns:
                    unknown_columns.append(col)
        else:
            if not schema.tables_with_column(col) and col not in unknown_columns:
                unknown_columns.append(col)

    if unknown_columns:
        errors.append(f"Referenced column(s) not present in schema: {', '.join(unknown_columns)}")

    return ValidationReport(
        is_valid=len(errors) == 0,
        is_read_only=is_read_only,
        unknown_tables=unknown_tables,
        unknown_columns=unknown_columns,
        warnings=warnings,
        errors=errors,
    )
