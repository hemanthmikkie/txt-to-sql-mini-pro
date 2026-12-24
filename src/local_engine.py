"""Offline deterministic schema-grounded SQL engine (no external API or billing required)."""

from __future__ import annotations

import re
from collections import deque
from typing import Optional

from src.models import ColumnInfo, DatabaseSchema, LLMOutputSchema, TableInfo

_STOPWORDS = {
    "a", "an", "the", "all", "show", "list", "get", "find", "retrieve", "give", "me",
    "display", "fetch", "select", "what", "which", "who", "whose", "where", "when",
    "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does",
    "with", "without", "from", "to", "of", "in", "on", "at", "for", "by", "per",
    "each", "every", "and", "or", "not", "no", "how", "many", "much", "number",
    "count", "total", "sum", "average", "avg", "minimum", "min", "maximum", "max",
    "highest", "lowest", "top", "bottom", "first", "more", "less", "greater", "than",
    "over", "under", "above", "below", "older", "younger", "after", "before", "since",
    "between", "equals", "equal", "records", "rows", "data", "information", "details",
    "report", "please", "want", "need", "only", "most", "least", "grouped", "group",
    "sort", "sorted", "order", "ordered", "descending", "ascending", "placed", "made",
    "never", "ever", "any", "exist", "their", "them", "they", "it", "its", "that", "this",
}

_AMBIGUOUS_TEMPORAL = re.compile(
    r"\b(recent|recently|lately|newest|latest|current|currently)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_TIMEFRAME = re.compile(
    r"\b(last\s+\d+|past\s+\d+|since\s+\d{4}|after\s+\d{4}|before\s+\d{4}|in\s+\d{4}|today|yesterday)\b",
    flags=re.IGNORECASE,
)
_VAGUE_METRIC = re.compile(r"\b(best|worst|good|bad|popular|top\s+performing)\b", flags=re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _singular(word: str) -> str:
    w = word.lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def _match_table(token: str, schema: DatabaseSchema) -> Optional[TableInfo]:
    t_norm = _norm(token)
    t_sing = _singular(t_norm)
    for tbl in schema.tables:
        n = _norm(tbl.name)
        if n == t_norm or _singular(n) == t_sing:
            return tbl
    return None


def _match_column(
    phrase: str, schema: DatabaseSchema, preferred_tables: list[TableInfo]
) -> Optional[tuple[TableInfo, ColumnInfo]]:
    p_norm = _norm(phrase)
    if not p_norm or p_norm in _STOPWORDS:
        return None
    p_sing = _singular(p_norm)
    search_order = preferred_tables + [t for t in schema.tables if t not in preferred_tables]
    for tbl in search_order:
        for col in tbl.columns:
            c_norm = _norm(col.name)
            if c_norm == p_norm or _singular(c_norm) == p_sing:
                return tbl, col
            if c_norm.endswith(f"_{p_norm}") or c_norm.startswith(f"{p_norm}_"):
                return tbl, col
    return None


def _schema_vocabulary(schema: DatabaseSchema) -> set[str]:
    vocab: set[str] = set()
    for tbl in schema.tables:
        t_norm = _norm(tbl.name)
        vocab.add(t_norm)
        vocab.add(_singular(t_norm))
        for part in t_norm.split("_"):
            if part:
                vocab.add(part)
                vocab.add(_singular(part))
        for col in tbl.columns:
            c_norm = _norm(col.name)
            vocab.add(c_norm)
            vocab.add(_singular(c_norm))
            for part in c_norm.split("_"):
                if part:
                    vocab.add(part)
                    vocab.add(_singular(part))
    return vocab


def _find_join_path(
    schema: DatabaseSchema, table_names: list[str]
) -> Optional[list[tuple[str, str, str, str]]]:
    """Find explicit FK / REFERENCES join edges connecting all requested tables."""
    if len(table_names) <= 1:
        return []

    edges: dict[str, list[tuple[str, str, str]]] = {t.name: [] for t in schema.tables}
    for tbl in schema.tables:
        for col in tbl.columns:
            if col.references and "." in col.references:
                ref_tbl, ref_col = col.references.split(".", 1)
                target = schema.get_table(ref_tbl)
                if target:
                    edges[tbl.name].append((target.name, col.name, ref_col))
                    edges[target.name].append((tbl.name, ref_col, col.name))

    connected = {table_names[0]}
    join_steps: list[tuple[str, str, str, str]] = []

    for target_name in table_names[1:]:
        if target_name in connected:
            continue
        queue: deque[tuple[str, list[tuple[str, str, str, str]]]] = deque((c, []) for c in connected)
        visited = set(connected)
        found_path: Optional[list[tuple[str, str, str, str]]] = None

        while queue:
            curr, path = queue.popleft()
            if curr == target_name:
                found_path = path
                break
            for nxt, src_col, dst_col in edges.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + [(curr, src_col, nxt, dst_col)]))

        if found_path is None:
            return None
        for step in found_path:
            if step[2] not in connected:
                join_steps.append(step)
                connected.add(step[2])

    return join_steps


def _is_numeric_col(col: ColumnInfo) -> bool:
    dt = col.data_type.upper()
    if any(k in dt for k in ("INT", "DEC", "NUM", "FLOAT", "DOUBLE", "REAL")):
        return True
    name = col.name.lower()
    return any(
        k in name
        for k in ("age", "price", "amount", "total", "salary", "cost", "qty", "quantity", "score", "marks", "count", "balance", "year", "stock", "fee", "rate")
    )


def generate_local_grounded_sql(user_request: str, schema: DatabaseSchema) -> LLMOutputSchema:
    """
    Deterministically analyze any user-provided DatabaseSchema + request.
    Produces grounded SQL when unambiguous and fully supported; otherwise safely marks unclear parts.
    """
    q = user_request.strip()
    q_lower = q.lower()

    # 1. Ambiguous temporal/subjective conditions (e.g. "show recent users")
    temporal_match = _AMBIGUOUS_TEMPORAL.search(q)
    if temporal_match and not _EXPLICIT_TIMEFRAME.search(q):
        word = temporal_match.group(1)
        has_date_col = any(
            any(k in col.name.lower() or k in col.data_type.lower() for k in ("date", "time", "created", "updated"))
            for tbl in schema.tables
            for col in tbl.columns
        )
        reason = (
            f"The condition '{word}' is undefined (no explicit timeframe such as 'last 7 days' was provided)"
            + ("" if has_date_col else " and the provided schema has no date/timestamp column")
            + "."
        )
        return LLMOutputSchema(
            status="ambiguous_request",
            intent_summary=f"Retrieve {word} records matching the user's request.",
            sql_query="",
            explanation=reason,
            tables_used=[],
            conditions_applied=[f"UNCLEAR: '{word}' condition is undefined"],
            referenced_columns=[],
            missing_details=[reason],
            assumptions_avoided=[f"Did not assume a date range or timestamp column for '{word}'."],
        )

    vague_match = _VAGUE_METRIC.search(q)
    if vague_match and not re.search(r"\bby\s+[a-z_]+", q_lower):
        word = vague_match.group(1)
        return LLMOutputSchema(
            status="ambiguous_request",
            intent_summary=f"Identify '{word}' records from the database.",
            sql_query="",
            explanation=f"The criterion '{word}' is ambiguous because no ranking column or metric was specified.",
            tables_used=[],
            conditions_applied=[f"UNCLEAR: '{word}' metric is undefined"],
            referenced_columns=[],
            missing_details=[f"Specify which column/metric defines '{word}'."],
            assumptions_avoided=[f"Did not guess how to rank '{word}'."],
        )

    # 2. Identify explicitly referenced tables
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", q_lower)
    mentioned_tables: list[TableInfo] = []
    for tok in tokens:
        tbl = _match_table(tok, schema)
        if tbl and tbl not in mentioned_tables:
            mentioned_tables.append(tbl)

    vocab = _schema_vocabulary(schema)
    conditions: list[str] = []
    condition_cols: list[tuple[TableInfo, ColumnInfo]] = []
    missing_items: list[str] = []
    literal_words: set[str] = set()

    # 3a. Age comparisons ("older than 25", "younger than 30")
    age_cmp = re.search(r"\b(older|younger)\s+than\s+(\d+(?:\.\d+)?)\b", q_lower)
    if age_cmp:
        op = ">" if age_cmp.group(1) == "older" else "<"
        val = age_cmp.group(2)
        age_match = _match_column("age", schema, mentioned_tables)
        if age_match:
            tbl, col = age_match
            conditions.append(f"{col.name} {op} {val}")
            condition_cols.append((tbl, col))
            if tbl not in mentioned_tables:
                mentioned_tables.append(tbl)
        else:
            missing_items.append("column 'age' (required for 'older/younger than' filter)")

    # 3b. General numeric comparisons ("salary >= 50000", "marks above 80", "stock under 10", "price over 100")
    cmp_pattern = re.compile(
        r"\b([a-z_][a-z0-9_]*)?\s*(?:is|are)?\s*"
        r"(>=|<=|!=|>|<|=|greater\s+than|more\s+than|over|above|at\s+least|less\s+than|under|below|at\s+most|equals?)"
        r"\s*\$?(\d+(?:\.\d+)?)\b",
        flags=re.IGNORECASE,
    )
    for m in cmp_pattern.finditer(q_lower):
        if age_cmp and m.start() >= age_cmp.start() and m.end() <= age_cmp.end():
            continue
        hint_col = (m.group(1) or "").strip()
        op_raw = m.group(2).strip().lower()
        val = m.group(3)

        if op_raw in {">", "<", ">=", "<=", "=", "!="}:
            op = op_raw
        elif "at least" in op_raw:
            op = ">="
        elif "at most" in op_raw:
            op = "<="
        elif any(k in op_raw for k in ("less than", "under", "below")):
            op = "<"
        elif "equal" in op_raw:
            op = "="
        else:
            op = ">"

        matched_num = _match_column(hint_col, schema, mentioned_tables)
        if not matched_num and hint_col and hint_col not in _STOPWORDS:
            missing_items.append(f"column '{hint_col}'")
            continue

        if not matched_num:
            # Fallback: pick the single unambiguous numeric column in mentioned tables if only 1 non-PK numeric exists
            search_tbls = mentioned_tables or schema.tables
            numeric_candidates = [
                (t, c)
                for t in search_tbls
                for c in t.columns
                if _is_numeric_col(c) and not c.is_primary_key and not c.name.lower().endswith("_id") and c.name.lower() != "id"
            ]
            if len(numeric_candidates) == 1:
                matched_num = numeric_candidates[0]

        if matched_num:
            tbl, col = matched_num
            cond = f"{col.name} {op} {val}"
            if cond not in conditions:
                conditions.append(cond)
                condition_cols.append((tbl, col))
            if tbl not in mentioned_tables:
                mentioned_tables.append(tbl)
        else:
            missing_items.append(f"numeric column for '{m.group(0).strip()}'")

    # 3c. Explicit date comparisons ("after 2024-01-01", "before 2025-06-30", "since 2024-01-01")
    date_cmp = re.search(
        r"\b([a-z_][a-z0-9_]*)?\s*(after|since|before|on)\s+['\"]?(\d{4}-\d{2}-\d{2})['\"]?\b",
        q_lower,
    )
    if date_cmp:
        hint_col = (date_cmp.group(1) or "").strip()
        kw = date_cmp.group(2)
        dt_val = date_cmp.group(3)
        op = ">" if kw == "after" else (">=" if kw == "since" else ("<" if kw == "before" else "="))
        matched_dt = _match_column(hint_col, schema, mentioned_tables)
        if not matched_dt:
            search_tbls = mentioned_tables or schema.tables
            dt_candidates = [
                (t, c)
                for t in search_tbls
                for c in t.columns
                if any(k in c.name.lower() or k in c.data_type.lower() for k in ("date", "time"))
            ]
            if len(dt_candidates) == 1:
                matched_dt = dt_candidates[0]
        if matched_dt:
            tbl, col = matched_dt
            cond = f"{col.name} {op} '{dt_val}'"
            conditions.append(cond)
            condition_cols.append((tbl, col))
            if tbl not in mentioned_tables:
                mentioned_tables.append(tbl)
        else:
            missing_items.append(f"date column for '{date_cmp.group(0).strip()}'")

    # 3d. Explicit string equality filters: "<col> is 'X'", "<col> = 'X'", "<col> is X"
    eq_pattern = re.compile(
        r"\b([a-z_][a-z0-9_]*)\s+(?:is|=|equals?)\s+(['\"][^'\"]+['\"]|[A-Za-z0-9_-]+)",
        flags=re.IGNORECASE,
    )
    for m in eq_pattern.finditer(q):
        col_phrase = m.group(1)
        raw_val = m.group(2).strip().strip("'\"")
        if raw_val.replace(".", "", 1).isdigit():
            continue
        if col_phrase.lower() in _STOPWORDS:
            continue
        matched_col = _match_column(col_phrase, schema, mentioned_tables)
        if matched_col:
            tbl, col = matched_col
            cond = f"{col.name} = '{raw_val}'"
            if cond not in conditions:
                conditions.append(cond)
                condition_cols.append((tbl, col))
            if tbl not in mentioned_tables:
                mentioned_tables.append(tbl)
            literal_words.add(raw_val.lower())
        else:
            missing_items.append(f"column '{col_phrase}'")

    # Common status adjectives when 'status' column exists
    for status_word in ("completed", "pending", "cancelled", "active", "churned", "trial"):
        if re.search(rf"\b{status_word}\b", q_lower):
            status_match = _match_column("status", schema, mentioned_tables)
            if status_match:
                tbl, col = status_match
                cond = f"{col.name} = '{status_word}'"
                if cond not in conditions:
                    conditions.append(cond)
                    condition_cols.append((tbl, col))
                if tbl not in mentioned_tables:
                    mentioned_tables.append(tbl)
                literal_words.add(status_word)

    # 3e. Quoted string literals anywhere in request belong to filter values, not unknown schema terms
    for lit in re.findall(r"['\"]([^'\"]+)['\"]", q):
        for part in re.findall(r"[A-Za-z0-9_]+", lit.lower()):
            literal_words.add(part)

    # Check if an explicit aggregation metric synonym (e.g. spending/revenue) maps to a numeric column
    wants_sum_early = bool(re.search(r"\b(total|sum|revenue|spending|sales)\b", q_lower))
    has_numeric_col = any(
        _is_numeric_col(c) and not c.is_primary_key and not c.name.lower().endswith("_id") and c.name.lower() != "id"
        for t in schema.tables
        for c in t.columns
    )
    metric_synonym_words = {"revenue", "spending", "sales"} if (wants_sum_early and has_numeric_col) else set()

    # Check for unknown domain nouns/columns not present in schema vocabulary
    unknown_concepts: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS or tok in literal_words or tok in metric_synonym_words:
            continue
        if _singular(tok) in vocab or tok in vocab:
            continue
        if _match_table(tok, schema) or _match_column(tok, schema, mentioned_tables):
            continue
        if tok not in unknown_concepts:
            unknown_concepts.append(tok)

    if missing_items or unknown_concepts:
        all_missing = list(dict.fromkeys(missing_items + [f"table or column for '{term}'" for term in unknown_concepts]))
        return LLMOutputSchema(
            status="insufficient_schema",
            intent_summary="Answer the user's database query from the provided schema.",
            sql_query="",
            explanation=(
                "Cannot generate a safe SQL query because the request references details not present in "
                "the explicitly provided schema: " + ", ".join(all_missing) + "."
            ),
            tables_used=[t.name for t in mentioned_tables],
            conditions_applied=[f"UNCLEAR: missing {item}" for item in all_missing],
            referenced_columns=[],
            missing_details=all_missing,
            assumptions_avoided=["Did not invent tables or columns outside the explicitly provided schema."],
        )

    # 4. Determine grouping / aggregation / projection (and infer needed tables from matched columns)
    group_match = re.search(r"\b(?:by|per|for\s+each|in\s+each)\s+([a-z_]+(?:\s+[a-z_]+)?)", q_lower)
    group_col: Optional[tuple[TableInfo, ColumnInfo]] = None
    if group_match:
        words = group_match.group(1).split()
        for candidate in ("_".join(words), words[0]):
            m = _match_column(candidate, schema, mentioned_tables)
            if m:
                group_col = m
                if m[0] not in mentioned_tables:
                    mentioned_tables.append(m[0])
                break

    wants_count = bool(re.search(r"\b(count|how\s+many|number\s+of)\b", q_lower))
    wants_sum = bool(re.search(r"\b(total|sum|revenue|spending)\b", q_lower))
    wants_avg = bool(re.search(r"\b(average|avg)\b", q_lower))
    wants_min = bool(re.search(r"\b(minimum|min|lowest)\b", q_lower))
    wants_max = bool(re.search(r"\b(maximum|max|highest)\b", q_lower))

    metric_col: Optional[tuple[TableInfo, ColumnInfo]] = None
    if wants_sum or wants_avg or wants_min or wants_max:
        agg_col_match = re.search(
            r"\b(?:total|sum|average|avg|minimum|min|maximum|max|highest|lowest)\s+(?:of\s+)?([a-z_][a-z0-9_]*)",
            q_lower,
        )
        if agg_col_match:
            m = _match_column(agg_col_match.group(1), schema, mentioned_tables)
            if m:
                metric_col = m
                if m[0] not in mentioned_tables:
                    mentioned_tables.append(m[0])
        if not metric_col:
            search_tbls = mentioned_tables or schema.tables
            for t in search_tbls:
                for c in t.columns:
                    if _is_numeric_col(c) and not c.is_primary_key and not c.name.lower().endswith("_id") and c.name.lower() != "id":
                        metric_col = (t, c)
                        if t not in mentioned_tables:
                            mentioned_tables.append(t)
                        break
                if metric_col:
                    break

    explicit_proj: list[tuple[TableInfo, ColumnInfo]] = []
    if not (group_col or wants_count or metric_col):
        head_phrase = re.split(r"\b(?:where|older|younger|with|whose|from|in|after|before)\b", q_lower, maxsplit=1)[0]
        if "all" not in head_phrase.split():
            for tok in re.findall(r"[a-z_][a-z0-9_]*", head_phrase):
                if tok in _STOPWORDS or _match_table(tok, schema):
                    continue
                m = _match_column(tok, schema, mentioned_tables)
                if m and m not in explicit_proj:
                    explicit_proj.append(m)
                    if m[0] not in mentioned_tables:
                        mentioned_tables.append(m[0])

    if not mentioned_tables:
        if len(schema.tables) == 1:
            mentioned_tables = [schema.tables[0]]
        else:
            return LLMOutputSchema(
                status="ambiguous_request",
                intent_summary="Query database tables.",
                sql_query="",
                explanation="Could not determine which table(s) from the schema to query.",
                tables_used=[],
                conditions_applied=["UNCLEAR: target table not specified"],
                referenced_columns=[],
                missing_details=["Specify which table(s) to query."],
                assumptions_avoided=["Did not guess which table to select from."],
            )

    # Resolve joins if >1 table is needed
    table_names = [t.name for t in mentioned_tables]
    joins = _find_join_path(schema, table_names)
    if joins is None:
        return LLMOutputSchema(
            status="insufficient_schema",
            intent_summary="Combine data across multiple tables.",
            sql_query="",
            explanation="Cannot join the requested tables because no explicit foreign-key relationship exists between them in the provided schema.",
            tables_used=table_names,
            conditions_applied=["UNCLEAR: missing explicit join/foreign-key relationship between tables"],
            referenced_columns=[],
            missing_details=[f"Explicit foreign key connecting {', '.join(table_names)}"],
            assumptions_avoided=["Did not guess join keys without explicit REFERENCES."],
        )

    use_prefix = len(table_names) > 1

    def _col_ref(tbl: TableInfo, col: ColumnInfo) -> str:
        return f"{tbl.name}.{col.name}" if use_prefix else col.name

    # Build SELECT clause
    select_parts: list[str] = []
    group_by_clause = ""
    order_by_clause = ""
    limit_clause = ""

    if group_col or wants_count or metric_col:
        if group_col:
            select_parts.append(_col_ref(*group_col))
            group_by_clause = f"GROUP BY {_col_ref(*group_col)}"
        if wants_count:
            select_parts.append("COUNT(*) AS record_count")
        if metric_col:
            if wants_avg:
                fn, prefix = "AVG", "avg"
            elif wants_min:
                fn, prefix = "MIN", "min"
            elif wants_max:
                fn, prefix = "MAX", "max"
            else:
                fn, prefix = "SUM", "total"
            alias = f"{prefix}_{metric_col[1].name}"
            select_parts.append(f"{fn}({_col_ref(*metric_col)}) AS {alias}")
            order_by_clause = f"ORDER BY {alias} {'ASC' if wants_min else 'DESC'}"
        elif wants_count and group_col:
            order_by_clause = "ORDER BY record_count DESC"
        if not select_parts:
            select_parts.append("COUNT(*) AS total_count")
    else:
        if explicit_proj:
            select_parts = [_col_ref(t, c) for t, c in explicit_proj]
        else:
            select_parts = ["*"]

    top_match = re.search(r"\b(?:top|first)\s+(\d+)\b", q_lower)
    if top_match:
        limit_clause = f"LIMIT {top_match.group(1)}"

    base_table = table_names[0]
    from_lines = [f"FROM {base_table}"]
    join_conditions: list[str] = []
    for src_t, src_c, dst_t, dst_c in joins:
        from_lines.append(f"JOIN {dst_t} ON {src_t}.{src_c} = {dst_t}.{dst_c}")
        join_conditions.append(f"{src_t}.{src_c} = {dst_t}.{dst_c}")

    qualified_where: list[str] = []
    for (tbl, col), raw_cond in zip(condition_cols, conditions):
        if use_prefix and not raw_cond.startswith(f"{tbl.name}."):
            qualified_where.append(raw_cond.replace(col.name, f"{tbl.name}.{col.name}", 1))
        else:
            qualified_where.append(raw_cond)

    sql_lines = [f"SELECT {', '.join(select_parts)}"] + from_lines
    if qualified_where:
        sql_lines.append(f"WHERE {' AND '.join(qualified_where)}")
    if group_by_clause:
        sql_lines.append(group_by_clause)
    if order_by_clause:
        sql_lines.append(order_by_clause)
    if limit_clause:
        sql_lines.append(limit_clause)

    sql_query = "\n".join(sql_lines) + ";"
    all_conditions = join_conditions + qualified_where

    explanation_parts = [f"This query retrieves data from {', '.join(table_names)}"]
    if qualified_where:
        explanation_parts.append(f"filtering where {' and '.join(qualified_where)}")
    if group_col:
        explanation_parts.append(f"grouped by {group_col[1].name}")
    explanation = " ".join(explanation_parts) + "."

    ref_cols = [f"{t.name}.{c.name}" for t, c in condition_cols]
    if group_col:
        ref_cols.append(f"{group_col[0].name}.{group_col[1].name}")
    if metric_col:
        ref_cols.append(f"{metric_col[0].name}.{metric_col[1].name}")

    return LLMOutputSchema(
        status="success",
        intent_summary=f"Query {', '.join(table_names)} based on the requested criteria.",
        sql_query=sql_query,
        explanation=explanation,
        tables_used=table_names,
        conditions_applied=all_conditions,
        referenced_columns=list(dict.fromkeys(ref_cols)),
        missing_details=[],
        assumptions_avoided=[],
    )
