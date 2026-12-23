"""End-to-end tests for TextToSQLGenerator, Expected Output schema, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace

from main import main as cli_main
from src.generator import TextToSQLGenerator
from src.samples import ECOMMERCE_SAMPLE, build_sample_sqlite_connection
from src.schema_parser import parse_schema


class _FakeInteractions:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.last_kwargs: dict = {}

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(output_text=json.dumps(self.payload))


class _FakeGeminiClient:
    def __init__(self, payload: dict) -> None:
        self.interactions = _FakeInteractions(payload)


def test_clear_request_with_users_schema_matches_expected_output() -> None:
    """Test Case 1: Clear request with schema -> valid SQL query and exact 4-key output."""
    schema = parse_schema("DATABASE CONTEXT:\n Table users(id, name, age, city)")
    payload = {
        "status": "success",
        "intent_summary": "Retrieve all users older than 25.",
        "sql_query": "SELECT * FROM users WHERE age > 25;",
        "explanation": "This query retrieves all records from the users table where the age is greater than 25.",
        "tables_used": ["users"],
        "conditions_applied": ["age > 25"],
        "referenced_columns": ["users.age"],
        "missing_details": [],
        "assumptions_avoided": [],
    }
    gen = TextToSQLGenerator(provider="gemini", client=_FakeGeminiClient(payload))
    result = gen.generate("Show all users older than 25", schema)

    assert result.status == "success"
    assert result.validation is not None and result.validation.is_valid is True
    expected = result.to_expected_dict()
    assert expected == {
        "sql_query": "SELECT *\nFROM users\nWHERE age > 25;",
        "explanation": "This query retrieves all records from the users table where the age is greater than 25.",
        "tables_used": ["users"],
        "conditions_applied": ["age > 25"],
    }


def test_missing_schema_details_marked_safely() -> None:
    """Test Case 2: Missing schema details -> unclear parts marked safely without guessing."""
    schema = parse_schema("DATABASE CONTEXT:\n Table users(id, name, age, city)")
    payload = {
        "status": "insufficient_schema",
        "intent_summary": "Retrieve users with orders above $100.",
        "sql_query": "",
        "explanation": "Cannot generate SQL because the provided schema only has users(id, name, age, city) and does not include an orders table or order amount column.",
        "tables_used": ["users"],
        "conditions_applied": ["UNCLEAR: missing orders table and order amount column"],
        "referenced_columns": [],
        "missing_details": ["orders table", "order amount column"],
        "assumptions_avoided": ["Did not assume an orders table or amount column exists."],
    }
    gen = TextToSQLGenerator(provider="gemini", client=_FakeGeminiClient(payload))
    result = gen.generate("Show all users who placed orders over $100", schema)

    assert result.status == "insufficient_schema"
    assert result.sql_query == ""
    expected = result.to_expected_dict()
    assert expected["sql_query"] == ""
    assert any("UNCLEAR:" in c for c in expected["conditions_applied"])


def test_ambiguous_recent_users_condition_flagged_as_unclear() -> None:
    """Test Case 3: Ambiguous question ('show recent users') -> condition flagged as unclear."""
    schema = parse_schema("DATABASE CONTEXT:\n Table users(id, name, age, city)")
    payload = {
        "status": "ambiguous_request",
        "intent_summary": "Retrieve recent users.",
        "sql_query": "",
        "explanation": "The condition 'recent' is undefined and the users table has no signup or timestamp column to filter by.",
        "tables_used": ["users"],
        "conditions_applied": [
            "UNCLEAR: 'recent' timeframe is undefined and no date/timestamp column exists in users"
        ],
        "referenced_columns": [],
        "missing_details": [
            "Definition of 'recent' (e.g., last 7 days)",
            "Date/timestamp column on users (e.g., created_at)",
        ],
        "assumptions_avoided": ["Did not assume a created_at column or arbitrary day range."],
    }
    gen = TextToSQLGenerator(provider="gemini", client=_FakeGeminiClient(payload))
    result = gen.generate("show recent users", schema)

    assert result.status == "ambiguous_request"
    assert result.sql_query == ""
    expected = result.to_expected_dict()
    assert expected["sql_query"] == ""
    assert any("UNCLEAR:" in c and "recent" in c for c in expected["conditions_applied"])


def test_generator_produces_executable_grounded_sql() -> None:
    schema = parse_schema(ECOMMERCE_SAMPLE.ddl, dialect="SQLite")
    payload = {
        "status": "success",
        "intent_summary": "Calculate total revenue and completed order count per product category.",
        "sql_query": (
            "SELECT p.category, SUM(oi.line_total) AS total_revenue, "
            "COUNT(DISTINCT o.order_id) AS order_count "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.status = 'completed' "
            "GROUP BY p.category "
            "ORDER BY total_revenue DESC"
        ),
        "explanation": "This query sums item sales and counts unique completed orders for each product category.",
        "tables_used": ["order_items", "products", "orders"],
        "conditions_applied": ["o.status = 'completed'"],
        "referenced_columns": [
            "products.category",
            "order_items.line_total",
            "orders.order_id",
            "orders.status",
        ],
        "missing_details": [],
        "assumptions_avoided": [],
    }
    fake_client = _FakeGeminiClient(payload)
    gen = TextToSQLGenerator(provider="gemini", client=fake_client)
    result = gen.generate("Show total revenue and orders by category for completed orders.", schema)

    assert result.status == "success"
    assert result.validation is not None and result.validation.is_valid is True
    assert result.sql_query and result.sql_query.endswith(";")

    conn = build_sample_sqlite_connection(ECOMMERCE_SAMPLE)
    rows = conn.execute(result.sql_query).fetchall()
    conn.close()
    assert len(rows) == 2
    assert rows[0][0] == "Electronics"


def test_generator_blocks_hallucinated_column_via_validator() -> None:
    schema = parse_schema(ECOMMERCE_SAMPLE.ddl, dialect="PostgreSQL")
    payload = {
        "status": "success",
        "intent_summary": "Show shipping carriers per order.",
        "sql_query": "SELECT o.order_id, o.shipping_carrier FROM orders o",
        "explanation": "Lists orders with their shipping carrier.",
        "tables_used": ["orders"],
        "conditions_applied": [],
        "referenced_columns": ["orders.order_id", "orders.shipping_carrier"],
        "missing_details": [],
        "assumptions_avoided": [],
    }
    gen = TextToSQLGenerator(provider="gemini", client=_FakeGeminiClient(payload))
    result = gen.generate("List orders with shipping carrier.", schema)

    assert result.status == "validation_failed"
    assert result.sql_query == ""
    assert result.validation is not None
    assert result.validation.is_valid is False
    assert "orders.shipping_carrier" in result.validation.unknown_columns
    assert any("UNCLEAR:" in c for c in result.conditions_applied)


def test_cli_json_output_matches_expected_schema(monkeypatch, capsys) -> None:
    payload = {
        "status": "success",
        "intent_summary": "Show all users older than 25.",
        "sql_query": "SELECT * FROM users WHERE age > 25;",
        "explanation": "This query retrieves all records from the users table where the age is greater than 25.",
        "tables_used": ["users"],
        "conditions_applied": ["age > 25"],
        "referenced_columns": ["users.age"],
        "missing_details": [],
        "assumptions_avoided": [],
    }

    def _fake_init(self, provider="gemini", model=None, api_key=None, base_url=None, client=None):
        self.provider = provider
        self.model = model or "gemini-4-hydrogen"
        self.api_key = api_key
        self.base_url = base_url
        self._client = _FakeGeminiClient(payload)

    monkeypatch.setattr(TextToSQLGenerator, "__init__", _fake_init)
    exit_code = cli_main(
        [
            "--schema-text",
            "Table users(id, name, age, city)",
            "--request",
            "Show all users older than 25",
            "--json",
        ]
    )
    assert exit_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert set(captured.keys()) == {"sql_query", "explanation", "tables_used", "conditions_applied"}
    assert captured["tables_used"] == ["users"]
    assert captured["conditions_applied"] == ["age > 25"]


def test_openai_compatible_provider_groq_preset() -> None:
    schema = parse_schema("customers(customer_id INT PK, country TEXT)", dialect="PostgreSQL")
    payload = {
        "status": "success",
        "intent_summary": "Count customers per country.",
        "sql_query": "SELECT country, COUNT(*) AS customer_count FROM customers GROUP BY country;",
        "explanation": "Counts customers grouped by country.",
        "tables_used": ["customers"],
        "conditions_applied": [],
        "referenced_columns": ["customers.country"],
        "missing_details": [],
        "assumptions_avoided": [],
    }

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
                )
            )
        )
    )
    gen = TextToSQLGenerator(provider="groq", client=fake_openai)
    assert gen.base_url == "https://api.groq.com/openai/v1"
    result = gen.generate("Count customers by country", schema)
    assert result.status == "success"
    assert result.model_used == "groq:llama-3.3-70b-versatile"


def test_local_engine_clear_missing_and_ambiguous_end_to_end() -> None:
    """Verify the offline default/local engine passes all 3 test cases without external APIs."""
    schema = parse_schema("DATABASE CONTEXT:\n Table users(id, name, age, city)", dialect="SQLite")
    gen = TextToSQLGenerator(provider="local")

    # 1. Clear request with schema -> valid SQL query
    res_clear = gen.generate("Show all users older than 25", schema)
    assert res_clear.status == "success"
    assert res_clear.validation is not None and res_clear.validation.is_valid is True
    expected = res_clear.to_expected_dict()
    assert expected["tables_used"] == ["users"]
    assert expected["conditions_applied"] == ["age > 25"]
    assert "WHERE age > 25;" in expected["sql_query"]

    # 2. Missing schema details -> unclear parts marked safely
    res_missing = gen.generate("Show all users who placed orders over $100", schema)
    assert res_missing.status == "insufficient_schema"
    assert res_missing.sql_query == ""
    assert any("UNCLEAR:" in c for c in res_missing.conditions_applied)

    # 3. Ambiguous question ("show recent users") -> condition flagged as unclear
    res_ambig = gen.generate("show recent users", schema)
    assert res_ambig.status == "ambiguous_request"
    assert res_ambig.sql_query == ""
    assert any("UNCLEAR:" in c and "recent" in c for c in res_ambig.conditions_applied)


def test_auto_provider_falls_back_cleanly_when_gemini_fails() -> None:
    schema = parse_schema("Table users(id, name, age, city)")

    class _FailingInteractions:
        def create(self, **kwargs):
            raise RuntimeError("403 permission_denied: free tier disabled")

    failing_client = SimpleNamespace(interactions=_FailingInteractions())
    gen = TextToSQLGenerator(provider="auto", client=failing_client)
    result = gen.generate("Show all users older than 25", schema)

    assert result.status == "success"
    assert "(auto-fallback)" in result.model_used
    assert result.tables_used == ["users"]
    assert result.conditions_applied == ["age > 25"]


def test_local_engine_generalizes_to_arbitrary_schemas() -> None:
    """Verify arbitrary user-provided schemas (healthcare, education, inventory) work end-to-end."""
    gen = TextToSQLGenerator(provider="local")

    # Arbitrary inventory schema
    inv_schema = parse_schema("Table inventory(sku, item_name, category, stock, price)", dialect="SQLite")
    res1 = gen.generate("Show item_name and price from inventory where stock < 10", inv_schema)
    assert res1.status == "success"
    assert res1.validation is not None and res1.validation.is_valid is True
    normalized_sql1 = " ".join((res1.sql_query or "").split())
    assert "SELECT item_name, price FROM inventory WHERE stock < 10;" == normalized_sql1
    assert res1.conditions_applied == ["stock < 10"]

    # Arbitrary education schema with explicit equality & aggregation
    edu_schema = parse_schema(
        "Table enrollments(enrollment_id, student_name, major, score)", dialect="SQLite"
    )
    res2 = gen.generate("Show average score per major", edu_schema)
    assert res2.status == "success"
    assert "AVG(score)" in (res2.sql_query or "")
    assert "GROUP BY major" in (res2.sql_query or "")

    # Unconnected tables without foreign keys must not assume a join
    unlinked = parse_schema("Table alpha(id, name); Table beta(id, amount)")
    res3 = gen.generate("Show total amount per name from alpha and beta", unlinked)
    assert res3.status == "insufficient_schema"
    assert res3.sql_query == ""


