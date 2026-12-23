"""Tests for deterministic post-generation SQL schema validation."""

from __future__ import annotations

from src.samples import ECOMMERCE_SAMPLE
from src.schema_parser import parse_schema
from src.sql_validator import validate_sql_against_schema


def _ecommerce_schema():
    return parse_schema(ECOMMERCE_SAMPLE.ddl, dialect="PostgreSQL")


def test_valid_join_and_aggregation_passes() -> None:
    schema = _ecommerce_schema()
    sql = """
    SELECT
        p.category,
        SUM(oi.line_total) AS total_revenue,
        COUNT(DISTINCT o.order_id) AS order_count
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    JOIN orders o ON oi.order_id = o.order_id
    WHERE o.status = 'completed'
    GROUP BY p.category
    HAVING COUNT(DISTINCT o.order_id) > 0
    ORDER BY total_revenue DESC
    LIMIT 10
    """
    report = validate_sql_against_schema(sql, schema)
    assert report.is_valid is True
    assert report.is_read_only is True
    assert report.unknown_tables == []
    assert report.unknown_columns == []


def test_valid_cte_and_extract_passes() -> None:
    schema = _ecommerce_schema()
    sql = """
    WITH completed_orders AS (
        SELECT
            o.order_id,
            o.customer_id,
            EXTRACT(YEAR FROM o.order_date) AS order_year,
            o.total_amount
        FROM orders o
        WHERE o.status = 'completed'
    )
    SELECT
        c.full_name,
        co.order_year,
        SUM(co.total_amount) AS yearly_spend
    FROM completed_orders co
    JOIN customers c ON co.customer_id = c.customer_id
    GROUP BY c.full_name, co.order_year
    ORDER BY yearly_spend DESC
    """
    report = validate_sql_against_schema(sql, schema)
    assert report.is_valid is True
    assert report.unknown_tables == []
    assert report.unknown_columns == []


def test_rejects_hallucinated_table() -> None:
    schema = _ecommerce_schema()
    sql = "SELECT s.carrier_name FROM shipments s"
    report = validate_sql_against_schema(sql, schema)
    assert report.is_valid is False
    assert "shipments" in report.unknown_tables


def test_rejects_hallucinated_qualified_and_unqualified_columns() -> None:
    schema = _ecommerce_schema()
    sql1 = "SELECT c.full_name, c.phone_number FROM customers c"
    report1 = validate_sql_against_schema(sql1, schema)
    assert report1.is_valid is False
    assert "customers.phone_number" in report1.unknown_columns

    sql2 = "SELECT product_name, profit_margin FROM products"
    report2 = validate_sql_against_schema(sql2, schema)
    assert report2.is_valid is False
    assert "profit_margin" in report2.unknown_columns


def test_rejects_non_read_only_and_multi_statement_sql() -> None:
    schema = _ecommerce_schema()
    drop_report = validate_sql_against_schema("DROP TABLE orders", schema)
    assert drop_report.is_valid is False
    assert drop_report.is_read_only is False

    delete_report = validate_sql_against_schema("DELETE FROM orders WHERE order_id = 1", schema)
    assert delete_report.is_valid is False
    assert delete_report.is_read_only is False

    multi_report = validate_sql_against_schema("SELECT * FROM orders; SELECT * FROM customers;", schema)
    assert multi_report.is_valid is False
