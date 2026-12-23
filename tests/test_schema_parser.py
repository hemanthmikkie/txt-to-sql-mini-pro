"""Tests for database schema parsing across DDL, JSON, shorthand, and SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.schema_parser import SchemaParseError, load_schema_from_sqlite, parse_schema


def test_parse_ddl_with_keys_types_and_comments() -> None:
    ddl = """
    CREATE TABLE public.customers (
        customer_id INTEGER PRIMARY KEY,
        full_name VARCHAR(120) NOT NULL, -- Customer display name
        country TEXT
    );

    CREATE TABLE IF NOT EXISTS "orders" (
        order_id INTEGER,
        customer_id INTEGER NOT NULL,
        total_amount DECIMAL(10, 2) NOT NULL,
        PRIMARY KEY (order_id),
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
    );
    """
    schema = parse_schema(ddl, dialect="PostgreSQL")
    assert schema.dialect == "PostgreSQL"
    assert schema.table_names() == ["customers", "orders"]

    customers = schema.get_table("customers")
    assert customers is not None
    assert customers.get_column("customer_id").is_primary_key is True
    assert customers.get_column("full_name").nullable is False
    assert customers.get_column("full_name").description == "Customer display name"

    orders = schema.get_table("orders")
    assert orders is not None
    assert orders.get_column("order_id").is_primary_key is True
    assert orders.get_column("customer_id").references == "customers.customer_id"
    assert orders.get_column("total_amount").data_type == "DECIMAL(10, 2)"


def test_parse_json_schema_variants() -> None:
    structured_json = """
    {
      "tables": [
        {
          "name": "products",
          "columns": [
            {"name": "product_id", "type": "INT", "primary_key": true},
            {"name": "price", "type": "DECIMAL(8,2)", "nullable": false}
          ]
        }
      ]
    }
    """
    schema1 = parse_schema(structured_json, dialect="MySQL")
    assert schema1.has_table("products")
    assert schema1.has_column("products", "price")

    compact_json = '{"users": {"user_id": "INT", "email": "TEXT"}}'
    schema2 = parse_schema(compact_json)
    assert schema2.has_column("users", "email")


def test_parse_shorthand_schema() -> None:
    shorthand = "invoices(invoice_id INT PK, amount DECIMAL, paid BOOLEAN)"
    schema = parse_schema(shorthand)
    assert schema.table_names() == ["invoices"]
    inv = schema.get_table("invoices")
    assert inv is not None
    assert inv.get_column("invoice_id").is_primary_key is True
    assert inv.has_column("amount")


def test_parse_database_context_table_format() -> None:
    context = """
    DATABASE CONTEXT:
     Table users(id, name, age, city)
    """
    schema = parse_schema(context, dialect="PostgreSQL")
    assert schema.table_names() == ["users"]
    users = schema.get_table("users")
    assert users is not None
    assert users.column_names() == ["id", "name", "age", "city"]


def test_load_schema_from_sqlite(tmp_path: Path) -> None:
    db_file = tmp_path / "sample.db"
    with sqlite3.connect(db_file) as conn:
        conn.executescript(
            """
            CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT NOT NULL);
            CREATE TABLE staff (
                staff_id INTEGER PRIMARY KEY,
                dept_id INTEGER REFERENCES departments(dept_id),
                name TEXT NOT NULL
            );
            """
        )
    schema = load_schema_from_sqlite(db_file)
    assert schema.table_names() == ["departments", "staff"]
    assert schema.get_table("staff").get_column("dept_id").references == "departments.dept_id"


def test_parse_empty_or_invalid_raises() -> None:
    with pytest.raises(SchemaParseError):
        parse_schema("   ")
    with pytest.raises(SchemaParseError):
        parse_schema("{not valid json")
    with pytest.raises(SchemaParseError):
        parse_schema("just some random words without tables")
