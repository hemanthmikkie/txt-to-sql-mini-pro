"""CLI entrypoint for schema-grounded Natural Language to SQL generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.generator import DEFAULT_GEMINI_MODEL, PROVIDER_PRESETS, GenerationError, TextToSQLGenerator
from src.schema_parser import SchemaParseError, load_schema_from_sqlite, parse_schema


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a schema-grounded SQL query and explanation from a natural language request."
    )
    parser.add_argument(
        "--request",
        "-r",
        required=True,
        help="Natural language business request.",
    )
    schema_group = parser.add_mutually_exclusive_group(required=True)
    schema_group.add_argument(
        "--schema-file",
        "-s",
        help="Path to a .sql (DDL) or .json schema file.",
    )
    schema_group.add_argument(
        "--schema-text",
        help="Inline schema text (DDL, JSON, or table(col TYPE) shorthand).",
    )
    schema_group.add_argument(
        "--sqlite-db",
        help="Path to a SQLite database file whose explicit schema should be inspected.",
    )
    parser.add_argument(
        "--dialect",
        "-d",
        default="PostgreSQL",
        help="Target SQL dialect (default: PostgreSQL).",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=list(PROVIDER_PRESETS.keys()),
        help="LLM provider (default: auto, tries Gemini and falls back to local engine if unavailable).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional OpenAI-compatible base URL (used for custom/ollama/groq/openrouter).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model name (default: {DEFAULT_GEMINI_MODEL} for gemini).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the exact 4-field Expected Output schema (sql_query, explanation, tables_used, conditions_applied) as JSON.",
    )
    parser.add_argument(
        "--verbose-json",
        action="store_true",
        help="Output the full diagnostic result including validation report as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.sqlite_db:
            schema = load_schema_from_sqlite(args.sqlite_db, dialect=args.dialect)
        elif args.schema_file:
            raw_schema = Path(args.schema_file).read_text(encoding="utf-8")
            schema = parse_schema(raw_schema, dialect=args.dialect)
        else:
            schema = parse_schema(args.schema_text, dialect=args.dialect)
    except (SchemaParseError, OSError) as exc:
        print(f"Schema error: {exc}", file=sys.stderr)
        return 2

    try:
        generator = TextToSQLGenerator(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )
        result = generator.generate(args.request, schema)
    except (GenerationError, ValueError) as exc:
        print(f"Generation error: {exc}", file=sys.stderr)
        return 1

    if args.verbose_json:
        print(json.dumps(result.model_dump(), indent=2))
        return 0

    if args.json:
        print(json.dumps(result.to_expected_dict(), indent=2))
        return 0

    print(f"Status             : {result.status.upper()}")
    print(f"Dialect            : {result.dialect}")
    print(f"Model              : {result.model_used}")
    print(f"Intent             : {result.intent_summary}")
    print(f"Explanation        : {result.explanation}")
    print(f"Tables Used        : {result.tables_used}")
    print(f"Conditions Applied : {result.conditions_applied}")
    if result.sql_query:
        print("\nSQL Query:")
        print(result.sql_query)
    if result.missing_details:
        print("\nMissing / Unclear Details:")
        for item in result.missing_details:
            print(f"  - {item}")
    if result.assumptions_avoided:
        print("\nAssumptions Avoided:")
        for item in result.assumptions_avoided:
            print(f"  - {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
