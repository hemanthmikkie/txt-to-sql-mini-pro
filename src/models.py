"""Pydantic data models for schema representation, LLM output, and SQL validation."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    """Explicitly declared column metadata within a database table."""

    name: str
    data_type: str = "UNKNOWN"
    nullable: bool = True
    is_primary_key: bool = False
    references: Optional[str] = None
    description: Optional[str] = None


class TableInfo(BaseModel):
    """Explicitly declared table metadata within a database schema."""

    name: str
    columns: list[ColumnInfo] = Field(default_factory=list)
    description: Optional[str] = None

    def column_names(self) -> list[str]:
        """Return ordered column names."""
        return [col.name for col in self.columns]

    def has_column(self, col_name: str) -> bool:
        """Case-insensitive check whether a column exists on this table."""
        target = col_name.strip().lower()
        return any(col.name.lower() == target for col in self.columns)

    def get_column(self, col_name: str) -> Optional[ColumnInfo]:
        """Return matching ColumnInfo (case-insensitive) or None."""
        target = col_name.strip().lower()
        for col in self.columns:
            if col.name.lower() == target:
                return col
        return None


class DatabaseSchema(BaseModel):
    """Canonical representation of an explicitly provided database schema."""

    tables: list[TableInfo] = Field(default_factory=list)
    dialect: str = "PostgreSQL"

    def table_names(self) -> list[str]:
        """Return ordered table names."""
        return [tbl.name for tbl in self.tables]

    def get_table(self, table_name: str) -> Optional[TableInfo]:
        """Return matching TableInfo (case-insensitive) or None."""
        target = table_name.strip().lower()
        for tbl in self.tables:
            if tbl.name.lower() == target:
                return tbl
        return None

    def has_table(self, table_name: str) -> bool:
        """Case-insensitive check whether a table exists in the schema."""
        return self.get_table(table_name) is not None

    def has_column(self, table_name: str, col_name: str) -> bool:
        """Case-insensitive check whether a column exists on a specific table."""
        tbl = self.get_table(table_name)
        return tbl.has_column(col_name) if tbl else False

    def tables_with_column(self, col_name: str) -> list[str]:
        """Return names of all tables that contain the given column."""
        return [tbl.name for tbl in self.tables if tbl.has_column(col_name)]

    def to_prompt_string(self) -> str:
        """Render the schema unambiguously for LLM grounding."""
        lines: list[str] = [
            f"SQL Dialect: {self.dialect}",
            "Tables and Columns (EXPLICITLY PROVIDED ONLY):",
        ]
        for tbl in self.tables:
            header = f"- TABLE {tbl.name}"
            if tbl.description:
                header += f" -- {tbl.description}"
            lines.append(header)
            for col in tbl.columns:
                flags: list[str] = [col.data_type]
                if col.is_primary_key:
                    flags.append("PRIMARY KEY")
                if not col.nullable:
                    flags.append("NOT NULL")
                if col.references:
                    flags.append(f"REFERENCES {col.references}")
                meta = ", ".join(flags)
                desc = f" -- {col.description}" if col.description else ""
                lines.append(f"    * {col.name} ({meta}){desc}")
        return "\n".join(lines)


class ExpectedSQLOutput(BaseModel):
    """Exact 4-field output schema required for downstream consumers."""

    sql_query: str = ""
    explanation: str
    tables_used: list[str] = Field(default_factory=list)
    conditions_applied: list[str] = Field(default_factory=list)


class LLMOutputSchema(BaseModel):
    """Structured output contract returned by the Generative AI model."""

    status: Literal["success", "insufficient_schema", "ambiguous_request"] = Field(
        description=(
            "'success' ONLY when the request can be answered 100% from the explicitly provided "
            "tables and columns; 'insufficient_schema' when required tables, columns, or relationships "
            "are missing; 'ambiguous_request' when a term or condition (like 'recent') is undefined."
        )
    )
    intent_summary: str = Field(
        description="Concise 1-sentence summary of the business user's analytical intent."
    )
    sql_query: Optional[str] = Field(
        default="",
        description="Valid read-only SQL query using ONLY explicitly provided tables/columns, or empty string if status != 'success'.",
    )
    explanation: str = Field(
        description="Short, plain-English explanation of what the SQL query retrieves or what details/conditions are unclear."
    )
    tables_used: list[str] = Field(
        default_factory=list,
        description="Exact table names from the provided schema used in the query.",
    )
    conditions_applied: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit filter/join/having conditions applied (e.g. ['age > 25']), "
            "or 'UNCLEAR: ...' markers when schema details or conditions are undefined."
        ),
    )
    referenced_columns: list[str] = Field(
        default_factory=list,
        description="Exact table.column pairs from the provided schema used in the query.",
    )
    missing_details: list[str] = Field(
        default_factory=list,
        description="Specific missing tables, columns, or undefined conditions when status != 'success'.",
    )
    assumptions_avoided: list[str] = Field(
        default_factory=list,
        description="Schema or condition assumptions deliberately NOT made (empty if none needed).",
    )


class ValidationReport(BaseModel):
    """Deterministic post-generation schema grounding & safety report."""

    is_valid: bool
    is_read_only: bool
    unknown_tables: list[str] = Field(default_factory=list)
    unknown_columns: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class TextToSQLResult(BaseModel):
    """Final end-to-end response combining expected output, LLM metadata, and validation."""

    status: Literal["success", "insufficient_schema", "ambiguous_request", "validation_failed"]
    intent_summary: str
    sql_query: Optional[str] = None
    explanation: str
    tables_used: list[str] = Field(default_factory=list)
    conditions_applied: list[str] = Field(default_factory=list)
    referenced_tables: list[str] = Field(default_factory=list)
    referenced_columns: list[str] = Field(default_factory=list)
    missing_details: list[str] = Field(default_factory=list)
    assumptions_avoided: list[str] = Field(default_factory=list)
    validation: Optional[ValidationReport] = None
    dialect: str = "PostgreSQL"
    model_used: str = ""

    def to_expected_output(self) -> ExpectedSQLOutput:
        """Return the exact 4-field Expected Output schema object."""
        return ExpectedSQLOutput(
            sql_query=self.sql_query or "",
            explanation=self.explanation,
            tables_used=self.tables_used,
            conditions_applied=self.conditions_applied,
        )

    def to_expected_dict(self) -> dict[str, object]:
        """Serialize the exact 4-field Expected Output schema as a dictionary."""
        return self.to_expected_output().model_dump()
