# Schema-Grounded Generative AI Text-to-SQL System

A Generative AI application that translates plain-English business requests into **validated, read-only SQL queries** along with **concise business explanations** — strictly grounded in the explicitly provided database schema so unstated tables, columns, or relationships are never assumed.

## Features

- **Strict Zero-Assumption Grounding**:
  - System prompts + JSON Schema structured output (`LLMOutputSchema`) instruct the model to refuse requests that depend on missing tables/columns (`status = "insufficient_schema"`) or undefined conditions such as `"recent"` (`status = "ambiguous_request"`).
  - **Deterministic Post-Generation SQL Guardrail** (`src/sql_validator.py`) parses generated SQL with `sqlparse`, enforces single-statement read-only `SELECT` / `WITH` queries, and verifies every referenced table and column against the parsed `DatabaseSchema`.
- **Expected 4-Field Output Schema**:
  ```json
  {
    "sql_query": "SELECT *\nFROM users\nWHERE age > 25;",
    "explanation": "This query retrieves data from users filtering where age > 25.",
    "tables_used": ["users"],
    "conditions_applied": ["age > 25"]
  }
  ```
- **Multi-Provider + Offline Default Support** (`src/generator.py`, `src/local_engine.py`):
  - `auto` (default): uses Google Gemini (`google-genai`) when available and automatically falls back to the offline schema-grounded engine (`local`) if an API key or billing tier is unavailable.
  - Supports `local`, `gemini`, `groq`, `openrouter`, `openai`, `ollama`, and `custom` OpenAI-compatible endpoints.
- **Flexible Schema Input** (`src/schema_parser.py`):
  - SQL DDL (`CREATE TABLE ...`, including `PRIMARY KEY`, `FOREIGN KEY`, `REFERENCES`, and `--` column comments)
  - JSON schemas
  - Compact shorthand (`DATABASE CONTEXT: Table users(id, name, age, city)`)
  - Live SQLite inspection (`load_schema_from_sqlite`)
- **Interactive Business UI (`app.py`) & CLI (`main.py`)**:
  - Includes 6 preset business schemas (Users Directory, E-Commerce Orders & Products, SaaS Subscriptions & Billing, HR & Payroll, Healthcare Patients & Visits, and University Students & Enrollments) with answerable prompts, out-of-schema trap questions, and optional in-memory SQLite execution.

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Optional — configure a cloud API key in `.env` (copy `.env.example` to `.env`):
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(If no billing-enabled cloud key is available, the default `auto` mode automatically uses the offline `local` engine.)*
3. Launch the Streamlit web app:
   ```bash
   streamlit run app.py
   ```
4. Or run via CLI:
   ```bash
   python main.py --schema-text "Table users(id, name, age, city)" --request "Show all users older than 25" --json
   ```
5. Run the automated test suite:
   ```bash
   python -m pytest -v
   ```
