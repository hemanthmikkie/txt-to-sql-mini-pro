# Schema-Grounded Generative AI Text-to-SQL System

A Generative AI system that translates plain-English business requests into **validated, read-only SQL queries** along with **concise explanations** — strictly grounded in the explicitly provided database schema so unstated tables, columns, relationships, or undefined conditions are never assumed.

---

## Problem Statement

Business users often know what information they want from a database, but do not know how to write SQL queries to retrieve it. As a result, they depend on technical teams even for simple reporting needs. This project solves that by understanding user intent from natural language and returning structured SQL + a plain-English explanation **strictly from the provided schema**.

---

## Architecture & Project Structure

```text
mini_pro/
├── app.py                   # Streamlit interactive web application
├── main.py                  # CLI entrypoint (--json, --verbose-json, --sqlite-db)
├── workflow_steps.ipynb     # Step 1-11 LangChain LCEL implementation notebook
├── requirements.txt         # Python dependencies (including langchain, langchain-google-genai, grandalf)
├── .env.example             # Sample environment variables template
├── .gitignore               # Excludes .env, caches, and local DB artifacts
├── src/
│   ├── __init__.py          # Public package exports
│   ├── models.py            # Pydantic models (DatabaseSchema, ExpectedSQLOutput, TextToSQLResult)
│   ├── schema_parser.py     # Parses SQL DDL, JSON, shorthand, and SQLite databases
│   ├── sql_validator.py     # Deterministic sqlparse AST/token grounding & read-only guardrail
│   ├── prompts.py           # Zero-assumption system & user prompt templates
│   ├── local_engine.py      # Offline deterministic schema-grounded SQL engine
│   ├── langchain_pipeline.py# LangChain 11-step LCEL workflow (init_chat_model, RunnableParallel, RunnableBranch)
│   ├── generator.py         # Multi-provider TextToSQLGenerator (auto, local, Gemini, OpenAI-compatible)
│   └── samples.py           # 6 built-in business datasets with SQLite seed data & trap prompts
└── tests/
    ├── test_schema_parser.py
    ├── test_sql_validator.py
    ├── test_langchain_pipeline.py
    └── test_generator.py
```

---

## Three-Layer Schema Grounding

1. **Explicit Schema Parsing (`src/schema_parser.py`)**:
   - Parses only explicitly supplied tables, columns, data types, primary keys, and `FOREIGN KEY` / `REFERENCES` relationships.
2. **Constrained Prompt & Structured Output (`src/prompts.py`, `src/models.py`)**:
   - Instructs the model to return `status = "insufficient_schema"` or `"ambiguous_request"` with `sql_query = ""` and `UNCLEAR:` markers rather than guessing missing columns, tables, joins, or undefined filters.
3. **Deterministic Post-Generation SQL Guardrail (`src/sql_validator.py`)**:
   - Uses `sqlparse` to enforce single-statement, read-only `SELECT` / `WITH ... SELECT` queries (blocking `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, etc.).
   - Verifies that every referenced table, table alias, and column exists in the parsed `DatabaseSchema`. Any ungrounded SQL is blocked with `status = "validation_failed"`.

---

## Expected Output Schema & Example Scenarios

Every generation returns the structured 4-field JSON format (`ExpectedSQLOutput`):

```json
{
  "sql_query": "string",
  "explanation": "string",
  "tables_used": ["string"],
  "conditions_applied": ["string"]
}
```

### 1. Clear Request with Schema → Valid SQL Generated

**Input:**
```text
DATABASE CONTEXT:
 Table users(id, name, age, city)
QUESTION:
 Show all users older than 25
```

**Output:**
```json
{
  "sql_query": "SELECT *\nFROM users\nWHERE age > 25;",
  "explanation": "This query retrieves data from users filtering where age > 25.",
  "tables_used": ["users"],
  "conditions_applied": ["age > 25"]
}
```

### 2. Missing Schema Details → Marked Safely Without Guessing

**Question:** `Show all users who placed orders over $100`

```json
{
  "sql_query": "",
  "explanation": "Cannot generate a safe SQL query because the request references details not present in the explicitly provided schema: table or column for 'orders'.",
  "tables_used": ["users"],
  "conditions_applied": ["UNCLEAR: missing table or column for 'orders'"]
}
```

### 3. Ambiguous Question → Undefined Condition Flagged Safely

**Question:** `show recent users`

```json
{
  "sql_query": "",
  "explanation": "The condition 'recent' is undefined (no explicit timeframe such as 'last 7 days' was provided) and the provided schema has no date/timestamp column.",
  "tables_used": [],
  "conditions_applied": ["UNCLEAR: 'recent' condition is undefined"]
}
```

---

## Supported Schema Input Formats

- **SQL DDL**: `CREATE TABLE ...` statements including `PRIMARY KEY`, `FOREIGN KEY`, `REFERENCES`, and `--` column comments.
- **Shorthand / `DATABASE CONTEXT:`**: e.g. `Table users(id, name, age, city)` or `orders(order_id INT PK, total DECIMAL)`.
- **JSON Schema**: Either `{"tables": [{"name": ..., "columns": [...]}]}` or `{"table_name": {"col": "TYPE"}}`.
- **SQLite Database**: Direct inspection of `.db` / `.sqlite` files via `--sqlite-db` (`load_schema_from_sqlite`).

---

## Preset Sample Datasets (`src/samples.py`)

The Streamlit UI includes 6 ready-to-test datasets with in-memory SQLite seed data, valid questions, and out-of-schema trap questions:

1. **Users Directory (Quick Example)** (`users`)
2. **E-Commerce Orders & Products** (`customers`, `products`, `orders`, `order_items`)
3. **SaaS Subscriptions & Billing** (`accounts`, `plans`, `subscriptions`, `invoices`)
4. **HR & Payroll** (`departments`, `employees`, `salaries`)
5. **Healthcare Patients & Visits** (`patients`, `doctors`, `visits`)
6. **University Students & Enrollments** (`students`, `courses`, `enrollments`)

---

## LLM Providers & Offline Default (`auto`)

- **`auto` (default)**: Attempts Google Gemini (`google-genai`, default `gemini-4-hydrogen`) when a key is configured, and automatically falls back to the offline `local` schema-grounded engine if API billing or connectivity is unavailable.
- **`local`**: Offline deterministic schema-grounded engine (zero API key or billing required).
- **`gemini`**: Google Gemini (`gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-3.5-flash-lite`).
- **OpenAI-compatible providers**: `groq`, `openrouter`, `openai`, `ollama`, or `custom` (`--base-url`).

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Optional Environment Configuration
Copy `.env.example` to `.env` and add your provider API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
# GROQ_API_KEY=your_groq_api_key_here
# OPENROUTER_API_KEY=your_openrouter_api_key_here
# OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Run the Streamlit Web App
```bash
streamlit run app.py
```

### 4. Run via CLI
```bash
# Exact 4-field Expected Output JSON
python main.py --schema-text "Table users(id, name, age, city)" --request "Show all users older than 25" --json

# From a DDL/JSON schema file
python main.py --schema-file schema.sql --request "Show total revenue per category" --dialect PostgreSQL --json

# Inspect a local SQLite database directly
python main.py --sqlite-db sample.db --request "Count users by city" --dialect SQLite --json

# Include full validation & diagnostic metadata
python main.py --schema-text "Table users(id, name, age, city)" --request "Show all users older than 25" --verbose-json
```

### 5. Run Automated Tests
```bash
python -m pytest -v
```
