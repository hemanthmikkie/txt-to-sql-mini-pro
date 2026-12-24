"""Streamlit web application for schema-grounded Natural Language to SQL generation."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from src.generator import (
    DEFAULT_GEMINI_MODEL,
    PROVIDER_PRESETS,
    SUPPORTED_GEMINI_MODELS,
    GenerationError,
    TextToSQLGenerator,
)
from src.samples import SAMPLE_DATASETS, build_sample_sqlite_connection
from src.schema_parser import SchemaParseError, parse_schema

st.set_page_config(
    page_title="Schema-Grounded Text-to-SQL",
    page_icon="🗄️",
    layout="wide",
)

st.title("🗄️ Schema-Grounded Text-to-SQL Assistant")
st.caption(
    "Turn plain-English business questions into validated SQL queries and clear explanations — "
    "strictly grounded in the schema you provide, with zero assumed tables or columns."
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    provider = st.selectbox(
        "LLM Provider",
        options=["auto", "local", "gemini", "groq", "openrouter", "openai", "ollama", "custom"],
        index=0,
        help="'auto' uses Gemini when available and automatically falls back to the offline schema-grounded engine if billing/key is unavailable.",
    )

    base_url = None
    if provider == "local":
        model_name = "schema-grounded-engine"
        api_key = ""
        st.caption("Running in offline schema-grounded mode (no API billing required).")
    elif provider in {"auto", "gemini"}:
        model_name = st.selectbox(
            "Gemini Model",
            options=SUPPORTED_GEMINI_MODELS,
            index=SUPPORTED_GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL),
        )
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        api_key = st.text_input(
            "Gemini API Key",
            value=env_key,
            type="password",
            help="Reads GEMINI_API_KEY or GOOGLE_API_KEY from .env if set.",
        )
    else:
        preset = PROVIDER_PRESETS[provider]
        model_name = st.text_input("Model Name", value=preset["default_model"])
        if provider == "custom":
            base_url = st.text_input("OpenAI-Compatible Base URL", value="http://localhost:11434/v1")
        elif preset["base_url"]:
            base_url = st.text_input("Endpoint Base URL", value=preset["base_url"])

        env_map = {
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "ollama": "OLLAMA_API_KEY",
            "custom": "OPENAI_API_KEY",
        }
        env_key = os.getenv(env_map[provider]) or ""
        api_key = st.text_input(
            f"{provider.title()} API Key",
            value=env_key,
            type="password",
            help=f"Reads {env_map[provider]} from .env if set (not required for local Ollama).",
        )

    dialect = st.selectbox(
        "Target SQL Dialect",
        options=["PostgreSQL", "SQLite", "MySQL", "Standard ANSI SQL"],
        index=0,
    )

    st.divider()
    st.subheader("📚 Sample Business Schemas")
    sample_choice = st.selectbox(
        "Load a preset schema",
        options=["Custom (Paste Your Own)"] + list(SAMPLE_DATASETS.keys()),
        index=1,
    )

    active_sample = SAMPLE_DATASETS.get(sample_choice)
    if active_sample:
        st.info(active_sample.description)

# Initialize session state for schema & prompt
if "schema_text" not in st.session_state or st.session_state.get("last_sample") != sample_choice:
    st.session_state["last_sample"] = sample_choice
    if active_sample:
        st.session_state["schema_text"] = active_sample.ddl
    elif "schema_text" not in st.session_state:
        st.session_state["schema_text"] = ""

if "nl_request" not in st.session_state:
    st.session_state["nl_request"] = (
        active_sample.valid_questions[0] if active_sample else ""
    )

# --- Main Two-Column Layout ---
col_schema, col_query = st.columns([1.05, 1.0], gap="large")

with col_schema:
    st.subheader("1. Explicit Database Schema")
    schema_text = st.text_area(
        "Paste SQL DDL (CREATE TABLE ...), JSON schema, or table(col TYPE) shorthand:",
        value=st.session_state["schema_text"],
        height=310,
        key="schema_editor",
    )
    st.session_state["schema_text"] = schema_text

    parsed_schema = None
    parse_error = None
    try:
        parsed_schema = parse_schema(schema_text, dialect=dialect)
    except SchemaParseError as exc:
        parse_error = str(exc)

    if parse_error:
        st.error(f"Schema Parse Error: {parse_error}")
    elif parsed_schema:
        with st.expander(
            f"✅ Parsed Schema Explorer ({len(parsed_schema.tables)} tables recognized)",
            expanded=False,
        ):
            for tbl in parsed_schema.tables:
                st.markdown(f"**`{tbl.name}`**")
                rows = [
                    {
                        "Column": c.name,
                        "Type": c.data_type,
                        "Key / Ref": (
                            "PK"
                            if c.is_primary_key
                            else (f"FK -> {c.references}" if c.references else "")
                        ),
                        "Nullable": "Yes" if c.nullable else "No",
                        "Notes": c.description or "",
                    }
                    for c in tbl.columns
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with col_query:
    st.subheader("2. Business Request")

    if active_sample:
        with st.expander("💡 Try Sample Questions (Valid & Schema-Trap Tests)", expanded=True):
            st.markdown("**Answerable from schema:**")
            for idx, q in enumerate(active_sample.valid_questions):
                if st.button(q, key=f"valid_q_{idx}", width="stretch"):
                    st.session_state["nl_request"] = q

            st.markdown("**Out-of-schema traps (should refuse without guessing):**")
            for idx, q in enumerate(active_sample.trap_questions):
                if st.button(f"⚠️ {q}", key=f"trap_q_{idx}", width="stretch"):
                    st.session_state["nl_request"] = q

    nl_request = st.text_area(
        "What information do you need from the database?",
        value=st.session_state["nl_request"],
        height=120,
        placeholder="e.g., Show total revenue and order count by product category.",
    )
    st.session_state["nl_request"] = nl_request

    generate_clicked = st.button(
        "🚀 Generate Grounded SQL",
        type="primary",
        width="stretch",
        disabled=parsed_schema is None or not nl_request.strip(),
    )

# --- Generation & Output Section ---
if generate_clicked and parsed_schema is not None:
    with st.spinner(f"Analyzing intent & grounding against schema ({provider})..."):
        try:
            effective_provider = (
                "local"
                if provider == "auto" and st.session_state.get("gemini_billing_blocked")
                else provider
            )
            generator = TextToSQLGenerator(
                provider=effective_provider,
                model=model_name,
                api_key=api_key.strip() or None,
                base_url=base_url.strip() if isinstance(base_url, str) and base_url.strip() else None,
            )
            result = generator.generate(nl_request, parsed_schema)
            if "(auto-fallback)" in result.model_used:
                st.session_state["gemini_billing_blocked"] = True
            st.session_state["last_result"] = result
        except (GenerationError, ValueError) as exc:
            err_msg = str(exc)
            st.error(f"Generation failed: {err_msg}")
            if "free tier is not available for this project" in err_msg.lower():
                st.info(
                    "Your Google Cloud / AI Studio project has the Gemini API free tier disabled. "
                    "Either enable billing at https://aistudio.google.com/billing, use an API key from "
                    "an enabled project, or switch **LLM Provider** in the sidebar to **groq**, "
                    "**openrouter**, **openai**, or local **ollama**."
                )
            st.session_state.pop("last_result", None)

result = st.session_state.get("last_result")
if result is not None:
    st.divider()
    st.subheader("3. Generated Output & Verification")

    if result.status == "success":
        st.success(f"Status: **SUCCESS** · Grounded & Validated · Dialect: `{result.dialect}` · Model: `{result.model_used}`")
    elif result.status == "insufficient_schema":
        st.warning(f"Status: **INSUFFICIENT SCHEMA** · Refused to assume unstated schema details · Model: `{result.model_used}`")
    elif result.status == "ambiguous_request":
        st.warning(f"Status: **AMBIGUOUS REQUEST** · Needs clarification · Model: `{result.model_used}`")
    else:
        st.error(f"Status: **VALIDATION FAILED** · Guardrail blocked ungrounded SQL · Model: `{result.model_used}`")

    st.markdown(f"**Understood Intent:** {result.intent_summary}")
    st.markdown(f"**Business Explanation:** {result.explanation}")

    if result.sql_query:
        st.markdown("**Generated SQL Query:**")
        st.code(result.sql_query, language="sql")

    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
        st.markdown("**Tables Used:**")
        if result.tables_used:
            st.write(", ".join(f"`{t}`" for t in result.tables_used))
        else:
            st.write("_None_")

        st.markdown("**Conditions Applied:**")
        if result.conditions_applied:
            for cond in result.conditions_applied:
                st.write(f"- `{cond}`")
        else:
            st.write("_None_")

    with meta_col2:
        if result.missing_details:
            st.markdown("**Missing Schema Details / Clarifications Needed:**")
            for item in result.missing_details:
                st.write(f"- {item}")
        if result.assumptions_avoided:
            st.markdown("**Assumptions Deliberately Avoided:**")
            for item in result.assumptions_avoided:
                st.write(f"- {item}")

    with st.expander("📦 Expected JSON Output Schema", expanded=True):
        st.json(result.to_expected_dict())

    if result.validation is not None:
        with st.expander("🛡️ Deterministic Schema Guardrail Report"):
            st.json(result.validation.model_dump())

    with st.expander("🔗 LangChain 11-Step LCEL Workflow Graph (Grandalf)"):
        from src.langchain_pipeline import get_workflow_ascii_diagram

        st.code(get_workflow_ascii_diagram(), language="text")

    # Optional: Run against sample SQLite DB when active sample is loaded and dialect is SQLite-compatible
    if result.status == "success" and result.sql_query and active_sample is not None:
        if st.button("▶️ Execute Query on Sample In-Memory SQLite Data"):
            try:
                conn = build_sample_sqlite_connection(active_sample)
                df = pd.read_sql_query(result.sql_query, conn)
                conn.close()
                st.dataframe(df, width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(
                    f"Could not execute directly in SQLite (this can happen if a non-SQLite dialect such as PostgreSQL was selected): {exc}"
                )
