"""Generative AI Text-to-SQL engine with strict schema grounding and post-generation validation."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import sqlparse
from dotenv import load_dotenv

from src.local_engine import generate_local_grounded_sql
from src.models import DatabaseSchema, LLMOutputSchema, TextToSQLResult
from src.prompts import SYSTEM_INSTRUCTION, build_user_prompt
from src.sql_validator import validate_sql_against_schema

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
SUPPORTED_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
]
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
PROVIDER_PRESETS = {
    "auto": {"default_model": DEFAULT_GEMINI_MODEL, "base_url": None},
    "local": {"default_model": "schema-grounded-engine", "base_url": None},
    "gemini": {"default_model": DEFAULT_GEMINI_MODEL, "base_url": None},
    "openai": {"default_model": DEFAULT_OPENAI_MODEL, "base_url": None},
    "groq": {"default_model": "llama-3.3-70b-versatile", "base_url": "https://api.groq.com/openai/v1"},
    "openrouter": {"default_model": "meta-llama/llama-3.3-70b-instruct:free", "base_url": "https://openrouter.ai/api/v1"},
    "ollama": {"default_model": "qwen2.5-coder:7b", "base_url": "http://localhost:11434/v1"},
    "custom": {"default_model": "gpt-4o-mini", "base_url": ""},
}


class GenerationError(RuntimeError):
    """Raised when an LLM call fails or returns an unparseable payload."""


def _extract_json_text(raw_text: str) -> str:
    """Strip optional markdown code fences and isolate the JSON object."""
    text = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _extract_interaction_text(interaction: Any) -> str:
    """Extract text output from a google-genai Interaction response."""
    output_text = getattr(interaction, "output_text", None)
    if output_text:
        return str(output_text)

    outputs = getattr(interaction, "outputs", None) or []
    parts: list[str] = []
    for item in outputs:
        text = getattr(item, "text", None)
        if text:
            parts.append(str(text))
    if parts:
        return "\n".join(parts)

    steps = getattr(interaction, "steps", None) or []
    for step in reversed(steps):
        if getattr(step, "type", None) == "model_output":
            for content in getattr(step, "content", None) or []:
                text = getattr(content, "text", None)
                if text:
                    parts.append(str(text))
    return "\n".join(parts)


class TextToSQLGenerator:
    """Generates schema-grounded SQL queries and explanations from natural language."""

    def __init__(
        self,
        provider: str = "gemini",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.provider = provider.strip().lower()
        if self.provider not in PROVIDER_PRESETS:
            supported = ", ".join(PROVIDER_PRESETS)
            raise ValueError(f"Unsupported provider '{provider}'. Choose one of: {supported}.")

        preset = PROVIDER_PRESETS[self.provider]
        self.model = model or preset["default_model"]
        self.api_key = api_key
        self.base_url = base_url if base_url is not None else preset["base_url"]
        self._client = client

    def _get_gemini_client(self) -> Any:
        if self._client is not None:
            return self._client

        resolved_key = (
            self.api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        if not resolved_key:
            raise GenerationError(
                "Missing Gemini API key. Set GEMINI_API_KEY in .env or enter it in the UI."
            )

        from google import genai

        self._client = genai.Client(api_key=resolved_key)
        return self._client

    def _get_openai_client(self) -> Any:
        if self._client is not None:
            return self._client

        env_var_map = {
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "ollama": "OLLAMA_API_KEY",
            "custom": "OPENAI_API_KEY",
        }
        env_name = env_var_map.get(self.provider, "OPENAI_API_KEY")
        resolved_key = self.api_key or os.getenv(env_name)
        if not resolved_key and self.provider == "ollama":
            resolved_key = "ollama"
        if not resolved_key:
            raise GenerationError(
                f"Missing API key for {self.provider}. Set {env_name} in .env or enter it in the UI."
            )

        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": resolved_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def _call_gemini(self, prompt: str) -> LLMOutputSchema:
        client = self._get_gemini_client()
        schema_json = LLMOutputSchema.model_json_schema()

        try:
            interaction = client.interactions.create(
                model=self.model,
                input=prompt,
                system_instruction=SYSTEM_INSTRUCTION,
                response_format=schema_json,
                generation_config={"temperature": 0.0},
                store=False,
            )
        except Exception as exc:
            raise GenerationError(f"Gemini API request failed: {exc}") from exc

        raw_text = _extract_interaction_text(interaction)
        if not raw_text.strip():
            raise GenerationError("Gemini returned an empty response.")

        json_text = _extract_json_text(raw_text)
        try:
            return LLMOutputSchema.model_validate_json(json_text)
        except Exception as exc:
            raise GenerationError(f"Failed to parse structured JSON from Gemini: {exc}") from exc

    def _call_openai(self, prompt: str) -> LLMOutputSchema:
        client = self._get_openai_client()
        schema_hint = json.dumps(LLMOutputSchema.model_json_schema(), indent=2)
        try:
            response = client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": f"{SYSTEM_INSTRUCTION}\n\nOutput JSON matching this schema:\n{schema_hint}",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception as exc:
            raise GenerationError(f"OpenAI API request failed: {exc}") from exc

        raw_text = response.choices[0].message.content or ""
        if not raw_text.strip():
            raise GenerationError("OpenAI returned an empty response.")

        json_text = _extract_json_text(raw_text)
        try:
            return LLMOutputSchema.model_validate_json(json_text)
        except Exception as exc:
            raise GenerationError(f"Failed to parse structured JSON from OpenAI: {exc}") from exc

    def generate(self, user_request: str, schema: DatabaseSchema) -> TextToSQLResult:
        """Translate a natural language request into a validated, schema-grounded SQL query."""
        cleaned_request = (user_request or "").strip()
        if not cleaned_request:
            raise ValueError("Natural language request cannot be empty.")

        prompt = build_user_prompt(cleaned_request, schema)
        active_provider = self.provider
        active_model = self.model
        fallback_reason: Optional[str] = None

        if self.provider == "local":
            llm_output = generate_local_grounded_sql(cleaned_request, schema)
        elif self.provider == "auto":
            try:
                llm_output = self._call_gemini(prompt)
                active_provider = "gemini"
            except GenerationError as exc:
                fallback_reason = str(exc)
                llm_output = generate_local_grounded_sql(cleaned_request, schema)
                active_provider = "local"
                active_model = "schema-grounded-engine"
        elif self.provider == "gemini":
            llm_output = self._call_gemini(prompt)
        else:
            llm_output = self._call_openai(prompt)

        model_label = f"{active_provider}:{active_model}"
        if fallback_reason:
            model_label += " (auto-fallback)"

        if llm_output.status != "success" or not (llm_output.sql_query or "").strip():
            conditions = list(llm_output.conditions_applied)
            if not conditions and llm_output.missing_details:
                conditions = [f"UNCLEAR: {item}" for item in llm_output.missing_details]
            return TextToSQLResult(
                status=llm_output.status,
                intent_summary=llm_output.intent_summary,
                sql_query="",
                explanation=llm_output.explanation,
                tables_used=llm_output.tables_used,
                conditions_applied=conditions,
                referenced_tables=llm_output.tables_used,
                referenced_columns=llm_output.referenced_columns,
                missing_details=llm_output.missing_details,
                assumptions_avoided=llm_output.assumptions_avoided,
                validation=None,
                dialect=schema.dialect,
                model_used=model_label,
            )

        formatted_sql = sqlparse.format(
            llm_output.sql_query.strip(),
            reindent=True,
            keyword_case="upper",
        ).strip()
        if not formatted_sql.endswith(";"):
            formatted_sql += ";"

        validation = validate_sql_against_schema(formatted_sql, schema)
        if not validation.is_valid:
            missing = list(llm_output.missing_details)
            for tbl in validation.unknown_tables:
                missing.append(f"Table '{tbl}' is not present in the provided schema.")
            for col in validation.unknown_columns:
                missing.append(f"Column '{col}' is not present in the provided schema.")
            unclear_conditions = [f"UNCLEAR: {item}" for item in missing] or [
                f"UNCLEAR: {err}" for err in validation.errors
            ]

            return TextToSQLResult(
                status="validation_failed",
                intent_summary=llm_output.intent_summary,
                sql_query="",
                explanation=(
                    "The generated SQL query was blocked by the schema-grounding validator because it "
                    "referenced schema elements or operations outside your explicitly provided schema: "
                    + "; ".join(validation.errors)
                ),
                tables_used=llm_output.tables_used,
                conditions_applied=unclear_conditions,
                referenced_tables=llm_output.tables_used,
                referenced_columns=llm_output.referenced_columns,
                missing_details=missing,
                assumptions_avoided=llm_output.assumptions_avoided,
                validation=validation,
                dialect=schema.dialect,
                model_used=model_label,
            )

        return TextToSQLResult(
            status="success",
            intent_summary=llm_output.intent_summary,
            sql_query=formatted_sql,
            explanation=llm_output.explanation,
            tables_used=llm_output.tables_used,
            conditions_applied=llm_output.conditions_applied,
            referenced_tables=llm_output.tables_used,
            referenced_columns=llm_output.referenced_columns,
            missing_details=llm_output.missing_details,
            assumptions_avoided=llm_output.assumptions_avoided,
            validation=validation,
            dialect=schema.dialect,
            model_used=model_label,
        )
