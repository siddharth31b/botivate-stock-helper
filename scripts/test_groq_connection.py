"""Standalone Groq API connectivity check script for Botivate Stock Helper.

Loads environment variables from ``.env``, verifies configuration without revealing
credentials, sends one harmless test prompt, and classifies common API failures safely.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm import (  # noqa: E402
    DEFAULT_GROQ_MODEL,
    ENV_PATH,
    GroqConfigurationError,
    classify_groq_error,
    create_groq_model,
    redact_secrets,
)
from agent.tracing import collect_sensitive_env_secrets  # noqa: E402


def _classify_connection_error(exc: Exception, raw_key: str | None) -> str:
    """Return a safe, human-readable diagnostic without leaking credentials."""
    return classify_groq_error(exc, raw_key, extra_secrets=collect_sensitive_env_secrets())[1]


def run_connection_test() -> int:
    """Validate configuration and send a single harmless test message to Groq."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)

    raw_key = os.getenv("GROQ_API_KEY")
    raw_model = os.getenv("GROQ_MODEL")

    if not raw_key or not raw_key.strip():
        print("[FAIL] GROQ_API_KEY is missing. Add it to your local .env file.")
        return 1
    print("[PASS] GROQ_API_KEY is present (value hidden).")

    resolved_model = (raw_model or "").strip() or DEFAULT_GROQ_MODEL
    print(f"[PASS] GROQ_MODEL is set to: {resolved_model}")

    try:
        model = create_groq_model(load_env=False)
    except GroqConfigurationError as exc:
        safe_err = redact_secrets(str(exc), [raw_key, *collect_sensitive_env_secrets()])
        print(f"[FAIL] Configuration error: {safe_err}")
        return 1

    try:
        response = model.invoke(
            [HumanMessage(content="Reply with 'Connection successful.' and nothing else.")]
        )
    except Exception as exc:
        print(f"[FAIL] {_classify_connection_error(exc, raw_key)}")
        return 1

    content = getattr(response, "text", getattr(response, "content", ""))
    preview = str(content).strip()
    print("[PASS] Groq API connection succeeded.")
    print(f"Model response: {preview or '(empty response)'}")
    return 0


def main() -> int:
    """CLI entry point."""
    return run_connection_test()


if __name__ == "__main__":
    sys.exit(main())
