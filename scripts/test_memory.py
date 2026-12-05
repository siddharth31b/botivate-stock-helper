"""Interactive CLI script to manually test Groq + LangGraph MemorySaver."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm import GroqConfigurationError, redact_secrets  # noqa: E402
from agent.runtime import create_stock_runtime  # noqa: E402
from agent.service import ChatServiceError, chat  # noqa: E402
from agent.tracing import collect_sensitive_env_secrets  # noqa: E402

EXIT_COMMANDS = frozenset({"exit", "quit", "/exit", "/quit"})


def _format_cli_error(exc: Exception) -> str:
    """Convert an exception to text with all configured API key secrets redacted."""
    return redact_secrets(str(exc), collect_sensitive_env_secrets())


def main() -> int:
    """Run an interactive multi-turn chat loop sharing one stable thread_id."""
    try:
        graph = create_stock_runtime()
    except GroqConfigurationError as exc:
        print(f"[FAIL] Configuration error: {_format_cli_error(exc)}")
        return 1
    except Exception as exc:
        print(f"[FAIL] Failed to initialize runtime ({type(exc).__name__}): {_format_cli_error(exc)}")
        return 1

    thread_id = f"manual-session-{uuid.uuid4().hex[:8]}"
    print("Botivate Stock Helper – Manual Memory Test")
    print(f"Session thread_id: {thread_id}")
    print("Type 'exit' or 'quit' to end the session.\n")

    while True:
        try:
            user_input = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            return 0

        if not user_input:
            continue

        if user_input.lower() in EXIT_COMMANDS:
            print("Session ended.")
            return 0

        try:
            reply = chat(user_input, thread_id=thread_id, graph=graph)
            print(f"\nAssistant: {reply}\n")
        except (ValueError, GroqConfigurationError, ChatServiceError) as exc:
            print(f"\n[ERROR] {_format_cli_error(exc)}\n")
        except Exception as exc:
            print(f"\n[ERROR] Unexpected error ({type(exc).__name__}): {_format_cli_error(exc)}\n")


if __name__ == "__main__":
    sys.exit(main())
