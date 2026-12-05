# Botivate Stock Helper – Architecture Reference

---

## 1. High-Level Architecture & User Message Flow

Botivate Stock Helper is a local-first conversational inventory assistant built on an explicit **LangGraph `StateGraph`** (not `create_react_agent`), **LangChain inventory tools**, **Groq (`ChatGroq`)**, **in-process `MemorySaver` checkpointing**, and a **Streamlit web UI**.

```mermaid
flowchart TD
    ui["Streamlit UI (app.py)"] -->|"prompt + thread_id"| svc["Service Layer (agent/service.py)"]
    svc -->|"snapshot IDs + config.configurable.thread_id"| START(["START"])
    START --> agent["agent node (ChatGroq + SYSTEM_PROMPT + bound tools)"]
    agent -->|"non-tool reply with Devanagari -> 1 rewrite"| fix["Bounded Script Guard (_maybe_correct_script_response)"]
    fix --> END(["END"])
    agent -->|"route_tools: tool_calls present"| tools["tools node (ToolNode)"]
    agent -->|"route_tools: clean text reply"| END
    tools -->|"load_products() per call"| csv[("data/products.csv")]
    tools -->|"ToolMessages + fixed edge"| agent
    agent -.->|"checkpoints clean turn state"| mem[("MemorySaver (RAM)")]
    tools -.->|"checkpoints ToolMessages"| mem
    svc -->|"on failure: RemoveMessage as_node='agent'"| mem
    END --> svc
    svc -->|"ChatTurnResult(reply, tools_used) or ChatServiceError"| ui
```

### End-to-End Turn Lifecycle

1. The user submits text via `st.chat_input()` or clicks a starter question button (`pending_prompt`).
2. `app.py` immediately clears the welcome slot (`empty_slot.empty()`), renders the user message inside `chat_container`, and displays a synchronous inline loading status inside `response_slot = st.empty()`.
3. `send_chat_turn()` retrieves the cached compiled graph via `get_cached_stock_graph()` and calls `agent_service.chat_with_metadata(prompt, thread_id=..., graph=...)`.
4. `agent/service.py` snapshots pre-turn checkpoint IDs, invokes the compiled `StateGraph` under `configurable.thread_id`, validates the final assistant reply (`_extract_latest_ai_text`), and extracts actual current-turn executed tool names (`_extract_current_turn_tools`).
5. Inside the graph, `agent_node` prepends `SYSTEM_PROMPT`, calls `ChatGroq`, loops through `ToolNode(STOCK_TOOLS)` if tool calls are emitted, and runs `_maybe_correct_script_response()` on the final non-tool reply before returning to LangGraph state.
6. `app.py` replaces `response_slot` in-place with the assistant text, renders a compact `🔧 Tool used:` caption below that reply if tools executed, and saves `{"role": "assistant", "content": ..., "tools_used": [...]}` into `st.session_state["messages"]`.

---

## 2. Language Resolution & System Prompt (`agent/graph.py`)

### System Prompt & Out-of-Scope Policy

`SYSTEM_PROMPT` defines strict domain boundaries alongside a two-mode language policy:

- **Allowed domain:** Hardware product names, SKUs, INR prices, stock quantities, order-quantity availability, low-stock lists, reorder levels, and contextual follow-up queries.
- **Strict out-of-scope policy:** Unrelated requests (poems, jokes, stories, general trivia, programming help) must **not** invoke tools and politely decline with `OUT_OF_SCOPE_RESPONSE`:
  > *"I'm sorry, I can only help with product information, prices, stock levels, availability, and reorder-related questions."*
- **Two supported output modes only:**
  1. **English** (`"english"`)
  2. **Roman Hinglish** (`"hinglish"` — Hindi written using English/Roman A–Z letters mixed with natural inventory terms such as `stock`, `price`, `units`, `reorder level`, `available`)
- **Devanagari prohibition:** `SYSTEM_PROMPT` explicitly forbids generating Devanagari Hindi characters (`हिंदी अक्षर`) in any assistant response under any circumstance, and instructs the model to preserve exact SKUs, product names, numbers, and INR (`₹`) values verbatim.

### Per-Turn Language Resolver (`resolve_target_language`)

`resolve_target_language(text)` evaluates **only the latest `HumanMessage`** on every turn (`LanguageMode = Literal["english", "hinglish"]`):

1. Explicit English requests (`"Reply in English"`, `"answer in english"`, `"speak in english"`, `"in english"`, `"english mein"`) -> `"english"`.
2. Explicit Hinglish/Hindi requests (`"Hinglish mein batao"`, `"in hinglish"`, `"roman hinglish"`, `"hindi mein"`, etc.) -> `"hinglish"`.
3. Unexpected Devanagari input (`contains_devanagari(text)`) -> `"hinglish"` (for example, `"BRG-6205 का स्टॉक कितना है?"` maps to Roman Hinglish).
4. Otherwise, two-tier token scoring checks `_STRONG_ROMAN_HINDI_WORDS` and `_SECONDARY_ROMAN_HINDI_WORDS` (preventing false positives on English words like `"main"` when used without Hindi grammar) -> `"hinglish"` or `"english"`.

`is_roman_hinglish_request(text)` wraps `resolve_target_language(text) == "hinglish"`.

---

## 3. LangGraph Agent & `ToolNode` Execution (`agent/state.py`, `agent/graph.py`)

### State Schema (`agent/state.py`)

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

LangGraph's `add_messages` reducer appends `HumanMessage`, `AIMessage`, and `ToolMessage` records across supersteps, assigns UUIDs to messages missing an `id`, and supports ID-based deletion (`RemoveMessage`).

### Custom `StateGraph` (`create_stock_graph`)

`create_stock_graph(model, checkpointer=None, *, system_prompt=SYSTEM_PROMPT)`:

1. Validates that `model` exposes callable `bind_tools` and binds `STOCK_TOOLS`.
2. Registers two nodes: `"agent"` (`agent_node`) and `"tools"` (`ToolNode(STOCK_TOOLS)`).
3. Wires edges explicitly:
   - `START -> "agent"`
   - Conditional edges from `"agent"` via `route_tools`: `"tools"` when the latest message is an `AIMessage` with non-empty `.tool_calls`, otherwise `END` (`"__end__"`).
   - Fixed edge `"tools" -> "agent"`.
4. Compiles via `workflow.compile(checkpointer=checkpointer)`.

### Dynamic System Prompt Injection

`_build_model_messages(state["messages"], system_prompt)` dynamically prepends `[SystemMessage(content=system_prompt)]` only when invoking the model (unless already present at index 0), keeping `MemorySaver` checkpoints free of duplicated system instructions.

---

## 4. Inventory Tools & CSV Data Flow (`agent/tools.py`, `data/products.csv`)

### Registered Tools (`STOCK_TOOLS`)

Three read-only `@tool` functions validate arguments via strict Pydantic schemas (`StrictStr` / `StrictInt`) and attach `handle_validation_error` formatters so malformed LLM arguments return controlled error dictionaries rather than crashing `ToolNode`:

1. **`get_product(sku_or_name: str)` (`GetProductInput`):** Exact case-insensitive SKU (`normalize_sku`) or whitespace/case-normalized name (`normalize_name`) lookup returning `sku`, `name`, `price_inr`, `stock_qty`, `reorder_level`, and `low_stock`, or `"not_found"` / `"error"`.
2. **`list_low_stock()` (`ListLowStockInput`):** Evaluates `stock_qty < reorder_level` across all rows and returns `low_stock_count` and matching items.
3. **`check_availability(name: str, qty: int)` (`CheckAvailabilityInput`):** Rejects non-strings, booleans, and `qty <= 0`, looks up the item, and computes `available = stock_qty >= qty` without modifying inventory.

### CSV Reads & Validation (`load_products`, `data/validate_data.py`)

- **Fresh per-call reads:** `load_products()` reads `data/products.csv` (`PRODUCTS_CSV_PATH`) via Python's stdlib `csv.reader` on every tool invocation with no in-memory catalog caching.
- **Parser & integrity rules:** Enforces UTF-8 readability, exact header presence (`sku`, `name`, `price_inr`, `stock_qty`, `reorder_level`), no duplicate columns or ragged rows, non-empty identifiers, normalized unique SKUs and names, strict finite `price_inr > 0` (`parse_positive_price`), integer `stock_qty >= 0`, and integer `reorder_level >= 1`.
- **Standalone validator (`data/validate_data.py`):** Runs 13 checks including exact 20-product row count, schema/numeric constraints, mandatory `BRG-6205` values (`Ball Bearing 6205`, `₹85`, stock `12`, reorder `50`), V-Belt stock `>= 25`, and multiple low-stock records (`>= 2`; currently `7`).

---

## 5. Roman Hinglish Script Validation & Bounded Correction (`agent/graph.py`)

To prevent live LLM runs from slipping into Devanagari script on Roman Hinglish or unexpected Devanagari inputs, `agent_node` runs [`_maybe_correct_script_response()`](../agent/graph.py#L340-L394) immediately after `model_with_tools.invoke(prompt_messages)`:

1. **Non-intrusive guards:**
   - **Tool calls untouched:** If `response` is not an `AIMessage` or has non-empty `.tool_calls`, it returns immediately so `ToolNode` executes normally.
   - **Zero overhead on clean replies:** `extract_ai_text(response)` extracts response text cleanly (reused by `agent/service.py`). If `contains_devanagari(draft_text)` is `False`, the response is returned unchanged with zero additional model calls.
2. **Bounded single correction pass:**
   - Resolves `target_mode = resolve_target_language(_latest_human_text(state_messages))` (`"hinglish"` or `"english"`).
   - Builds a self-contained single-turn rewrite request via `_build_script_correction_messages()`, passing `SYSTEM_PROMPT`, the latest user message, any tool JSON outputs emitted since that `HumanMessage` (`_current_turn_tool_outputs()`), and the Devanagari draft, explicitly prohibiting Devanagari characters and requiring verbatim preservation of SKUs, names, numbers, and prices.
   - Invokes `correction_invoker` (preferring unbound `model.invoke` when callable so no extra `tool_calls` schema is sent) **strictly once**—no loops and no recursion.
3. **Clean memory & unbreakable non-Devanagari fallback:**
   - Because validation happens inside `agent_node` *before* returning `{"messages": [validated]}`, neither the Devanagari draft nor the internal rewrite prompt is ever appended to `AgentState` or persisted in `MemorySaver`.
   - If the single correction attempt raises an exception, returns tool calls, or returns empty/Devanagari output, `_maybe_correct_script_response()` logs a secret-free `WARNING` and returns `_SAFE_FALLBACK_BY_MODE[target_mode]` (never Devanagari and never leaking exception details).

---

## 6. Conversation Memory & Failed-Turn Rollback (`agent/runtime.py`, `agent/service.py`)

### In-Process `MemorySaver` & Thread Lifecycle

- `create_memory_saver()` constructs a `MemorySaver` (`langgraph.checkpoint.memory`); `create_stock_runtime(model=None, checkpointer=None)` pairs `create_groq_model()` and `MemorySaver` inside `create_stock_graph()`.
- `chat_with_metadata()` / `chat()` reuse caller-provided graphs or `_get_default_graph()` (protected by `_RUNTIME_LOCK`), passing `config = {"configurable": {"thread_id": clean_thread_id}}`.
- In `app.py`, `init_session_state()` generates one UUID4 `thread_id` per conversation, and **New Chat** calls `reset_conversation()` to rotate to a new non-repeating `thread_id` and clear UI messages without resetting the cached graph or other threads.
- **Process-RAM scope:** Checkpoints exist strictly in process memory and reset on server restart or across separate worker processes.

### Failed-Turn Rollback & Limitations

1. Before `active_graph.invoke(...)`, `_snapshot_message_ids()` reads `graph.get_state(config)` to record `pre_turn_ids`.
2. On any exception (`ValueError`, `GroqConfigurationError`, `ChatServiceError`, or `Exception`), all exception handlers call `_rollback_failed_turn(active_graph, config, pre_turn_ids)`:
   - Finds all message IDs added after `pre_turn_ids` (covering the turn's `HumanMessage`, any partial `AIMessage(tool_calls)`, and any intermediate `ToolMessage`s).
   - Removes them with `graph.update_state(config, {"messages": [RemoveMessage(id=msg_id) for msg_id in added_ids]}, as_node="agent")`, which re-evaluates `route_tools` on the restored pre-turn state and resets `next=()` cleanly for subsequent same-thread retries.

**Known memory/rollback limitations:**
- If pre-turn `get_state` raises in `_snapshot_message_ids()`, a secret-free `WARNING` (thread ID + exception class name only) is logged and rollback is skipped for that turn so healthy turns are not blocked.
- If `update_state()` raises inside `_rollback_failed_turn()`, a `WARNING` is logged while the caller error still propagates, which can leave partial messages in `MemorySaver` while the UI pops the prompt.
- **Shared-`thread_id` concurrency:** `_RUNTIME_LOCK` guards only `_DEFAULT_GRAPH` creation; `chat_with_metadata()` / `chat()` do not serialize concurrent requests on the same `thread_id`. Sequential single-session Streamlit runs are unaffected, but concurrent multi-user/API callers sharing a `thread_id` require per-`thread_id` locking around `snapshot -> invoke -> rollback`.

---

## 7. Per-Turn Tool Attribution (`agent/service.py`, `app.py`)

### Service Extraction (`chat_with_metadata`, `ChatTurnResult`, `_extract_current_turn_tools`)

- `chat_with_metadata(message, thread_id, graph=None)` returns `ChatTurnResult(reply: str, tools_used: tuple[str, ...])`, while `chat(...) -> str` delegates to it for backwards compatibility.
- `_extract_current_turn_tools(result)` extracts executed tool names solely from LangGraph state—**never** by parsing assistant reply text:
  1. Walks backward from the end of `result["messages"]` until hitting the latest `HumanMessage` (`break`), then reverses that slice. Because earlier turns sit before the latest `HumanMessage`, previous-turn tools can never leak onto a memory-only follow-up or clarification turn.
  2. Iterates over the current-turn slice in chronological order, recording `ToolMessage.name` (falling back to current-turn `AIMessage.tool_calls` mapped by `tool_call_id` only if `ToolMessage.name` is empty).
  3. Deduplicates names via a `seen` set while preserving exact execution order, returning only tool name strings (never `ToolMessage.content` payloads).

### UI Storage & Display (`app.py`)

- `send_chat_turn()` calls `agent_service.chat_with_metadata()` (preserving fallback compatibility when tests monkeypatch `agent_service.chat`).
- In `_process_prompt()`, each assistant entry appended to `st.session_state["messages"]` stores `{"role": "assistant", "content": turn.reply, "tools_used": list(turn.tools_used)}`.
- Both `_process_prompt()` (live turn) and `main()` (history replay) call `_render_tools_used(tools_used)`, which uses `format_tools_used()`:
  - `()` -> renders nothing (no caption on clarifications, memory-only turns, or out-of-scope refusals).
  - 1 tool -> `st.caption("🔧 Tool used: get_product")`.
  - Multiple tools -> `st.caption("🔧 Tools used: list_low_stock, get_product")`.

---

## 8. Streamlit Rendering, Layout Stability & Loading Behavior (`app.py`)

`app.py` structures element generation so Turn 1, Turn 2, and subsequent turns avoid delta index shifts, transient height bounces, and stale trailing nodes:

- **Early bottom input registration:** `main()` calls `user_input = st.chat_input(...)` at top-level `st` *before* rendering containers or blocking on Groq, so Streamlit places it in `RootContainer.BOTTOM` immediately at the start of every rerun.
- **Fixed empty-state and history slots:** `empty_slot = st.empty()` and `chat_container = st.container()` sit in fixed main-container slots. When `active_prompt` (`pending_prompt` or `user_input`) is present—even on Turn 1—`empty_slot.empty()` clears the welcome state immediately so Turn 2 never removes 10 leading blocks or shifts previous messages upward.
- **In-place immediate loading indicator:** `_process_prompt()` opens `response_slot = st.empty()` inside `st.chat_message("assistant")` and writes an inline CSS loading indicator (`.botivate-status` / `.botivate-spinner`, `"Checking inventory..."`) synchronously at `t = 0`, replacing Streamlit's `0.5s`-delayed `st.spinner()` transient (`8rem` empty block -> spinner -> text oscillation). Once `send_chat_turn()` finishes, `response_slot.markdown(turn.reply)` replaces the loading slot in-place and `_render_tools_used()` appends the caption directly beneath (matching history replay child positions 1-for-1).
- **Viewport stability CSS:** `_apply_responsive_styles()` keeps `.block-container` max-width at `860px` with `scrollbar-gutter: stable` on `[data-testid="stAppScrollToBottomContainer"]` so Windows scrollbars do not shift centered content horizontally.

---

## 9. Groq Integration, Error Handling & Security Boundaries (`agent/llm.py`, `agent/service.py`, `app.py`)

### Groq Factory (`agent/llm.py`)

`create_groq_model(...)` loads `.env` via `python-dotenv` (`override=False`), enforces non-empty non-placeholder `GROQ_API_KEY` (`GroqConfigurationError`), wraps credentials in Pydantic `SecretStr`, resolves `GROQ_MODEL` (default `DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"`), validates `GROQ_TEMPERATURE` in `[0.0, 2.0]` (default `0.2`), and configures `ChatGroq` with `DEFAULT_MAX_RETRIES = 2`.

### Layered Error & Secret Boundaries

| Boundary | Module | Mechanism & Security Guarantee |
| :--- | :--- | :--- |
| **Tools / CSV** | `agent/tools.py` | Catches `ProductLookupError`, `ProductDatabaseError`, and Pydantic input errors via `handle_validation_error`; returns structured status dicts to `agent_node` without exposing raw stack traces. |
| **LLM Config** | `agent/llm.py` | Raises `GroqConfigurationError` on missing/placeholder keys/models or invalid temperature; wraps key in `SecretStr` and scrubs configured secrets via `redact_secret()` / `redact_secrets()` (`[REDACTED]`). |
| **Opt-in Tracing Guard** | `agent/tracing.py` | Loads `.env` (`override=False`), keeps LangSmith disabled by default unless `LANGSMITH_TRACING` is validly `true` with a non-placeholder `LANGSMITH_API_KEY`, neutralizes legacy `LANGCHAIN_TRACING*`/`LANGCHAIN_HANDLER`, defaults `LANGSMITH_HIDE_*` privacy flags to `"true"` when tracing is active, and performs zero network calls. |
| **Script Correction & Memory** | `agent/graph.py`, `agent/service.py` | Logs only exception type/thread ID (never exception payloads or secrets) at `WARNING` if snapshot, rollback, or script correction fails; failed turns roll back via `RemoveMessage` before re-raising. |
| **Runtime Error Classification** | `agent/llm.py`, `agent/service.py` | `classify_groq_error()` maps Groq SDK exceptions and error bodies into `auth_error`, `rate_limit`, `model_not_found`, `network_error`, `server_error`, or `service_error`; scrubs `GROQ_API_KEY`, `LANGSMITH_API_KEY`, and `LANGCHAIN_API_KEY` (`collect_sensitive_env_secrets()` + `redact_secrets()`) before logging or raising `ChatServiceError`. |
| **Streamlit UI** | `app.py` | `format_safe_error()` converts exceptions into plain-language alerts without revealing API keys, environment variables, raw `ToolMessage` payloads, or tracebacks, while popping failed user prompts from `session_state["messages"]`. |

---

## 10. Optional LangSmith Tracing & Privacy Architecture (`agent/tracing.py`, `agent/runtime.py`, `agent/service.py`)

### Integration Design (Opt-In & Disabled by Default)

- **Native callback propagation without graph modifications:** LangGraph (`StateGraph`) and LangChain (`ChatGroq`, `ToolNode`, and nested bounded script-correction calls inside `agent_node`) propagate run trees, parent/child span IDs, `thread_id` metadata, and callbacks automatically through LangChain's built-in tracing hooks when `LANGSMITH_TRACING=true`. Neither `agent/graph.py` nor `agent/tools.py` creates manual LangSmith clients or `@traceable` wrappers.
- **Pre-flight configuration (`configure_langsmith_tracing()`):**
  - Invoked at the start of `create_stock_runtime()` in `agent/runtime.py` (covering both default Groq runtimes and injected-model runtimes) and inside `chat_with_metadata()` in `agent/service.py` before graph invocation.
  - Loads `.env` safely via `python-dotenv` (`override=False`) and resolves `ENV_PATH` cleanly without overwriting shell environment variables or mutating `os.environ` when custom test mappings are supplied.
  - Keeps tracing **disabled by default** when `LANGSMITH_TRACING` is unset or explicitly falsy (`false`, `0`, `no`, `off`), and treats invalid boolean strings safely as disabled (`"false"`) with a warning.
  - Validates `LANGSMITH_API_KEY` is non-empty and non-placeholder (ignoring quotes/whitespace); if missing, blank, or placeholder while tracing is requested, disables tracing cleanly (`LANGSMITH_TRACING=false`) and logs a secret-free warning without spawning any client or making network requests.
  - Neutralizes legacy `LANGCHAIN_TRACING` / `LANGCHAIN_HANDLER` / conflicting `V2` flags so deprecated v1 flags cannot activate unintended tracing or raise `RuntimeError` inside `langchain_core.callbacks.manager`.
  - Uses standard public `LANGSMITH_*` environment variables only—no direct `langsmith.Client` instantiation or private internal hooks in production code. `LANGSMITH_ENDPOINT` is not required for standard LangSmith Cloud.

### Data Exposure, Privacy Controls & Streamlit Cache Behavior

- **Data potentially transmitted when `LANGSMITH_TRACING=true`:** Prompts (`HumanMessage`), multi-turn `AgentState` history for the active `thread_id`, `SYSTEM_PROMPT`, LLM completions (plus intermediate bounded script-correction prompts/drafts when triggered), inventory tool names, tool arguments, tool JSON results from `data/products.csv`, usage metadata, and runtime environment details. API keys (`GROQ_API_KEY`, `LANGSMITH_API_KEY`, `LANGCHAIN_API_KEY`) are never passed as model inputs and are scrubbed by `redact_secrets()` across logs and exceptions.
- **Privacy-first defaults (`LANGSMITH_HIDE_*`):** `.env.example` sets `LANGSMITH_HIDE_INPUTS=true`, `LANGSMITH_HIDE_OUTPUTS=true`, and `LANGSMITH_HIDE_METADATA=true`, and `configure_langsmith_tracing()` defaults unset hide flags fail-closed to `"true"` whenever tracing is active so trace latency/status/structure can be observed without uploading prompts, inventory payloads, or replies unless explicitly opted into (`false`).
- **How to create an API key & toggle locally:** Generate a LangSmith API key in LangSmith (`smith.langchain.com` → **Settings** → **API Keys**), set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=<your-key>` in local `.env` (plus optional `LANGSMITH_PROJECT`), and set `LANGSMITH_TRACING=false` (or remove the variables) to disable tracing.
- **Streamlit restart requirement:** Because `app.py` caches `get_cached_stock_graph()` via `@st.cache_resource` and `langsmith` caches environment lookups/client state per Python process, **restart the Streamlit server after changing `.env` settings**.
