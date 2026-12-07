# Botivate Stock Helper

An AI-powered hardware inventory assistant built with **LangGraph**, **LangChain**, **Groq (`ChatGroq`)**, and **Streamlit**. It answers product, price, stock, availability, and low-stock questions from a sample CSV inventory database, matches **English** or **Roman Hinglish** automatically on every turn, displays which inventory tool backed each answer, remembers conversation context within a session, and politely declines out-of-scope requests.

- **Live App:** https://botivate-stock-ai.streamlit.app
- **GitHub Repository:** https://github.com/siddharth31b/botivate-stock-helper

> **Project status:** Publicly deployed on **Streamlit Community Cloud** (https://botivate-stock-ai.streamlit.app) and verified locally with automated offline tests and CSV validation.

---

## App Preview

![Botivate Stock Helper Streamlit UI](docs/images/app-preview.jpg)

---

## Main Features

- **Real CSV inventory lookups:** Reads product records directly from `data/products.csv` on every tool call via Python's built-in `csv` module and Pydantic validation (no hardcoded catalog replies).
- **Custom LangGraph `StateGraph`:** Orchestrates `ChatGroq` (`openai/gpt-oss-120b`), bound inventory tools (`ToolNode`), conditional routing (`START -> agent -> tools/END`), and bounded script validation.
- **Two-mode per-turn language matching (English & Roman Hinglish):** Automatically detects the latest user message's language and replies in **English** or **Roman Hinglish** (never Devanagari Hindi script). Supports explicit `"Reply in English"` / `"Hinglish mein batao"` overrides, routes unexpected Devanagari input to Roman Hinglish, and runs at most one bounded script-correction pass before saving to memory if a model draft contains Devanagari.
- **Per-turn tool attribution in UI:** Captures executed LangGraph `ToolMessage` names (`get_product`, `list_low_stock`, `check_availability`) per turn—never inferred from response text—and renders a compact caption (`🔧 Tool used: ...` or `🔧 Tools used: ...`) directly beneath each tool-backed answer, omitting captions when no tool executed.
- **Session conversation memory (`MemorySaver`) & rollback:** Retains multi-turn follow-up context per conversation `thread_id` in process memory, with automatic failed-turn rollback so incomplete turns do not corrupt thread history or the UI.
- **Strict domain guardrails:** Answers product, price, stock, availability, and reorder questions while politely refusing unrelated prompts without calling tools.
- **Stable Streamlit chat UI:** Uses fixed layout slots (`empty_slot` + `chat_container`), early `st.chat_input()` bottom registration, `scrollbar-gutter: stable`, an immediate inline CSS loading indicator (`Checking inventory...`) replaced in-place, starter prompts, **New Chat** thread reset, and secret-redacted error banners.

---

## Technology Stack

| Layer | Technology | Role | Version (Verified) |
| :--- | :--- | :--- | :--- |
| Language | Python | Core runtime (`.python-version`, supports `>=3.11, <4.0`) | `3.12.10` |
| Agent Orchestration | LangGraph | Custom `StateGraph`, `ToolNode`, `MemorySaver` | `1.2.25` |
| LLM Framework | LangChain / LangChain Core | Tool definitions and chat message types | `1.5.2` / `1.9.0` |
| Observability *(opt-in)* | LangSmith *(via `langchain-core`)* | Optional run tracing via `agent/tracing.py` *(available via `langchain-core`; not separately declared as a direct runtime dependency)* | `0.16.8` |
| LLM Provider | `langchain-groq` / `groq` | `ChatGroq` client (`openai/gpt-oss-120b`) and SDK error classification | `1.2.1` / `1.7.0` |
| Web Interface | Streamlit | Browser chat UI (`app.py`) | `1.68.0` |
| Validation & Environment | Pydantic / `python-dotenv` / stdlib `csv` | Schema validation, `.env` loading, CSV parsing | `2.14.4` / `1.2.4` |
| Testing *(dev only)* | `pytest` *(via `requirements-dev.txt`)* | Offline unit and UI test suite (`tests/`) | `9.2.0` |

---

## Project Folder Structure

```text
botivate-stock-helper/
├── .env.example                    # Environment variable template (no real secrets)
├── .gitignore                      # Excludes .venv/, .env, cache, and test artifacts
├── .python-version                 # Pinned local Python version (3.12.10)
├── README.md                       # Project documentation
├── requirements.txt                # Application runtime dependencies
├── requirements-dev.txt            # Development/test dependencies (-r requirements.txt + pytest, httpx, langsmith)
├── app.py                          # Streamlit chat UI (stable containers, inline loader, tool captions)
├── agent/
│   ├── __init__.py                 # Public package exports for the three inventory tools
│   ├── graph.py                    # Custom StateGraph, SYSTEM_PROMPT, two-mode script validator, ToolNode
│   ├── llm.py                      # ChatGroq factory, multi-secret redaction, and error classification
│   ├── runtime.py                  # Runtime wiring (tracing config + ChatGroq + StateGraph + MemorySaver)
│   ├── service.py                  # Conversation service (chat_with_metadata, chat, tool capture, rollback)
│   ├── state.py                    # AgentState TypedDict with add_messages reducer
│   ├── tools.py                    # Strict CSV loader and three @tool functions
│   └── tracing.py                  # Opt-in LangSmith config helper and privacy boolean normalization
├── data/
│   ├── products.csv                # 20-product sample hardware inventory CSV dataset
│   └── validate_data.py            # 13-check CSV integrity and business-rule validator
├── docs/
│   ├── architecture.md             # Detailed component, language, tool-attribution, and UI architecture
│   └── images/
│       └── app-preview.jpg         # Live Streamlit application screenshot for README.md
├── scripts/
│   ├── test_groq_connection.py     # Standalone Groq API connectivity check
│   └── test_memory.py              # Interactive CLI chat loop for manual MemorySaver testing
└── tests/
    ├── __init__.py
    ├── conftest.py                   # Shared autouse Streamlit resource-cache cleanup fixture
    ├── test_app.py                 # Offline Streamlit UI, layout-stability, and AppTest tests
    ├── test_graph.py               # Custom StateGraph construction, routing, and tool-loop tests
    ├── test_language_matching.py   # English/Roman Hinglish policy and bounded script-correction tests
    ├── test_llm.py                 # Groq config, temperature validation, and secret-redaction tests
    ├── test_memory.py              # MemorySaver persistence, isolation, and rollback tests
    ├── test_price_query.py         # Price lookup and safe error-handling regression tests
    ├── test_runtime.py             # Runtime factory and checkpointer tests
    ├── test_scope_guard.py         # Out-of-scope refusal, Hinglish, and tool-skipping tests
    ├── test_tool_attribution.py    # Per-turn ToolMessage extraction and UI tool-caption tests
    ├── test_tools.py               # CSV parsing, validation, and inventory tool unit tests
    └── test_tracing.py             # Offline opt-in LangSmith config, privacy, and redaction tests
```

---

## Installation & Setup

### Prerequisites

- **Python `3.12.10`** (recorded in `.python-version`; installed dependencies require Python `>=3.11, <4.0`).
- A valid **Groq API key** (`GROQ_API_KEY`).

### Windows PowerShell Setup

Open PowerShell, clone the repository, create a Python 3.12 virtual environment, and install dependencies:

```powershell
# 1. Clone and enter the project directory
git clone https://github.com/siddharth31b/botivate-stock-helper.git
cd botivate-stock-helper

# 2. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip (recommended)
python -m pip install --upgrade pip

# 4. Install runtime dependencies
pip install -r requirements.txt
```

To also install automated testing tools (`pytest`), install the development requirements instead (which include `requirements.txt`):

```powershell
pip install -r requirements-dev.txt
```

### macOS / Linux (Optional Reference)

```bash
git clone https://github.com/siddharth31b/botivate-stock-helper.git
cd botivate-stock-helper
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt       # runtime only
pip install -r requirements-dev.txt   # runtime + pytest
```

---

## Environment Configuration (Groq API)

Create your local `.env` file from `.env.example` (never commit `.env` or share real API keys):

```powershell
Copy-Item .env.example .env
```

`.env.example`:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_TEMPERATURE=0.2

# Optional LangSmith tracing
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=botivate-stock-helper

# Privacy-first defaults
LANGSMITH_HIDE_INPUTS=true
LANGSMITH_HIDE_OUTPUTS=true
LANGSMITH_HIDE_METADATA=true
```

- **`GROQ_API_KEY`** *(required)*: Your Groq API key. Missing or placeholder values raise `GroqConfigurationError`; keys are wrapped in `SecretStr` and scrubbed (`[REDACTED]`) from diagnostics and logs.
- **`GROQ_MODEL`** *(optional, default `openai/gpt-oss-120b`)*: Groq chat model ID used by `create_groq_model()` in `agent/llm.py`.
- **`GROQ_TEMPERATURE`** *(optional, default `0.2`)*: Finite sampling temperature validated in `[0.0, 2.0]`.

Optionally verify your live Groq API connection before launching the web app:

```powershell
.\.venv\Scripts\python.exe scripts\test_groq_connection.py
```

### Streamlit Community Cloud Secrets (Placeholders Only)

When deploying on Streamlit Community Cloud (**App settings -> Secrets**), configure root-level TOML secrets using quoted string values instead of committing `.env`:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_TEMPERATURE = "0.2"
```

*(To enable optional LangSmith tracing in Cloud Secrets, add `LANGSMITH_TRACING = "true"`, `LANGSMITH_API_KEY = "your_langsmith_api_key_here"`, `LANGSMITH_PROJECT = "botivate-stock-helper"`, and quoted `"true"`/`"false"` values for `LANGSMITH_HIDE_INPUTS`, `LANGSMITH_HIDE_OUTPUTS`, and `LANGSMITH_HIDE_METADATA`.)*

---

## Optional LangSmith Tracing & Privacy Controls

LangSmith observability is **completely optional and disabled by default** (`LANGSMITH_TRACING=false`). When disabled or unconfigured, no traces or external LangSmith requests are sent.

### How to Create a LangSmith API Key
1. Sign in to LangSmith (`https://smith.langchain.com`).
2. Open **Settings** -> **API Keys** -> **Create API Key** and copy your key locally (never commit it or share it).

### How to Enable Tracing Locally
Update your local `.env` file (created from `.env.example`):

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_actual_langsmith_api_key
LANGSMITH_PROJECT=botivate-stock-helper
```

- Standard LangSmith Cloud works without setting `LANGSMITH_ENDPOINT`.
- When tracing is enabled, `configure_langsmith_tracing()` defaults `LANGSMITH_PROJECT=botivate-stock-helper`, `LANGSMITH_HIDE_INPUTS=true`, `LANGSMITH_HIDE_OUTPUTS=true`, and `LANGSMITH_HIDE_METADATA=true` automatically—even if those settings are omitted from `.env`.
- If `LANGSMITH_TRACING=true` is set with a missing, blank, or placeholder `LANGSMITH_API_KEY`, `agent/tracing.py` automatically disables tracing with a warning so chat continues offline without failing.
- Legacy `LANGCHAIN_TRACING` / `LANGCHAIN_HANDLER` flags are ignored cleanly unless `LANGSMITH_TRACING=true` is set with a valid API key.
- **Important:** Because Streamlit caches the compiled runtime via `@st.cache_resource`, **restart the Streamlit app after editing `.env`** (`Ctrl+C`, then re-run `.\.venv\Scripts\streamlit.exe run app.py`).

### How to Disable Tracing
Set `LANGSMITH_TRACING=false` in `.env` (or delete the `LANGSMITH_*` lines from `.env`) and restart Streamlit.

### What Data May Be Transmitted & Privacy Controls
When `LANGSMITH_TRACING=true`, native LangChain/LangGraph callbacks can send run telemetry to LangSmith, including:
- User messages (`HumanMessage`) and multi-turn conversation history in the active `thread_id`
- `SYSTEM_PROMPT`, LLM completions, token usage metadata, and any intermediate script-correction prompts/drafts
- Inventory tool names, arguments, and returned CSV fields (`sku`, `name`, `price_inr`, `stock_qty`, `reorder_level`, availability)
- Python/package runtime metadata

`GROQ_API_KEY`, `LANGSMITH_API_KEY`, and `LANGCHAIN_API_KEY` are never sent as trace inputs and are scrubbed (`[REDACTED]`) from logs and error messages.

To protect sensitive payloads when tracing latency/status/structure, keep the **privacy-first defaults** in `.env` (which `configure_langsmith_tracing()` also applies automatically when tracing is active and those variables are omitted from `.env`, alongside defaulting `LANGSMITH_PROJECT=botivate-stock-helper`):

```dotenv
LANGSMITH_HIDE_INPUTS=true
LANGSMITH_HIDE_OUTPUTS=true
LANGSMITH_HIDE_METADATA=true
```

Change any flag to `false` locally only if you intentionally want inputs, outputs, or run metadata visible in LangSmith.

---

## Running the Streamlit Application

With `.venv` activated (or using the explicit `.venv` executable):

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

UI capabilities in `app.py`:
- **Stable chat layout & loading indicator:** Registers `st.chat_input()` before blocking calls, clears the empty-state welcome block via a fixed `st.empty()` slot immediately on Turn 1, renders an inline `Checking inventory...` indicator at `t = 0` inside `response_slot = st.empty()` and swaps it in-place with the final reply (or error banner), and keeps `scrollbar-gutter: stable` on the scroll container so Turn 2+ interactions do not flicker or jump.
- **Per-answer tool attribution:** Shows `🔧 Tool used: <tool_name>` (or `🔧 Tools used: <tool_1>, <tool_2>`) directly beneath assistant replies when tools actually executed, with no caption on no-tool turns.
- **Sidebar controls & empty-state starters:** The sidebar contains branding, the **New Chat** button (clears displayed history and rotates UUID4 `thread_id`), **What I Can Help With**, and **Active thread**; clickable starter questions appear only in the main chat empty state before the first message.
- **Safe error display:** Maps configuration, rate-limit, authentication, model, network, server, and empty-response errors to safe UI alerts without exposing API keys or tracebacks.

---

## Inventory Tools (`agent/tools.py`)

Three LangChain `@tool` functions read `data/products.csv` fresh on each call and enforce strict Pydantic input schemas (`GetProductInput`, `ListLowStockInput`, `CheckAvailabilityInput`):

1. **`get_product(sku_or_name: str)`**
   - Looks up a single product by exact case-insensitive SKU (`normalize_sku`) or whitespace-normalized product name (`normalize_name`).
   - Returns `sku`, `name`, `price_inr`, `stock_qty`, `reorder_level`, and `low_stock` (`stock_qty < reorder_level`), or a structured `"not_found"` / `"error"` dictionary.
2. **`list_low_stock()`**
   - Scans the entire CSV catalog and returns `low_stock_count` plus every item where `stock_qty < reorder_level`.
3. **`check_availability(name: str, qty: int)`**
   - Validates that `qty` is a strict positive integer (`> 0`), finds the product by SKU or name, and checks `stock_qty >= qty` without modifying inventory.

---

## LangGraph Architecture, Language Policy & Tool Attribution

### Custom `StateGraph` & Tool-Calling Flow

The agent uses an explicit `StateGraph(AgentState)` in `agent/graph.py` rather than `create_react_agent`:

```mermaid
flowchart TD
    ui["Streamlit UI (app.py)"] -->|"prompt + thread_id"| svc["chat_with_metadata() / chat() (agent/service.py)"]
    svc -->|"config.configurable.thread_id"| START(["START"])
    START --> agent["agent node (ChatGroq + bound tools + script guard)"]
    agent -->|"route_tools: tool_calls present"| tools["tools node (ToolNode)"]
    agent -->|"route_tools: no tool_calls"| END(["END"])
    tools --> agent
    agent -.->|"checkpoints clean reply"| mem[("MemorySaver (RAM)")]
    tools -.->|"checkpoints ToolMessages"| mem
    END --> svc
    svc -->|"ChatTurnResult(reply, tools_used)"| ui
```

1. **State (`AgentState`):** A `TypedDict` in `agent/state.py` holding `messages: Annotated[list[AnyMessage], add_messages]`.
2. **Agent node (`agent_node`):** Prepends `SYSTEM_PROMPT` dynamically in `_build_model_messages()` (without persisting duplicate `SystemMessage` entries into `MemorySaver`), invokes `model.bind_tools(STOCK_TOOLS)`, and validates non-tool replies via `_maybe_correct_script_response()` before emitting the final `AIMessage`.
3. **Conditional routing & `ToolNode`:** `route_tools()` sends execution to `"tools"` (`ToolNode(STOCK_TOOLS)`) when the latest `AIMessage` contains non-empty `tool_calls`, or to `END` otherwise. Tool execution always feeds back along `tools -> agent` so the model can synthesize tool JSON payloads into a clear response.

### Two-Mode Language Matching & Bounded Script Correction

- **Supported output modes only:** The assistant replies strictly in **English** or **Roman Hinglish** (Hindi written using Roman A–Z letters, mixing natural inventory terms like `stock`, `price`, `units`, `reorder level`). Devanagari Hindi characters (`हिंदी अक्षर`) are never generated in any assistant response.
- **Per-turn evaluation:** `resolve_target_language()` evaluates the latest `HumanMessage` on each turn without locking the conversation to Turn 1's language:
  - English prompt or explicit `"Reply in English"` -> English response.
  - Roman Hinglish prompt or explicit `"Hinglish mein batao"` -> Roman Hinglish response.
  - Unexpected Devanagari Hindi prompt -> Roman Hinglish response.
  - Mixed English/Roman Hinglish -> matches the dominant conversational language.
- **Bounded single-attempt correction:** If a final non-tool `AIMessage` from the model accidentally contains Devanagari characters, `_maybe_correct_script_response()` runs **at most one** rewrite call (`_build_script_correction_messages()`) inside `agent_node` before returning to LangGraph state. As a result, `MemorySaver` stores only the clean English or Roman Hinglish reply—never the Devanagari draft or internal correction prompt. If correction fails or still emits Devanagari, a safe non-Devanagari fallback message is returned without leaking exceptions.

### Per-Turn Tool Attribution

- `chat_with_metadata()` in `agent/service.py` extracts executed tool names strictly from the **current turn's `ToolMessage` records** via `_extract_current_turn_tools()` (walking backward only up to the latest `HumanMessage`), deduplicating while preserving execution order.
- Tool attribution never relies on guessing from assistant text, never exposes raw `ToolMessage` contents, never inherits tools from earlier turns, and displays no caption for clarifications, memory-only follow-ups, or out-of-scope refusals.

### Conversation Memory (`MemorySaver`) & Failed-Turn Rollback

- `create_stock_runtime()` in `agent/runtime.py` initializes one in-process `MemorySaver` instance and compiles the `StateGraph` once (cached in `app.py` via `@st.cache_resource`).
- `app.py` assigns each browser conversation a unique UUID4 `thread_id` (rotated cleanly on **New Chat**).
- Before invoking the graph, `agent/service.py` snapshots pre-turn message IDs (`_snapshot_message_ids()`) and rolls back incomplete turn messages with `RemoveMessage(..., as_node="agent")` (`_rollback_failed_turn()`) if the model or output validation fails, keeping both `MemorySaver` and the Streamlit UI consistent for retries.

### Out-of-Scope Query Handling

- `SYSTEM_PROMPT` restricts the assistant strictly to hardware products, SKUs, prices, stock quantities, availability, reorder status, and contextual inventory follow-ups.
- Unrelated requests (poems, jokes, stories, trivia, general coding help) skip tool execution and return a polite refusal:
  > *"I'm sorry, I can only help with product information, prices, stock levels, availability, and reorder-related questions."*

See [docs/architecture.md](docs/architecture.md) for a detailed module-by-module architectural reference.

---

## Example Inventory Questions

| Prompt | Expected Behavior | Tool Attribution Shown |
| :--- | :--- | :--- |
| `What is the price of BRG-6205?` | Calls `get_product("BRG-6205")` and answers `Ball Bearing 6205` at `₹85` in English. | `🔧 Tool used: get_product` |
| `BRG-6205 ka stock kitna hai?` *(Roman Hinglish)* | Calls `get_product("BRG-6205")` and replies in Roman Hinglish (`BRG-6205 ka current stock 12 units hai.`). | `🔧 Tool used: get_product` |
| `BRG-6205 का स्टॉक कितना है?` *(unexpected Devanagari)* | Calls `get_product("BRG-6205")` and replies in Roman Hinglish (`BRG-6205 ka current stock 12 units hai.`), never Devanagari. | `🔧 Tool used: get_product` |
| `Is it below the reorder level?` *(memory follow-up)* | Resolves `BRG-6205` from `MemorySaver` context (`12 < 50`). | *(None if answered from memory; `get_product` if called)* |
| `Show me all low-stock products.` | Calls `list_low_stock()` and lists all 7 low-stock products. | `🔧 Tool used: list_low_stock` |
| `Is V-Belt A42 available in quantity 20?` | Calls `check_availability("V-Belt A42", 20)` and confirms `38` units in stock (`available=True`). | `🔧 Tool used: check_availability` |
| `Aap mujhe V-Belt ki details batao.` *(clarification)* | Replies in Roman Hinglish asking for exact product name or SKU without calling tools. | *(None)* |
| `Write me a poem.` *(out-of-scope)* | Skips tools and politely explains it only helps with products and stock. | *(None)* |

---

## Product CSV Schema & Validation Rules

`data/products.csv` contains a **20-product sample CSV inventory dataset** using these exact header columns:

```text
sku,name,price_inr,stock_qty,reorder_level
```

Schema and validation rules enforced by both `agent/tools.py` (`load_products()`) and `data/validate_data.py`:
- File exists and header matches `["sku", "name", "price_inr", "stock_qty", "reorder_level"]` in order, with no duplicate header names or ragged rows.
- Exactly `20` product rows with no empty `sku`, `name`, or numeric cells.
- Case-insensitive unique SKUs (`normalize_sku`) and whitespace/case-normalized unique product names (`normalize_name`).
- `price_inr`: strict finite numeric value `> 0` (no underscores or scientific notation).
- `stock_qty`: strict ASCII integer `>= 0`.
- `reorder_level`: strict ASCII integer `>= 1`.
- Dataset business assertions checked by `data/validate_data.py`: `BRG-6205` (`Ball Bearing 6205`, price `85`, stock `12`, reorder level `50`, low-stock `True`), a V-Belt item with stock `>= 25` (`VBL-A42`, stock `38`), and at least `2` low-stock products (currently `7`: `BRG-6205`, `BRG-6306`, `NUT-M10`, `FST-ANC10`, `ELC-CON20`, `TLS-WRN12`, `IND-SEAL35`).

---

## Running Tests & Data Validation

All automated tests run offline using deterministic fake models (`requirements-dev.txt` required for `pytest`):

```powershell
# Run the full offline test suite (168 tests across 11 test modules)
.\.venv\Scripts\python.exe -m pytest -q

# Run the 13-check CSV dataset and business-rule validator
.\.venv\Scripts\python.exe data\validate_data.py
```

Optional interactive CLI session using your live Groq configuration in `.env`:

```powershell
.\.venv\Scripts\python.exe scripts\test_memory.py
```

---

## Current Limitations & Future Improvements

### Current Limitations
- **Sample CSV dataset only:** The app reads a static 20-item sample CSV (`data/products.csv`). It does **not** perform real purchases, stock updates/deductions, order placement, or external ERP integrations.
- **In-process memory only (`MemorySaver`):** Conversation checkpoints exist strictly in Python process RAM, not in a persistent database; restarting the app or scaling across multiple worker processes clears thread history.
- **Shared-`thread_id` concurrency limitation:** `agent/service.py` does not serialize concurrent calls on the same `thread_id`. Streamlit runs sequential turns on per-session UUID4 threads, so single-user UI sessions are safe, but concurrent multi-user or API requests sharing a `thread_id` could interleave or cause one failed turn's rollback to remove an overlapping committed turn.
- **Two output modes only:** Only English and Roman Hinglish outputs are supported; Devanagari output is prohibited. Live language adherence relies on `ChatGroq` (`openai/gpt-oss-120b`), backed by one bounded script-correction pass and a safe fallback notice if Devanagari still appears or correction fails.
- **Exact SKU/name matching:** `get_product` and `check_availability` match exact SKUs or exact product names (case-insensitively); unrecognized partial names or typos return structured `"not_found"` responses.
- **No authentication or dedicated production infrastructure:** The app is publicly hosted on Streamlit Community Cloud (https://botivate-stock-ai.streamlit.app), while user login, access control, and dedicated production infrastructure are not implemented.

### Future Improvements
- **Per-`thread_id` locking / thread synchronization:** Add per-`thread_id` locking around `snapshot -> invoke -> rollback` before exposing `chat()` / `chat_with_metadata()` behind concurrent web APIs or multi-worker services.
- **Durable checkpointer:** Swap `MemorySaver` for a persistent LangGraph checkpointer (`SqliteSaver` or `PostgresSaver`) so conversation history survives server restarts.
- **Transactional database backend:** Move inventory storage from `data/products.csv` to SQLite/PostgreSQL to support real stock updates, reservations, and audit logs.
- **Fuzzy / semantic product lookup:** Add fuzzy matching or catalog suggestions when users enter partial product names or minor spelling mistakes.
- **CI/CD and extended telemetry:** Optional LangSmith tracing is already implemented; automate `pytest` and `validate_data.py` checks in CI and add custom application-level metrics/alerting before cloud deployment.
