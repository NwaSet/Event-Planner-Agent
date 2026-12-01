# Event-Planner-Agent

Academic prototype of a **multi-agent AI system** that helps organise an event in Belgium: an LLM Supervisor coordinates four specialist agents (planning, budget, selection, writing), Python validates every decision, and the user approves the plan and each email draft.

> **Academic demonstration only.** All venues, caterers and technical providers are fictional. The system never books anything, never contacts a provider and never sends an email.

## Table of contents

1. [Features](#1-features)
2. [Installation](#2-installation)
3. [Running the application](#3-running-the-application)
4. [Architecture](#4-architecture)
5. [The agents](#5-the-agents)
6. [Orchestration, limits and error handling](#6-orchestration-limits-and-error-handling)
7. [Tools and external services](#7-tools-and-external-services)
8. [Data, memory and conversations](#8-data-memory-and-conversations)
9. [Human validation](#9-human-validation)
10. [Traces, logs and costs](#10-traces-logs-and-costs)
11. [Security and privacy](#11-security-and-privacy)
12. [Tests](#12-tests)
13. [Technologies](#13-technologies)
14. [Limitations](#14-limitations)
15. [Authors and license](#15-authors-and-license)

---

## 1. Features

- **Natural-language requests** such as *"Organise une soirée à Namur pour 100 personnes avec un budget de 10 000 €."*
- **Five LLM agents**: a Supervisor (orchestrator) and four specialists (Planning, Budgetary, Decision-Making, Writer), each with its own system prompt, tools and output contract.
- **Python control layer**: every specialist output is validated (dates, budget shares, catalogue IDs); amounts and the final summary are computed by Python, never by the LLM.
- **Real tools**: weather forecasts (Open-Meteo) and commune geolocation for the nearest compatible offer (Overpass / OpenStreetMap).
- **Human in the loop**: the plan must be approved before any email is drafted, then the exact draft must be approved or refused.
- **Persistent conversations**: each event is a JSON file that can be reopened, revised (*"finalement nous serons 150"*) and continued later.
- **Two interfaces** sharing the same conversations: a Streamlit chat with a live agent trace panel, and a Rich terminal.
- **Cost tracking**: tokens per agent and per request, with an estimated cost from configurable rates.

---

## 2. Installation

Requirements: **Python 3.10 or later** (developed with 3.12), Git, and an API key for an OpenAI-compatible LLM provider (OpenRouter in the examples; a local Ollama server also works).

```bash
git clone https://github.com/NwaSet/Event-Planner-Agent.git
cd Event-Planner-Agent

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Windows (CMD):        .venv\Scripts\activate.bat
# Linux / macOS:        source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env          # Windows CMD: copy .env.example .env
```

Then edit `.env`. **Never commit `.env` or an API key** (`.env` is ignored by Git).

### Configuration (`.env`)

| Variable | Required | Purpose |
|---|---|---|
| `LLM_BASE_URL_ORCHESTRATOR` | yes | OpenAI-compatible endpoint of the Supervisor model, e.g. `https://openrouter.ai/api/v1` |
| `LLM_API_KEY_ORCHESTRATOR` | yes (except local server) | API key of that provider |
| `LLM_MODEL_ORCHESTRATOR` | yes | Supervisor model, e.g. `anthropic/claude-sonnet-5.5` |
| `LLM_BASE_URL_AGENTS`, `LLM_API_KEY_AGENTS`, `LLM_MODEL_AGENTS` | no | Model of the four specialists. Each empty value reuses the orchestrator value. |
| `LLM_PRICE_INPUT_PER_M_ORCHESTRATOR`, `LLM_PRICE_OUTPUT_PER_M_ORCHESTRATOR` | no | Indicative prices (USD per million tokens) of the Supervisor model |
| `LLM_PRICE_INPUT_PER_M_AGENTS`, `LLM_PRICE_OUTPUT_PER_M_AGENTS` | no | Indicative prices of the agents' model |
| `OVERPASS_URL` | yes for the nearest-commune search | Overpass endpoint (see [section 7](#7-tools-and-external-services)) |
| `OVERPASS_KEY` | no | Sent as the `X-API-Key` header |

Notes:

- Use **one exact model identifier** per profile and a model that supports tool calls. A router such as `openrouter/free` answers with a different model on every call, so runs and costs cannot be compared.
- The orchestrator key is reused by the agents **only when they use the same URL**: it is never sent to another provider. A different `LLM_BASE_URL_AGENTS` needs its own `LLM_API_KEY_AGENTS` (except a local server).
- The former names `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_PRICE_INPUT_PER_M` and `LLM_PRICE_OUTPUT_PER_M` are still accepted for the orchestrator.
- In `.env`, an inline comment needs a space before `#` (`LLM_MODEL_AGENTS=x  # comment`); otherwise the comment becomes part of the value.

---

## 3. Running the application

### Streamlit (recommended for the demo)

```bash
streamlit run streamlit_app.py
```

The interface opens on **http://127.0.0.1:8501** (local access only, see [section 11](#11-security-and-privacy)).

- **Left panel**: banner, *Nouvelle conversation*, and the saved conversations (most recently modified first). The **⋯** menu renames or deletes a conversation (deletion asks for confirmation).
- **New conversation**: logo, title *Organiser votre événement*, clickable example requests and a centred input field.
- **Conversation**: user and Supervisor messages. While a request runs, the **trace panel** shows each agent in its own bubble with its icon, what it is doing, and the **tokens consumed live** (see [section 10](#10-traces-logs-and-costs)). When the request ends, the trace collapses into one line (`Organisation terminée en 14 s · 3 agents · 12 étapes · 23 450 tokens`) above the answer; clicking it reopens the details.
- **Approvals**: *Approuver* / *Refuser* buttons for the plan and the email draft; a clarification or a requested change is typed in the input field.
- **+ button** (left of the input): conversation-wide consumption, truncated traces of the last request and the saved event state.

Opening a conversation never calls a model. The active conversation is kept in the URL (`?c=<id>`), so a reload reopens it.

### Terminal (Rich)

```bash
python main.py                    # Windows: opens a new console window
python main.py --current-console  # stay in the current terminal
```

Menu: `1` new conversation, `2` history (read, then continue a conversation), `3` quit. In a conversation, the `Vous >` prompt accepts follow-up messages; `Quitter` or an empty line returns to the menu. History works without any API key. Exit codes: `0` success or waiting for an answer, `2` partial or refused, `1` configuration, execution or storage error, `130` interruption.

### Demo scenario

```text
Vous > Organise une soirée à Namur pour 100 personnes avec un budget de 10 000 €.
       → Budgetary splits the budget, Planning proposes a date, Decision-Making selects
         a venue, a caterer and a technical provider; Python prints the costed summary.
Vous > Rédige un email pour demander un devis au traiteur.
       → The consolidated plan is shown for approval.
Vous > oui                                 (or the "Approuver le plan" button)
       → Writer prepares the draft, shown for approval.
Vous > oui                                 (or "Approuver ce brouillon")
       → The exact draft is stored as approved. Nothing is sent.
Vous > Finalement nous serons 150.
       → Only the decisions affected by the new headcount are reopened.
```

---

## 4. Architecture

The project follows a **View / Controller / Model / DAO** split. The views contain no business rule; both call the same controller.

```text
 User ──► View (Streamlit: streamlit_app.py + view/streamlit_view.py │ Rich: main.py + view/view.py)
            │  request text, approvals (oui / non)          ▲ answer, trace events, usage
            ▼                                               │
          Controller (controller/event_controller.py) ──────┤──► DAO (dao/conversation_dao.py)
            │  run_conversation / continue_conversation     │      data/conversations/<id>.json
            ▼                                               │
          Supervisor (model/event_orchestrator.py) ◄── EventRun (model/event_state.py)
            │  LLM tool calls: delegations, revise_event,      shared event_data, validation,
            │  clarify                                          costs (model/finance.py), summary
            ▼
          Specialists (model/agents/) ── ReAct loop (model/agent.py) ── LLM client (model/llm.py)
            │  get_next_day, get_meteo, catalogue search, ask_user          │ logs, usage
            ▼                                                               ▼
          Catalogues data/*.json · Open-Meteo · Overpass (model/geography.py)   data/logs/logs.jsonl
                                                         trace events (model/trace.py) ──► View
```

```text
Event-Planner-Agent/
├── streamlit_app.py           # Streamlit entry point
├── main.py                    # Rich terminal entry point
├── controller/
│   └── event_controller.py    # One turn: save, run the Supervisor, save the result
├── dao/
│   └── conversation_dao.py    # JSON conversations: create, save, load, list, rename, delete
├── model/
│   ├── agent.py               # Generic agent: ReAct loop, tool execution, Agent.as_tool()
│   ├── event_orchestrator.py  # Supervisor: prompt, delegation tools, stop conditions
│   ├── event_state.py         # EventRun: shared state, validation, revisions, approvals, summary
│   ├── finance.py             # Cost calculations (TTC)
│   ├── geography.py           # Overpass geocoding and straight-line distances
│   ├── llm.py                 # LLM client, two model profiles, retries, usage log
│   ├── usage.py               # Tokens and estimated cost per request; offline report
│   ├── trace.py               # Trace events (terminal display + UI listener)
│   └── agents/
│       ├── agents.py          # Construction of the four specialists
│       ├── prompt.py          # Specialist system prompts
│       ├── tools.py           # Catalogue searches, dates, weather, ask_user
│       └── search.py          # Compact candidate view given to Decision-Making
├── view/
│   ├── streamlit_view.py      # Streamlit interface (presentation only)
│   └── view.py                # Rich display of a saved conversation
├── data/
│   ├── venues.json, caterers.json, providers.json   # Fictional catalogues
│   ├── cities/                # Communes used by the proximity search
│   ├── conversations/         # Saved conversations (ignored by Git)
│   └── logs/                  # LLM call log (ignored by Git)
├── assets/                    # Banner and logo of the Streamlit interface
├── .streamlit/config.toml     # Theme and local-only server address
├── tests/                     # 26 test files, mocked LLM and network
├── .env.example
└── requirements.txt
```

---

## 5. The agents

| Agent | Responsibility | Tools | Output (validated by Python) |
|---|---|---|---|
| **Supervisor** (`model/event_orchestrator.py`) | Understands the request, records constraints, decides which specialist works and when, asks for clarification | `planning_agent`, `budgetary_agent`, `decision_making_agent(category)`, `writer_agent`, `revise_event`, `clarify` | Tool calls; the final answer is the Python summary |
| **Planning** | Date and start/end times | `get_next_day`, `get_meteo` (budget: 2 tool rounds) | `{"start": "YYYY-MM-DDTHH:MM", "end": "…"}`, future date, imposed day/date kept |
| **Budgetary** | Splits the budget between venue, catering and provider | none | `{"venue": 0.4, "catering": 0.3, "provider": 0.3}`, shares summing to 1 |
| **Decision-Making** | Chooses one offer among the candidates prepared by Python (one category per delegation) | catalogue search of that category | `{"id"}`, `{"id", "formula_id"}` or `{"id", "kit_id"}`, which must belong to the candidates shown |
| **Writer** | Drafts an email or a summary from the selected data only | `ask_user` (approval of the exact draft) | The approved text, stored unchanged |

- All agents share the same **ReAct loop** (`Agent._run`): call the model, execute the requested tools, observe, repeat until a final answer.
- Specialists are exposed to the Supervisor as tools with **`Agent.as_tool()`**. Their only argument is `instruction` (plus `category` for Decision-Making). Python injects the relevant context, so an agent never receives the whole conversation.
- A specialist may answer `{"error": "…"}` when a task is impossible, for example when no offer satisfies the constraints. The result is then recorded as an explicit conflict, never replaced by a Python choice.

---

## 6. Orchestration, limits and error handling

**Pattern: Supervisor with human-in-the-loop.**
- **The LLM Supervisor decides** which specialist to call and in which order. The order is not fixed: a fixed schedule skips Planning, an unknown budget skips Budgetary, a simple question needs no specialist.
- **Python (`EventRun`) controls** the rest:
  - task registry and statuses ;
  - validation of every output ;
  - recalculation of costs ;
  - invalidation of incompatible choices after a revision ;
  - the two approvals.

**Context given to the Supervisor**: the current request, today's date, requirements, valid decisions (IDs and names), calculated costs, task statuses and any pending question. Earlier messages are not replayed: the event state replaces the history.

**Stop conditions and limits** (values used by the application, `create_orchestrator()`):

| Limit | Value |
|---|---|
| Supervisor ReAct iterations per turn | 6 |
| LLM calls per turn (all agents, retries included) | 24 |
| Specialist delegations per turn | 8 |
| ReAct iterations of a specialist | 10 |
| Tool rounds of Planning | 2, then the final answer is required without tools |
| Attempts per task and per turn | 2 |
| Stagnation | stop after 2 tool rounds without new information |
| Repair of an invalid output | 1 correction |
| Decision-Making output | 2,048 tokens maximum; JSON mode and low reasoning effort on OpenRouter |
| LLM request timeout | 120 s; HTTP 429 retried after 2, 5, 10, 20, 30, 60 s; HTTP 5xx retried once |

A turn also ends as soon as every announced task is settled or a human answer is awaited. When a limit is reached, the user gets a partial result that names the unresolved tasks (*"Résultat partiel. Limite globale d'appels LLM atteinte."*). Every decision already validated is saved.

**Malformed outputs.**
- Invalid tool arguments, unknown tools and hidden parameters are refused with a structured error the model can read.
- A specialist answer may contain reasoning before its JSON object: Python keeps the final ```json block or the object ending the answer, never an object in the middle of the text.
- An answer that is still invalid gets one correction request, then the task is marked `invalid_output`.
- A truncated answer (`finish_reason=length`) gets one compact repair attempt.

---

## 7. Tools and external services

| Tool | Used by | Real or simulated | Irreversible action |
|---|---|---|---|
| Catalogue search (`get_venues`, `get_caterers`, `get_providers`) | Decision-Making | Fictional JSON catalogues | No (read only) |
| `get_next_day` | Planning | Local date calculation | No |
| `get_meteo` | Planning | **Real HTTP**: Open-Meteo geocoding and forecast (16-day horizon) | No |
| Nearest commune (`model/geography.py`) | Python, before the search | **Real HTTP**: Overpass, then straight-line (haversine) distance | No |
| `ask_user` | Writer | Human approval, stored as pending state | No: nothing is sent |
| `revise_event`, `clarify` | Supervisor | Local state change | Reversible by a new revision |
| Conversation deletion | User (Streamlit) | Local file | **Yes**, after confirmation |

**Search rules.**
- Capacity, known budget, event type, music end time and explicitly required equipment are **mandatory filters**. Preferences such as *"extérieur si possible"* remain qualitative criteria for the agent.
- Decision-Making sees at most 5 candidates (10 on request), never the full catalogue.
- If the requested commune has no compatible offer, the nearest compatible commune is used (straight-line distance, not a driving distance).
- After a venue is chosen, caterer, provider and weather searches use the venue's commune.

**`OVERPASS_URL`** accepts:
- a base URL (`https://overpass-api.de/api`) ;
- a full interpreter URL (`…/api/interpreter`) ;
- a provider URL with a key in its path (`https://api.overpass.ch/v1/<key>/`). An MCP endpoint (`…/v1/<key>/mcp`) is mapped to the interpreter at the same level.

The effective URL is written to the trace with keys masked. Overpass errors are reported explicitly, without the URL. A city name outside the catalogues must be spelled exactly, accents included (*Écaussinnes*).

**Planning calendar.** Python gives Planning the next Fridays and Saturdays (or the requested weekday) and the last date with a weather forecast. Planning therefore no longer searches dates one by one, and never asks for a forecast outside the horizon.

---

## 8. Data, memory and conversations

### Fictional catalogues

| File | Content |
|---|---|
| `data/venues.json` | 150 venues in 22 communes: capacity, day/evening price (TTC), space type, compatible event types, equipment, music end time |
| `data/caterers.json` | 100 caterers, 322 formulas: service type, complete meal or not, capacity, price per person (TTC), dietary options |
| `data/providers.json` | 40 technical providers, 240 kits: sound, light and video levels (`absent < basique < standard < bon < excellent`), price (TTC) |

All prices are fictional final prices including VAT. The total adds the venue price, the meal price × headcount and the kit price. Availability is never checked.

### Shared state and memory

- Each turn creates an `EventRun` from the saved `event_data`, which holds:
  - `requirements` (constraints) ;
  - `results`: planning, budget, venue, catering, providers, documents, weather ;
  - `tasks` (statuses) ;
  - `workflow`: pending question or approval, approvals, revision number, archives.
- Only Python writes validated results. Each specialist starts with an empty history and receives a context limited to its task.
- A revision reopens only the affected decisions. Earlier choices and approvals are archived with their revision number, and a new email requires approving the new plan.

### Conversation files

One UTF-8 JSON file per conversation: `data/conversations/<32-hex id>.json`, ignored by Git.

```json
{
  "schema_version": 1,
  "conversation_id": "0123456789abcdef0123456789abcdef",
  "title": "Organise une soirée à Namur pour 100 personnes…",
  "created_at": "2026-11-30T21:00:00+00:00",
  "updated_at": "2026-11-30T21:02:05+00:00",
  "status": "completed",
  "messages": [
    {"role": "user", "content": "Organise une soirée à Namur…"},
    {"role": "assistant", "content": "Résultat consolidé. …", "usage": {"demande": "4ecfe64f", "agents": {}, "total": {}}}
  ],
  "event_data": {},
  "event_details": {}
}
```

- **Status**: `running`, `completed`, `partial`, `waiting` (a human answer is expected), `refused`, `error` or `interrupted`.
- **Writing**: atomic (temporary file, `fsync`, replace). The request is saved with status `running` before any LLM call.
- **Optimistic locking**: a copy older than the file is refused before any LLM call. Streamlit then reloads the conversation and warns, without replaying the message or the approval.
- **Path checks**: IDs cannot contain a path, and symbolic links are refused.

```python
from controller.event_controller import run_conversation, continue_conversation
from dao.conversation_dao import list_conversations, load_conversation

conversation = run_conversation("Organise une soirée à Namur.")        # calls the models
saved = load_conversation(conversation["conversation_id"])            # read only
saved = continue_conversation(saved, "Ajoute un traiteur.")           # calls the models
history = list_conversations()      # {"conversations": [...], "errors": [...]}
```

All these functions accept an optional `directory` argument (used by the tests).

---

## 9. Human validation

| Control point | What the user decides | On refusal |
|---|---|---|
| **Plan approval**, before any email | The consolidated plan (date, venue, caterer, provider, costs) | No email is drafted; the plan is kept and can be revised |
| **Draft approval** | The exact email text | The draft is stored as refused; nothing is sent |
| **Clarification** | Answers a question of the Supervisor | The answer becomes the next turn |
| **Conversation deletion** (Streamlit) | Confirms the deletion | Nothing is deleted |

- A *oui*/*non* answer to a draft, and a refusal of the plan, are handled entirely in Python, without any LLM call.
- Approving the plan starts Writer.
- A change requested during a validation is treated as a revision, never as an implicit approval.
- No sending or booking mechanism exists in the code.

---

## 10. Traces, logs and costs

### Live trace panel (Streamlit)

Each trace event from the agents (`model/trace.py`) is shown live in the trace panel:
- **Bubbles**: each agent speaks in its own bubble. For example, the Supervisor *delegates to Planning*; Planning *receives its mission*, *computes a date*, *returns its result*.
- **Tokens per action**: after each action, the tokens of the LLM call that produced it are shown in grey (`1 063 entrée · 218 sortie`).
- **Totals**: the bubble header shows the agent's running total, and the status line shows the request total.
- **Errors**: wrong formats, a reached tool budget and interrupted calls appear as steps.

The terminal prints the same events in colour.

### LLM log

Each successful LLM call is appended to `data/logs/logs.jsonl` (local, ignored by Git, no rotation). Fields:
- `horodatage`, `demande` (8-character request ID), `agent` ;
- `modele` (requested) and `modele_retourne` (actual) ;
- `finish_reason`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `duree_s` ;
- `response`: the model's message, including tool calls.

### Consumption and estimated cost per request

- Each answer stores its consumption in `messages[-1].usage`: calls and tokens per agent, total, models used and, when rates are configured, the estimated cost.
- Streamlit shows it in a folded *Consommation* block under each answer; the terminal prints a table.
- Each agent is priced with the rate of **its own model** (orchestrator or agents profile), and the total is the sum.
- An agent whose model has no rate is shown as *not estimated*, and so is the total, rather than being priced wrongly.
- The cost is an estimate (`tokens × price per million`), not an invoice.

To price logged requests again offline, for example to compare two models:

```bash
python -m model.usage --input 2 --output 10 --input-agents 0.09 --output-agents 0.18
python -m model.usage --input 2 --output 10 --demande 4ecfe64f
```

---

## 11. Security and privacy

- **Local only.** `.streamlit/config.toml` sets `server.address = "127.0.0.1"`. The interface has no authentication: do not expose it on a network (anyone could read or delete conversations, approve drafts and start paid LLM calls).
- **No real actions.** The tools only read (catalogues, Open-Meteo, Overpass). Emails and bookings do not exist in the code.
- **Prompt injection.** A request cannot bypass the approvals. Approvals are stored in Python and resolved only by an explicit *oui*/*non*. Tool arguments outside the schema are refused. Selected IDs must belong to the candidates. Specialist error texts are bounded before being shown to the Supervisor.
- **Secrets.** API keys stay in `.env`. Provider error messages are never shown or stored as is. Control characters are removed from displayed and stored texts.
- **Personal data.** Requests, drafts and decisions are sent to the configured LLM provider. They are stored locally, unencrypted, in `data/conversations/` and `data/logs/`, **with no automatic retention limit**. Use fictional data only.

---

## 12. Tests

```bash
python -m pytest -q
```

**721 tests in 26 files**, run without network access (blocked in `tests/conftest.py`) and with simulated LLM and API responses. No paid call is made. They cover:
- catalogue integrity and search scenarios ;
- delegations and their validation ;
- budget and planning rules, including the Planning tool budget ;
- revisions, approvals and refusals ;
- persistence and optimistic locking ;
- the two model profiles and per-agent pricing ;
- Overpass URL formats ;
- tolerant JSON parsing ;
- the Streamlit interface (`streamlit.testing.AppTest`), including the live token display.

These tests check contracts and behaviour, not the quality of a real model's choices.

---

## 13. Technologies

| Technology | Use |
|---|---|
| Python 3.10+ | Language (pure Python orchestration, no agent framework) |
| `openai` SDK | Chat Completions client for any OpenAI-compatible provider (OpenRouter, Ollama…) |
| Streamlit 1.67 | Graphical interface and live trace panel |
| Rich | Terminal interface and coloured traces |
| `requests` | Open-Meteo and Overpass calls |
| `python-dotenv` | Configuration from `.env` |
| pytest | Tests |
| JSON | Fictional catalogues, conversations, LLM log |

---

## 14. Limitations

- Catalogues are fictional; availability is never checked and nothing is booked or sent.
- Only one email draft can be pending at a time (several emails are drafted one after the other).
- Weather forecasts exist only for the next 16 days.
- City names outside the catalogues must be spelled exactly (accents included) for the nearest-commune search.
- Streamlit runs one request at a time for the whole application. Closing the page during a request leaves the conversation *Non finalisée* until the next message.
- The agent trace panel is kept for the last request of the browser session; the full history stays in `data/logs/`.
- Quality depends on the configured models: interpretation of free-form requests and qualitative choices remain LLM decisions; Python only guarantees that they respect the constraints.

---

## 15. Authors and license

- [Florian Samain](https://github.com/NwaSet)
- [Yohann Ducourtieux](https://github.com/Nhanyo)

Academic project — *Orchestrateurs IA* lab, 3 INTAR, Hénallux. Released under the MIT License, see [LICENSE](LICENSE).
