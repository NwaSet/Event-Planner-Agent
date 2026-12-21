# Event-Planner-Agent

Academic prototype of a **multi-agent AI system** that helps organise an event in Belgium. An LLM Supervisor coordinates four specialist agents (Planning, Budgetary, Decision-Making, Writer). Python validates every decision, and the user approves the plan and each email draft.

> **Academic demonstration only.** All venues, caterers and technical providers are fictional. The system never books anything, never contacts a provider and never sends an email.

## Features

- Natural-language requests, e.g. *"Organise une soirée à Namur pour 100 personnes avec un budget de 10 000 €."*
- A Supervisor (ReAct) that decides which specialist works and when.
- Python checks the outputs (dates, budget shares, catalogue IDs) and computes all costs.
- Real weather (Open-Meteo) and nearest-commune search (Overpass / OpenStreetMap).
- Human validation of the plan and of each exact email draft. Nothing is ever sent.
- Saved conversations that can be reopened and revised (*"finalement nous serons 150"*).
- Two interfaces: Streamlit with a live trace panel, and a Rich terminal.
- Tokens and estimated cost per agent and per request.

## Installation

Requirements: Python 3.11 or later, Git, and an API key for an OpenAI-compatible LLM provider.

```bash
git clone https://github.com/NwaSet/Event-Planner-Agent.git
cd Event-Planner-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Linux / macOS: cp .env.example .env
```

Then fill in `.env` (never commit it):

| Variable | Purpose |
|---|---|
| `LLM_BASE_URL_ORCHESTRATOR`, `LLM_API_KEY_ORCHESTRATOR`, `LLM_MODEL_ORCHESTRATOR` | Supervisor model (required) |
| `LLM_BASE_URL_AGENTS`, `LLM_API_KEY_AGENTS`, `LLM_MODEL_AGENTS` | Specialists model. Empty: the Supervisor values are used (the key only if the URL is the same) |
| `LLM_PRICE_INPUT_PER_M_*`, `LLM_PRICE_OUTPUT_PER_M_*` | Prices in USD per million tokens, used for the cost estimate |
| `LLM_TEMPERATURE_ORCHESTRATOR`, `LLM_TEMPERATURE_AGENTS` | Temperature (0 to 2). Leave empty for models that refuse it (recent Claude models) |
| `OVERPASS_URL`, `OVERPASS_KEY` | Overpass endpoint for the nearest-commune search, and its optional key |

## Running

```bash
streamlit run streamlit_app.py    # http://127.0.0.1:8501
python main.py                    # terminal version
```

Demo scenario:

```text
Organise une soirée à Namur pour 100 personnes avec un budget de 10 000 €.
  → budget split, date, venue, caterer and provider, then plan approval
oui
  → plan approved, without any LLM call
Rédige un email pour demander un devis au traiteur.
  → Writer drafts the email, shown for approval (nothing is sent)
Finalement nous serons 150.
  → only the affected decisions are reopened
```

## Architecture

View / Controller / Model / DAO. Both interfaces call the same controller.

```text
streamlit_app.py, main.py       entry points
view/                           Streamlit and Rich display
controller/event_controller.py  one turn: save, run the Supervisor, save the result
dao/conversation_dao.py         one JSON file per conversation (data/conversations/)
model/event_orchestrator.py     Supervisor: prompt, delegation tools, limits
model/event_state.py            EventRun: shared state, validation, revisions, approvals
model/agent.py                  generic ReAct loop, Agent.as_tool()
model/agents/                   the four specialists, their prompts and tools
model/llm.py, usage.py          LLM client, log (data/logs/logs.jsonl), costs
data/*.json                     fictional catalogues (venues, caterers, providers)
```

| Agent | Role | Tools |
|---|---|---|
| Supervisor | Understands the request, delegates, revises, asks for clarification | the 4 specialists, `revise_event`, `clarify` |
| Planning | Date and times | `get_next_day`, `get_meteo` |
| Budgetary | Splits the budget between venue, catering and provider | none |
| Decision-Making | Chooses one offer among the candidates filtered by Python | `get_venues`, `get_caterers`, `get_providers` |
| Writer | Drafts an email or a summary | `ask_user` |

Limits per turn: 6 Supervisor iterations, 24 LLM calls, 8 delegations, 2 attempts per task. When a limit is reached, the user gets a partial result and the validated decisions are kept.

## Tests

```bash
python -m pytest -q
```

More than 700 tests, run without network access and with simulated LLM responses (no paid call).

## Limitations

- Fictional catalogues. Availability is never checked.
- Weather forecasts only cover 16 days.
- Local use only: the Streamlit interface has no authentication.
- Conversations and logs are stored locally, unencrypted, without automatic deletion.

## Authors and license

- [Florian Samain](https://github.com/NwaSet)
- [Yohann Ducourtieux](https://github.com/Nhanyo)

Academic project, *Orchestrateurs IA* lab, 3 INTAR, Hénallux. MIT License, see [LICENSE](LICENSE).
