"""Teste la régression f8d96bd9 : JSON imbriqué, raisonnement interrompu et reprise ciblée.

Vérifie aussi que seule la réponse de l'agent de décision est bornée en jetons et forcée en JSON,
et qu'un nouveau tour ne rouvre que les échecs temporaires de sortie.
"""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from controller.event_controller import run_conversation, continue_conversation
from dao.conversation_dao import load_conversation
from model import agent as agent_module, event_state, llm, trace
from model.agents import create_all_agents
from model.event_orchestrator import create_orchestrator
from model.event_state import EventRun, encode


REQUEST = "Organise une soirée à Namur, budget 10 000 €, 100 personnes, bon repas prioritaire et musique secondaire."
PREFERENCES = "bon repas prioritaire et musique secondaire"
PLANNING = {"start": "2026-12-12T19:00", "end": "2026-12-12T23:00"}
ALLOCATION = {"venue": .35, "catering": .5, "provider": .15}


def message(content: str | None = None, *calls: SimpleNamespace) -> SimpleNamespace:
    """Construit un faux message du LLM avec un texte et d'éventuels appels d'outils."""
    return SimpleNamespace(content=content, tool_calls=list(calls) or None)


def call(name: str, **arguments: Any) -> SimpleNamespace:
    """Construit un faux appel d'outil dont les arguments sont encodés en JSON."""
    return SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=encode(arguments)))


def response(msg: SimpleNamespace, finish_reason: str = "stop", tokens: int = 40,
             reasoning: int = 0) -> SimpleNamespace:
    """Construit une fausse réponse de l'API avec sa raison de fin et son usage de jetons."""
    return SimpleNamespace(model="modele-simule", choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=2587, completion_tokens=tokens,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning)))


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fige la date, isole le journal LLM, simule OpenRouter et interdit tout appel au LLM non simulé."""
    class Today(date):
        """Date dont le jour courant est figé au 29 novembre 2026."""

        @classmethod
        def today(cls) -> "Today":
            """Renvoie la date figée du 29 novembre 2026."""
            return cls(2026, 11, 29)

    monkeypatch.setattr(event_state, "date", Today)
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(llm, "FICHIER_TRACES", tmp_path / "logs.jsonl")
    monkeypatch.setattr(llm, "JOURNAL", [])
    monkeypatch.setattr(llm, "BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm, "MODELE", "openrouter/free")
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))


@pytest.mark.parametrize("agent", ["Supervisor", "planning agent", "budgetary agent", "writer agent", "decision making agent"])
@pytest.mark.parametrize("with_tools", [False, True])
def test_only_decision_requests_a_bounded_json_response(
        monkeypatch: pytest.MonkeyPatch, agent: str, with_tools: bool) -> None:
    """Vérifie que seul l'agent de décision demande une réponse JSON bornée, avec ou sans outils."""
    api = Mock(return_value=response(message('{"id":"salle_054"}')))
    monkeypatch.setattr(llm, "client", lambda *_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api))))
    tools = [llm.tool_schema("get_venues", "Recherche", {})] if with_tools else None
    llm.chat([{"role": "user", "content": "Retournez du JSON"}], tools=tools, agent=agent)
    args = api.call_args.kwargs
    if agent == "decision making agent":
        assert args["max_tokens"] == llm.MAX_TOKENS_DECISION
        assert args["response_format"] == {"type": "json_object"}
        assert args["extra_body"] == {"reasoning": {"effort": "low"}, "provider": {"require_parameters": True}}
    else:
        assert not {"max_tokens", "response_format", "extra_body"} & args.keys()
    assert args.get("tools") == tools
    if with_tools:
        assert args["tool_choice"] == "auto"


def test_unknown_backend_keeps_the_limit_without_openrouter_extensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un autre fournisseur garde la limite de jetons sans recevoir les extensions OpenRouter."""
    monkeypatch.setattr(llm, "BASE_URL", "http://localhost:11434/v1")
    api = Mock(return_value=response(message('{"id":"salle_054"}')))
    monkeypatch.setattr(llm, "client", lambda *_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api))))
    llm.chat([], agent="decision making agent")
    assert api.call_args.kwargs["max_tokens"] == llm.MAX_TOKENS_DECISION
    assert not {"response_format", "extra_body"} & api.call_args.kwargs.keys()


@pytest.mark.parametrize("code", ["invalid_output", "interrupted_output"])
def test_new_user_turn_reopens_exhausted_temporary_selection_only(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Vérifie qu'un nouveau tour rouvre seulement la sélection en échec temporaire, sauvegarde intacte."""
    run = EventRun(REQUEST, interactive=True)
    run.remember({"city": "Namur", "guests": 100}, ["catering", "provider"])
    run.event_data["results"]["providers"] = [{"id": "002", "kit_id": 5}]
    run.event_data["tasks"]["provider"] = {"status": "success"}
    run.attempts["catering"] = {"count": 2, "input": run.context("catering")}
    outcome = run.record("catering", {"status": "error", "code": code, "error": "Sortie interrompue ou invalide"})
    assert not outcome["retryable"]
    saved = deepcopy(run.event_data)
    resumed = EventRun("Réessaie uniquement le traiteur", event_data=saved, interactive=True)
    assert saved == run.event_data  # Aucune réécriture de la sauvegarde à l'ouverture.
    assert resumed.event_data["tasks"]["catering"]["retryable"]
    assert resumed.event_data["tasks"]["catering"]["error_kind"] == "temporary_output"
    _, _, _, decision = create_all_agents()

    def choose(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Simule l'agent de décision en choisissant le deuxième traiteur et sa première formule."""
        payload = json.loads(messages[1]["content"])
        row = payload["search"]["candidates"][1]
        return message(encode({"id": row["id"], "formula_id": row["formules"][0]["id"]}))

    chat = Mock(side_effect=choose)
    monkeypatch.setattr(agent_module, "chat", chat)
    assert resumed.delegate(decision, "Choisir le traiteur", "catering")["status"] == "success"
    assert chat.call_count == 1
    assert resumed.event_data["results"]["providers"] == saved["results"]["providers"]
    assert resumed.event_data["tasks"]["provider"] == saved["tasks"]["provider"]


@pytest.mark.parametrize("status,code", [("no_match", None), ("error", "impossible")])
def test_new_turn_does_not_reopen_a_permanent_business_failure(status: str, code: str | None) -> None:
    """Vérifie qu'un nouveau tour ne rouvre pas un échec métier définitif."""
    run = EventRun("Traiteur", interactive=True)
    run.event_data["tasks"]["catering"] = {"status": status, "code": code, "retryable": False}
    resumed = EventRun("Encore", event_data=run.event_data, interactive=True)
    _, _, _, decision = create_all_agents()
    assert resumed.delegate(decision, "Traiteur", "catering")["status"] == "reused"
    agent_module.chat.assert_not_called()


def test_party_nested_json_then_length_and_catering_only_resume(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Vérifie qu'après JSON imbriqué puis coupure par longueur, la reprise ne relance que le traiteur."""
    supervisor_turn = 0
    catering_calls = 0
    resumed = False
    selected = {}
    called_tasks = []

    def api(**params: Any) -> SimpleNamespace:
        """Simule l'API pour chaque agent et produit l'incident du traiteur avant la reprise."""
        nonlocal supervisor_turn, catering_calls
        messages = params["messages"]
        payload = json.loads(messages[1]["content"])
        task = payload.get("task")
        if task is None:
            assert "max_tokens" not in params
            if resumed:
                return response(message(None, call("decision_making_agent", category="catering", instruction="Réessayer le traiteur")), "tool_calls")
            supervisor_turn += 1
            if supervisor_turn == 1:
                assert "annonce planning" in messages[0]["content"]
                return response(message(None, call("revise_event", requirements={"city": "Namur", "guests": 100,
                    "budget_total": 10000, "preferences": PREFERENCES}, tasks=["planning", "venue", "catering", "provider"])), "tool_calls")
            if supervisor_turn == 2:
                return response(message(None, call("planning_agent", instruction="Proposer une date et des horaires"),
                    call("budgetary_agent", instruction="Répartir selon les priorités")), "tool_calls")
            if supervisor_turn == 3:
                return response(message(None, call("decision_making_agent", category="venue", instruction="Choisir la salle")), "tool_calls")
            if supervisor_turn == 4:
                return response(message(None, call("decision_making_agent", category="provider", instruction="Musique secondaire"),
                    call("decision_making_agent", category="catering", instruction="Bon repas prioritaire")), "tool_calls")
            return response(message("La sélection du traiteur a été interrompue ; les autres décisions sont conservées."))
        called_tasks.append(task)
        if task in ("planning", "budget"):
            assert payload["requirements"]["preferences"] == PREFERENCES
            assert "max_tokens" not in params and "response_format" not in params
            if task == "budget":
                assert payload["categories"] == ["venue", "catering", "provider"]
            return response(message(encode(PLANNING if task == "planning" else ALLOCATION)))
        assert payload["preferences"] == PREFERENCES
        assert params["max_tokens"] == llm.MAX_TOKENS_DECISION and params["response_format"] == {"type": "json_object"}
        rows = payload["search"]["candidates"]
        assert len(rows) > 1
        row = rows[1]  # Le choix du LLM simulé n'est pas remplacé par le premier résultat.
        choice = {"id": row["id"]}
        if task == "provider":
            choice["kit_id"] = row["kits"][0]["id"]
        if task == "catering":
            catering_calls += 1
            choice["formula_id"] = row["formules"][0]["id"]
            if not resumed:
                if catering_calls == 1:
                    return response(message(encode({"catering": choice})))
                assert catering_calls == 2 and "tools" not in params
                assert "JSON plat" in messages[-1]["content"]
                return response(message(""), "length", tokens=1024, reasoning=1024)
        selected[task] = choice
        return response(message(encode(choice)))

    monkeypatch.setattr(llm, "client", lambda *_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api))))
    monkeypatch.setattr(agent_module, "chat", llm.chat)
    conversation = run_conversation(REQUEST, directory=tmp_path, orchestrator_factory=create_orchestrator)
    data = conversation["event_data"]
    assert data["results"]["planning"] == PLANNING
    assert data["results"]["budget"] == ALLOCATION
    assert data["tasks"]["catering"]["code"] == "interrupted_output"
    assert data["tasks"]["catering"]["error_kind"] == "temporary_output"
    assert data["results"]["catering"] is None
    assert called_tasks == ["planning", "budget", "venue", "provider", "catering", "catering"]
    length_entry = next(entry for entry in llm.JOURNAL if entry["finish_reason"] == "length")
    assert length_entry["reasoning_tokens"] == length_entry["completion_tokens"] == 1024
    assert length_entry["response"]["content"] == ""
    before = deepcopy(data)
    called_tasks.clear()
    resumed = True
    saved = load_conversation(conversation["conversation_id"], tmp_path)
    conversation = continue_conversation(saved, "Réessaie uniquement le traiteur", directory=tmp_path,
                                         orchestrator_factory=create_orchestrator)
    assert conversation["status"] == "waiting", conversation["messages"][-1]  # validation d'office
    assert called_tasks == ["catering"]
    data = conversation["event_data"]
    assert data["results"]["catering"] == selected["catering"]
    for field in ("planning", "budget", "venue", "providers"):
        assert data["results"][field] == before["results"][field]
    assert data["requirements"] == before["requirements"]
