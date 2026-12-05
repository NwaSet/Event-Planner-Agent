"""Teste le périmètre de l'agent budgétaire et la reprise des sorties invalides, sans LLM réel."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from model import agent as agent_module, trace
from model.agents import create_all_agents
from model.event_orchestrator import create_orchestrator
from model.event_state import EventRun, encode


ALLOCATION = {"venue": .4, "catering": .4, "provider": .2}


def message(content: str | None = None, *calls: SimpleNamespace) -> SimpleNamespace:
    """Construit une fausse réponse du LLM avec un texte et d'éventuels appels d'outils."""
    return SimpleNamespace(content=content, tool_calls=list(calls) or None)


def call(name: str, **arguments: Any) -> SimpleNamespace:
    """Construit un faux appel d'outil dont les arguments sont encodés en JSON."""
    return SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=encode(arguments)))


@pytest.fixture(autouse=True)
def simulated_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coupe les traces et fait échouer tout appel au LLM qu'un test n'a pas explicitement simulé."""
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))


@pytest.mark.parametrize("interactive", [False, True])
def test_unknown_scope_does_not_become_an_empty_allocation(interactive: bool) -> None:
    """Vérifie qu'un périmètre budgétaire inconnu exige les tâches au lieu d'une allocation vide."""
    run = EventRun("Organise la soirée", interactive=interactive)
    run.remember({"budget_total": 10000})
    budget, _, _, _ = create_all_agents()
    assert run.get_budget_context()["categories"] is None
    assert run.delegate(budget, "Répartir", "budget")["requires"] == "tasks"
    assert run.counters["delegations"] == 0
    assert run.event_data["results"]["budget"] is None
    with pytest.raises(ValueError, match="catégories"):
        run.validate_budget(encode(dict.fromkeys(ALLOCATION, 0)))
    run.remember(tasks=["venue", "catering", "provider"])
    assert run.get_budget_context()["categories"] == list(ALLOCATION)
    run.validate_budget(encode(ALLOCATION))


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("category", list(ALLOCATION))
def test_implicitly_registered_selection_is_the_budget_scope(
        monkeypatch: pytest.MonkeyPatch, interactive: bool, category: str) -> None:
    """Vérifie qu'une sélection enregistrée implicitement devient à elle seule le périmètre du budget."""
    run = EventRun("Une prestation", interactive=interactive)
    run.remember({"budget_total": 10000})
    _, _, _, decision = create_all_agents()

    def choose(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Simule l'agent de décision en choisissant le premier candidat et sa première offre."""
        row = json.loads(messages[1]["content"])["search"]["candidates"][0]
        selected = {"id": row["id"]}
        if category == "catering":
            selected["formula_id"] = row["formules"][0]["id"]
        if category == "provider":
            selected["kit_id"] = row["kits"][0]["id"]
        return message(encode(selected))

    monkeypatch.setattr(agent_module, "chat", choose)
    assert run.delegate(decision, "Choisir", category)["status"] == "success"
    assert not run.scope_declared
    assert run.get_budget_context()["categories"] == [category]
    run.validate_budget(encode({key: int(key == category) for key in ALLOCATION}))
    for invalid in (ALLOCATION, dict.fromkeys(ALLOCATION, 0)):
        with pytest.raises(ValueError):
            run.validate_budget(encode(invalid))


@pytest.mark.parametrize("succeeds", [False, True])
def test_budget_invalid_output_can_retry_unchanged_once(monkeypatch: pytest.MonkeyPatch, succeeds: bool) -> None:
    """Vérifie qu'une sortie budgétaire invalide n'est retentée qu'une fois et ne bloque pas la sélection."""
    run = EventRun("Soirée complète", interactive=True)
    run.remember({"budget_total": 10000}, list(ALLOCATION))
    budget, _, _, decision = create_all_agents()
    outputs = [message("{}"), message("{}")]
    outputs += [message(encode(ALLOCATION))] if succeeds else [message("{}"), message("{}")]
    chat = Mock(side_effect=outputs)
    monkeypatch.setattr(agent_module, "chat", chat)
    first = run.delegate(budget, "Répartir", "budget")
    assert first["code"] == "invalid_output" and first["retryable"]
    assert all(run.event_data["tasks"][category]["status"] == "pending" for category in ALLOCATION)
    second = run.delegate(budget, "Répartir", "budget")
    assert second["status"] == ("success" if succeeds else "error")
    assert not second["retryable"]
    assert run.attempts["budget"]["count"] == 2
    assert run.delegate(budget, "Répartir", "budget")["status"] == "reused"
    assert chat.call_count == (3 if succeeds else 4)
    assert run.event_data["results"]["budget"] == (ALLOCATION if succeeds else None)
    # L'échec de Budgetary ne devient pas une dépendance de la sélection.
    monkeypatch.setattr(agent_module, "chat", lambda messages, **kwargs: message(encode({
        "id": json.loads(messages[1]["content"])["search"]["candidates"][0]["id"]})))
    assert run.delegate(decision, "Choisir", "venue")["status"] == "success"


@pytest.mark.parametrize("budget_total", [None, 10000])
def test_requested_services_finish_with_or_without_budget(
        monkeypatch: pytest.MonkeyPatch, budget_total: int | None) -> None:
    """Vérifie que les services demandés sont tous sélectionnés, avec ou sans budget global."""
    supervisor_turn = 0
    budget_calls = 0
    selections = []

    def fake(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le Supervisor, l'agent budgétaire et l'agent de décision selon la trace reproduite."""
        nonlocal supervisor_turn, budget_calls
        if agent == "Supervisor":
            supervisor_turn += 1
            if supervisor_turn == 1:
                return message(None, call("revise_event", requirements={
                    "city": "Namur", "guests": 100, "budget_total": budget_total}))
            if supervisor_turn == 2 and budget_total is not None:
                # Reproduction de la trace : Budgetary appelé avant l'annonce des prestations.
                return message(None, call("budgetary_agent", instruction="Répartir"))
            if supervisor_turn == (3 if budget_total is not None else 2):
                if budget_total is not None:
                    assert json.loads(messages[-1]["content"])["requires"] == "tasks"
                return message(None, call("revise_event", tasks=list(ALLOCATION)))
            if budget_total is not None and not budget_calls:
                return message(None, call("budgetary_agent", instruction="Répartir"))
            return message(None, *(call("decision_making_agent", category=category, instruction="Choisir")
                                   for category in ALLOCATION))
        payload = json.loads(messages[1]["content"])
        if agent == "budgetary agent":
            budget_calls += 1
            assert payload["categories"] == list(ALLOCATION)
            return message(encode(ALLOCATION))
        assert agent == "decision making agent"
        category = payload["task"]
        selections.append(category)
        row = payload["search"]["candidates"][0]
        selection = {"id": row["id"]}
        if category == "catering":
            selection["formula_id"] = row["formules"][0]["id"]
        if category == "provider":
            selection["kit_id"] = row["kits"][0]["id"]
        return message(encode(selection))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    response = supervisor.run("Salle, traiteur et prestataire à Namur pour 100 personnes" +
                              (" ; budget global de 10000 euros" if budget_total is not None else ""), interactive=True)
    assert selections == list(ALLOCATION), response
    assert budget_calls == int(budget_total is not None)
    assert all(outcome["status"] == "success" for outcome in supervisor.event_data["tasks"].values())
    assert supervisor.event_data["results"]["budget"] == (ALLOCATION if budget_total is not None else None)
