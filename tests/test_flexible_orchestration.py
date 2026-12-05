"""Teste l'orchestration flexible : ordre décidé par le Supervisor, état fiable et validations humaines.

Les spécialistes sont simulés par choose et la date du jour est figée.
"""

from copy import deepcopy
from datetime import date
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from model import agent as agent_module, event_state, trace
from model.agents import create_all_agents
from model.event_orchestrator import create_orchestrator
from model.event_state import EventRun, encode


PLANNING = {"start": "2026-12-12T19:00", "end": "2026-12-12T23:00"}
ALLOCATION = {"venue": .41, "catering": .44, "provider": .15}


def message(content: str | None = None, *calls: SimpleNamespace) -> SimpleNamespace:
    """Construit une réponse LLM simulée avec un contenu et d'éventuels appels d'outils."""
    return SimpleNamespace(content=content, tool_calls=list(calls) or None)


def call(name: str, **args: Any) -> SimpleNamespace:
    """Construit un appel d'outil simulé dont les arguments sont encodés en JSON."""
    return SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=encode(args)))


def choose(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
    """Simule les spécialistes : planning, répartition ou premier candidat, avec recherche si besoin."""
    payload = json.loads(messages[1]["content"])
    if payload["task"] == "planning":
        return message(encode(PLANNING))
    if payload["task"] == "budget":
        return message(encode(ALLOCATION))
    rows = payload["search"]["candidates"]
    if not rows:
        if len(messages) == 2:
            return message(None, call({"venue": "get_venues", "catering": "get_caterers", "provider": "get_providers"}[payload["task"]]))
        rows = json.loads(messages[-1]["content"])["candidates"]
    row = rows[0]
    selected = {"id": row["id"]}
    if payload["task"] == "catering":
        selected["formula_id"] = row["formules"][0]["id"]
    if payload["task"] == "provider":
        selected["kit_id"] = row["kits"][0]["id"]
    return message(encode(selected))


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fige la date du jour, neutralise le traceur et simule tous les spécialistes avec choose."""
    class Today(date):
        """Date dont le jour courant est figé pour rendre les tests reproductibles."""
        @classmethod
        def today(cls) -> date:
            """Renvoie la date fixe utilisée comme jour courant."""
            return cls(2026, 11, 29)

    monkeypatch.setattr(event_state, "date", Today)
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=choose))


@pytest.mark.parametrize("order,total", [
    (["planning", "venue", "catering", "provider"], None),
    (["budget", "planning", "venue", "catering", "provider"], 10000),
    (["catering", "provider", "venue", "planning", "budget"], 10000),
    (["planning", "budget", "venue", "provider", "catering"], 10000),
])
def test_supervisor_order_is_executed_without_hidden_dependencies(monkeypatch: pytest.MonkeyPatch, order: list[str],
                                                                  total: int | None) -> None:
    """Vérifie que les tâches suivent l'ordre choisi par le Supervisor, sans dépendance cachée."""
    calls = []
    phases = iter([
        message(None, call("revise_event", requirements={"city": "Namur", "guests": 100, "budget_total": total}, tasks=order)),
        message(None, *(call({"planning": "planning_agent", "budget": "budgetary_agent"}.get(task, "decision_making_agent"),
                            instruction="Exécuter", **({"category": task} if task in ALLOCATION else {})) for task in order)),
    ])

    def fake(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le Supervisor en deux phases et note la tâche de chaque spécialiste appelé."""
        if agent == "Supervisor":
            return next(phases)
        payload = json.loads(messages[1]["content"])
        calls.append(payload["task"])
        return choose(messages)

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    supervisor.run("Organise une soirée à Namur pour 100 personnes", interactive=True)
    assert calls == order
    assert all(outcome["status"] == "success" for outcome in supervisor.event_data["tasks"].values())
    assert supervisor.event_data["requirements"].get("budget_total") == total
    assert supervisor.event_data["results"]["budget"] == (ALLOCATION if total else None)


@pytest.mark.parametrize("wording", ["Budget de dix mille euros", "Budget 10.000 EUR", "Recherche le prestataire"])
def test_structured_budget_is_authoritative_and_survives_unrelated_revision(wording: str) -> None:
    """Vérifie que le budget structuré fait foi et survit à une révision sans rapport."""
    run = EventRun(wording, interactive=True)
    supervisor = create_orchestrator()
    supervisor._bind(run)
    supervisor.fonctions["revise_event"](requirements={"budget_total": 10000}, tasks=["budget", "venue"])
    assert run.event_data["requirements"]["budget_total"] == 10000
    supervisor.fonctions["revise_event"](requirements={"preferences": "Un bon repas"})
    assert run.event_data["requirements"]["budget_total"] == 10000
    supervisor.fonctions["revise_event"](requirements={"budget_total": 12000})
    assert run.event_data["requirements"]["budget_total"] == 12000
    assert run.event_data["tasks"]["budget"]["status"] == "pending"


def test_budget_limits_new_selections_even_without_an_allocation() -> None:
    """Vérifie que le budget limite les nouvelles sélections même sans répartition budgétaire."""
    run = EventRun("Une soirée", interactive=True)
    run.remember({"budget_total": 2000, "city": "Namur", "guests": 100}, ["venue", "provider"])
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    spent = run.costs()["known_ttc_subtotal"]
    assert run.context("provider")["filters"]["max_budget"] == 2000 - spent
    outcome = run.delegate(decision, "Technique", "provider")
    assert outcome["status"] in ("success", "no_match")
    assert not run.costs()["known_over_budget"]
    assert run.event_data["results"]["budget"] is None


def test_supervisor_can_complete_a_selection_without_requesting_budgetary() -> None:
    """Vérifie que le Supervisor peut terminer une sélection sans solliciter l'agent budgétaire."""
    run = EventRun("Une salle avec un budget global de 10000 euros", interactive=True)
    supervisor = create_orchestrator()
    supervisor._bind(run)
    supervisor.fonctions["revise_event"](requirements={"budget_total": 10000, "city": "Namur"}, tasks=["venue"])
    assert "budget" not in run.event_data["tasks"]
    assert supervisor.fonctions["decision_making_agent"](category="venue", instruction="Choisir")["status"] == "success"
    assert run.complete() and run.successful()
    assert run.event_data["requirements"]["budget_total"] == 10000
    assert not run.costs()["known_over_budget"]


def test_partial_catering_with_budget_keeps_unknown_cost_explicit() -> None:
    """Vérifie que le traiteur choisi sans effectif garde un coût inconnu explicite."""
    run = EventRun("Un traiteur", interactive=True)
    run.remember({"budget_total": 10000}, ["venue", "catering"])
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Traiteur", "catering")["status"] == "success"
    assert run.event_data["tasks"]["venue"]["status"] == "pending"
    assert run.costs()["details"]["catering"]["known_ttc"] is None
    assert "Effectif du repas à préciser." in run.costs()["missing"]
    run.revise_event(requirements={"guests": 100})
    assert run.costs()["details"]["catering"]["known_ttc"] is not None


def test_temporary_failure_can_retry_without_loosening_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la sortie invalide temporaire peut être réessayée sans assouplir les contraintes."""
    run = EventRun("Une salle", interactive=True)
    run.remember({"city": "Namur", "guests": 100, "venue_constraints": {"space_type": "interieur"}}, ["venue"])
    _, _, _, decision = create_all_agents()
    chat = Mock(side_effect=[message("{}"), message("{}")])
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(decision, "Salle", "venue")["code"] == "invalid_output"
    constraints = deepcopy(run.event_data["requirements"])
    chat.side_effect = choose
    assert run.delegate(decision, "Réessayer", "venue")["status"] == "success"
    assert run.event_data["requirements"] == constraints
    assert run.delegate(decision, "Encore", "venue")["status"] == "reused"
    assert chat.call_count == 3


def test_real_no_match_does_not_prevent_revising_one_service() -> None:
    """Vérifie que le vrai no_match n'empêche pas de réviser ensuite ce service."""
    run = EventRun("Une salle", interactive=True)
    run.remember({"city": "Namur", "guests": 100000}, ["venue"])
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Salle", "venue")["status"] == "no_match"
    assert run.delegate(decision, "Identique", "venue")["status"] == "reused"
    run.revise_event(requirements={"guests": 100})
    assert run.event_data["tasks"]["venue"]["status"] == "pending"
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"


def test_partial_writer_keeps_both_human_approvals_and_exact_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la rédaction partielle garde les deux validations humaines et le brouillon exact."""
    run = EventRun("Rédige un email de devis au traiteur", interactive=True)
    run.remember({"city": "Namur"}, ["venue", "catering", "provider", "documents"])
    _, writer, _, _ = create_all_agents()
    assert run.delegate(writer, "Brouillon partiel", "documents")["status"] == "waiting"
    assert run.event_data["workflow"]["pending_input"]["kind"] == "plan_approval"
    agent_module.chat.assert_not_called()
    restored = EventRun("oui", event_data=json.loads(encode(run.event_data)), interactive=True)
    assert restored.resolve_pending("oui")
    draft = "  Objet : Demande de devis\nBonjour, date et effectif à confirmer. Aucune réservation confirmée.\n"

    def write(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Simule le rédacteur : contrôle les données manquantes et soumet le brouillon à validation."""
        payload = json.loads(messages[1]["content"])
        assert payload["planning"] is None and payload["catering"] is None
        return message(None, call("ask_user", message=draft))

    monkeypatch.setattr(agent_module, "chat", write)
    assert restored.delegate(writer, "Brouillon", "documents")["status"] == "waiting"
    assert restored.event_data["workflow"]["pending_input"]["kind"] == "email_approval"
    final = EventRun("oui", event_data=json.loads(encode(restored.event_data)), interactive=True)
    assert final.resolve_pending("oui")
    assert final.event_data["results"]["documents"][0]["content"] == draft
    assert final.event_data["results"]["documents"][0]["approved"] is True
    assert final.event_data["results"]["venue"] is None


def test_revising_a_failed_task_does_not_remove_independent_success() -> None:
    """Vérifie que la révision d'une tâche échouée ne retire pas le succès indépendant."""
    run = EventRun("Soirée", interactive=True)
    run.remember({"city": "Namur"}, ["provider", "catering"])
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Technique", "provider")["status"] == "success"
    provider = deepcopy(run.event_data["results"]["providers"])
    run.record("catering", {"status": "error", "code": "interrupted_output"})
    assert run.revise_event(replace=["catering"])["status"] == "updated"
    assert run.event_data["tasks"]["catering"]["status"] == "pending"
    assert run.event_data["results"]["providers"] == provider


@pytest.mark.parametrize("interactive", [False, True])
def test_new_explicit_date_is_kept_and_reopens_only_incompatible_planning(interactive: bool) -> None:
    """Vérifie que la nouvelle date explicite est gardée et ne rouvre que le planning incompatible."""
    run = EventRun("Une soirée", interactive=interactive)
    run.remember({"budget_total": 10000}, ["planning", "venue"])
    run.record("planning", {"status": "success", "result": PLANNING})
    run.remember({"date": "2026-12-19"})
    assert run.event_data["requirements"]["date"] == "2026-12-19"
    assert run.event_data["requirements"]["budget_total"] == 10000
    assert run.event_data["results"]["planning"] is None
    assert run.event_data["tasks"]["planning"]["status"] == "pending"


def test_saved_invalidated_status_is_read_as_pending_without_rewriting_input() -> None:
    """Vérifie que le statut invalidated sauvegardé est lu comme pending sans modifier l'entrée."""
    run = EventRun("Reprise")
    run.event_data["tasks"]["venue"] = {"status": "invalidated", "error": "Ancienne révision"}
    original = deepcopy(run.event_data)
    restored = EventRun("Continue", event_data=original, interactive=True)
    assert restored.event_data["tasks"]["venue"]["status"] == "pending"
    assert original["tasks"]["venue"]["status"] == "invalidated"
