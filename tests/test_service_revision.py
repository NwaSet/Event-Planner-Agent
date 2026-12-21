"""Teste la révision d'un événement préparé : budget après retrait ou ajout d'une prestation, remplacements.

Couvre la répartition budgétaire invalidée lorsqu'une prestation financée est retirée (comme lors d'un ajout),
l'exclusion de l'ancien traiteur ou prestataire après un remplacement explicite (UC02), le simple changement
de formule qui conserve l'entreprise, et les salles déjà protégées par rejected_venues.
Modèles simulés, réseau interdit.
"""

import json
from datetime import date
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from model import agent as agent_module, event_state, trace
from model.agents import tools, create_all_agents
from model.event_state import EventRun


PLANNING = {"start": "2026-12-19T20:00", "end": "2026-12-20T00:00"}
ALLOCATION = {"venue": .4, "catering": .3, "provider": .3}


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fige la date, coupe la trace et interdit tout appel LLM ou saisie bloquante non simulés."""

    class Today(date):
        """Date dont `today` renvoie toujours le 25 novembre 2026."""

        @classmethod
        def today(cls) -> "Today":
            """Renvoie la date figée du 25 novembre 2026."""
            return cls(2026, 11, 25)

    monkeypatch.setattr(event_state, "date", Today)
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))
    monkeypatch.setattr(tools, "ask_user", Mock(side_effect=AssertionError("Aucune saisie bloquante")))


def chooser(prefer: dict[str, tuple[Any, Any]] | None = None, seen: list[dict[str, Any]] | None = None) -> Any:
    """Simule Budgetary (40/30/30) et Decision-Making (candidat préféré ou premier candidat proposé).

    Args:
        prefer: Sélection imposée par catégorie, (id, formula_id ou kit_id).
        seen: Liste complétée avec chaque contexte reçu par un spécialiste.
    """
    def chat(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Renvoie la réponse simulée du spécialiste appelé."""
        payload = json.loads(messages[1]["content"])
        if seen is not None:
            seen.append(payload)
        if "categories" in payload:
            return SimpleNamespace(content=json.dumps(ALLOCATION), tool_calls=None)
        task, row = payload["task"], payload["search"]["candidates"][0]
        offer_key, offers = {"catering": ("formula_id", "formules"), "provider": ("kit_id", "kits")}.get(task, (None, None))
        if prefer and task in prefer:
            selection = dict(zip(("id", offer_key), prefer[task])) if offer_key else {"id": prefer[task][0]}
        else:
            selection = {"id": row["id"], **({offer_key: row[offers][0]["id"]} if offer_key else {})}
        return SimpleNamespace(content=json.dumps(selection), tool_calls=None)

    return chat


def approved_event(monkeypatch: pytest.MonkeyPatch, prefer: dict[str, tuple[Any, Any]] | None = None) -> EventRun:
    """Renvoie une soirée de 10 000 € répartis 40/30/30, avec salle, traiteur et prestataire choisis et plan approuvé."""
    run = EventRun("Organise une soirée pour 100 personnes, budget 10 000 €", interactive=True)
    run.remember({"guests": 100, "budget_total": 10000, "planning": PLANNING, "venue_filters": {"ids": ["salle_010"]}},
                 ["budget", "venue", "catering", "provider"])
    budget, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", chooser(prefer))
    assert run.delegate(budget, "Répartir le budget", "budget")["status"] == "success"
    for category in ("venue", "catering", "provider"):
        assert run.delegate(decision, category, category)["status"] == "success"
    assert run.costs()["allocations"] == {"venue": 4000, "catering": 3000, "provider": 3000}
    run.event_data["workflow"]["plan_approval"] = {"approved": True, "plan": {}, "content": "Plan approuvé",
                                                   "revision": run.event_data["workflow"]["revision"]}
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("Contrôles Python uniquement")))
    return run


def test_removing_funded_service_invalidates_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que retirer le traiteur financé invalide la répartition et renvoie le Supervisor vers Budgetary."""
    run = approved_event(monkeypatch)
    result = run.revise_event(remove=["catering"])
    assert "budget" in result["invalidated"]
    assert run.event_data["results"]["budget"] is None and run.costs()["allocations"] is None
    assert run.event_data["tasks"]["budget"]["status"] == "pending"
    assert "catering" not in run.event_data["tasks"] and run.event_data["workflow"]["plan_approval"] is None
    assert run.get_budget_context()["categories"] == ["venue", "provider"]
    # Aucun recalcul Python : la nouvelle répartition passe par Budgetary, sans le traiteur.
    budget, _, _, _ = create_all_agents()
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=lambda messages, **kwargs: (
        seen.append(json.loads(messages[1]["content"])),
        SimpleNamespace(content=json.dumps({"venue": .6, "catering": 0, "provider": .4}), tool_calls=None))[1]))
    assert run.delegate(budget, "Répartir entre salle et prestataire", "budget")["status"] == "success"
    assert seen[0]["categories"] == ["venue", "provider"]
    assert run.costs()["allocations"] == {"venue": 6000, "catering": 0, "provider": 4000}


def test_adding_service_still_invalidates_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie, en non-régression, qu'une prestation ajoutée après la répartition l'invalide toujours."""
    run = approved_event(monkeypatch)
    run.revise_event(remove=["provider"])
    budget, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=SimpleNamespace(
        content=json.dumps({"venue": .6, "catering": .4, "provider": 0}), tool_calls=None)))
    assert run.delegate(budget, "Répartir", "budget")["status"] == "success"
    assert run.event_data["workflow"]["budget_categories"] == ["venue", "catering"]
    monkeypatch.setattr(agent_module, "chat", chooser())
    assert run.delegate(decision, "Prestataire technique", "provider", tasks=["provider"])["status"] == "success"
    assert run.event_data["results"]["budget"] is None
    assert run.event_data["tasks"]["budget"]["status"] == "pending"
    assert run.event_data["workflow"]["budget_categories"] is None


def test_replace_caterer_excludes_previous_caterer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que « un autre traiteur » écarte l'ancien des candidats et que sa resélection est refusée."""
    run = approved_event(monkeypatch)
    old = run.event_data["results"]["catering"]
    run.revise_event(replace=["catering"])
    assert run.event_data["workflow"]["rejected_caterers"] == [old["id"]]
    assert run.event_data["tasks"]["catering"]["status"] == "pending"
    _, _, _, decision = create_all_agents()
    seen: list[dict[str, Any]] = []
    replies = iter([json.dumps(old), None])

    def stubborn(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Tente d'abord l'ancien traiteur, puis choisit le premier candidat proposé."""
        seen.append(messages)
        reply = next(replies)
        return SimpleNamespace(content=reply, tool_calls=None) if reply else chooser()(messages)

    monkeypatch.setattr(agent_module, "chat", stubborn)
    assert run.delegate(decision, "Un autre traiteur", "catering")["status"] == "success"
    candidates = json.loads(seen[0][1]["content"])["search"]["candidates"]
    assert candidates and old["id"] not in [row["id"] for row in candidates]
    assert "Traiteur écarté par l'utilisateur" in seen[1][-1]["content"]
    assert run.event_data["results"]["catering"]["id"] != old["id"]


def test_replace_provider_excludes_previous_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que « un autre prestataire » écarte l'ancien des candidats et que sa resélection est refusée."""
    run = approved_event(monkeypatch)
    old = run.event_data["results"]["providers"][0]
    run.revise_event(replace=["provider"])
    assert run.event_data["workflow"]["rejected_providers"] == [old["id"]]
    _, _, _, decision = create_all_agents()
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=lambda messages, **kwargs: (
        seen.append(messages), SimpleNamespace(content=json.dumps(old), tool_calls=None))[1]))
    result = run.delegate(decision, "Un autre prestataire", "provider")
    candidates = json.loads(seen[0][1]["content"])["search"]["candidates"]
    assert candidates and old["id"] not in [row["id"] for row in candidates]
    # L'agent qui insiste sur l'ancienne entreprise n'obtient jamais sa sélection.
    assert result["status"] == "error" and run.event_data["results"]["providers"] == []
    assert "Prestataire écarté par l'utilisateur" in seen[1][-1]["content"]


def test_change_formula_keeps_same_caterer_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un simple changement de formule n'exclut pas le traiteur retenu."""
    run = approved_event(monkeypatch, prefer={"catering": ("traiteur_076", "formule_01")})
    assert run.event_data["results"]["catering"] == {"id": "traiteur_076", "formula_id": "formule_01"}
    result = run.revise_event(replace_offer=["catering"])
    assert result["status"] == "updated" and run.event_data["tasks"]["catering"]["status"] == "pending"
    assert run.event_data["workflow"]["rejected_caterers"] == []
    _, _, _, decision = create_all_agents()
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(agent_module, "chat", chooser({"catering": ("traiteur_076", "formule_02")}, seen))
    assert run.delegate(decision, "Une autre formule chez le même traiteur", "catering")["status"] == "success"
    assert "traiteur_076" in [row["id"] for row in seen[0]["search"]["candidates"]]
    assert run.event_data["results"]["catering"] == {"id": "traiteur_076", "formula_id": "formule_02"}


def test_rejected_venues_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie, en non-régression, que le remplacement de salle reste protégé par rejected_venues seul."""
    run = approved_event(monkeypatch)
    old = run.event_data["results"]["venue"]["id"]
    run.revise_event(replace=["venue"])
    workflow = run.event_data["workflow"]
    assert workflow["rejected_venues"] == [old] and workflow["venue_replacement_pending"] is True
    assert workflow["rejected_caterers"] == workflow["rejected_providers"] == []
    assert not run.services_available(next(row for row in run.catalogs["venue"] if row["id"] == old))
    assert "ids" not in run.event_data["requirements"].get("venue_constraints", {})
