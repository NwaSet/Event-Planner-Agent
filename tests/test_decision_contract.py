"""Teste le contrat de délégation au Decision-Making via un replay minimal de la trace 4d4b9578.

Aucun LLM ni réseau réel : les réponses des agents sont simulées et la date du jour est figée.
"""

import copy
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from model import agent as agent_module, event_state, trace
from model.event_orchestrator import create_orchestrator
from model.event_state import EventRun
from controller.event_controller import run_conversation, continue_conversation
from dao.conversation_dao import load_conversation


FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "decision_4d4b9578.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fige la date du jour, neutralise le traceur et interdit tout appel LLM non simulé."""
    class Today(date):
        """Date dont le jour courant est figé pour rendre les tests reproductibles."""
        @classmethod
        def today(cls) -> date:
            """Renvoie la date fixe utilisée comme jour courant."""
            return cls(2026, 11, 26)

    monkeypatch.setattr(event_state, "date", Today)
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))


def bound_run(student: bool = True) -> tuple[EventRun, agent_module.Agent]:
    """Prépare un événement à Namur (budget et planning réussis) lié à un Supervisor réel."""
    run = EventRun("Étudiant, pour 100 personnes, maximum 10 000 €, un samedi de préférence." if student else
                   "Un anniversaire pour 100 personnes à Namur", interactive=True)
    run.remember({"city": "Namur", "location_scope": "city", "guests": 100, "budget_total": 10000,
                  **({"event_type": "soiree_etudiante"} if student else {})}, ["venue", "budget", "planning"])
    run.event_data["results"]["budget"] = {"venue": .4, "catering": .3, "provider": .3}
    run.event_data["results"]["planning"] = {"start": "2026-11-28T20:00", "end": "2026-11-29T04:00" if student else "2026-11-28T23:00"}
    if student:
        run.event_data["requirements"]["preferences"] = run.turn_request
    for task in ("budget", "planning"):
        run.event_data["tasks"][task] = {"status": "success"}
    supervisor = create_orchestrator()
    supervisor._bind(run)
    return run, supervisor


def test_decision_schema_requires_explicit_category_and_small_business_requirements() -> None:
    """Vérifie que le schéma de decision_making_agent exige une catégorie explicite et rien d'autre."""
    _, supervisor = bound_run()
    schema = next(item["function"] for item in supervisor.schemas if item["function"]["name"] == "decision_making_agent")
    parameters = schema["parameters"]
    assert "category" in parameters["required"]
    assert parameters["properties"]["category"]["enum"] == ["venue", "catering", "provider"]
    assert all(value in parameters["properties"]["category"]["description"] for value in ("venue", "catering", "provider"))
    assert set(parameters["properties"]) == {"instruction", "category"}
    assert parameters["required"] == ["instruction", "category"]


@pytest.mark.parametrize("category", [None, "", "salle", ["venue"]])
def test_missing_or_ambiguous_category_never_reaches_business_logic(monkeypatch: pytest.MonkeyPatch,
                                                                    category: Any) -> None:
    """Vérifie que toute catégorie absente ou ambiguë est rejetée sans délégation ni appel LLM."""
    run, supervisor = bound_run()
    delegate = Mock(side_effect=AssertionError("Ne pas atteindre la logique métier"))
    monkeypatch.setattr(run, "delegate", delegate)
    arguments = {"demande": "Salle", **({"category": category} if category is not None else {})}
    result = supervisor.fonctions["decision_making_agent"](**arguments)
    assert result["code"] == "invalid_arguments" and "category" in result["error"]
    delegate.assert_not_called()
    agent_module.chat.assert_not_called()


def test_logged_arguments_do_not_invent_constraints_or_writer_task() -> None:
    """Vérifie que les arguments journalisés n'inventent ni contraintes, ni filtres, ni tâche de rédaction."""
    run, supervisor = bound_run()
    arguments = copy.deepcopy(FIXTURE["calls"][1]["arguments"])
    result = supervisor.fonctions["decision_making_agent"](**arguments)
    assert result["status"] == "no_match"
    req = run.event_data["requirements"]
    assert not set(req) & {"provider_vat_rate", "provider_distance_km", "catering_distance_km", "provider_vehicles",
                           "document_kind", "venue_filters", "catering_filters", "provider_filters", "music_required"}
    assert "documents" not in run.event_data["tasks"]
    filters = run.context("venue")["filters"]
    assert not set(filters) & {"accessible", "seated", "space_type"}
    assert filters["event_type"] == "soiree_etudiante" and filters["max_budget"] == 4000
    assert run.event_data["tasks"]["planning"]["status"] == run.event_data["tasks"]["budget"]["status"] == "success"
    agent_module.chat.assert_not_called()


def test_compatible_candidates_require_a_qualitative_specialist_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que des candidats compatibles déclenchent un appel au spécialiste sans filtres inventés."""
    run, supervisor = bound_run(student=False)
    calls = []

    def select(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le spécialiste : contrôle les filtres reçus et choisit le dernier candidat."""
        calls.append(agent)
        payload = json.loads(messages[1]["content"])
        assert not set(payload["filters"]) & {"accessible", "seated", "space_type"}
        assert "catering_filters" not in payload and "provider_filters" not in payload
        return SimpleNamespace(content=json.dumps({"id": payload["search"]["candidates"][-1]["id"]}), tool_calls=None)

    monkeypatch.setattr(agent_module, "chat", select)
    result = supervisor.fonctions["decision_making_agent"](category="venue", demande="Salle",
        requirements={"venue_filters": {"accessible": True, "seated": True, "space_type": "les deux"},
                      "provider_vat_rate": .2, "provider_distance_km": 0, "document_kind": "email"})
    assert result["status"] == "success" and calls == ["decision making agent"]
    assert run.event_data["results"]["venue"]["id"] == result["result"]["id"]


def test_logged_revision_does_not_reintroduce_invented_filters_or_restart_no_match() -> None:
    """Vérifie que la révision journalisée reste sans effet et ne relance pas la recherche sans résultat."""
    run, supervisor = bound_run()
    supervisor.fonctions["decision_making_agent"](category="venue", demande="Salle")
    before = copy.deepcopy(run.event_data)
    attempts = copy.deepcopy(run.attempts)
    revision = copy.deepcopy(FIXTURE["calls"][2]["arguments"] )
    revision["requirements"]["planning"] = copy.deepcopy(run.event_data["results"]["planning"])
    result = supervisor.fonctions["revise_event"](**revision)
    assert result["status"] == "unchanged"
    assert run.event_data == before and run.attempts == attempts


def test_unrequested_writer_and_document_task_are_rejected_without_execution() -> None:
    """Vérifie que le rédacteur et la tâche documents non demandés sont refusés sans exécution."""
    run, supervisor = bound_run()
    result = supervisor.fonctions["writer_agent"](demande="Rédige un email", tasks=["documents"], requirements={"document_kind": "email"})
    assert result["status"] == "not_requested"
    assert "documents" not in run.event_data["tasks"] and "document_kind" not in run.event_data["requirements"]
    agent_module.chat.assert_not_called()


def tool_message(name: str, **arguments: Any) -> SimpleNamespace:
    """Construit une réponse LLM simulée contenant un unique appel d'outil."""
    return SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id=name,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))])


def test_real_scenario_two_messages_saved_reopened_and_useful_revision(monkeypatch: pytest.MonkeyPatch,
                                                                       tmp_path: Path) -> None:
    """Vérifie que le scénario réel en deux messages est sauvegardé, rouvert puis utilement révisé."""
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=tool_message("clarify", question="Quel type et combien de personnes ?")))
    conversation = run_conversation("Organise un événement uniquement à Namur.", directory=tmp_path, orchestrator_factory=create_orchestrator)
    assert conversation["event_data"]["workflow"]["pending_input"]["kind"] == "clarification"
    answer = "Étudiant, pour 100 personnes, maximum 10 000 €, un samedi de préférence."
    stages = iter([
        tool_message("budgetary_agent", demande="Répartition", requirements={"city": "Namur", "guests": 100,
            "event_type": "soiree_etudiante", "budget_total": 10000, "weekday": "saturday"}, tasks=["planning", "budget", "venue"]),
        tool_message("planning_agent", demande="Date un samedi de préférence"),
        tool_message("decision_making_agent", **FIXTURE["calls"][0]["arguments"]),
        tool_message("decision_making_agent", **FIXTURE["calls"][1]["arguments"]),
        tool_message("revise_event", **FIXTURE["calls"][2]["arguments"]),
        SimpleNamespace(content="Aucune salle compatible à Namur ; les décisions indépendantes restent acquises.", tool_calls=None),
    ])
    agents = []

    def simulate(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le Supervisor, l'agent budgétaire et l'agent de planification selon l'agent appelé."""
        agents.append(agent)
        if agent == "Supervisor":
            return next(stages)
        if agent == "budgetary agent":
            return SimpleNamespace(content=json.dumps({"venue": 1, "catering": 0, "provider": 0}), tool_calls=None)
        if agent == "planning agent":
            payload = json.loads(messages[1]["content"])
            assert "weekday" not in payload["requirements"]
            assert "préférence" in payload["requirements"]["preferences"]
            return SimpleNamespace(content=json.dumps({"start": "2026-11-28T20:00", "end": "2026-11-29T04:00"}), tool_calls=None)
        pytest.fail("Aucun Decision-Making nécessaire sans candidat compatible")

    monkeypatch.setattr(agent_module, "chat", simulate)
    conversation = continue_conversation(conversation, answer, directory=tmp_path, orchestrator_factory=create_orchestrator)
    data = conversation["event_data"]
    assert data["tasks"]["venue"]["status"] == "no_match"
    assert "documents" not in data["tasks"]
    assert not set(data["requirements"]) & {"provider_vat_rate", "provider_distance_km", "catering_distance_km",
                                            "venue_filters", "catering_filters", "provider_filters", "weekday"}
    assert data["results"]["planning"] and data["results"]["budget"] and conversation["status"] == "partial"
    assert agents.count("planning agent") == agents.count("budgetary agent") == 1
    assert "decision making agent" not in agents
    reopened = load_conversation(conversation["conversation_id"], tmp_path)
    assert reopened == conversation
    original_plan, original_budget = copy.deepcopy(data["results"]["planning"]), copy.deepcopy(data["results"]["budget"])
    run = EventRun("Cherche dans les environs, dans la province de Namur", event_data=reopened["event_data"], interactive=True)
    supervisor = create_orchestrator()
    supervisor._bind(run)
    result = supervisor.fonctions["revise_event"](requirements={"location_scope": "province_fallback"})
    assert result["status"] == "updated" and run.event_data["tasks"]["venue"]["status"] == "pending"
    assert run.event_data["results"]["planning"] == original_plan and run.event_data["results"]["budget"] == original_budget

    def choose(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Contrôle la recherche élargie à la province et choisit le premier candidat."""
        payload = json.loads(messages[1]["content"])
        assert payload["location_search"]["expanded"]
        assert payload["filters"]["province"] == "Namur" and payload["filters"]["city"] == "Namur"
        assert payload["location_search"]["selected_city"] == "Dinant"
        return SimpleNamespace(content=json.dumps({"id": payload["search"]["candidates"][0]["id"]}), tool_calls=None)

    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=choose))
    assert supervisor.fonctions["decision_making_agent"](category="venue", demande="Salle dans la province")["status"] == "success"
    assert agent_module.chat.call_count == 1
    assert supervisor.fonctions["decision_making_agent"](category="venue", demande="Même recherche")["status"] == "reused"
    assert agent_module.chat.call_count == 1


def test_confirmed_constraints_are_reused_even_if_not_repeated_in_message() -> None:
    """Vérifie que les contraintes confirmées sont réutilisées même si le message ne les répète pas."""
    run, supervisor = bound_run(student=False)
    run.event_data["requirements"]["venue_constraints"] = {"space_type": "exterieur"}
    captured = Mock(return_value={"status": "captured"})
    run.delegate = captured
    supervisor.fonctions["decision_making_agent"](category="venue", demande="Salle")
    assert run.context("venue")["filters"]["space_type"] == "exterieur"


def test_only_supported_space_filter_remains_after_simplification() -> None:
    """Vérifie que seul le filtre de type d'espace subsiste après simplification des exigences."""
    run = EventRun("Salle avec accès PMR obligatoire, places assises, intérieur et extérieur", interactive=True)
    req = run.supervisor_requirements({"accessible": True, "seated": True, "space_type": "les deux"}, category="venue")
    run.remember(req)
    filters = run.context("venue")["filters"]
    assert "accessible" not in filters and "seated" not in filters and filters["space_type"] == "les deux"
    assert "venue_filters" not in run.event_data["requirements"]


@pytest.mark.parametrize("rate,distance", [(0, 0), (.2, 25)])
def test_explicit_financial_values_remain_valid_without_assumed_defaults(rate: float, distance: int) -> None:
    """Vérifie que la TVA, les distances et les véhicules explicites ne deviennent pas des exigences."""
    run = EventRun(f"TVA {rate * 100:g} %, prestataire à {distance} km, traiteur à {distance} km, 1 véhicule", interactive=True)
    values = {"provider_vat_rate": rate, "provider_distance_km": distance,
              "catering_distance_km": distance, "provider_vehicles": 1}
    assert run.supervisor_requirements(values) == {}


def test_explicit_email_request_still_creates_pending_plan_approval() -> None:
    """Vérifie que la demande explicite d'email crée une validation du plan en attente sans appel LLM."""
    run, supervisor = bound_run(student=False)
    run.event_data["results"]["venue"] = {"id": "salle_010"}
    run.event_data["tasks"]["venue"] = {"status": "success"}
    run.turn_request = "Rédige un email de demande de devis à la salle"
    assert supervisor.fonctions["writer_agent"](demande="Email", requirements={"document_kind": "email"}, tasks=["documents"])["status"] == "waiting"
    assert run.event_data["workflow"]["pending_input"]["kind"] == "plan_approval"
    agent_module.chat.assert_not_called()


def test_identical_no_match_and_replace_do_not_repeat_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que le remplacement ou la reformulation d'une recherche sans résultat ne la relancent pas."""
    run, supervisor = bound_run()
    from model import event_state as state
    search = Mock(wraps=state.search_candidates)
    monkeypatch.setattr(state, "search_candidates", search)
    assert supervisor.fonctions["decision_making_agent"](category="venue", demande="Salle")["status"] == "no_match"
    calls = search.call_count
    assert supervisor.fonctions["revise_event"](requirements={}, replace=["venue"])["status"] == "unchanged"
    assert supervisor.fonctions["decision_making_agent"](category="venue", demande="Autre formulation identique")["status"] == "reused"
    assert search.call_count == calls
    agent_module.chat.assert_not_called()


def test_stringified_requirements_are_rejected_before_state_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que des exigences passées en chaîne JSON sont rejetées avant toute délégation."""
    run, supervisor = bound_run()
    delegate = Mock(side_effect=AssertionError("Contrat invalide"))
    monkeypatch.setattr(run, "delegate", delegate)
    result = supervisor.fonctions["decision_making_agent"](category="venue", demande="Salle", requirements='{"city":"Namur"}')
    assert result["code"] == "invalid_arguments"
    delegate.assert_not_called()


def test_weekday_preference_survives_unsupported_accessibility() -> None:
    """Vérifie que la préférence de jour reste en préférence malgré l'accessibilité non prise en charge."""
    run = EventRun("Accès PMR obligatoire, un samedi de préférence.", interactive=True)
    requirements = run.supervisor_requirements({"accessible": True, "weekday": "saturday"})
    assert "accessible" not in requirements
    assert "weekday" not in requirements and "samedi" in requirements["preferences"]


@pytest.mark.parametrize("wording", ["Sans email", "Pas d'email", "Pas de mail", "Aucun courriel"])
def test_unwanted_document_cannot_be_added(wording: str) -> None:
    """Vérifie que le refus explicite d'email empêche d'ajouter un document."""
    run = EventRun(wording + ". Une salle seulement.", interactive=True)
    assert not run.document_requested()
    assert run.supervisor_requirements({"document_kind": "email"}) == {}


def test_unknown_null_budget_does_not_erase_known_budget_but_explicit_unlimited_does() -> None:
    """Vérifie que le budget à None n'efface le budget connu que s'il est déclaré illimité."""
    run, supervisor = bound_run()
    assert run.supervisor_requirements({"budget_total": None}) == {}
    run = EventRun("Finalement, budget illimité", event_data=run.event_data, interactive=True)
    supervisor._bind(run)
    result = supervisor.fonctions["revise_event"](requirements={"budget_total": None})
    assert result["status"] == "updated"
    assert "budget_total" not in run.event_data["requirements"] and run.event_data["results"]["budget"] is None


def test_structured_headcount_and_budget_are_not_silently_discarded() -> None:
    """Vérifie que le nombre d'invités et le budget structurés sont conservés, même à zéro."""
    run = EventRun("Organise un événement à Namur", interactive=True)
    assert run.supervisor_requirements({"guests": 100, "budget_total": 0}) == {"guests": 100, "budget_total": 0}


def test_legacy_accessibility_and_seating_are_removed() -> None:
    """Vérifie que les anciens filtres de salle (PMR, places assises, espace, limite) sont retirés."""
    run = EventRun("Une salle PMR avec des places assises obligatoires", interactive=True)
    assert run.supervisor_requirements({"venue_filters": {"accessible": True, "seated": True,
                                                          "space_type": "les deux", "limit": 5}}, category="venue") == {}
