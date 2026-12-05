"""Permet de tester les scénarios métier de l'orchestration sans réseau ni facturation LLM.

Le LLM, la météo et l'approbation humaine sont simulés pour vérifier la délégation du Supervisor,
la validation des exigences, la recherche dans les catalogues, le budget, la rédaction des emails
et la synthèse finale produite par Python.
"""

import copy
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from model import agent as agent_module, event_state, llm, trace
from model.agent import Agent
from model.agents import create_all_agents, tools
from model.agents.search import compact_tool, compatible, load_catalogs, search_candidates
from model.event_orchestrator import create_orchestrator
from model.event_state import EventRun, encode


PLANNING = {"start": "2026-12-19T20:00", "end": "2026-12-20T00:00"}
STUDENT_PLANNING = {"start": "2026-12-05T22:00", "end": "2026-12-06T04:00"}
WEATHER_FORECAST = {"temperature_min": 3.4, "temperature_max": 7.3, "precipitation_mm": 0,
                    "rain_probability": 20, "wind_max_kmh": 20.2, "weather_code": 3}


def message(content: str | None = None, *calls: SimpleNamespace) -> SimpleNamespace:
    """Construit une réponse LLM simulée avec un contenu et d'éventuels appels d'outils."""
    return SimpleNamespace(content=content, tool_calls=list(calls) or None)


def call(name: str, **arguments: Any) -> SimpleNamespace:
    """Construit un appel d'outil simulé dont les arguments sont encodés en JSON."""
    return SimpleNamespace(id=name + str(len(encode(arguments))),
                           function=SimpleNamespace(name=name, arguments=encode(arguments)))


@pytest.fixture(autouse=True)
def quiet_and_fixed_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fige la date du jour, coupe les traces et interdit tout appel LLM non simulé."""

    class Today(date):
        """Date dont le jour courant est figé au 24 novembre 2026."""

        @classmethod
        def today(cls) -> "Today":
            """Renvoie la date figée du 24 novembre 2026."""
            return cls(2026, 11, 24)

    monkeypatch.setattr(event_state, "date", Today)
    monkeypatch.setattr(trace, "tracer", Mock())
    # Toute tentative LLM doit être remplacée explicitement par le scénario.
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))


def select_first(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
    """Simule un spécialiste qui choisit le premier candidat (après une recherche s'il n'y en a aucun)."""
    payload = json.loads(messages[1]["content"])
    candidates = payload["search"]["candidates"]
    if not candidates:
        if len(messages) == 2:
            return message(None, call({"venue": "get_venues", "catering": "get_caterers", "provider": "get_providers"}[payload["task"]]))
        candidates = json.loads(messages[-1]["content"])["candidates"]
    candidate = candidates[0]
    selected = {"id": candidate["id"]}
    if payload["task"] == "catering":
        selected["formula_id"] = candidate["formules"][0]["id"]
    if payload["task"] == "provider":
        selected["kit_id"] = candidate["kits"][0]["id"]
    return message(encode(selected))


def prepared(requirements: dict[str, Any] | None = None, tasks: list[str] | None = None) -> EventRun:
    """Crée un EventRun de test avec les exigences et les tâches données (salle par défaut)."""
    run = EventRun("Demande de test")
    run.remember(requirements or {}, tasks or ["venue"])
    return run


@pytest.mark.parametrize("nested,top", [(False, ["planning"]), (True, None), (True, ["planning"])])
def test_delegation_tasks_normalization_needs_no_llm_repair(
        monkeypatch: pytest.MonkeyPatch, nested: bool, top: list[str] | None) -> None:
    """Vérifie que les tâches imbriquées dans les exigences sont normalisées sans réparation LLM."""
    run = EventRun("Une date")
    _, _, planning, _ = create_all_agents()
    requirements = {"city": "Namur", **({"tasks": ["planning"]} if nested else {})}
    original = copy.deepcopy(requirements)
    chat = Mock(return_value=message(encode(PLANNING)))
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(planning, "Date", "planning", requirements=requirements, tasks=top)["status"] == "success"
    assert requirements == original and "tasks" not in run.event_data["requirements"]
    assert run.complete() and run.counters["llm_calls"] == 1
    chat.assert_called_once()


def test_delegation_tasks_order_is_not_a_conflict() -> None:
    """Vérifie que les mêmes tâches dans un ordre différent ne sont pas un conflit."""
    run = EventRun("test")
    run.remember({"tasks": ["venue", "planning"]}, ["planning", "venue"])
    assert set(run.event_data["tasks"]) == {"venue", "planning"}


@pytest.mark.parametrize("nested,top", [(["planning"], ["venue"]), (["planning"], []),
                                       ([], None), ("planning", None), (["unknown"], None)])
def test_delegation_tasks_conflicts_or_invalid_values_are_not_silently_merged(
        monkeypatch: pytest.MonkeyPatch, nested: list[str] | str, top: list[str] | None) -> None:
    """Vérifie que des tâches contradictoires ou invalides sont refusées sans appel LLM."""
    run = EventRun("test")
    _, _, planning, _ = create_all_agents()
    result = run.delegate(planning, "Date", "planning", requirements={"tasks": nested}, tasks=top)
    assert result["code"] == "invalid_requirements"
    assert not run.event_data["results"]["planning"]
    agent_module.chat.assert_not_called()


def test_tasks_recovery_does_not_weaken_business_validation() -> None:
    """Vérifie que la récupération des tâches n'affaiblit pas la validation des champs inconnus ou de l'effectif."""
    with pytest.raises(ValueError, match="inconnus"):
        EventRun("test").remember({"tasks": ["planning"], "unknown": True})
    with pytest.raises(ValueError, match="Effectif"):
        EventRun("test").remember({"tasks": ["planning"], "guests": -1})


def simulate_weather_http(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Simule les réponses HTTP de géocodage et de prévision Open-Meteo pour Namur."""
    geo = Mock()
    geo.json.return_value = {"results": [{"name": "Namur", "country": "Belgique", "latitude": 50.46, "longitude": 4.86}]}
    forecast = Mock()
    forecast.json.return_value = {"daily": {"time": ["2026-12-05"],
        **{field: [WEATHER_FORECAST[key]] for key, field in tools.WEATHER_FIELDS.items()}}}
    get = Mock(side_effect=[geo, forecast])
    monkeypatch.setattr(tools.requests, "get", get)
    monkeypatch.setattr(tools, "date", event_state.date)
    return get


def test_weather_captured_from_validated_api_shared_and_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la météo validée est capturée une seule fois, partagée avec la salle et résumée."""
    run = prepared({"city": "Namur"}, ["planning", "venue"])
    _, _, planning, _ = create_all_agents()
    original = planning.fonctions
    get = simulate_weather_http(monkeypatch)
    chat = Mock(side_effect=[message(None, call("get_meteo", day="2026-12-05", city="Namur"),
                                    call("get_meteo", day="2026-12-05", city=" namur ")),
                             message(encode(STUDENT_PLANNING))])
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(planning, "Date et météo", "planning")["status"] == "success"
    weather = run.event_data["results"]["weather"]
    assert len(weather) == 1 and weather[0]["status"] == "available"
    assert weather[0]["source"] == "Open-Meteo" and weather[0]["city"] == "Namur"
    assert weather[0]["date"] == "2026-12-05" and weather[0]["forecast"] == WEATHER_FORECAST
    assert run.context("venue")["weather"] == weather[0]
    assert get.call_count == 2 and chat.call_count == 2  # géocodage + prévision, sans synthèse LLM
    assert planning.fonctions is original
    assert "3.4 à 7.3 °C" in run.summary("") and "sans garantie" in run.summary("")
    assert "weather" not in run.context("provider")


def test_decision_agent_receives_forecast_without_relaxing_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'agent de décision reçoit la prévision sans que les contraintes soient relâchées."""
    run = prepared({"city": "Namur", "guests": 100, "planning": {
        "start": "2026-12-05T20:00", "end": "2026-12-05T23:00"}}, ["venue"])
    simulate_weather_http(monkeypatch)
    run.observe_weather("2026-12-05", "Namur")
    _, _, _, decision = create_all_agents()

    def choose(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Vérifie la météo et les filtres transmis puis choisit le premier candidat."""
        payload = json.loads(messages[1]["content"])
        assert payload["weather"]["forecast"] == WEATHER_FORECAST
        assert payload["filters"]["guests"] == 100
        assert all(row["lieux"]["commune"] == "Namur" for row in payload["search"]["candidates"])
        return select_first(messages)

    monkeypatch.setattr(agent_module, "chat", choose)
    assert run.delegate(decision, "Salle couverte si possible", "venue")["status"] == "success"


@pytest.mark.parametrize("failure", ["api_error", "horizon"])
def test_weather_unavailable_is_stored_without_blocking_planning(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Vérifie qu'une météo indisponible est mémorisée sans nouvel appel API ni blocage du planning."""
    run = prepared({"city": "Namur"}, ["planning"])
    _, _, planning, _ = create_all_agents()
    monkeypatch.setattr(tools, "date", event_state.date)
    get = Mock(side_effect=tools.requests.ConnectionError("offline"))
    monkeypatch.setattr(tools.requests, "get", get)
    day = "2026-12-05" if failure == "api_error" else "2026-12-19"
    schedule = STUDENT_PLANNING if failure == "api_error" else PLANNING
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=[
        message(None, call("get_meteo", day=day, city="Namur")), message(encode(schedule))]))
    assert run.delegate(planning, "Date", "planning")["status"] == "success"
    observation = run.event_data["results"]["weather"][0]
    assert observation["status"] == "unavailable" and "forecast" not in observation
    assert observation["code"] == ("api_error" if failure == "api_error" else "forecast_unavailable")
    assert run.observe_weather(day, "Namur") == observation  # pas de nouvelle tentative API
    assert get.call_count == (1 if failure == "api_error" else 0)
    assert "indisponible" in run.summary("") and "°C" not in run.summary("")


@pytest.mark.parametrize("city,day", [("Dinant", "2026-12-05"), ("Namur", "2026-12-06"), ("Namur", None)])
def test_weather_not_forwarded_for_another_city_or_date(
        monkeypatch: pytest.MonkeyPatch, city: str, day: str | None) -> None:
    """Vérifie que la météo n'est pas transmise à la salle pour une autre ville ou une autre date."""
    run = prepared({"city": city, **({"date": day} if day else {})})
    simulate_weather_http(monkeypatch)
    run.observe_weather("2026-12-05", "Namur")
    assert "weather" not in run.context("venue")


def test_no_weather_call_or_summary_when_planning_does_not_need_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'aucun appel ni résumé météo n'a lieu quand le planning n'en a pas besoin."""
    run = prepared({}, ["planning"])
    _, _, planning, _ = create_all_agents()
    get = Mock()
    monkeypatch.setattr(tools.requests, "get", get)
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message(encode(PLANNING))))
    assert run.delegate(planning, "Date", "planning")["status"] == "success"
    assert run.event_data["results"]["weather"] == [] and "weather" not in run.context("venue")
    assert "Météo consultée" not in run.summary("")
    get.assert_not_called()


@pytest.mark.parametrize("location", ["Uniquement à Namur", "Obligatoirement dans la commune de Namur",
                                      "Pas en dehors de Namur", "Autour de Namur, mais uniquement à Namur"])
def test_strict_city_never_expands_even_when_province_has_candidates(
        monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    """Vérifie qu'une ville imposée n'est jamais élargie à la province, même s'il y a des candidats."""
    run = EventRun("Soirée étudiante. " + location)
    run.remember({"city": "Namur", "guests": 120, "planning": STUDENT_PLANNING}, ["venue"])
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Salle", "venue")["status"] == "no_match"
    assert run.event_data["workflow"]["location_search"] is None and run.event_data["results"]["venue"] is None
    assert "recherche élargie" not in run.summary("")
    agent_module.chat.assert_not_called()


@pytest.mark.parametrize("location", ["Dans le coin de Namur", "Autour de Namur", "Près de Namur", "Dans les environs de Namur"])
def test_soft_city_expands_to_same_province_and_preserves_actual_commune(
        monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    """Vérifie qu'une ville souple s'élargit à la province en conservant la commune réelle de la salle."""
    run = EventRun("Soirée étudiante. " + location)
    run.remember({"guests": 120, "planning": STUDENT_PLANNING}, ["venue"])
    _, _, _, decision = create_all_agents()

    def choose(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Vérifie la recherche élargie à Dinant puis choisit le premier candidat."""
        payload = json.loads(messages[1]["content"])
        assert payload["filters"]["city"] == "Namur"
        assert payload["location_search"]["selected_city"] == "Dinant"
        assert payload["location_search"]["requested_city"] == "Namur"
        assert all(row["lieux"]["commune"] == "Dinant" for row in payload["search"]["candidates"])
        assert payload["filters"]["event_type"] == "soiree_etudiante" and payload["filters"]["guests"] == 120
        return select_first(messages)

    chat = Mock(side_effect=choose)
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.event_data["results"]["venue"] == {"id": "salle_109"}
    assert run.event_data["requirements"]["city"] == "Namur"  # demande originale conservée
    run.remember({"preferences": "Bon son"})  # les vérifications ultérieures acceptent la salle de la zone étendue
    assert run.context("venue")["filters"]["city"] == "Namur"
    output = run.summary("")
    assert "recherche rapprochée de Dinant" in output
    assert "Halle des Hautes Lumières — Dinant" in output and "Distance à vol d'oiseau" in output
    chat.assert_called_once()


def test_soft_city_keeps_local_results_before_considering_province(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une ville souple garde les résultats locaux avant d'envisager la province."""
    run = EventRun("Anniversaire autour de Namur")
    run.remember({"event_type": "anniversaire", "guests": 100}, ["venue"])
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.selected_row("venue")["lieux"]["commune"] == "Namur"
    assert run.event_data["workflow"]["location_search"] is None


@pytest.mark.parametrize("requirements", [
    {"guests": 10000}, {"venue_filters": {"ids": ["salle_010"]}},
    {"venue_filters": {"max_budget": 1}}, {"venue_filters": {"space_type": "exterieur"}},
    {"planning": {"start": "2026-12-05T22:00", "end": "2026-12-06T06:00"}},
])
def test_expansion_cannot_bypass_capacity_ids_budget_space_or_hours(
        monkeypatch: pytest.MonkeyPatch, requirements: dict[str, Any]) -> None:
    """Vérifie que l'élargissement ne contourne ni capacité, ni identifiants, ni budget, ni espace, ni horaires."""
    run = EventRun("Soirée étudiante autour de Namur")
    run.remember({"guests": 120, "planning": STUDENT_PLANNING, **requirements}, ["venue"])
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Salle", "venue")["status"] == "no_match"
    assert run.event_data["results"]["venue"] is None
    assert run.event_data["workflow"]["location_search"] is None
    agent_module.chat.assert_not_called()


def test_expansion_allows_previously_selected_provider_without_exclusivity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'élargissement conserve le prestataire déjà choisi, faute d'exclusivité de la salle."""
    run = EventRun("Soirée étudiante autour de Namur")
    run.remember({"guests": 120, "planning": STUDENT_PLANNING, "province": "Namur"}, ["venue", "provider"])
    run.record("provider", {"status": "success", "result": {"id": "002", "kit_id": 1}})
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.event_data["results"]["providers"] == [{"id": "002", "kit_id": 1}]  # Première salle : service compatible conservé.
    assert run.event_data["tasks"]["provider"]["status"] == "success"


def test_expansion_cannot_be_redirected_to_another_province_by_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un appel d'outil ne peut pas rediriger la recherche élargie vers une autre province."""
    run = EventRun("Soirée étudiante autour de Namur")
    run.remember({"guests": 120, "planning": STUDENT_PLANNING, "province": "Namur"}, ["venue"])
    _, _, _, decision = create_all_agents()

    def fake(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Demande le Hainaut, vérifie le refus des filtres puis choisit une salle namuroise."""
        if len(messages) == 2:
            return message(None, call("get_venues", province="Hainaut"))
        observation = json.loads(messages[-1]["content"])
        assert observation["status"] == "invalid_filters" and "province" in observation["error"]
        return message(encode({"id": "salle_109"}))

    monkeypatch.setattr(agent_module, "chat", fake)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.selected_row("venue")["lieux"]["province"] == "Namur"


def test_unknown_soft_city_does_not_fall_back_to_entire_country(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une ville inconnue ne provoque pas de repli sur tout le pays."""
    run = prepared({"city": "Ville inconnue", "location_scope": "city"})
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Salle", "venue")["status"] == "no_match"
    assert run.event_data["workflow"]["location_search"] is None
    agent_module.chat.assert_not_called()


STUDENT_REQUEST = ("On aimerait faire une grosse soirée entre étudiants dans le coin de Namur, "
                   "avec du bon son et de la place pour danser. On est environ 120 et on n'a pas vraiment "
                   "de limite de prix. Tu peux nous organiser ça ?")


@pytest.mark.parametrize("compatible_venue", [True, False])
def test_real_student_request_integration_with_structural_fix_weather_finance_and_geography(
        monkeypatch: pytest.MonkeyPatch, compatible_venue: bool) -> None:
    """Vérifie de bout en bout la vraie demande étudiante : météo, élargissement géographique et coûts."""
    get = simulate_weather_http(monkeypatch)
    stages = []
    if not compatible_venue:
        catalogs = load_catalogs()
        catalogs["venue"] = [row for row in catalogs["venue"] if row["id"] != "salle_109"]
        monkeypatch.setattr(event_state, "load_catalogs", lambda: catalogs)

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Joue le Supervisor et les spécialistes tour par tour selon l'agent appelé."""
        stages.append(agent)
        if agent == "planning agent":
            if len(messages) == 2:
                return message(None, call("get_meteo", day="2026-12-05", city="Namur"))
            return message(encode(STUDENT_PLANNING))
        if agent == "decision making agent":
            payload = json.loads(messages[1]["content"])
            if payload["task"] == "venue":
                assert payload["location_search"]["selected_city"] == "Dinant"
                assert "weather" not in payload  # Namur n'est pas la météo de Dinant
            return select_first(messages)
        assert agent == "Supervisor"
        turn = stages.count("Supervisor")
        if turn == 1:
            tasks = ["planning", "venue", "provider"]
            return message(None, call("planning_agent", demande="Date et météo", tasks=tasks, requirements={
                "city": "Namur", "event_type": "soiree_etudiante", "guests": 120, "budget_total": None,
                "rental_period": "soiree", "music_required": True, "province": "Namur", "tasks": tasks}))
        if turn == 2:
            return message(None, call("decision_making_agent", category="venue", demande="Salle"))
        if turn == 3:
            return message(None, call("decision_making_agent", category="provider", demande="Bon son"))
        assert turn == 4 and not compatible_venue
        return message("Résultats partiels : aucune salle compatible, prestataire proposé.")

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    output = supervisor.run(STUDENT_REQUEST)
    assert supervisor.last_status == ("success" if compatible_venue else "partial")
    assert supervisor.event_data["results"]["planning"] == STUDENT_PLANNING
    assert supervisor.counters["llm_calls"] == (7 if compatible_venue else 6)
    assert supervisor.counters["delegations"] == (3 if compatible_venue else 2)
    assert get.call_count == 2 and len(supervisor.event_data["results"]["weather"]) == 1
    assert "05/12/2026 à 22:00" in output and "06/12/2026 à 04:00" in output
    assert "Météo consultée — Namur, 2026-12-05" in output
    if compatible_venue:
        assert "Coût TTC total : non déterminable" not in output
        assert "TVA du prestataire inconnue" not in output
        assert supervisor.event_data["results"]["venue"] == {"id": "salle_109"}
        assert supervisor.event_data["results"]["providers"][0]["id"] == "009"  # Classement géographique simulé, aucune exclusivité.
        assert "— Dinant" in output and "TTC" in output
    else:
        assert supervisor.event_data["results"]["venue"] is None
        assert supervisor.event_data["results"]["providers"]
        assert supervisor.event_data["tasks"]["provider"]["status"] == "success"
        assert "future salle à confirmer" in output
        assert "Somme connue à mobiliser" in output and ": 0,00 EUR" not in output


def test_final_financial_response_cannot_replace_python_amounts_with_llm_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la réponse finale garde les montants calculés par Python et non ceux affirmés par le LLM."""

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue une salle puis affirme faussement que tout est gratuit."""
        if agent == "decision making agent":
            return select_first(messages)
        if tools is None:
            return message("Tout est gratuit, total garanti : 0 EUR.")
        return message(None, call("decision_making_agent", demande="Salle", category="venue", tasks=["venue"],
                                  requirements={"venue_filters": {"ids": ["salle_001"], "rental_period": "soiree"}}))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    response = supervisor.run("Salle pour une soirée")
    assert supervisor.last_status == "success"
    assert "gratuit" not in response and "total garanti" not in response
    assert "2 425,00 EUR TTC" in response and "tout compris" in response
    assert "2 425,00 EUR" in response


def test_natural_supervisor_finish_returns_and_traces_only_the_verified_summary(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une fin naturelle du Supervisor renvoie et trace uniquement le résumé vérifié."""
    turns = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue une salle puis conclut par un texte inventé."""
        if agent == "decision making agent":
            return select_first(messages)
        turns.append(1)
        if len(turns) == 1:
            return message(None, call("decision_making_agent", demande="Salle", category="venue",
                                      requirements={"venue_filters": {"ids": ["salle_001"], "rental_period": "soiree"}}))
        return message("Salle inventée gratuite, tout est réservé.")

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    response = supervisor.run("Salle pour une soirée")
    assert supervisor.last_status == "success" and supervisor.counters["llm_calls"] == 3
    assert "Domaine des Brumes Dorées" in response and "2 425,00 EUR TTC" in response
    assert "inventée" not in response and "aucune réservation confirmée" in response
    final_traces = [entry.args[2] for entry in trace.tracer.call_args_list
                    if entry.args[:2] == ("Supervisor", "RESPONSE")]
    assert final_traces == [response]


def test_dictionary_preferences_are_losslessly_normalized_for_all_specialists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que des préférences en dictionnaire sont converties sans perte en texte pour tous les spécialistes."""
    preferences = {"ambiance": "étudiante", "musique": {"style": "électro", "volume": "modéré"},
                   "options": ["buffet", "extérieur"], "inconnue": None}
    run = EventRun("Soirée à Namur")
    _, _, planning, _ = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message(encode(PLANNING))))
    assert run.delegate(planning, "Date", "planning", requirements={"preferences": preferences})["status"] == "success"
    stored = run.event_data["requirements"]["preferences"]
    assert isinstance(stored, str) and json.loads(stored) == preferences
    assert run.context("planning")["requirements"]["preferences"] == stored
    assert run.context("budget")["requirements"]["preferences"] == stored
    assert run.context("documents")["requirements"]["preferences"] == stored
    for category in ("venue", "catering", "provider"):
        assert run.context(category)["preferences"] == stored
        assert "event_type" not in run.context(category)["filters"]  # préférence ≠ exigence


def test_corrected_preferences_retry_after_first_failure_without_losing_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que des préférences corrigées permettent un nouvel essai sans perdre les tâches prévues."""
    run = EventRun("Date et prestataire")
    _, _, planning, _ = create_all_agents()
    bad = {"preferences": ["électro"]}
    first = run.delegate(planning, "Date", "planning", requirements=bad, tasks=["planning", "provider"])
    assert first["code"] == "invalid_requirements" and first["retryable"]
    assert run.event_data["tasks"]["provider"]["status"] == "pending"
    assert run.delegate(planning, "Date", "planning", requirements=bad,
                        tasks=["planning", "provider"])["status"] == "reused"
    assert run.attempts["planning"]["count"] == 1
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message(encode(PLANNING))))
    second = run.delegate(planning, "Date", "planning", requirements={"preferences": "électro"})
    assert second["status"] == "success" and run.attempts["planning"]["count"] == 2
    assert run.event_data["results"]["planning"] == PLANNING and run.counters["llm_calls"] == 1


def test_temporary_error_retries_once_without_inventing_new_preferences(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une erreur temporaire n'est réessayée qu'une fois, même avec de nouvelles préférences."""
    run = EventRun("Proposer une date")
    _, _, planning, _ = create_all_agents()
    chat = Mock(return_value=message("{}"))
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(planning, "Date", "planning", requirements={"preferences": "soir"})["retryable"]
    assert chat.call_count == 2  # une réparation JSON dans la première délégation
    result = run.delegate(planning, "Réessayer", "planning")
    assert result["status"] == "error" and not result["retryable"]
    assert chat.call_count == 4 and run.counters["delegations"] == 2
    result = run.delegate(planning, "Date", "planning", requirements={"preferences": "matin"})
    assert result["status"] == "reused" and chat.call_count == 4


def test_missing_headcount_can_be_added_after_provisional_catering(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'effectif manquant peut être ajouté après un traiteur provisoire sans perdre le budget."""
    run = prepared({"city": "Namur", "catering_filters": {"max_budget": 5000}}, ["catering"])
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    first = run.delegate(decision, "Traiteur", "catering")
    assert first["status"] == "success"
    assert run.costs()["details"]["catering"]["known_ttc"] is None
    second = run.delegate(decision, "Traiteur", "catering", requirements={"catering_filters": {"guests": 40}})
    assert second["status"] == "reused"
    assert run.context("catering")["filters"]["max_budget"] == 5000
    assert run.context("catering")["filters"]["guests"] == 40


def test_a_provider_refusal_remains_permanent_even_with_changed_preferences(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un refus du fournisseur LLM reste définitif même si les préférences changent."""
    run = EventRun("Date")
    _, _, planning, _ = create_all_agents()
    chat = Mock(side_effect=llm.ErreurLLM("content_filter"))
    monkeypatch.setattr(agent_module, "chat", chat)
    first = run.delegate(planning, "Date", "planning")
    assert first["code"] == "llm_error" and not first["retryable"]
    assert run.delegate(planning, "Date", "planning", requirements={"preferences": "soir"})["status"] == "reused"
    assert chat.call_count == 1


def test_namur_offers_multiple_student_party_venues() -> None:
    """Vérifie que Namur propose plusieurs salles pour soirée étudiante, avec une liste tronquée à cinq."""
    all_namur = search_candidates("venue", {"city": "Namur", "limit": 10})
    limited = search_candidates("venue", {"city": "Namur"})
    assert all_namur["total"] == 7 and limited["shown"] == 5 and limited["truncated"]
    assert [row["id"] for row in all_namur["candidates"][5:]] == ["salle_120", "salle_142"]
    assert all("soiree_etudiante" in row["types_evenements_adaptes"] for row in all_namur["candidates"])
    filtered = search_candidates("venue", {"city": "Namur", "event_type": "soiree_etudiante"}, context={"location_scope": "city"})
    assert filtered["status"] == "matched" and filtered["total"] == 7 and filtered["shown"] == 5
    assert filtered["filters"]["event_type"] == "soiree_etudiante"


def test_student_party_requirement_reaches_search_even_if_supervisor_only_passes_city(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que le type soirée étudiante de la demande atteint la recherche même si seule la ville est transmise."""
    run = EventRun("Organise une soirée étudiante uniquement à Namur.")
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    result = run.delegate(decision, "Salle", "venue", requirements={"city": "Namur", "preferences": {"ambiance": "luxe"}})
    assert result["status"] == "success"
    assert run.context("venue")["filters"] == {"city": "Namur", "event_type": "soiree_etudiante"}
    assert run.event_data["results"]["venue"]
    with pytest.raises(ValueError, match="Contrainte"):
        run.remember({"event_type": "mariage"})


def test_equivalent_student_type_spellings_do_not_create_false_conflicts() -> None:
    """Vérifie que des graphies équivalentes de soirée étudiante ne créent pas de faux conflit."""
    run = EventRun("Organise une soirée étudiante à Namur")
    for _ in range(2):
        run.remember({"event_type": "Soirée étudiante", "venue_filters": {"event_type": "soirée étudiante"}})
    assert run.event_data["requirements"]["event_type"] == "soiree_etudiante"
    assert run.context("venue")["filters"]["event_type"] == "soiree_etudiante"


@pytest.mark.parametrize("user_request", ["Organise une soirée à Namur", "Ce n'est pas une soirée étudiante"])
def test_student_category_is_not_invented_for_generic_or_negated_request(user_request: str) -> None:
    """Vérifie que le type soirée étudiante n'est pas inventé pour une demande générique ou négative."""
    assert "event_type" not in EventRun(user_request).event_data["requirements"]


def test_mandatory_constraints_are_all_applied_before_result_limit() -> None:
    """Vérifie que toutes les contraintes obligatoires sont appliquées avant la limite de résultats."""
    catalogs = load_catalogs()
    base = copy.deepcopy(catalogs["venue"][0])
    base["lieux"]["commune"] = "Namur"
    base["types_evenements_adaptes"] = ["soiree_etudiante"]
    base["capacite"] = 200
    base["prix"].update(location_soiree_ttc=1100)
    base["heure_fin_musique"] = "02:00"
    base["type_espace"] = "interieur"
    base["equipements"] = ["bar"]
    rows = [copy.deepcopy(base) for _ in range(8)]
    for index, row in enumerate(rows):
        row["id"] = f"test_{index}"
    rows[0]["types_evenements_adaptes"] = ["conference"]  # type incompatible
    rows[1]["capacite"] = 99
    rows[2]["prix"]["location_soiree_ttc"] = 3000
    rows[3]["heure_fin_musique"] = "22:00"
    rows[4]["equipements"] = []
    rows[5]["type_espace"] = "exterieur"
    catalogs["venue"] = rows
    result = search_candidates("venue", {"city": "Namur", "event_type": "soiree_etudiante", "guests": 100,
                               "max_budget": 2000, "rental_period": "soiree", "equipment": ["bar"],
                               "space_type": "interieur", "limit": 1}, catalogs=catalogs, context={"planning": PLANNING})
    assert result["total"] == 2 and result["shown"] == 1 and result["truncated"]
    assert result["candidates"][0]["id"] == "test_6"


def test_refined_search_cannot_select_a_stale_forbidden_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'après une recherche affinée, un candidat de l'ancienne liste devenu interdit est refusé."""
    run = prepared({"city": "Namur"})
    _, _, _, decision = create_all_agents()
    calls = []

    def fake(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Affine la recherche puis choisit une salle qui n'est plus autorisée."""
        calls.append(1)
        if len(calls) == 1:
            return message(None, call("get_venues", guests=400))
        return message('{"id":"salle_010"}')  # existait dans l'ancienne liste, interdit désormais

    monkeypatch.setattr(agent_module, "chat", fake)
    result = run.delegate(decision, "Respecter le type étudiant", "venue")
    assert result["status"] == "error" and result["code"] == "invalid_output"
    assert run.event_data["results"]["venue"] is None and len(calls) == 3


def test_repaired_first_task_is_not_stopped_before_supervisor_can_correct_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une première délégation invalide peut être corrigée par le Supervisor avant l'arrêt."""
    turns = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue d'abord des préférences invalides, puis des préférences corrigées."""
        if agent == "planning agent":
            return message(encode(PLANNING))
        if tools is None:
            return message("Date proposée : 19 décembre 2026.")
        turns.append(1)
        return message(None, call("planning_agent", demande="Date", tasks=["planning"],
                                  requirements={"preferences": [] if len(turns) == 1 else {"horaire": "soir"}}))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    supervisor.run("Propose une date")
    assert len(turns) == 2 and supervisor.last_status == "success"
    assert supervisor.event_data["results"]["planning"] == PLANNING


def test_independent_services_continue_when_strict_venue_search_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que traiteur et prestataire sont choisis même si le planning et la salle stricte échouent."""
    turns, observed = [], []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Fait échouer le planning et enchaîne les délégations salle, traiteur et prestataire."""
        if agent == "planning agent":
            payload = json.loads(messages[1]["content"])
            assert isinstance(payload["requirements"]["preferences"], str)
            raise llm.ErreurLLM("content_filter")
        if agent == "decision making agent":
            payload = json.loads(messages[1]["content"])
            observed.append(payload["task"])
            assert payload["task"] != "venue"  # aucune salle autorisée ne doit atteindre le LLM
            return select_first(messages)
        turns.append(1)
        if len(turns) == 1:
            return message(None, call("planning_agent", demande="Date", requirements={"city": "Namur", "venue_constraints": {"max_budget": 1}, "preferences": {"musique": "électro"}},
                                      tasks=["planning", "venue", "catering", "provider"]))
        if len(turns) == 2:
            return message(None, call("decision_making_agent", category="venue", demande="Salle"))
        if len(turns) == 3:
            return message(None, call("decision_making_agent", category="catering", demande="Traiteur indépendant"),
                           call("decision_making_agent", category="provider", demande="Prestataire indépendant"))
        return message("Proposition partielle sans date ni salle.")

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    response = supervisor.run("Organise une soirée étudiante uniquement à Namur sans limite de budget. Date, salle, traiteur et prestataire.")
    data = supervisor.event_data
    assert supervisor.last_status == "partial" and data["results"]["planning"] is None and data["results"]["venue"] is None
    assert data["results"]["catering"] and data["results"]["providers"]
    assert set(observed) == {"catering", "provider"}
    assert all(data["tasks"][task]["status"] == "success" for task in ("catering", "provider"))
    assert "future salle à confirmer" in response
    assert all(text in response for text in ("Non résolu — planning", "Non résolu — salle", "soirée étudiante"))


def test_a_direct_planning_without_requirements_or_task_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un planning délégué sans exigences ni liste de tâches aboutit avec la ville déduite."""
    request = "Propose une date pour une soirée à Namur."
    rounds = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue directement le planning puis conclut par une date proposée."""
        if agent == "planning agent":
            payload = json.loads(messages[1]["content"])
            assert "request" not in payload and payload["requirements"] == {"city": "Namur"}
            return message(encode(PLANNING))
        rounds.append(1)
        if len(rounds) == 1:
            assert {schema["function"]["name"] for schema in tools} == {
                "planning_agent", "budgetary_agent", "decision_making_agent", "writer_agent", "revise_event"}
            return message(None, call("planning_agent", demande="Proposer une date et des horaires"))
        return message("Date proposée : 19 décembre 2026, de 20 h à minuit.")

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    assert "19/12/2026 à 20:00" in supervisor.run(request)
    assert supervisor.last_status == "success"
    assert supervisor.event_data["results"]["planning"] == PLANNING
    assert supervisor.counters["llm_calls"] == 3


def test_b_direct_venue_specialist_searches_namur_without_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une délégation directe de salle cherche à Namur sans configuration préalable."""
    rounds = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Vérifie la recherche du spécialiste salle et joue le Supervisor."""
        if agent == "decision making agent":
            assert [schema["function"]["name"] for schema in tools] == ["get_venues"]
            if len(messages) == 2:
                payload = json.loads(messages[1]["content"])
                assert payload["search"]["filters"] == {"city": "Namur"}
                assert payload["search"]["candidates"]
            return select_first(messages)
        rounds.append(1)
        if len(rounds) == 1:
            return message(None, call("decision_making_agent", category="venue", demande="Salle à Namur"))
        return message("Salle proposée à Namur, disponibilité à confirmer.")

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    supervisor.run("Trouve une salle à Namur.")
    assert supervisor.last_status == "success"
    row = next(row for row in load_catalogs()["venue"] if row["id"] == supervisor.event_data["results"]["venue"]["id"])
    assert row["lieux"]["commune"] == "Namur"
    assert supervisor.event_data["results"]["planning"] is None
    assert supervisor.counters["llm_calls"] == 3


def test_c_multiple_delegations_without_a_declared_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que plusieurs délégations sans plan déclaré donnent une salle et un traiteur compatibles."""
    rounds = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue la salle, puis le traiteur, puis conclut."""
        if agent == "decision making agent":
            return select_first(messages)
        rounds.append(1)
        if len(rounds) == 1:
            return message(None, call("decision_making_agent", category="venue", demande="Salle",
                                      requirements={"city": "Namur"}))
        if len(rounds) == 2:
            return message(None, call("decision_making_agent", category="catering", demande="Traiteur compatible"))
        return message("Salle et traiteur proposés, disponibilité à confirmer.")

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    supervisor.run("Organise une soirée à Namur avec une salle et un traiteur.")
    data = supervisor.event_data
    assert supervisor.last_status == "success"
    assert data["results"]["venue"] and data["results"]["catering"] and data["results"]["planning"] is None
    venue = next(row for row in load_catalogs()["venue"] if row["id"] == data["results"]["venue"]["id"])
    caterer = next(row for row in load_catalogs()["catering"] if row["id"] == data["results"]["catering"]["id"])
    assert venue["lieux"]["commune"] == "Namur"
    assert compatible("catering", caterer, {"venue": venue})
    assert supervisor.counters["llm_calls"] == 5


@pytest.mark.parametrize("failure", ["content_filter", "json"])
def test_e_planning_failure_keeps_all_three_catalogue_decisions(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Vérifie qu'un échec du planning n'empêche pas les trois choix de catalogue (salle, traiteur, prestataire)."""
    rounds, planning_calls = [], []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Fait échouer le planning et délègue les trois choix de catalogue."""
        if agent == "planning agent":
            planning_calls.append(1)
            if failure == "content_filter":
                raise llm.ErreurLLM("Réponse du modèle interrompue : content_filter")
            return message("JSON invalide")
        if agent == "decision making agent":
            return select_first(messages)
        if tools is None:
            return message("Proposition partielle, sans date.")
        rounds.append(1)
        if len(rounds) == 1:
            return message(None, call("planning_agent", demande="Date", requirements={"city": "Namur"},
                                      tasks=["planning", "venue", "catering", "provider"]))
        if len(rounds) == 2:
            return message(None, call("decision_making_agent", category="venue", demande="Salle sans date confirmée"))
        return message(None, call("decision_making_agent", category="catering", demande="Traiteur"),
                       call("decision_making_agent", category="provider", demande="Prestataire"))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    output = supervisor.run("Organise une soirée à Namur sans limite de budget : date, salle, traiteur et prestataire.")
    data = supervisor.event_data
    assert supervisor.last_status == "partial" and data["results"]["planning"] is None
    assert data["results"]["venue"] and data["results"]["catering"] and data["results"]["providers"]
    assert all(data["tasks"][task]["status"] == "success" for task in ("venue", "catering", "provider"))
    assert data["tasks"]["planning"]["code"] == ("llm_error" if failure == "content_filter" else "invalid_output")
    assert len(planning_calls) == (1 if failure == "content_filter" else 2)
    assert all(label in output for label in ("Salle :", "Traiteur :", "Prestataire :", "Non résolu", "Disponibilités non vérifiées"))


def test_direct_delegation_schema_has_only_essential_required_arguments() -> None:
    """Vérifie que les schémas de délégation n'exigent que l'instruction (et la catégorie pour la décision)."""
    for schema in create_orchestrator().schemas:
        function = schema["function"]
        assert function["parameters"]["required"] == (["instruction", "category"]
            if function["name"] == "decision_making_agent" else ["instruction"])


def test_unlimited_budget_skips_specialist_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un budget illimité fait sauter l'agent budgétaire sans appel LLM."""
    run = EventRun("Sans limite de budget")
    budget, _, _, _ = create_all_agents()
    assert run.delegate(budget, "Budget", "budget")["status"] == "skipped"
    agent_module.chat.assert_not_called()
    assert run.event_data["results"]["budget"] is None and not run.successful()


def test_late_planning_reopens_incompatible_venue_without_repairing_valid_schedule(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un planning tardif rouvre une salle incompatible sans réparer un horaire valide."""
    run = prepared({"venue_filters": {"ids": ["salle_001"]}}, ["venue", "planning"])
    _, _, planning, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle d'abord", "venue")["status"] == "success"
    schedule = {"start": "2026-12-19T20:00", "end": "2026-12-20T03:00"}
    chat = Mock(return_value=message(encode(schedule)))
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(planning, "Horaires compatibles", "planning")["status"] == "success"
    assert chat.call_count == 1
    assert json.loads(chat.call_args.args[0][1]["content"])["venue_constraints"]["heure_fin_musique"] == "02:00"
    assert run.event_data["results"]["planning"] == schedule
    assert run.event_data["results"]["venue"] is None
    assert run.event_data["tasks"]["venue"]["status"] == "pending"


def test_provider_can_precede_venue_and_honors_user_supplier_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que le prestataire peut être choisi avant la salle en respectant l'identifiant demandé."""
    run = prepared({"provider_filters": {"ids": ["005"]}}, ["provider", "venue"])
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Prestataire d'abord", "provider")["status"] == "success"
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.delegate(decision, "Prestataire choisi par l'utilisateur", "provider")["status"] == "reused"
    assert run.event_data["results"]["providers"][0]["id"] == "005"


def test_late_budget_cannot_validate_a_previously_overpriced_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un budget ajouté tardivement annule une salle déjà choisie devenue trop chère."""
    run = prepared({"venue_filters": {"ids": ["salle_001"]}}, ["venue"])
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    run.remember({"budget_total": 1})
    run.validate_budget('{"venue":1,"catering":0,"provider":0}')
    assert run.event_data["results"]["venue"] is None
    assert run.event_data["tasks"]["venue"]["status"] == "pending"
    assert run.event_data["results"]["budget"] is None


def test_exact_date_is_kept_without_catering_lead_time() -> None:
    """Vérifie qu'une date exacte proche est gardée sans imposer de délai de commande au traiteur."""
    run = prepared({"date": "2026-11-25", "catering_filters": {"ids": ["traiteur_001"]}}, ["catering"])
    context = run.context("catering")
    result = search_candidates("catering", context["filters"], catalogs=run.catalogs, context=context)
    assert result["status"] == "matched"


@pytest.mark.parametrize("field,value", [
    ("province", 12), ("date", "samedi"), ("preferences", []), ("assumptions", {}),
    ("guests", 0), ("budget_total", -1), ("budget_total", ""), ("music_required", "peut-être"),
    ("venue_filters", []), ("venue_filters", {"guests": "cent"}),
    ("venue_filters", {"unknown": None}), ("unknown", None),
])
def test_invalid_requirements_are_local_to_the_task(monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    """Vérifie qu'une exigence invalide n'échoue que pour sa tâche sans polluer les exigences communes."""
    run = EventRun("Demande de test")
    _, _, planning, decision = create_all_agents()
    result = run.delegate(decision, "Salle", "venue", requirements={field: value})
    assert result["status"] == "error" and result["code"] == "invalid_requirements"
    assert run.event_data["requirements"] == {}
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message(encode(PLANNING))))
    assert run.delegate(planning, "Date", "planning")["status"] == "success"
    assert not run.successful() and run.event_data["results"]["planning"] == PLANNING


def test_missing_catering_headcount_does_not_block_venue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un effectif traiteur manquant ne bloque pas la salle mais laisse le coût non certifié."""
    run = prepared({"city": "Namur", "budget_total": 10000}, ["venue", "catering"])
    budget, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message('{"venue":0.5,"catering":0.5,"provider":0}')))
    assert run.delegate(budget, "Répartir", "budget")["status"] == "success"
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.delegate(decision, "Traiteur", "catering")["status"] == "success"
    assert run.costs()["details"]["catering"]["known_ttc"] is None
    assert run.event_data["results"]["venue"] and run.successful()
    assert run.costs()["missing"]  # Succès de sélection provisoire, coût total non certifié.


def test_provider_refusal_is_not_repaired_as_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un refus explicite du fournisseur LLM n'est pas traité comme un JSON à réparer."""
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content=None, refusal="Refus explicite", tool_calls=None))])
    monkeypatch.setattr(llm, "client", lambda *_: client)
    monkeypatch.setattr(llm, "_enregistrer_usage", Mock())
    monkeypatch.setattr(agent_module, "chat", llm.chat)
    run = EventRun("Date")
    _, _, planning, _ = create_all_agents()
    outcome = run.delegate(planning, "Date", "planning")
    assert outcome["code"] == "llm_error" and "Refus" in outcome["error"]
    assert client.chat.completions.create.call_count == 1


def test_reference_namur_end_to_end_and_fresh_second_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie le scénario de référence à Namur de bout en bout, puis une seconde exécution repartant de zéro."""
    phases, requests = [], []

    def fake_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                  agent: str | None = None) -> SimpleNamespace:
        """Enregistre chaque requête et joue les trois phases du Supervisor puis la synthèse."""
        requests.append((agent, copy.deepcopy(messages), tools))
        if agent == "planning agent":
            return message(encode(PLANNING))
        if agent == "decision making agent":
            return select_first(messages)
        if tools is None:
            assert "Disponibilités non vérifiées" in messages[-1]["content"]
            return message("Soirée proposée à Namur, disponibilité à confirmer.")
        phase = len(phases) % 3
        phases.append(phase)
        if phase == 0:
            return message(None, call("planning_agent", demande="Proposer une date et des horaires.",
                                      requirements={"city": "Namur"}, tasks=["planning", "venue", "catering", "provider"]))
        if phase == 1:
            return message(None, call("decision_making_agent", category="venue", demande="Choisir une salle."))
        return message(None, call("decision_making_agent", category="catering", demande="Choisir un traiteur compatible."),
                       call("decision_making_agent", category="provider", demande="Choisir un prestataire compatible."))

    monkeypatch.setattr(agent_module, "chat", fake_chat)
    supervisor = create_orchestrator()
    for _ in range(2):
        response = supervisor.run("Organise une soirée à Namur sans limite de budget. Donne-moi une date, une salle, un traiteur et un prestataire.")
        assert all(label in response for label in ("Résultat consolidé", "Salle :", "Traiteur :", "Prestataire :", "Sous-total des postes TTC connus"))
        data = supervisor.event_data
        assert supervisor.last_status == "success"
        assert data["results"]["planning"] == PLANNING and data["results"]["venue"] and data["results"]["catering"] and data["results"]["providers"]
        assert data["results"]["budget"] is None and not data["results"]["documents"]
        assert supervisor.counters["delegations"] == 4
        assert supervisor.counters["llm_calls"] == 7
        assert all(t["status"] == "success" for t in data["tasks"].values())
        if _ == 0:
            previous = data
        else:
            assert previous is not data and previous["tasks"] is not data["tasks"]
    assert len(requests) == 14
    assert all(schemas is not None for agent, _, schemas in requests if agent == "Supervisor")
    assert all(agent not in ("budgetary agent", "writer agent") for agent, _, _ in requests)


def test_limited_budget_allocation_and_selected_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie la répartition d'un budget limité et que chaque offre choisie respecte son plafond."""
    run = prepared({"budget_total": 5000, "guests": 40, "city": "Namur",
                      "venue_filters": {"rental_period": "soiree"}}, ["venue", "catering", "provider"])
    budget, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message('{"venue":0.4,"catering":0.3,"provider":0.3}')))
    assert run.delegate(budget, "Répartir", "budget")["status"] == "success"
    assert run.context("venue")["filters"]["max_budget"] == 2000
    assert run.context("catering")["filters"]["max_budget"] == 1500
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.costs()["known"]["venue_ttc"] <= 2000
    assert run.delegate(decision, "Traiteur", "catering")["status"] == "success"
    assert run.delegate(decision, "Prestataire", "provider")["status"] == "success"
    assert run.costs()["known"]["catering_ttc"] <= 1500
    assert run.costs()["known"]["provider_ttc"] <= 1500
    assert run.costs()["allocations"] == {"venue": 2000, "catering": 1500, "provider": 1500}
    assert "Simulation académique" in run.costs()["warning"]


@pytest.mark.parametrize("budget", [
    {}, {"venue": "0.4", "catering": .3, "provider": .3},
    {"venue": .4, "catering": .3, "provider": .4},
    {"venue": True, "catering": 0, "provider": 0},
    {"venue": float("nan"), "catering": 0, "provider": 0},
    {"venue": -0.1, "catering": .8, "provider": .3},
])
def test_invalid_budget_contract(budget: dict[str, Any]) -> None:
    """Vérifie qu'une répartition budgétaire mal formée ou incohérente est rejetée."""
    run = prepared({}, ["venue", "catering", "provider"])
    with pytest.raises(ValueError):
        run.validate_budget(encode(budget))


def test_budget_absent_categories_and_no_invented_ceiling() -> None:
    """Vérifie que seules les catégories demandées reçoivent du budget et qu'aucun plafond n'est inventé."""
    run = prepared({"budget_total": None}, ["venue"])
    run.validate_budget('{"venue":1,"catering":0,"provider":0}')
    with pytest.raises(ValueError):
        run.validate_budget('{"venue":0.4,"catering":0.3,"provider":0.3}')
    assert "max_budget" not in run.context("venue")["filters"]


@pytest.mark.parametrize("venue_id", ["salle_109", "salle_001"])
def test_user_supplier_ids_survive_delegation_without_venue_exclusivity(
        monkeypatch: pytest.MonkeyPatch, venue_id: str) -> None:
    """Vérifie que le prestataire demandé par l'utilisateur est conservé quelle que soit la salle."""
    run = prepared({"planning": PLANNING, "venue_filters": {"ids": [venue_id]},
                    "provider_filters": {"ids": ["030"]}}, ["venue", "provider"])
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert run.delegate(decision, "Prestataire demandé", "provider")["status"] == "success"
    assert run.selected_row("provider")["id"] == "030"


def test_simultaneous_constraints_and_no_relaxation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la salle choisie respecte toutes les contraintes à la fois et qu'elles restent figées."""
    run = prepared({"city": "Namur", "guests": 100, "planning": PLANNING,
                      "venue_filters": {"equipment": ["bar"], "space_type": "interieur",
                                        "max_budget": 5000, "rental_period": "soiree"}}, ["venue"])
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    result = run.delegate(decision, "Salle", "venue")
    assert result["status"] == "success"
    venue = run.selected_row("venue")
    assert venue["lieux"]["commune"] == "Namur"
    assert "bar" in venue["equipements"]
    assert venue["capacite"] >= 100
    assert run.costs()["known"]["venue_ttc"] <= 5000
    with pytest.raises(ValueError, match="Contrainte"):
        run.remember({"city": "Liège"}, ["venue"])


def test_no_match_is_terminal_and_never_exposes_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une absence de résultat est définitive et n'expose aucune solution de repli."""
    run = prepared({"city": "Ville impossible", "location_scope": "city"})
    _, _, _, decision = create_all_agents()
    chat = Mock()
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(decision, "Choisir", "venue")["status"] == "no_match"
    assert run.delegate(decision, "Choisir encore avec d'autres mots", "venue")["status"] == "reused"
    chat.assert_not_called()
    assert run.complete() and not run.successful()
    assert "Aucune salle" in run.summary("Conflit")
    assert tools.get_venues(city="Ville impossible", limit=1)["code"] == "geography_unavailable"


@pytest.mark.parametrize("category,filters", [
    ("venue", {"city": "Namur", "max_budget": 1}),
    ("venue", {"event_type": "type_inconnu"}),
    ("provider", {"ids": []}),
    ("catering", {"max_budget": 2000, "guests": 10000}),
    ("venue", {"guests": "beaucoup"}),
])
def test_compact_search_diagnostics(category: str, filters: dict[str, Any]) -> None:
    """Vérifie qu'une recherche sans résultat ou aux filtres invalides renvoie un diagnostic compact."""
    result = search_candidates(category, filters)
    assert result["status"] in ("no_match", "invalid_filters")
    assert not result["candidates"] and len(encode(result)) < 300


@pytest.mark.parametrize("category,filters,field", [
    ("catering", {"ids": ["traiteur_001"], "guests": 100, "max_price_per_person": 40}, "formules"),
    ("provider", {"ids": ["005"], "max_budget": 1000}, "kits"),
])
def test_only_compatible_offers_are_projected(category: str, filters: dict[str, Any], field: str) -> None:
    """Vérifie que seules les formules ou kits compatibles avec les filtres sont présentés."""
    result = search_candidates(category, filters)
    assert result["status"] == "matched"
    assert len(result["candidates"][0][field]) < len(load_catalogs()[category][int(filters["ids"][0].split('_')[-1]) - 1][field])
    for row in result["candidates"]:
        for offer in row[field]:
            assert offer["id"] is not None
            if category == "catering":
                assert offer["prix_par_personne_ttc"] <= 40
            else:
                assert offer["prix_ttc"] <= 5000


def test_invalid_json_repaired_once_in_same_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un JSON invalide est réparé une fois dans la même conversation."""
    run = prepared({}, ["planning"])
    _, _, planning, _ = create_all_agents()
    chat = Mock(side_effect=[message("pas du JSON"), message(encode(PLANNING))])
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(planning, "Date", "planning")["status"] == "success"
    assert chat.call_count == 2
    assert "Sortie invalide" in chat.call_args.args[0][-1]["content"]


def test_invalid_output_failure_cached_without_third_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'après deux sorties invalides l'échec est réutilisé sans troisième tentative."""
    run = prepared({}, ["planning"])
    _, _, planning, _ = create_all_agents()
    chat = Mock(return_value=message("{}"))
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(planning, "Date", "planning")["status"] == "error"
    assert run.delegate(planning, "Date encore", "planning")["status"] == "error"
    assert run.delegate(planning, "Troisième essai", "planning")["status"] == "reused"
    assert chat.call_count == 4 and run.event_data["results"]["planning"] is None


@pytest.mark.parametrize("selected", [{"id": 5, "kit_id": 1}, {"id": "005", "kit_id": True},
                                      {"id": "005", "kit_id": "1"}, {"id": "001", "kit_id": 1}])
def test_selection_ids_exact_types_and_candidate_membership(
        monkeypatch: pytest.MonkeyPatch, selected: dict[str, Any]) -> None:
    """Vérifie qu'une sélection aux identifiants mal typés ou hors candidats est refusée."""
    run = prepared({"provider_filters": {"ids": ["005"]}}, ["provider"])
    _, _, _, decision = create_all_agents()
    chat = Mock(return_value=message(encode(selected)))
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(decision, "Choisir", "provider")["status"] == "error"
    assert run.event_data["results"]["providers"] == [] and chat.call_count == 2


def test_duplicate_delegation_reuses_result_despite_paraphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une délégation répétée avec d'autres mots réutilise le résultat existant."""
    run = prepared({"city": "Namur"})
    _, _, _, decision = create_all_agents()
    chat = Mock(side_effect=select_first)
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(decision, "Choisir salle", "venue")["status"] == "success"
    assert run.delegate(decision, "Trouver une salle", "venue")["status"] == "reused"
    assert chat.call_count == 1 and run.counters["delegations"] == 1


def test_last_iteration_tools_are_available_for_final_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que les observations d'outils de la dernière itération servent à la réponse finale."""
    observed = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             **kwargs: Any) -> SimpleNamespace:
        """Appelle l'outil tant qu'il est proposé, puis répond en mémorisant les messages."""
        if tools:
            return message(None, call("compute"))
        observed.extend(copy.deepcopy(messages))
        return message("Résultat : 42")

    monkeypatch.setattr(agent_module, "chat", fake)
    agent = Agent("test", "test", [(lambda: {"value": 42}, llm.tool_schema("compute", "Calcul", {}))], max_iterations=1)
    assert agent.run("Calculer") == "Résultat : 42"
    assert any(item["role"] == "tool" and "42" in item["content"] for item in observed)


def test_global_limit_returns_last_tool_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'à la limite globale d'appels LLM l'agent renvoie un résultat partiel avec ses observations."""
    counters = {"llm_calls": 0, "max_llm_calls": 1}
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message(None, call("compute"))))
    agent = Agent("test", "test", [(lambda: {"value": 42}, llm.tool_schema("compute", "Calcul", {}))], max_iterations=1)
    result = json.loads(agent.run("Calculer", counters=counters))
    assert result["status"] == "partial" and "42" in result["observations"][0]["result"]
    assert counters["llm_calls"] == 1


def test_global_budget_shared_by_supervisor_and_nested_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la limite globale d'appels LLM est partagée entre le Supervisor et les agents délégués."""

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue planning et salle, et renvoie un planning pour les spécialistes."""
        if agent == "Supervisor":
            return message(None, call("planning_agent", demande="Date", tasks=["planning", "venue"]),
                           call("decision_making_agent", category="venue", demande="Salle"))
        return message(encode(PLANNING))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator(max_llm_calls=2)
    output = supervisor.run("Date et salle")
    assert "Résultat partiel" in output and "19/12/2026 à 20:00" in output
    assert "Limite globale" in output
    assert supervisor.event_data["results"]["planning"] == PLANNING
    assert supervisor.event_data["results"]["venue"] is None
    assert supervisor.counters["llm_calls"] == 2


def test_delegation_limit_preserves_previous_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la limite de délégations conserve les succès déjà obtenus."""
    run = EventRun("test", max_delegations=1)
    run.remember({}, ["planning", "venue"])
    _, _, planning, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message(encode(PLANNING))))
    assert run.delegate(planning, "Date", "planning")["status"] == "success"
    outcome = run.delegate(decision, "Salle", "venue")
    assert outcome["status"] == "error" and outcome["code"] == "limit"
    assert "19/12/2026 à 20:00" in run.summary("Limite") and run.counters["delegations"] == 1


def test_email_refused_never_finalized_or_reapproved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un email refusé n'est jamais finalisé ni soumis de nouveau à l'approbation."""
    run = prepared({"document_kind": "email"}, ["documents"])
    _, writer, _, _ = create_all_agents()
    approval = Mock(side_effect=[{"approved": True}, {"approved": False}])
    monkeypatch.setattr(tools, "ask_user", approval)
    chat = Mock(side_effect=[message(None, call("ask_user", message="Objet : demande de disponibilité")),
                             message("Email approuvé !")])
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(writer, "Rédiger", "documents")["status"] == "refused"
    assert run.event_data["results"]["documents"][0]["approved"] is False
    assert run.delegate(writer, "Rédiger encore", "documents")["status"] == "reused"
    assert approval.call_count == 2  # plan, puis brouillon
    assert chat.call_count == 1
    assert not run.successful()


def test_email_preserves_approved_text_without_llm_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que le texte approuvé de l'email est conservé sans réécriture par le LLM."""
    run = prepared({"document_kind": "email"}, ["documents"])
    _, writer, _, _ = create_all_agents()
    monkeypatch.setattr(tools, "ask_user", Mock(return_value={"approved": True}))
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=[message(None, call("ask_user", message="Brouillon validé")),
                                                              message("Texte changé après validation")]))
    assert run.delegate(writer, "Rédiger", "documents")["status"] == "success"
    assert run.event_data["results"]["documents"] == [{"content": "Brouillon validé", "approved": True}]
    agent_module.chat.assert_called_once()


@pytest.mark.parametrize("approved", [True, False])
def test_real_writer_incident_preserves_original_and_never_consumes_rewrite(
        monkeypatch: pytest.MonkeyPatch, approved: bool) -> None:
    """Vérifie, sur l'incident réel rejoué, que le brouillon soumis est gardé et la réécriture jamais consommée."""
    replay = json.loads((Path(__file__).parent / "fixtures" / "writer_52c0c76e.json").read_text(encoding="utf-8"))
    original, rewrite = replay["responses"]
    draft = json.loads(original["tool_calls"][0]["function"]["arguments"])["message"]
    assert draft != rewrite["content"] and "a retenue" in draft and "a retenu toute" in rewrite["content"]
    run = prepared({"document_kind": "email", "venue_filters": {"ids": ["salle_010"]}}, ["venue", "documents"])
    _, writer, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    venue = copy.deepcopy(run.event_data["results"]["venue"])
    approval = Mock(side_effect=[{"approved": True}, {"approved": approved}])
    monkeypatch.setattr(tools, "ask_user", approval)
    chat = Mock(side_effect=[message(original["content"], call("ask_user", message=draft)), message(rewrite["content"])])
    monkeypatch.setattr(agent_module, "chat", chat)
    result = run.delegate(writer, "Devis", "documents")
    assert result["status"] == ("success" if approved else "refused")
    assert run.event_data["results"]["documents"] == [{"content": draft, "approved": approved}]
    assert run.event_data["results"]["venue"] == venue
    assert approval.call_args_list[1].args == (draft,)
    chat.assert_called_once()
    assert draft in run.summary("Fin")
    assert run.delegate(writer, "Réécrire", "documents")["status"] == "reused"
    assert chat.call_count == 1 and approval.call_count == 2


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("document_kind", ["email", "synthesis"])
def test_draft_whitespace_punctuation_and_duplicate_tool_calls_are_preserved(
        monkeypatch: pytest.MonkeyPatch, approved: bool, document_kind: str) -> None:
    """Vérifie que le brouillon est conservé à l'identique et que seul le premier appel d'approbation compte."""
    run = prepared({"document_kind": document_kind}, ["documents"])
    _, writer, _, _ = create_all_agents()
    draft = " \t\r\nObjet : Devis – « salle » !\r\n\r\n  1 300 € / 1\u202f300\u00a0€…  \n\t"
    answers = ([{"approved": True}] if document_kind == "email" else []) + [{"approved": approved}]
    approval = Mock(side_effect=answers)
    monkeypatch.setattr(tools, "ask_user", approval)
    chat = Mock(return_value=message(None, call("ask_user", message=draft), call("ask_user", message="Réécriture")))
    monkeypatch.setattr(agent_module, "chat", chat)
    run.delegate(writer, "Email", "documents")
    assert run.event_data["results"]["documents"] == [{"content": draft, "approved": approved}]
    assert approval.call_args_list[-1].args == (draft,)
    assert approval.call_count == len(answers) and chat.call_count == 1
    assert run.counters["llm_calls"] == 1
    assert writer.last_status == "success"  # terminaison technique, accord stocké séparément


def test_plan_approval_does_not_replace_draft_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'approbation du plan ne remplace pas celle du brouillon d'email."""
    run = prepared({"document_kind": "email"}, ["documents"])
    _, writer, _, _ = create_all_agents()
    approval = Mock(return_value={"approved": True})
    monkeypatch.setattr(tools, "ask_user", approval)
    monkeypatch.setattr(agent_module, "chat", Mock(return_value=message("Email soi-disant approuvé")))
    assert run.delegate(writer, "Email", "documents")["status"] == "error"
    assert run.event_data["workflow"]["plan_approval"]["approved"] is True
    assert not run.event_data["results"]["documents"]
    approval.assert_called_once()


@pytest.mark.parametrize("pending", ["planning", "budget", "catering", "provider"])
def test_partial_plan_still_requires_human_approval_before_writer(monkeypatch: pytest.MonkeyPatch, pending: str) -> None:
    """Vérifie qu'un plan partiel exige quand même l'approbation humaine avant toute rédaction."""
    run = prepared({"document_kind": "email", **({"budget_total": 5000} if pending == "budget" else {})}, [pending, "documents"])
    _, writer, _, _ = create_all_agents()
    approval = Mock(return_value={"approved": False})
    monkeypatch.setattr(tools, "ask_user", approval)
    assert run.delegate(writer, "Email partiel", "documents")["status"] == "refused"
    approval.assert_called_once()
    agent_module.chat.assert_not_called()
    assert run.event_data["workflow"]["plan_approval"]["approved"] is False and not run.event_data["results"]["documents"]


@pytest.mark.parametrize("declare_scope", [True, False])
def test_plan_refusal_stops_supervisor_without_writer_or_further_llm(
        monkeypatch: pytest.MonkeyPatch, declare_scope: bool) -> None:
    """Vérifie qu'un refus du plan arrête le Supervisor sans rédacteur ni nouvel appel LLM."""
    stages = []
    approval = Mock(return_value={"approved": False})
    monkeypatch.setattr(tools, "ask_user", approval)

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue une salle, puis tente des délégations au rédacteur après le refus du plan."""
        assert approval.call_count == 0, "Aucun appel LLM après le refus du plan"
        stages.append(agent)
        if agent == "decision making agent":
            return select_first(messages)
        assert agent == "Supervisor"
        if stages.count("Supervisor") == 1:
            scope = {"tasks": ["venue", "documents"]} if declare_scope else {}
            return message(None, call("decision_making_agent", category="venue", demande="Salle", **scope))
        # Même une seconde délégation dans ce lot ne doit rien générer.
        return message(None, call("writer_agent", demande="Email"), call("writer_agent", demande="Insister"))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    output = supervisor.run(BIRTHDAY_EMAIL)
    data = supervisor.event_data
    assert stages == ["Supervisor", "decision making agent", "Supervisor"]
    assert supervisor.counters["llm_calls"] == 3 and supervisor.counters["delegations"] == 1
    assert supervisor.last_status == "partial"
    assert data["results"]["venue"] and data["results"]["documents"] == []
    assert data["tasks"]["documents"]["status"] == "refused"
    assert data["tasks"]["documents"]["retryable"] is False
    assert data["workflow"]["plan_approval"]["approved"] is False
    plan = data["workflow"]["plan_approval"]["plan"]
    assert plan["venue"]["id"] == data["results"]["venue"]["id"]
    assert next(row["nom"] for row in load_catalogs()["venue"] if row["id"] == plan["venue"]["id"]) in data["workflow"]["plan_approval"]["content"]
    assert "Approuvez-vous ce plan global" in data["workflow"]["plan_approval"]["content"]
    approval.assert_called_once_with(data["workflow"]["plan_approval"]["content"])
    assert "Plan global refusé" in output and "Aucun email généré ni envoyé" in output


def test_plan_refusal_is_terminal_even_if_delegated_again_with_new_requirements(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un refus du plan reste définitif même si l'on délègue de nouveau avec d'autres exigences."""
    run = prepared({"document_kind": "email"}, ["documents"])
    _, writer, _, _ = create_all_agents()
    approval = Mock(return_value={"approved": False})
    monkeypatch.setattr(tools, "ask_user", approval)
    assert run.delegate(writer, "Email", "documents")["status"] == "refused"
    saved = copy.deepcopy(run.event_data)
    assert run.delegate(writer, "Insister", "documents", requirements={"preferences": "nouveau"})["status"] == "reused"
    assert run.event_data == saved and run.complete() and not run.can_repair()
    approval.assert_called_once()
    agent_module.chat.assert_not_called()


def test_plan_approval_is_not_reused_for_a_changed_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'approbation du plan est réutilisée à l'identique mais redemandée si le plan change."""
    run = prepared({"document_kind": "email"}, ["documents"])
    approval = Mock(side_effect=[{"approved": True}, {"approved": False}])
    monkeypatch.setattr(tools, "ask_user", approval)
    assert run.approve_plan() is True
    assert run.approve_plan() is True
    run.remember({"planning": PLANNING})
    assert run.approve_plan() is False
    assert approval.call_count == 2
    assert run.event_data["workflow"]["plan_approval"]["plan"]["planning"] == PLANNING
    assert "19/12/2026 à 20:00" in run.event_data["workflow"]["plan_approval"]["content"]
    agent_module.chat.assert_not_called()


def test_planning_fixed_by_user_skips_specialist(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un planning fixé par l'utilisateur est réutilisé sans appeler le spécialiste."""
    run = prepared({"planning": PLANNING}, ["planning", "venue"])
    _, _, planning, _ = create_all_agents()
    assert run.delegate(planning, "Recalculer", "planning")["status"] == "reused"
    agent_module.chat.assert_not_called()


@pytest.mark.parametrize("planning", [
    {"start": "2026-12-19", "end": "2026-12-20"},
    {"start": "2026-12-19T20:00", "end": "2026-12-19T02:00"},
    {"start": "2020-12-19T20:00", "end": "2020-12-20T02:00"},
])
def test_incoherent_planning_rejected(planning: dict[str, str]) -> None:
    """Vérifie qu'un planning sans heure, inversé ou passé est rejeté."""
    with pytest.raises(ValueError):
        prepared({}, ["planning"]).validate_planning(encode(planning))


def test_multiday_schedule_does_not_introduce_arbitrary_duration_limit() -> None:
    """Vérifie qu'un horaire sur plusieurs jours est accepté sans limite de durée arbitraire."""
    prepared({}, ["planning"]).validate_planning(encode({"start": "2026-12-19T20:00", "end": "2026-12-22T02:00"}))


def test_music_deadline_after_midnight_and_explicit_music_end() -> None:
    """Vérifie l'heure limite de musique après minuit et la prise en compte d'une fin de musique explicite."""
    context = {"planning": {"start": "2026-12-19T20:00", "end": "2026-12-20T03:00"}}
    result = search_candidates("venue", {"ids": ["salle_001"]}, context=context)
    assert result["status"] == "no_match"  # salle_001 : musique jusqu'à 02h00
    context["music_end"] = "2026-12-20T01:30"
    assert search_candidates("venue", {"ids": ["salle_001"]}, context=context)["status"] == "matched"


def test_catering_has_no_kitchen_or_lead_time_requirement() -> None:
    """Vérifie que le traiteur n'exige ni cuisine dans la salle ni délai de commande."""
    catalogs = load_catalogs()
    venue = copy.deepcopy(catalogs["venue"][0])
    context = {"venue": venue, "planning": PLANNING, "today": "2026-11-24"}
    assert search_candidates("catering", {"ids": ["traiteur_001"]}, catalogs=catalogs, context=context)["status"] == "matched"
    context["today"] = "2026-12-18"
    assert search_candidates("catering", {"ids": ["traiteur_001"]}, catalogs=catalogs, context=context)["status"] == "matched"


def test_duplicate_search_observation_not_reinjected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une recherche identique n'est pas relancée et que son observation n'est pas réinjectée."""
    search = Mock(return_value={"data": "x" * 5000})
    chats = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             **kwargs: Any) -> SimpleNamespace:
        """Répète deux fois la même recherche puis termine."""
        chats.append(copy.deepcopy(messages))
        if len(chats) < 3:
            return message(None, call("search", city="Namur"))
        return message("Terminé")

    monkeypatch.setattr(agent_module, "chat", fake)
    agent = Agent("test", "test", [(search, llm.tool_schema("search", "search", {"city": {"type": "string"}}))])
    assert agent.run("Chercher") == "Terminé"
    search.assert_called_once()
    assert encode(chats[-1]).count("x" * 5000) == 1
    assert any('"status": "reused"' in row.get("content", "") for row in chats[-1])


def test_compact_browse_is_bounded_and_public_fallback_unchanged() -> None:
    """Vérifie que la navigation compacte est bornée et que les outils publics restent inchangés."""
    for category, public in (("venue", tools.get_venues), ("catering", tools.get_caterers), ("provider", tools.get_providers)):
        function, schema = compact_tool(category)
        result = function()
        assert result["shown"] == 5 and result["total"] == len(public())
        assert len(encode(result)) < len(encode(public())) / 5
        assert "Aucun repli" in schema["function"]["description"]


def test_tool_use_failed_has_no_identical_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une erreur 400 tool_use_failed n'est pas réessayée à l'identique."""
    # Construire l'erreur avec le transport effectivement utilisé par le SDK installé.
    import httpx2 as httpx
    error = llm.openai.BadRequestError("tool_use_failed", response=httpx.Response(400, request=httpx.Request("POST", "https://example.test")), body=None)
    client = Mock()
    client.chat.completions.create.side_effect = error
    monkeypatch.setattr(llm, "client", lambda *_: client)
    with pytest.raises(llm.ErreurLLM, match="400"):
        llm.chat([{"role": "user", "content": "test"}])
    assert client.chat.completions.create.call_count == 1


def test_rate_limit_retries_count_against_shared_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que les nouvelles tentatives après une limite de débit comptent dans la limite partagée."""
    import httpx2 as httpx
    error = llm.openai.RateLimitError("429", response=httpx.Response(429, request=httpx.Request("POST", "https://example.test")), body=None)
    client = Mock()
    client.chat.completions.create.side_effect = error
    monkeypatch.setattr(llm, "client", lambda *_: client)
    monkeypatch.setattr(llm.time, "sleep", Mock())
    monkeypatch.setattr(agent_module, "chat", llm.chat)
    counters = {"llm_calls": 0, "max_llm_calls": 2}
    agent = Agent("test", "test")
    assert "Limite globale" in agent.run("test", counters=counters)
    assert client.chat.completions.create.call_count == 2
    assert counters["llm_calls"] == 2


def test_impossible_planning_leaves_other_tasks_available_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un planning impossible laisse les autres tâches en attente, sans nouvelle tentative."""
    run = prepared({}, ["planning", "venue", "catering", "provider"])
    _, _, planning, _ = create_all_agents()
    chat = Mock(return_value=message('{"error":"Dates imposées incompatibles avec la durée demandée."}'))
    monkeypatch.setattr(agent_module, "chat", chat)
    result = run.delegate(planning, "Planifier", "planning")
    assert result["status"] == "error" and "Dates imposées" in result["error"]
    assert not run.complete() and not run.successful()
    assert all(run.event_data["tasks"][task]["status"] == "pending" for task in ("venue", "catering", "provider"))
    assert chat.call_count == 1


def test_standalone_caterer_uses_event_area_instead_of_its_head_office(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un traiteur choisi seul est cherché dans la zone de l'événement et non selon son siège."""
    run = prepared({"city": "Namur"}, ["catering"])
    assert "province" not in run.context("catering")["filters"]
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Traiteur à Namur", "catering")["status"] == "success"
    assert run.selected_row("catering")["lieux"]["commune"] == "Namur"


def test_early_final_response_cannot_claim_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une réponse finale prématurée ne peut pas annoncer un succès."""
    chat = Mock(return_value=message("Tout est organisé !"))
    monkeypatch.setattr(agent_module, "chat", chat)
    supervisor = create_orchestrator()
    assert "Résultat partiel" in supervisor.run("Organiser une soirée")
    assert supervisor.last_status == "partial" and chat.call_count == 2


def test_a_new_run_does_not_reuse_previous_error_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une nouvelle exécution ne reprend pas les diagnostics d'erreur de la précédente."""
    supervisor = create_orchestrator()
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=llm.ErreurLLM("Ancien diagnostic confidentiel")))
    assert "Ancien diagnostic" in supervisor.run("Première demande")
    turns = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Vérifie que la seconde demande repart de zéro et fait échouer le planning."""
        if agent == "planning agent":
            return message('{"error":"Nouvelle contrainte impossible"}')
        turns.append(1)
        if len(turns) == 1:
            assert len(messages) == 2 and messages[1]["content"] == "Deuxième demande"
            return message(None, call("planning_agent", demande="Date"))
        return message("Résultat partiel de la deuxième demande")

    monkeypatch.setattr(agent_module, "chat", fake)
    output = supervisor.run("Deuxième demande")
    assert "Ancien diagnostic" not in output and "Nouvelle contrainte impossible" in output
    assert supervisor.event_data["workflow"]["request"] == "Deuxième demande"


def test_validated_planning_does_not_require_a_final_llm_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un planning validé est restitué même si la synthèse finale du LLM échoue."""

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Délègue le planning, puis fait échouer la synthèse finale du Supervisor."""
        if tools is None and agent == "Supervisor":
            raise llm.ErreurLLM("Service indisponible")
        if agent == "planning agent":
            return message(encode(PLANNING))
        return message(None, call("planning_agent", demande="Date", tasks=["planning"]))

    chat = Mock(side_effect=fake)
    monkeypatch.setattr(agent_module, "chat", chat)
    supervisor = create_orchestrator()
    response = supervisor.run("Propose une date")
    assert "19/12/2026 à 20:00" in response and "non vérifiées" in response
    assert supervisor.event_data["results"]["planning"] == PLANNING
    assert chat.call_count == 2 and supervisor.last_status == "success"


def test_identical_errors_stop_before_iteration_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que des erreurs identiques répétées arrêtent l'agent avant la limite d'itérations."""
    count = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             **kwargs: Any) -> SimpleNamespace:
        """Appelle un outil inconnu tant que des outils sont proposés, puis répond."""
        count.append(tools)
        return message(None, call("unknown")) if tools else message("Résultat partiel : outil inconnu.")

    monkeypatch.setattr(agent_module, "chat", fake)
    agent = Agent("test", "test", [(lambda: None, llm.tool_schema("real_tool", "test", {}))], max_iterations=20)
    assert "partiel" in agent.run("test")
    assert len(count) == 4  # premier échec, deux répétitions sans progrès, puis restitution


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_truncated_provider_response_is_not_promoted(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    """Vérifie qu'une réponse tronquée ou filtrée du fournisseur lève une erreur au lieu d'être acceptée."""
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=reason, message=message('{"id":"salle_001"}'))])
    monkeypatch.setattr(llm, "client", lambda *_: client)
    monkeypatch.setattr(llm, "_enregistrer_usage", Mock())
    with pytest.raises(llm.ErreurLLM, match="interrompue"):
        llm.chat([{"role": "user", "content": "test"}])


def test_compatible_choice_not_replaced_by_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un choix compatible du spécialiste n'est pas remplacé par Python."""
    run = prepared({"city": "Namur"}, ["venue"])
    selected = []

    def choose_second(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Choisit le deuxième candidat proposé et mémorise son identifiant."""
        candidates = json.loads(messages[1]["content"])["search"]["candidates"]
        assert len(candidates) > 1
        selected.append(candidates[1]["id"])
        return message(encode({"id": selected[-1]}))

    monkeypatch.setattr(agent_module, "chat", choose_second)
    _, _, _, decision = create_all_agents()
    assert run.delegate(decision, "Choisir qualitativement", "venue")["status"] == "success"
    assert run.event_data["results"]["venue"]["id"] == selected[0]


def test_prepared_candidates_not_reinjected_when_specialist_searches_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une nouvelle recherche identique du spécialiste ne réinjecte pas les candidats préparés."""
    run = prepared({"city": "Namur"})
    _, _, _, decision = create_all_agents()
    observations = []

    def fake(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Relance la recherche préparée, vérifie sa réutilisation puis choisit le premier candidat."""
        if len(messages) == 2:
            return message(None, call("get_venues", city="Namur", limit=5))
        observations.extend(copy.deepcopy(messages))
        assert json.loads(messages[-1]["content"])["status"] == "reused"
        return select_first(messages)

    monkeypatch.setattr(agent_module, "chat", fake)
    search = Mock(wraps=event_state.search_candidates)
    monkeypatch.setattr(event_state, "search_candidates", search)
    assert run.delegate(decision, "Salle", "venue")["status"] == "success"
    assert search.call_count == 1
    assert "candidates" not in json.loads(observations[-1]["content"])


def test_venue_candidates_exclude_insufficient_capacity_without_supplier_exclusivity(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que les salles trop petites sont exclues sans imposer d'exclusivité de fournisseur."""
    run = prepared({"guests": 100, "provider_filters": {"ids": ["005"]}}, ["venue", "provider"])
    first = copy.deepcopy(run.catalogs["venue"][0])
    second = copy.deepcopy(first)
    first["capacite"] = 50
    second["id"] = "salle_solution"
    run.catalogs["venue"] = [first, second]
    _, _, _, decision = create_all_agents()
    monkeypatch.setattr(agent_module, "chat", select_first)
    assert run.delegate(decision, "Salle pour 100", "venue")["status"] == "success"
    assert run.event_data["results"]["venue"]["id"] == "salle_solution"
    assert run.delegate(decision, "Fournisseur", "provider")["status"] == "success"
    assert run.event_data["results"]["providers"][0]["id"] == "005"


def test_overnight_schedule_and_requested_weekday() -> None:
    """Vérifie l'horaire de nuit, le jour de semaine demandé et le refus d'une date non future."""
    run = prepared({"weekday": "saturday"}, ["planning"])
    run.validate_planning('{"start":"2026-11-28T20:00","end":"2026-11-29T02:00"}')
    with pytest.raises(ValueError, match="postérieure"):
        run.validate_planning('{"start":"2026-11-28T20:00","end":"2026-11-28T02:00"}')
    with pytest.raises(ValueError, match="jour de semaine"):
        run.validate_planning('{"start":"2026-11-29T20:00","end":"2026-11-30T02:00"}')
    with pytest.raises(ValueError, match="future"):
        prepared({}, ["planning"]).validate_planning(
            '{"start":"2026-11-24T20:00","end":"2026-11-25T02:00"}')


@pytest.mark.parametrize("category", ["venue", "catering", "provider"])
def test_optional_search_filters_can_be_missing_or_null(category: str) -> None:
    """Vérifie que les filtres de recherche peuvent être absents ou nuls, mais pas inconnus."""
    assert search_candidates(category)["status"] == "matched"
    assert search_candidates(category, None)["status"] == "matched"
    assert search_candidates(category, {"unknown": None})["status"] == "invalid_filters"


@pytest.mark.parametrize("user_request,requirements", [
    ("Organise une soirée à Namur, sans limite de budget. Donne-moi une date, une salle, un traiteur et un prestataire.",
     {"city": "Namur", "budget_total": None}),
    ("Organise une soirée à Namur pour 100 personnes avec un budget maximum de 5 000 €.",
     {"city": "Namur", "guests": 100, "budget_total": 5000}),
    ("Organise une soirée électronique luxueuse pour 150 personnes à Namur, un samedi soir.",
     {"city": "Namur", "guests": 150, "weekday": "saturday", "preferences": "Électronique, luxueuse"}),
], ids=["scenario_A", "scenario_B", "scenario_C"])
def test_requested_scenarios_complete_with_real_agents_and_mocked_llm(
        monkeypatch: pytest.MonkeyPatch, user_request: str, requirements: dict[str, Any]) -> None:
    """Vérifie que les scénarios demandés aboutissent avec les vrais agents et un LLM simulé."""
    phases, agents_seen = [], []
    planning = {"start": "2026-12-19T20:00", "end": "2026-12-20T02:00"}
    next_day = Mock(wraps=tools.get_next_day)
    monkeypatch.setattr("model.agents.agents.get_next_day", next_day)

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Joue chaque spécialiste et les phases successives du Supervisor."""
        agents_seen.append(agent)
        if agent != "Supervisor":
            payload = json.loads(messages[1]["content"])
            assert "request" not in payload and "instruction" in payload
        if agent == "planning agent":
            assert "date" not in payload["requirements"]
            if requirements.get("weekday"):
                if len(messages) == 2:
                    return message(None, call("get_next_day", day="saturday", from_date="2026-12-12"))
                assert messages[-1]["content"] == "2026-12-19"
            return message(encode(planning))
        if agent == "budgetary agent":
            assert payload["requirements"]["budget_total"] == 5000
            return message('{"venue":0.45,"catering":0.4,"provider":0.15}')
        if agent == "decision making agent":
            return select_first(messages)
        if tools is None:
            snapshot = messages[-1]["content"]
            assert all(label in snapshot for label in ("Salle :", "Traiteur :", "Prestataire :", "2026-12-20T02:00"))
            return message("Proposition finale :\n" + snapshot.split("\n", 1)[1])
        phases.append(1)
        if len(phases) == 1:
            return message(None, call("planning_agent", demande="Choisir la date et les horaires", requirements=requirements,
                                      tasks=["planning", "venue", "catering", "provider"]))
        if len(phases) == 2:
            calls = [call("budgetary_agent", demande="Répartir le budget")] if requirements.get("budget_total") else []
            return message(None, *calls, call("decision_making_agent", category="venue", demande="Choisir la salle"))
        return message(None, call("decision_making_agent", category="catering", demande="Choisir le traiteur"),
                       call("decision_making_agent", category="provider", demande="Choisir le prestataire"))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    response = supervisor.run(user_request)
    assert supervisor.last_status == "success", response
    assert response.startswith("Résultat consolidé")
    assert all(label in response for label in ("Salle :", "Traiteur :", "Prestataire :", "Sous-total des postes TTC connus"))
    assert supervisor.event_data["results"]["planning"] == planning
    assert all(task["status"] == "success" for task in supervisor.event_data["tasks"].values())
    assert supervisor.event_data["results"]["venue"] and supervisor.event_data["results"]["catering"] and supervisor.event_data["results"]["providers"]
    assert agents_seen.count("decision making agent") == 3
    assert "writer agent" not in agents_seen
    assert ("budgetary agent" in agents_seen) == (requirements.get("budget_total") is not None)
    assert next_day.call_count == (1 if requirements.get("weekday") else 0)


BIRTHDAY_EMAIL = ("Trouve une salle à Namur pour un anniversaire de 100 personnes et rédige un email "
                  "pour demander un devis. Je veux valider le message avant toute utilisation.")


def test_birthday_first_search_retains_city_and_all_structured_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la première recherche d'anniversaire garde la ville et toutes les contraintes structurées."""
    run = EventRun(BIRTHDAY_EMAIL)
    _, _, _, decision = create_all_agents()
    run.remember({"event_type": "anniversaire", "guests": "100", "budget_total": 5000,
                  "venue_filters": {"equipment": ["bar"], "rental_period": "soiree"}}, ["venue"])
    run.record("budget", {"status": "success", "result": {"venue": 1, "catering": 0, "provider": 0}})

    def fake(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Vérifie les filtres et les candidats transmis puis choisit le premier."""
        payload = json.loads(messages[1]["content"])
        filters = payload["search"]["filters"]
        assert filters == {"city": "Namur", "event_type": "anniversaire", "guests": 100,
                           "max_budget": 5000, "equipment": ["bar"], "rental_period": "soiree"}
        assert all(row["lieux"]["commune"] == "Namur" for row in payload["search"]["candidates"])
        return select_first(messages)

    chat = Mock(side_effect=fake)
    monkeypatch.setattr(agent_module, "chat", chat)
    assert run.delegate(decision, "Choisir", "venue")["status"] == "success"
    assert chat.call_count == 1
    assert run.event_data["tasks"]["documents"]["status"] == "pending"


@pytest.mark.parametrize("bad", [None, "", "Je choisis cette salle.", '{"id":'])
def test_decision_empty_non_json_or_partial_output_has_one_compact_repair(
        monkeypatch: pytest.MonkeyPatch, bad: str | None) -> None:
    """Vérifie qu'une sortie vide, non JSON ou partielle de la décision n'a droit qu'à une réparation compacte."""
    run = EventRun(BIRTHDAY_EMAIL)
    _, _, _, decision = create_all_agents()
    calls = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             **kwargs: Any) -> SimpleNamespace:
        """Renvoie d'abord la mauvaise sortie, puis une sélection valide lors de la réparation."""
        calls.append(copy.deepcopy(messages))
        if len(calls) == 1:
            assert tools
            payload = json.loads(messages[1]["content"])
            assert payload["search"]["total"] == 7 and payload["search"]["shown"] == 5
            return message(bad)
        assert tools is None
        assert "objet JSON compact" in messages[-1]["content"]
        return select_first(messages)

    monkeypatch.setattr(agent_module, "chat", fake)
    assert run.delegate(decision, "Choisir", "venue")["status"] == "success"
    assert len(calls) == 2


def test_temporary_json_error_is_bounded_but_not_a_permanent_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une erreur JSON temporaire est bornée sans devenir un résultat définitif."""
    run = EventRun(BIRTHDAY_EMAIL)
    _, _, _, decision = create_all_agents()
    chat = Mock(return_value=message("pas du JSON"))
    monkeypatch.setattr(agent_module, "chat", chat)
    failed = run.delegate(decision, "Choisir", "venue")
    assert failed["status"] == "error" and failed["error_kind"] == "temporary_output"
    assert failed["retryable"] and run.event_data["results"]["venue"] is None
    repeated = run.delegate(decision, "Encore", "venue")
    assert repeated["status"] == "error"
    assert repeated["error_kind"] == "temporary_output" and not repeated["retryable"]
    assert chat.call_count == 4
    run = EventRun("Réessaie", event_data=run.event_data, interactive=True)
    chat.side_effect = select_first
    repaired = run.delegate(decision, "Choisir", "venue", requirements={"preferences": "Ambiance élégante"})
    assert repaired["status"] == "success" and chat.call_count == 5
    assert run.delegate(decision, "Encore", "venue")["status"] == "reused"
    assert chat.call_count == 5


@pytest.mark.parametrize("second_reply", ["valid", "invalid", "interrupted", "tools"])
def test_interrupted_decision_gets_at_most_one_repair(monkeypatch: pytest.MonkeyPatch, second_reply: str) -> None:
    """Vérifie qu'une décision interrompue n'a droit qu'à une seule réparation."""
    run = EventRun(BIRTHDAY_EMAIL)
    _, _, _, decision = create_all_agents()
    calls = []

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             **kwargs: Any) -> SimpleNamespace:
        """Interrompt la première réponse puis renvoie la seconde réponse paramétrée."""
        calls.append(1)
        if len(calls) == 1 or second_reply == "interrupted":
            raise llm.SortieInterrompue("Réponse du modèle interrompue : length")
        assert tools is None
        if second_reply == "tools":
            return message(None, call("get_venues", city="Namur"))
        return select_first(messages) if second_reply == "valid" else message("non JSON")

    monkeypatch.setattr(agent_module, "chat", fake)
    result = run.delegate(decision, "Choisir", "venue")
    assert result["status"] == ("success" if second_reply == "valid" else "error")
    assert len(calls) == 2
    if second_reply != "valid":
        assert result["error_kind"] == "temporary_output" and run.event_data["results"]["venue"] is None


def test_provider_diagnostics_keep_raw_output_and_reasoning_count(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Vérifie que le journal garde la sortie brute du fournisseur et le nombre de jetons de raisonnement."""
    logfile = tmp_path / "logs.jsonl"
    monkeypatch.setattr(llm, "FICHIER_TRACES", logfile)
    monkeypatch.setattr(llm, "JOURNAL", [])
    response = SimpleNamespace(model="modele-simule", choices=[SimpleNamespace(
        finish_reason="tool_calls", message=message("", call("get_venues", city="Namur")))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=8063,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=8000)))
    llm._enregistrer_usage(response, "decision making agent", 0.1)
    entry = json.loads(logfile.read_text(encoding="utf-8"))
    assert entry["finish_reason"] == "tool_calls" and entry["reasoning_tokens"] == 8000
    assert entry["completion_tokens"] == 8063 and entry["modele_retourne"] == "modele-simule"
    assert entry["response"]["content"] == ""
    assert json.loads(entry["response"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Namur"}
    response.usage.completion_tokens_details = None
    response.choices[0].message = message("pas du JSON")
    response.choices[0].finish_reason = "stop"
    llm._enregistrer_usage(response, "decision making agent", 0.1)
    assert llm.JOURNAL[-1]["reasoning_tokens"] is None  # Inconnu, pas zéro supposé.
    assert llm.JOURNAL[-1]["response"]["content"] == "pas du JSON"


@pytest.mark.parametrize("approved", [True, False])
def test_birthday_venue_then_writer_then_human_approval_without_sending(
        monkeypatch: pytest.MonkeyPatch, approved: bool) -> None:
    """Vérifie l'enchaînement salle, plan approuvé, rédaction et approbation humaine sans aucun envoi."""
    stages = []
    draft = {}
    approval = Mock(side_effect=[{"approved": True}, {"approved": approved}])
    monkeypatch.setattr(tools, "ask_user", approval)

    def fake(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             agent: str | None = None) -> SimpleNamespace:
        """Joue le Supervisor, le spécialiste salle et le rédacteur en vérifiant leurs entrées."""
        stages.append(agent)
        assert all("send" not in tool["function"]["name"] for tool in tools or [])
        if agent == "decision making agent":
            payload = json.loads(messages[1]["content"])
            assert payload["filters"] == {"city": "Namur", "guests": 100, "event_type": "anniversaire"}
            assert payload["search"]["total"] == 7
            return select_first(messages)
        if agent == "writer agent":
            assert approval.call_count == 1  # le plan précède toute rédaction
            payload = json.loads(messages[1]["content"])
            assert payload["document_kind"] == "email"
            assert payload["venue"]["nom"] and payload["venue"]["lieux"]["commune"] == "Namur"
            assert "ne pas inventer" in payload["contact_note"]
            if len(messages) == 2:
                assert [tool["function"]["name"] for tool in tools] == ["ask_user"]
                draft["text"] = "Objet : Demande de devis\nBonjour " + payload["venue"]["nom"] + ",\nDevis pour un anniversaire de 100 personnes à Namur ?\nMerci."
                return message(None, call("ask_user", message=draft["text"]))
            return message(draft["text"])
        if stages.count("Supervisor") == 1:
            schema = next(tool for tool in tools if tool["function"]["name"] == "decision_making_agent")
            assert set(schema["function"]["parameters"]["properties"]) == {"instruction", "category"}
            # Reproduction : ville et documents omis par le Supervisor.
            return message(None, call("decision_making_agent", category="venue", demande="Salle",
                                      requirements={"event_type": "anniversaire", "guests": 100}, tasks=["venue"]))
        return message(None, call("writer_agent", demande="Rédige le devis demandé"))

    monkeypatch.setattr(agent_module, "chat", fake)
    supervisor = create_orchestrator()
    output = supervisor.run(BIRTHDAY_EMAIL)
    assert approval.call_count == 2
    assert approval.call_args_list[0].args == (supervisor.event_data["workflow"]["plan_approval"]["content"],)
    assert approval.call_args_list[1].args == (draft["text"],)
    assert supervisor.event_data["workflow"]["plan_approval"]["approved"] is True
    assert "Approuvez-vous ce plan global" in approval.call_args_list[0].args[0]
    assert stages == ["Supervisor", "decision making agent", "Supervisor", "writer agent"]
    assert supervisor.event_data["results"]["venue"]
    assert supervisor.event_data["results"]["documents"] == [{"content": draft["text"], "approved": approved}]
    assert supervisor.last_status == ("success" if approved else "partial")
    assert draft["text"] in output and "Aucun email envoyé" in output


def test_email_cannot_invent_venue_when_selection_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'email ne peut pas inventer de salle quand la sélection a échoué."""
    run = EventRun(BIRTHDAY_EMAIL)
    _, writer, _, decision = create_all_agents()
    result = run.delegate(decision, "Salle", "venue", requirements={"venue_filters": {"ids": []}})
    assert result["status"] == "no_match" and result["error_kind"] == "business_impossibility"
    approval = Mock(return_value={"approved": True})
    monkeypatch.setattr(tools, "ask_user", approval)
    draft = "Objet : Informations\nSalle et date à confirmer. Aucune réservation."

    def write(messages: list[dict[str, Any]], **kwargs: Any) -> SimpleNamespace:
        """Vérifie qu'aucune salle n'est transmise puis soumet le brouillon à l'approbation."""
        assert json.loads(messages[1]["content"])["venue"] is None
        return message(None, call("ask_user", message=draft))

    monkeypatch.setattr(agent_module, "chat", write)
    assert run.delegate(writer, "Email", "documents")["status"] == "success"
    assert run.delegate(writer, "Email", "documents")["status"] == "reused"
    assert run.counters["llm_calls"] == 1
    assert run.event_data["results"]["documents"][0]["content"] == draft
    assert approval.call_count == 2


def test_literal_city_case_and_negated_email_do_not_create_false_requirements() -> None:
    """Vérifie que la casse de la ville, un email refusé ou une ville niée ne créent pas de fausse exigence."""
    run = EventRun("Trouve une salle à Namur. Ne rédige pas un email.")
    run.remember({"city": "namur"})
    assert run.context("venue")["filters"]["city"] == "Namur"
    assert "documents" not in run.event_data["tasks"]
    assert "city" not in EventRun("Trouve une salle, pas à Namur.").event_data["requirements"]


@pytest.mark.parametrize("city", [100, {"ville": "Namur"}])
def test_invalid_city_type_does_not_break_the_run_or_drop_other_tasks(city: Any) -> None:
    """Vérifie qu'une ville mal typée est refusée sans casser l'exécution ni retirer les autres tâches."""
    run = EventRun(BIRTHDAY_EMAIL)
    _, _, _, decision = create_all_agents()
    outcome = run.delegate(decision, "Salle", "venue", requirements={"city": city})
    assert outcome["code"] == "invalid_requirements"
    assert run.event_data["requirements"]["city"] == "Namur"
    assert run.event_data["tasks"]["documents"]["status"] == "pending"
    assert run.counters["llm_calls"] == 0
