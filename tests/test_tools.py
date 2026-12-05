"""Teste les outils des agents : catalogues, validation utilisateur, dates, météo et schémas d'outils.

Couvre les recherches filtrées dans les catalogues JSON (traiteurs, prestataires, salles), `ask_user`,
`get_next_day`, `get_meteo` (réseau simulé), la cohérence des schémas avec les signatures et l'exécution
des outils par un `Agent`. Aucun appel réseau ni LLM réel.
"""

import copy
import inspect
import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import requests

from model import agent as agent_module, trace
from model.agent import Agent
from model.agents import tools
from model.event_orchestrator import create_orchestrator
from model.llm import tool_schema


CATALOGS = [
    (tools.get_caterers, "caterers.json", "traiteurs", 100),
    (tools.get_providers, "providers.json", "prestataires", 40),
    (tools.get_venues, "venues.json", "salles", 150),
]


def read_rows(filename: str, key: str) -> list[Any]:
    """Renvoie les lignes du catalogue réel `filename` rangées sous la clé racine `key`."""
    return json.loads((tools.DATA_DIR / filename).read_text(encoding="utf-8"))[key]


@pytest.mark.parametrize("function,filename,key,count", CATALOGS)
def test_real_catalog_fallback_and_preservation(function: Callable[..., Any], filename: str, key: str,
                                                count: int) -> None:
    """Vérifie que les filtres vides renvoient tout le catalogue réel sans jamais modifier le fichier."""
    original_bytes = (tools.DATA_DIR / filename).read_bytes()
    rows = read_rows(filename, key)
    assert len(rows) == count
    for filters in ({}, {"limit": 1}, {"city": "   ", "ids": []},
                    {"city": None, "limit": None}):
        assert function(**filters) == rows
    assert function(city="Ville inexistante", limit=1)["code"] == "geography_unavailable"
    assert function(ids=[rows[0]["id"]]) == [rows[0]]
    assert (tools.DATA_DIR / filename).read_bytes() == original_bytes


@pytest.mark.parametrize("function,filename,key,count", CATALOGS)
@pytest.mark.parametrize("bad_filters", [
    {"city": []}, {"city": 123}, {"limit": 0}, {"limit": -1}, {"limit": True},
    {"limit": 1.5}, {"ids": "001"}, {"ids": [1]}, {"max_budget": "100"},
    {"max_budget": -1}, {"max_budget": True}, {"max_budget": float("nan")},
    {"max_budget": float("inf")},
])
def test_invalid_filters_return_full_catalog(function: Callable[..., Any], filename: str, key: str, count: int,
                                             bad_filters: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    """Vérifie qu'un filtre invalide renvoie le catalogue complet et le signale dans les journaux."""
    assert function(**bad_filters) == read_rows(filename, key)
    assert "catalogue complet" in caplog.text


@pytest.mark.parametrize("function,filename,key,count", CATALOGS)
@pytest.mark.parametrize("content", [None, "{broken", "[]", "{}", '{"wrong": []}'])
def test_missing_corrupt_or_wrong_root(function: Callable[..., Any], filename: str, key: str, count: int,
                                       content: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un catalogue absent, corrompu ou mal structuré renvoie une erreur codée."""
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    if content is not None:
        (tmp_path / filename).write_text(content, encoding="utf-8")
    result = function(city="Namur")
    assert result["error"] and result["code"] in ("invalid_catalog", "catalog_read_error")


@pytest.mark.parametrize("function,filename,key,count", CATALOGS)
def test_invalid_rows_and_nested_filter_failure(function: Callable[..., Any], filename: str, key: str, count: int,
                                                tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                caplog: pytest.LogCaptureFixture) -> None:
    """Vérifie qu'une ligne invalide est refusée et qu'une erreur de filtrage conserve les lignes lisibles."""
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    path = tmp_path / filename
    path.write_text(json.dumps({key: [123]}), encoding="utf-8")
    assert function()["code"] == "invalid_catalog"
    rows = [{"id": "original", "lieux": 3}]
    path.write_text(json.dumps({key: rows}), encoding="utf-8")
    assert function(city="Namur", limit=1) == rows
    # Une erreur de filtrage inattendue doit aussi conserver tous les dictionnaires lisibles.
    monkeypatch.setattr(tools, "_common_match", Mock(side_effect=RuntimeError("filter failure")))
    assert function(ids=["original"]) == rows
    assert "filter failure" in caplog.text


def test_search_independent_of_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la recherche de salles trouve le catalogue quel que soit le dossier courant."""
    monkeypatch.chdir(tmp_path)
    assert len(tools.get_venues()) == 150


@pytest.mark.parametrize("function,filename,key,count", CATALOGS)
def test_catalog_permission_error(function: Callable[..., Any], filename: str, key: str, count: int,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un refus d'accès au fichier renvoie le code « catalog_read_error »."""
    monkeypatch.setattr(type(tools.DATA_DIR), "open", Mock(side_effect=PermissionError("denied")))
    assert function()["code"] == "catalog_read_error"


def test_caterer_filters_on_real_catalog() -> None:
    """Vérifie que les filtres combinés des traiteurs donnent le même résultat qu'un filtrage manuel."""
    rows = read_rows("caterers.json", "traiteurs")
    expected = [r for r in rows if r["lieux"]["province"] == "Namur"
                and "mariage" in r["types_evenements_adaptes"]
                and "vegan" in r["options_alimentaires"]
                and any(f["repas_complet"] and f["type_service"] == "buffet"
                        and 100 <= f["maximum_personnes"]
                        and f["prix_par_personne_ttc"] <= 50
                        and 100 * f["prix_par_personne_ttc"] <= 5000
                        for f in r["formules"])]
    assert expected and len(expected) < len(rows)
    filters = dict(province=" namur ", event_type="Mariage", guests=100, full_meal=True,
                   service_type="buffet", dietary_options=["vegan"],
                   max_price_per_person=50, max_budget=5000)
    assert tools.get_caterers(**filters, limit=None) == expected
    assert tools.get_caterers(**filters, limit=1) == expected[:1]
    assert tools.get_caterers(max_budget=5000) == rows
    assert tools.get_caterers(guests=False) == rows
    assert tools.get_caterers(full_meal="true") == rows


def test_caterer_criteria_cannot_match_different_formulas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que tous les critères d'un traiteur doivent être satisfaits par une même formule."""
    base = read_rows("caterers.json", "traiteurs")[0]
    split = copy.deepcopy(base)
    split["id"] = "split"
    split["formules"] = [dict(base["formules"][0], repas_complet=False, prix_par_personne_ttc=10),
                         dict(base["formules"][1], repas_complet=True, prix_par_personne_ttc=100)]
    match = copy.deepcopy(split)
    match["id"] = "match"
    match["formules"][1]["prix_par_personne_ttc"] = 20
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    (tmp_path / "caterers.json").write_text(json.dumps({"traiteurs": [split, match]}), encoding="utf-8")
    assert tools.get_caterers(full_meal=True, max_price_per_person=30) == [match]


def test_providers_budget_levels_and_absent_video() -> None:
    """Vérifie les filtres de budget, de niveau sonore et d'absence de vidéo des prestataires."""
    rows = read_rows("providers.json", "prestataires")
    expected = [r for r in rows if any(k["prix_ttc"] <= 3000
                and k["son"] in ("bon", "excellent")
                and k["video"] == "absent" for k in r["kits"])]
    assert expected and len(expected) < len(rows)
    assert tools.get_providers(max_budget=3000, sound_level="bien", video_level="null", limit=None) == expected
    assert tools.get_providers(max_budget=3000, sound_level="bien", video_level="null", limit=1) == expected[:1]
    assert tools.get_providers(sound_level="invalide") == rows
    assert tools.get_providers(ids=["001"])[0]["id"] == "001"


def test_provider_criteria_cannot_match_different_kits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que tous les critères d'un prestataire doivent être satisfaits par un même kit."""
    base = read_rows("providers.json", "prestataires")[0]
    split = copy.deepcopy(base)
    split["kits"] = [dict(base["kits"][0], prix_ttc=10, son="simple"),
                     dict(base["kits"][1], prix_ttc=1000, son="parfait")]
    match = copy.deepcopy(split)
    match["id"] = "002"
    match["kits"][1]["prix_ttc"] = 50
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    (tmp_path / "providers.json").write_text(json.dumps({"prestataires": [split, match]}), encoding="utf-8")
    assert tools.get_providers(max_budget=100, sound_level="bien") == [match]


def test_provider_city_matches_a_place_not_a_substring() -> None:
    """Vérifie que le filtre de ville compare des communes entières et non des sous-chaînes."""
    # « As » est une commune et ne doit pas correspondre à « Wasseiges ».
    assert [r["id"] for r in tools.get_providers(city="As", limit=None)] == ["006"]


def test_provider_explicit_province() -> None:
    """Vérifie que le filtre de province s'appuie sur la province explicite des prestataires."""
    rows = read_rows("providers.json", "prestataires")
    target = next(r for r in rows if r.get("province") and "/" not in r["province"])
    expected = [r for r in rows if target["province"] in r.get("province", "").split(" / ")]
    assert expected and len(expected) < len(rows)
    assert any("province" not in r for r in rows)
    assert tools.get_providers(province=target["province"], limit=None) == expected


def test_venue_capacity_budget_and_event_filters() -> None:
    """Vérifie les filtres de capacité, de budget, d'espace et de type d'événement des salles."""
    rows = read_rows("venues.json", "salles")
    expected = [r for r in rows if "mariage" in r["types_evenements_adaptes"]
                and r["type_espace"] in ("interieur", "les deux")
                and r["capacite"] >= 100
                and r["prix"]["location_soiree_ttc"] <= 4000]
    assert expected and len(expected) < len(rows)
    filters = dict(event_type="mariage", guests=100, space_type="intérieur",
                   max_budget=4000, rental_period="soirée")
    assert tools.get_venues(**filters, limit=None) == expected
    assert tools.get_venues(**filters, limit=1) == expected[:1]
    assert tools.get_venues(rental_period="soiree", limit=1) == rows


def test_venue_no_capacity_summing_or_ignored_price(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la capacité des salles n'est pas additionnée et qu'aucun prix n'est ignoré."""
    base = read_rows("venues.json", "salles")[0]
    too_small = copy.deepcopy(base)
    too_small["capacite"] = 100
    fits = copy.deepcopy(base)
    fits["id"] = "fits"
    fits["capacite"] = 150
    too_expensive = copy.deepcopy(fits)
    too_expensive["id"] = "expensive"
    too_expensive["prix"]["location_journee_ttc"] = 3000
    rows = [too_small, fits, too_expensive]
    monkeypatch.setattr(tools, "DATA_DIR", tmp_path)
    (tmp_path / "venues.json").write_text(json.dumps({"salles": rows}), encoding="utf-8")
    # La capacité générique, le prix et l'espace sont les seuls filtres physiques.
    assert tools.get_venues(guests=150, max_budget=2100) == [fits]


def test_venue_has_no_imposed_supplier_and_keeps_accent_matching() -> None:
    """Vérifie que les salles n'imposent aucun prestataire et que la ville est comparée sans accents."""
    rows = read_rows("venues.json", "salles")
    assert all("contraintes" not in row for row in rows)
    assert "provider_id" not in tools.SCHEMA_VENUES["function"]["parameters"]["properties"]
    liege = tools.get_venues(city=" LIEGE ", limit=None)
    assert 0 < len(liege) < len(rows)
    assert all(r["lieux"]["commune"] == "Liège" for r in liege)


@pytest.mark.parametrize("answers,approved", [(["oui"], True), ([" OUI "], True), (["non"], False),
                                            (["maybe", "", "yes"], True), (["?", "n"], False)])
def test_ask_user(answers: list[str], approved: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que `ask_user` affiche le message brut et redemande jusqu'à une réponse oui/non."""
    console = Mock()
    console.input.side_effect = answers
    monkeypatch.setattr(trace, "console", console)
    message = "[bold]Contenu complet[/bold]\n" + "x" * 500
    assert tools.ask_user(message) == {"approved": approved}
    console.print.assert_any_call(message, markup=False, highlight=False)


@pytest.mark.parametrize("exception", [EOFError(), KeyboardInterrupt(), OSError("no stdin")])
def test_ask_user_interrupted(exception: BaseException, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une saisie interrompue est traitée comme un refus."""
    monkeypatch.setattr(trace.console, "input", Mock(side_effect=exception))
    assert tools.ask_user("Valider ?") == {"approved": False}


@pytest.mark.parametrize("message", [None, 123, "", "  "])
def test_ask_user_invalid_message(message: Any) -> None:
    """Vérifie qu'un message absent, vide ou non textuel est refusé sans saisie."""
    assert tools.ask_user(message) == {"approved": False}


@pytest.mark.parametrize("day,reference,expected", [
    ("monday", "2026-11-16", "2026-11-23"),
    (" MONDAY ", "2026-11-17", "2026-11-23"),
    ("wednesday", "2026-11-17", "2026-11-18"),
    ("friday", "2026-12-31", "2027-01-01"),
    ("thursday", "2024-02-28", "2024-02-29"),
])
def test_next_day(day: str, reference: str, expected: str) -> None:
    """Vérifie que `get_next_day` renvoie la prochaine occurrence strictement future du jour demandé."""
    assert tools.get_next_day(day, reference) == expected


@pytest.mark.parametrize("day,reference", [(None, None), ([], None), ("invalid", None),
    ("monday", ""), ("monday", "2026-02-30"), ("monday", "20261117"),
    ("monday", 123), ("monday", "9999-12-31")])
def test_invalid_next_day(day: Any, reference: Any) -> None:
    """Vérifie qu'un jour ou une date de référence invalide renvoie une erreur."""
    assert tools.get_next_day(day, reference)["error"]


@pytest.fixture
def fixed_today(monkeypatch: pytest.MonkeyPatch) -> date:
    """Fige la date du jour des outils au 17 novembre 2026 et renvoie cette date."""

    class FixedDate(date):
        """Date dont `today` renvoie toujours le 17 novembre 2026."""

        @classmethod
        def today(cls) -> "FixedDate":
            """Renvoie la date figée du 17 novembre 2026."""
            return cls(2026, 11, 17)

    monkeypatch.setattr(tools, "date", FixedDate)
    return FixedDate.today()


def test_next_day_defaults_to_today(fixed_today: date) -> None:
    """Vérifie que `get_next_day` prend la date du jour comme référence par défaut."""
    assert tools.get_next_day("tuesday") == "2026-11-24"
    assert tools.get_next_day("tuesday", None) == "2026-11-24"


def response(payload: Any) -> Mock:
    """Renvoie une fausse réponse HTTP dont `json()` renvoie `payload`."""
    result = Mock()
    result.json.return_value = payload
    return result


GEO = {"results": [{"name": "Namur", "country": "Belgique", "latitude": 50.46, "longitude": 4.86}]}


def weather_payload(day: str) -> dict[str, Any]:
    """Renvoie une réponse Open-Meteo d'un seul jour dont chaque champ vaut son rang (0 à 5)."""
    return {"daily": {"time": [day], **{field: [i] for i, field in enumerate(tools.WEATHER_FIELDS.values())}}}


@pytest.mark.parametrize("offset", [0, 1, 7, 15])
def test_weather_available_dates(offset: int, fixed_today: date, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la météo est renvoyée pour les dates prévisibles avec les bons paramètres d'appel."""
    day = (fixed_today + timedelta(days=offset)).isoformat()
    get = Mock(side_effect=[response(GEO), response(weather_payload(day))])
    monkeypatch.setattr(tools.requests, "get", get)
    result = tools.get_meteo(day, " Namur ")
    assert result == {"city": "Namur", "country": "Belgique", "date": day,
                      **dict(zip(tools.WEATHER_FIELDS, range(6))), "source": "Open-Meteo"}
    assert get.call_count == 2
    assert get.call_args.kwargs["params"]["start_date"] == day
    assert get.call_args.kwargs["params"]["end_date"] == day
    assert all(call.kwargs["timeout"] == 10 for call in get.call_args_list)


@pytest.mark.parametrize("day,city,code", [
    ("2026-11-16", "Namur", "forecast_unavailable"), ("2026-12-03", "Namur", "forecast_unavailable"),
    ("2026-02-30", "Namur", "invalid_date"), ("20261117", "Namur", "invalid_date"),
    (None, "Namur", "invalid_date"), (123, "Namur", "invalid_date"),
    ("2026-11-17", "", "invalid_city"), ("2026-11-17", None, "invalid_city"),
])
def test_weather_invalid_inputs_without_network(day: Any, city: str | None, code: str, fixed_today: date) -> None:
    """Vérifie qu'une date ou une ville invalide renvoie une erreur codée sans appel réseau."""
    assert tools.get_meteo(day, city)["code"] == code


@pytest.mark.parametrize("payload,code", [({}, "unknown_city"), ([], "invalid_api_response"),
    ({"results": None}, "invalid_api_response"), ({"results": [{}]}, "invalid_api_response"),
    ({"error": True, "reason": "bad request"}, "api_error")])
def test_weather_invalid_geocoding(payload: Any, code: str, fixed_today: date,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une réponse de géocodage invalide arrête la recherche après un seul appel."""
    get = Mock(return_value=response(payload))
    monkeypatch.setattr(tools.requests, "get", get)
    assert tools.get_meteo("2026-11-18", "Namur")["code"] == code
    assert get.call_count == 1


@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.parametrize("exception", [requests.Timeout("timeout"), requests.HTTPError("503"),
                                        requests.ConnectionError("offline"), ValueError("invalid JSON")])
def test_weather_api_errors(stage: int, exception: Exception, fixed_today: date,
                            monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une erreur réseau ou JSON à chaque étape renvoie une erreur d'API codée."""
    broken = response(None)
    if isinstance(exception, ValueError):
        broken.json.side_effect = exception
    else:
        broken.raise_for_status.side_effect = exception
    get = Mock(side_effect=[response(GEO), broken] if stage else [broken])
    monkeypatch.setattr(tools.requests, "get", get)
    result = tools.get_meteo("2026-11-18", "Namur")
    assert result["error"] and result["code"] in ("api_error", "invalid_api_response")


@pytest.mark.parametrize("problem", ["no_daily", "wrong_day", "missing", "empty", "null", "wrong_type", "nan"])
def test_weather_unavailable_fields(problem: str, fixed_today: date, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'un champ météo absent, vide ou invalide rend la prévision indisponible."""
    payload = weather_payload("2026-11-18")
    field = "temperature_2m_min"
    if problem == "no_daily":
        payload = {}
    elif problem == "wrong_day":
        payload["daily"]["time"] = ["2026-11-19"]
    elif problem == "missing":
        del payload["daily"][field]
    else:
        payload["daily"][field] = {"empty": [], "null": [None], "wrong_type": "12", "nan": [float("nan")]}[problem]
    monkeypatch.setattr(tools.requests, "get", Mock(side_effect=[response(GEO), response(payload)]))
    assert tools.get_meteo("2026-11-18", "Namur")["code"] == "forecast_unavailable"


def test_weather_selects_requested_day_not_first_index(fixed_today: date, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la météo lit les valeurs du jour demandé et non celles du premier indice."""
    payload = weather_payload("2026-11-18")
    for values in payload["daily"].values():
        values.insert(0, "2026-11-17" if isinstance(values[0], str) else -100)
    monkeypatch.setattr(tools.requests, "get", Mock(side_effect=[response(GEO), response(payload)]))
    assert tools.get_meteo("2026-11-18", "Namur")["temperature_min"] == 0


PAIRS = [(tools.get_caterers, tools.SCHEMA_CATERERS), (tools.get_providers, tools.SCHEMA_PROVIDERS),
         (tools.get_venues, tools.SCHEMA_VENUES), (tools.ask_user, tools.SCHEMA_ASK_USER),
         (tools.get_next_day, tools.SCHEMA_NEXT_DAY), (tools.get_meteo, tools.SCHEMA_METEO)]


@pytest.mark.parametrize("function,schema", PAIRS)
def test_schemas_match_signatures(function: Callable[..., Any], schema: dict[str, Any]) -> None:
    """Vérifie que chaque schéma d'outil correspond exactement à la signature de sa fonction."""
    params = inspect.signature(function).parameters
    schema_params = schema["function"]["parameters"]
    assert schema["function"]["name"] == function.__name__
    assert set(schema_params["properties"]) == set(params)
    assert set(schema_params["required"]) == {n for n, p in params.items() if p.default is inspect.Parameter.empty}
    assert schema_params["additionalProperties"] is False
    for name, param in params.items():
        if param.default is None:
            assert "null" in schema_params["properties"][name]["type"]


def test_schema_required_default_and_explicit_empty() -> None:
    """Vérifie que `tool_schema` rend toutes les propriétés requises sauf liste `requis` explicite."""
    properties = {"a": {"type": "string"}}
    assert tool_schema("x", "x", properties)["function"]["parameters"]["required"] == ["a"]
    assert tool_schema("x", "x", properties, requis=[])["function"]["parameters"]["required"] == []


def call(name: str, arguments: Any) -> SimpleNamespace:
    """Renvoie un faux appel d'outil LLM nommé `name` avec les arguments bruts donnés."""
    return SimpleNamespace(id="call_1", function=SimpleNamespace(name=name, arguments=arguments))


@pytest.mark.parametrize("arguments", ["{broken", "[]", "null", "123", [1], []])
def test_agent_rejects_malformed_arguments(arguments: Any) -> None:
    """Vérifie que l'agent refuse des arguments d'outil qui ne forment pas un objet JSON."""
    agent = Agent("test", "test", [(tools.get_venues, tools.SCHEMA_VENUES)])
    assert json.loads(agent.execute_tool(call("get_venues", arguments)))["code"] == "invalid_arguments"


def test_agent_tool_execution_and_errors() -> None:
    """Vérifie que l'agent exécute un outil valide et refuse paramètre inconnu et outil absent."""
    agent = Agent("test", "test", [(tools.get_venues, tools.SCHEMA_VENUES)])
    result = json.loads(agent.execute_tool(call("get_venues", '{"city": "Namur"}')))
    assert result and all(r["lieux"]["commune"] == "Namur" for r in result)
    # Un paramètre absent du schéma est refusé avant l'exécution (aucun paramètre caché).
    rejected = json.loads(agent.execute_tool(call("get_venues", '{"unexpected": 1}')))
    assert rejected["code"] == "invalid_arguments" and "unexpected" in rejected["error"]
    assert json.loads(agent.execute_tool(call("missing", '{}')))["code"] == "unknown_tool"


def test_orchestrator_creation_and_mocked_agent_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie les délégations du superviseur et une boucle agent-outil complète avec LLM simulé."""
    supervisor = create_orchestrator()
    assert set(supervisor.fonctions) == {"budgetary_agent", "writer_agent", "planning_agent", "decision_making_agent"}
    agent = Agent("test", "test", [(tools.get_venues, tools.SCHEMA_VENUES)])
    chat = Mock(side_effect=[SimpleNamespace(content=None, tool_calls=[call("get_venues", '{"city":"Namur"}')]),
                             SimpleNamespace(content="Terminé", tool_calls=None)])
    monkeypatch.setattr(agent_module, "chat", chat)
    assert agent.run("Salle à Namur") == "Terminé"
    messages = chat.call_args.args[0]
    assert messages[-1]["role"] == "tool"
    assert json.loads(messages[-1]["content"])[0]["lieux"]["commune"] == "Namur"


def test_trace_can_display_long_tool_results() -> None:
    """Vérifie que la trace tronque un long résultat d'outil à 400 caractères suivis de « ... »."""
    assert trace.reduce_text("x" * 500) == "x" * 400 + "..."
