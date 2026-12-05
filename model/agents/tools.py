"""Recherches dans les catalogues et outils sûrs mis à la disposition des agents de l'événement.

Fournit les recherches publiques de salles, traiteurs et prestataires (get_venues, get_caterers,
get_providers), la validation utilisateur (ask_user), les calculs de dates (get_next_day,
upcoming_dates) et la météo Open-Meteo (get_meteo), ainsi que les schémas d'outils associés.
"""

import json
import logging
import math
import re
import unicodedata
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from .. import trace
from ..llm import tool_schema
from ..geography import select_filtered

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LOGGER = logging.getLogger(__name__)


def _error(code: str, message: str) -> dict[str, str]:
    """Construit le dictionnaire d'erreur renvoyé aux agents (message lisible et code stable)."""
    return {"error": message, "code": code}


def _normalize(value: str) -> str:
    """Normalise un texte pour la comparaison : casse, accents, tirets, soulignés et espaces multiples."""
    value = unicodedata.normalize("NFKD", value.strip().casefold())
    return " ".join("".join(c for c in value if not unicodedata.combining(c))
                    .replace("_", " ").replace("-", " ").split())


def _contains(values: list[str], expected: str) -> bool:
    """Indique si l'une des valeurs est égale à la valeur attendue, après normalisation."""
    return any(_normalize(value) == _normalize(expected) for value in values)


def normalize_event_type(value: str) -> str:
    """Normalise un type d'événement en appliquant les équivalences métier explicites.

    Aucune assimilation d'une soirée à un concert n'est faite.

    Args:
        value: Type d'événement tel que fourni par l'agent ou présent dans un catalogue.

    Returns:
        Type normalisé (minuscules, sans accents, mots reliés par « _ »), éventuellement remplacé par
        son équivalent métier.
    """
    normalized = _normalize(value).replace(" ", "_")
    return {"afterwork": "reception_entreprise", "after_work": "reception_entreprise",
            "soiree_classique": "soiree", "soiree_musicale": "soiree",
            "soiree_electronique": "soiree"}.get(normalized, normalized)


def _read_catalog(filename: str, key: str) -> list[dict[str, Any]] | dict[str, str]:
    """Lit la liste de fiches d'un catalogue JSON, ou renvoie un dictionnaire d'erreur si elle est illisible."""
    try:
        with (DATA_DIR / filename).open(encoding="utf-8") as source:
            content = json.load(source)
        rows = content.get(key) if isinstance(content, dict) else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            return _error("invalid_catalog", f"{filename} doit contenir une liste de dictionnaires '{key}'.")
        return rows
    except Exception as error:
        LOGGER.warning("Lecture de %s impossible : %s", filename, error)
        return _error("catalog_read_error", f"Impossible de lire {filename} : {error}")


def _validate_filters(filters: dict[str, Any] | None,
                      schema: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Valide les filtres selon le petit sous-ensemble de JSON Schema utilisé par ces outils de recherche.

    Renvoie les filtres nettoyés (valeurs nulles ou vides retirées, textes normalisés) et None,
    ou None et la description du problème.
    """
    if filters is None:
        filters = {}
    if not isinstance(filters, dict):
        return None, "Filtres attendus sous forme d'objet."
    properties = schema["function"]["parameters"]["properties"]
    cleaned = {}
    for name, value in filters.items():
        if name not in properties:
            return None, f"Filtre inconnu : {name}"
        if value is None:
            continue
        spec = properties[name]
        if name in ("sound_level", "light_level", "video_level") and isinstance(value, str):
            value = normalize_level(value)
        kind = spec["type"][0]
        valid = False
        if kind == "string":
            valid = isinstance(value, str)
            if valid and not value.strip():
                continue
        elif kind == "integer":
            valid = type(value) is int and value >= spec.get("minimum", 0)
        elif kind == "number":
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        elif kind == "boolean":
            valid = type(value) is bool
        elif kind == "array":
            valid = isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)
            if valid and not value:
                continue
        if valid and "enum" in spec:
            valid = _contains([x for x in spec["enum"] if x is not None], value)
        if not valid:
            return None, f"Paramètre invalide : {name}"
        cleaned[name] = normalize_event_type(value) if name == "event_type" else value.strip() if isinstance(value, str) else value
    return cleaned, None


def _search(filename: str, key: str, filters: dict[str, Any] | None, schema: dict[str, Any],
            matches: Callable[[dict[str, Any], dict[str, Any]], bool],
            modifiers: tuple[str, ...] = ()) -> list[dict[str, Any]] | dict[str, str]:
    """Filtre un catalogue puis retient la commune compatible la plus proche.

    Sans filtre exploitable ou avec un filtre invalide, le catalogue complet est renvoyé ;
    une géolocalisation indisponible produit une erreur explicite.
    """
    rows = _read_catalog(filename, key)
    if isinstance(rows, dict):
        return rows
    try:
        filters, problem = _validate_filters(filters, schema)
        if problem:
            LOGGER.warning("%s : %s ; retour du catalogue complet", filename, problem)
            return rows
        if filename == "caterers.json" and "max_budget" in filters and "guests" not in filters:
            LOGGER.warning("Budget traiteur inexploitable sans guests ; retour du catalogue complet")
            return rows
        if not set(filters).difference({"limit", *modifiers}):
            return rows
        nonlocal_filters = {key: value for key, value in filters.items() if key != "city"}
        candidates = [row for row in rows if matches(row, nonlocal_filters)]
        try:
            candidates, _ = nearest_candidates(filename, candidates, filters.get("city"))
        except (ValueError, RuntimeError) as error:
            return _error("geography_unavailable", str(error))
        limit = filters.get("limit")
        return candidates[:limit] if limit is not None else candidates
    except Exception as error:
        # Un catalogue lisible reste utilisable même si un champ imbriqué ne peut pas être filtré.
        LOGGER.warning("Filtrage de %s impossible : %s ; retour du catalogue complet", filename, error)
        return rows


def row_cities(row: dict[str, Any]) -> list[str]:
    """Renvoie les communes d'une fiche de catalogue.

    Args:
        row: Fiche dont le champ « lieux » est soit un dictionnaire avec « commune », soit un texte
            listant plusieurs communes séparées par « / » ou des parenthèses.

    Returns:
        Liste des noms de communes de la fiche.
    """
    location = row["lieux"]
    if isinstance(location, dict):
        return [location["commune"]]
    return [city.strip() for city in re.split(r"[/()]", location) if city.strip()]


def nearest_candidates(filename: str, candidates: list[dict[str, Any]], city: str | None, *,
                       strict: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Retient la commune compatible la plus proche, sans relâcher les autres critères.

    Args:
        filename: Nom du fichier catalogue ; son nom sans extension désigne la liste de communes géolocalisées.
        candidates: Fiches déjà filtrées sur les autres critères.
        city: Commune de référence ; aucun filtrage géographique si None ou vide.
        strict: Si True, aucune commune voisine n'est recherchée quand la commune demandée n'a pas de candidat.

    Returns:
        Les fiches situées dans la commune retenue, et la description de la recherche géographique
        (commune demandée, commune retenue, élargissement, base de calcul) ou None sans filtrage.

    Raises:
        ValueError: Si aucune commune candidate ne peut être géolocalisée.
    """
    if not city or not candidates:
        return candidates, None
    local = [row for row in candidates if _contains(row_cities(row), city)]
    selected_city = city
    if not local and not strict:
        cities = sorted({name for row in candidates for name in row_cities(row)})
        closest = select_filtered(Path(filename).stem, city, x=len(cities), cities=cities)
        if not closest:
            raise ValueError("Aucune ville candidate géolocalisée.")
        selected_city = closest[0]
        local = [row for row in candidates if _contains(row_cities(row), selected_city)]
    return local, {"requested_city": city, "selected_city": selected_city,
                   "expanded": _normalize(city) != _normalize(selected_city),
                   "basis": "Distance à vol d'oiseau entre communes géolocalisées (Overpass), pas un trajet routier."}


def _common_match(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Vérifie les filtres communs à tous les catalogues : identifiants autorisés et type d'événement."""
    if "ids" in filters and row["id"] not in filters["ids"]:
        return False
    if "event_type" in filters:
        event_type = normalize_event_type(filters["event_type"])
        if event_type not in [normalize_event_type(value) for value in row["types_evenements_adaptes"]]:
            return False
    return True


def _caterer_match(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Vérifie qu'un traiteur respecte les filtres, tous les critères de formule portant sur une même formule."""
    if not _common_match(row, filters):
        return False
    if "city" in filters and not _contains([row["lieux"]["commune"]], filters["city"]):
        return False
    if "province" in filters and not _contains([row["lieux"]["province"]], filters["province"]):
        return False
    for option in filters.get("dietary_options", []):
        if not _contains(row["options_alimentaires"], option):
            return False

    def formula_matches(formula: dict[str, Any]) -> bool:
        """Vérifie qu'une formule respecte le service, le repas complet, l'effectif et les plafonds de prix."""
        if "service_type" in filters and not _contains([formula["type_service"]], filters["service_type"]):
            return False
        if "full_meal" in filters and formula["repas_complet"] != filters["full_meal"]:
            return False
        if "guests" in filters and filters["guests"] > formula["maximum_personnes"]:
            return False
        price = formula["prix_par_personne_ttc"]
        if "max_price_per_person" in filters and price > filters["max_price_per_person"]:
            return False
        if "max_budget" in filters:
            total = price * filters["guests"]
            if total > filters["max_budget"]:
                return False
        return True

    return any(formula_matches(formula) for formula in row["formules"])


def get_caterers(city: str | None = None, province: str | None = None,
                 event_type: str | None = None, guests: int | None = None,
                 max_price_per_person: float | None = None, max_budget: float | None = None,
                 service_type: str | None = None, full_meal: bool | None = None,
                 dietary_options: list[str] | None = None,
                 ids: list[str] | None = None, limit: int | None = 5) -> list[dict] | dict:
    """Recherche les traiteurs dont une même formule respecte tous les critères.

    Le prix TTC académique d'une formule est le prix unitaire multiplié par l'effectif.

    Args:
        city: Commune de référence ; à défaut de résultat sur place, commune compatible la plus proche.
        province: Province d'implantation imposée.
        event_type: Type d'événement adapté.
        guests: Nombre de participants.
        max_price_per_person: Plafond TTC par personne de la formule.
        max_budget: Plafond TTC de la formule multipliée par guests ; nécessite guests.
        service_type: Type de service (cocktail, buffet, service_a_table, food_truck, barbecue).
        full_meal: Exige (True) ou exclut (False) une formule repas complet.
        dietary_options: Options alimentaires toutes requises.
        ids: Identifiants exacts autorisés.
        limit: Nombre maximal de candidats filtrés ; tous si None.

    Returns:
        Fiches complètes des traiteurs retenus, le catalogue intégral si aucun filtre n'est
        exploitable, ou un dictionnaire d'erreur.
    """
    return _search("caterers.json", "traiteurs", locals(), SCHEMA_CATERERS, _caterer_match)


LEVELS = ["absent", "basique", "standard", "bon", "excellent"]
# Conserve les demandes des conversations enregistrées tout en n'exposant que l'échelle commune.
LEVEL_ALIASES = {"null": "absent", "tres nul": "basique", "simple": "basique",
                 "normal": "standard", "bien": "bon", "tres bien": "excellent",
                 "tres bon": "excellent", "exelent": "excellent", "parfait": "excellent"}


def normalize_level(value: str) -> str:
    """Ramène un niveau technique (son, lumière, vidéo) à l'échelle commune.

    Args:
        value: Niveau exprimé librement, par exemple « très bien » ou « standard ».

    Returns:
        Niveau normalisé ; un alias connu est remplacé par son niveau de l'échelle LEVELS.
    """
    value = _normalize(value)
    return LEVEL_ALIASES.get(value, value)


def _level_matches(actual: str | None, requested: str) -> bool:
    """Indique si le niveau d'un kit atteint le niveau demandé ; « absent » exige l'absence."""
    if actual is None:
        return False
    actual, requested = normalize_level(actual), normalize_level(requested)
    if requested == "absent":
        return actual == "absent"
    return actual in LEVELS and requested in LEVELS and LEVELS.index(actual) >= LEVELS.index(requested)


def _provider_match(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Vérifie qu'un prestataire respecte les filtres, toutes les exigences techniques portant sur un même kit."""
    if not _common_match(row, filters):
        return False
    for parameter, field in (("city", "lieux"), ("province", "province")):
        if parameter in filters:
            value = row.get(field)
            pattern = r"(?<!\w)" + re.escape(_normalize(filters[parameter])) + r"(?!\w)"
            if not isinstance(value, str) or not re.search(pattern, _normalize(value)):
                return False

    def kit_matches(kit: dict[str, Any]) -> bool:
        """Vérifie qu'un kit respecte le budget et les niveaux minimaux de son, lumière et vidéo."""
        if "max_budget" in filters and kit["prix_ttc"] > filters["max_budget"]:
            return False
        for parameter, field in (("sound_level", "son"), ("light_level", "light"), ("video_level", "video")):
            if parameter in filters and not _level_matches(kit[field], filters[parameter]):
                return False
        return True

    return any(kit_matches(kit) for kit in row["kits"])


def get_providers(city: str | None = None, province: str | None = None,
                  max_budget: float | None = None,
                  sound_level: str | None = None, light_level: str | None = None,
                  video_level: str | None = None,
                  ids: list[str] | None = None, limit: int | None = 5) -> list[dict] | dict:
    """Recherche les prestataires techniques dont un même kit respecte toutes les exigences.

    Le prix TTC d'un kit est tout compris.

    Args:
        city: Commune de référence ; à défaut de résultat sur place, commune compatible la plus proche.
        province: Province d'implantation ; les fiches sans province ne correspondent pas.
        max_budget: Plafond du kit en EUR TTC tout compris.
        sound_level: Niveau minimal de son (absent, basique, standard, bon, excellent).
        light_level: Niveau minimal de lumière.
        video_level: Niveau minimal de vidéo.
        ids: Identifiants exacts autorisés.
        limit: Nombre maximal de candidats filtrés ; tous si None.

    Returns:
        Fiches complètes des prestataires retenus, le catalogue intégral si aucun filtre n'est
        exploitable, ou un dictionnaire d'erreur.
    """
    return _search("providers.json", "prestataires", locals(), SCHEMA_PROVIDERS, _provider_match)


def _venue_match(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Vérifie qu'une salle respecte les filtres de lieu, d'espace, de capacité, de prix et d'équipements."""
    if not _common_match(row, filters):
        return False
    for parameter, field in (("city", "commune"), ("province", "province")):
        if parameter in filters and not _contains([row["lieux"][field]], filters[parameter]):
            return False
    space = _normalize(filters.get("space_type", "les deux"))
    if "space_type" in filters and _normalize(row["type_espace"]) not in (space, "les deux"):
        return False
    if "guests" in filters and row["capacite"] < filters["guests"]:
        return False
    if "max_budget" in filters:
        period = _normalize(filters.get("rental_period", "journee"))
        price = row["prix"][f"location_{period}_ttc"]
        if price > filters["max_budget"]:
            return False
    if any(not _contains(row["equipements"], equipment) for equipment in filters.get("equipment", [])):
        return False
    return True


def get_venues(city: str | None = None, province: str | None = None,
               event_type: str | None = None, guests: int | None = None,
               max_budget: float | None = None, rental_period: str | None = None,
               space_type: str | None = None, equipment: list[str] | None = None,
               ids: list[str] | None = None, limit: int | None = 5) -> list[dict] | dict:
    """Recherche les salles ; le prix de location académique inclut tous les frais de la salle.

    Args:
        city: Commune de référence ; à défaut de résultat sur place, commune compatible la plus proche.
        province: Province de la salle.
        event_type: Type d'événement adapté.
        guests: Nombre de participants que la capacité doit accueillir.
        max_budget: Plafond EUR TTC de location, sans supplément.
        rental_period: Tarif à utiliser (journee par défaut, ou soiree).
        space_type: Espace requis (interieur, exterieur ou les deux).
        equipment: Équipements obligatoires.
        ids: Identifiants exacts autorisés.
        limit: Nombre maximal de candidats filtrés ; tous si None.

    Returns:
        Fiches complètes des salles retenues, le catalogue intégral si aucun filtre n'est exploitable,
        ou un dictionnaire d'erreur.
    """
    return _search("venues.json", "salles", locals(), SCHEMA_VENUES, _venue_match,
                   modifiers=("rental_period",))


def ask_user(message: str) -> dict:
    """Affiche le brouillon complet et demande sa validation ; n'envoie jamais rien.

    Args:
        message: Contenu complet à présenter à l'utilisateur.

    Returns:
        {"approved": True} si l'utilisateur valide, {"approved": False} s'il refuse, si le message
        est vide ou si la saisie est interrompue.
    """
    try:
        if not isinstance(message, str) or not message.strip():
            LOGGER.warning("Validation refusée : message vide ou invalide")
            return {"approved": False}
        trace.console.print(trace.clean_text(message), markup=False, highlight=False)
        while True:
            answer = trace.console.input("Validez-vous ce contenu ? (oui/non) : ").strip().casefold()
            if answer in ("oui", "o", "yes", "y"):
                return {"approved": True}
            if answer in ("non", "n", "no"):
                return {"approved": False}
            trace.console.print("Réponse invalide. Veuillez saisir oui ou non.")
    except (Exception, KeyboardInterrupt) as error:
        LOGGER.warning("Validation utilisateur interrompue : %s", error)
        return {"approved": False}


DAYS = {day: index for index, day in enumerate(
    ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))}


def _parse_date(value: object) -> date | None:
    """Convertit une date au format YYYY-MM-DD ; renvoie None si le format ou la date est invalide."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def get_next_day(day: str, from_date: str | None = None) -> str | dict:
    """Renvoie le jour de la semaine demandé strictement après la date de référence.

    Args:
        day: Jour de la semaine en anglais (monday à sunday).
        from_date: Date de référence au format YYYY-MM-DD ; aujourd'hui si None.

    Returns:
        Date trouvée au format YYYY-MM-DD, ou un dictionnaire d'erreur si un argument est invalide.
    """
    try:
        if not isinstance(day, str) or day.strip().casefold() not in DAYS:
            return _error("invalid_day", "Jour invalide : utilisez monday à sunday.")
        start = date.today() if from_date is None else _parse_date(from_date)
        if start is None:
            return _error("invalid_date", "Date de référence invalide : format YYYY-MM-DD attendu.")
        delta = (DAYS[day.strip().casefold()] - start.weekday()) % 7 or 7
        return (start + timedelta(days=delta)).isoformat()
    except Exception as error:
        return _error("date_error", f"Calcul de date impossible : {error}")


WEATHER_HORIZON_DAYS = 16  # prévisions Open-Meteo : aujourd'hui inclus


def upcoming_dates(today: str, weekday: str | None = None, weeks: int = 4) -> dict[str, str]:
    """Calcule en Python les prochaines occurrences (le modèle n'a plus à les chercher une par une).

    Sans jour imposé : vendredis et samedis des `weeks` prochaines semaines ; sinon ce jour-là.
    Format compact {"2026-12-04": "fri", …} : le contexte de Planning reste petit.

    Args:
        today: Date de référence au format YYYY-MM-DD.
        weekday: Jour imposé en anglais (monday à sunday) ; vendredi et samedi si absent ou inconnu.
        weeks: Nombre de semaines à couvrir.

    Returns:
        Dictionnaire date ISO -> abréviation anglaise du jour sur trois lettres.
    """
    days = [weekday.strip().casefold()] if isinstance(weekday, str) and weekday.strip().casefold() in DAYS \
        else ["friday", "saturday"]
    dates, reference = {}, today
    for _ in range(weeks):
        week = sorted((get_next_day(day, reference), day) for day in days)
        dates.update((value, day[:3]) for value, day in week)
        reference = max(value for value, _ in week)
    return dates


def weather_available_until(today: str) -> str:
    """Renvoie le dernier jour pour lequel get_meteo peut fournir une prévision.

    Args:
        today: Date du jour au format YYYY-MM-DD.

    Returns:
        Dernier jour de l'horizon de prévision, au format YYYY-MM-DD.
    """
    return (date.fromisoformat(today) + timedelta(days=WEATHER_HORIZON_DAYS - 1)).isoformat()


WEATHER_FIELDS = {
    "temperature_min": "temperature_2m_min",
    "temperature_max": "temperature_2m_max",
    "precipitation_mm": "precipitation_sum",
    "rain_probability": "precipitation_probability_max",
    "wind_max_kmh": "wind_speed_10m_max",
    "weather_code": "weather_code",
}


def get_meteo(day: str, city: str) -> dict:
    """Récupère et vérifie toutes les valeurs journalières d'Open-Meteo pour une date (jusqu'à 16 jours).

    Args:
        day: Date au format YYYY-MM-DD, entre aujourd'hui et la fin de l'horizon de prévision.
        city: Ville de l'événement, géocodée par Open-Meteo.

    Returns:
        Prévision (ville, pays, date, températures, précipitations, vent, code météo, source),
        ou un dictionnaire d'erreur si la date, la ville ou la réponse de l'API est invalide.
    """
    try:
        event_date = _parse_date(day)
        if event_date is None:
            return _error("invalid_date", "Date invalide : format YYYY-MM-DD attendu.")
        if not isinstance(city, str) or not city.strip():
            return _error("invalid_city", "La ville doit être une chaîne non vide.")
        days_ahead = (event_date - date.today()).days
        if not 0 <= days_ahead < WEATHER_HORIZON_DAYS:
            return _error("forecast_unavailable", "Prévisions indisponibles : date passée ou au-delà des 16 jours (aujourd'hui inclus).")
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city.strip(), "count": 1, "language": "fr"}, timeout=10,
        )
        geo.raise_for_status()
        geodata = geo.json()
        if not isinstance(geodata, dict):
            return _error("invalid_api_response", "Réponse de géocodage invalide.")
        if geodata.get("error"):
            return _error("api_error", f"Erreur Open-Meteo : {geodata.get('reason', 'géocodage impossible')}")
        locations = geodata.get("results", [])
        if not isinstance(locations, list):
            return _error("invalid_api_response", "Liste de villes invalide.")
        if not locations:
            return _error("unknown_city", f"Ville introuvable : {city}")
        location = locations[0]
        if not isinstance(location, dict) or not isinstance(location.get("name"), str):
            return _error("invalid_api_response", "Ville retournée invalide.")
        for coordinate, maximum in (("latitude", 90), ("longitude", 180)):
            value = location.get(coordinate)
            if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > maximum:
                return _error("invalid_api_response", "Coordonnées retournées invalides.")
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"], "longitude": location["longitude"],
                "daily": ",".join(WEATHER_FIELDS.values()), "timezone": "auto",
                "start_date": day, "end_date": day,
                "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
            }, timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return _error("invalid_api_response", "Réponse météo invalide.")
        if data.get("error"):
            return _error("api_error", f"Erreur Open-Meteo : {data.get('reason', 'prévisions indisponibles')}")
        daily = data.get("daily")
        if not isinstance(daily, dict) or not isinstance(daily.get("time"), list) or day not in daily["time"]:
            return _error("forecast_unavailable", "Prévisions indisponibles pour cette date.")
        index = daily["time"].index(day)
        result = {"city": location["name"], "country": location.get("country"), "date": day}
        for output, field in WEATHER_FIELDS.items():
            values = daily.get(field)
            if not isinstance(values, list) or len(values) <= index:
                return _error("forecast_unavailable", f"Prévision manquante : {field}.")
            value = values[index]
            if type(value) not in (int, float) or not math.isfinite(value):
                return _error("forecast_unavailable", f"Prévision indisponible : {field}.")
            result[output] = value
        result["source"] = "Open-Meteo"
        return result
    except requests.RequestException as error:
        return _error("api_error", f"Erreur API Open-Meteo : {error}")
    except Exception as error:
        return _error("invalid_api_response", f"Impossible de traiter la réponse Open-Meteo : {error}")


def _optional(kind: str, description: str, **constraints: Any) -> dict[str, Any]:
    """Construit la propriété de schéma d'un paramètre facultatif, qui accepte aussi null (y compris dans enum)."""
    if "enum" in constraints:
        constraints["enum"] = [*constraints["enum"], None]
    return {"type": [kind, "null"], "description": description, **constraints}


_CITY = _optional("string", "Commune de référence : sur place, puis commune compatible la plus proche à vol d'oiseau. Pour les services, utiliser la commune réelle de la salle retenue.")
_EVENT = _optional("string", "Type d'événement adapté, par exemple mariage, concert ou reception_entreprise.")
_GUESTS = _optional("integer", "Nombre de participants.", minimum=1)
_IDS = _optional("array", "Identifiants exacts autorisés ; conserver les zéros initiaux.", items={"type": "string"})
_LIMIT = _optional("integer", "Maximum de candidats filtrés (5 par défaut, null = tous). Jamais appliqué au repli.", minimum=1)
_FALLBACK = " Fiches originales complètes. Sans filtre exploitable ou filtre invalide : catalogue intégral. Aucun résultat compatible : liste vide ; géolocalisation indisponible : erreur explicite."

SCHEMA_CATERERS = tool_schema("get_caterers", "Recherche les traiteurs ; tous les critères de formule doivent correspondre à une même formule." + _FALLBACK, {
    "city": _CITY,
    "province": _optional("string", "Province d'implantation, seulement si explicitement imposée."),
    "event_type": _EVENT, "guests": _GUESTS,
    "max_price_per_person": _optional("number", "Plafond TTC par personne pour la formule seule.", minimum=0),
    "max_budget": _optional("number", "Plafond TTC formule × guests, sans supplément logistique. Nécessite guests.", minimum=0),
    "service_type": _optional("string", "Type de service.", enum=["cocktail", "buffet", "service_a_table", "food_truck", "barbecue"]),
    "full_meal": _optional("boolean", "Exiger (true) ou exclure (false) une formule repas complet."),
    "dietary_options": _optional("array", "Toutes les options requises : vegan, vegetarien, sans_gluten, sans_lactose, halal, casher, etc.", items={"type": "string"}),
    "ids": _IDS, "limit": _LIMIT,
}, requis=[])

SCHEMA_PROVIDERS = tool_schema("get_providers", "Recherche des prestataires techniques ; tous les critères doivent correspondre à un même kit." + _FALLBACK, {
    "city": _CITY,
    "province": _optional("string", "Province d'implantation ; les fiches sans province ne correspondent pas."),
    "max_budget": _optional("number", "Plafond du kit en EUR TTC tout compris.", minimum=0),
    **{name: _optional("string", "Niveau minimum : absent, basique, standard, bon, excellent. Absent exige l'absence ; null JSON = pas de filtre.", enum=LEVELS)
       for name in ("sound_level", "light_level", "video_level")},
    "ids": _IDS, "limit": _LIMIT,
}, requis=[])

SCHEMA_VENUES = tool_schema("get_venues", "Recherche les salles fictives par capacité, prix et espace, sans exclusivité fournisseur." + _FALLBACK, {
    "city": _CITY, "province": _optional("string", "Province de la salle."),
    "event_type": _EVENT, "guests": _GUESTS,
    "max_budget": _optional("number", "Plafond EUR TTC de location, sans supplément.", minimum=0),
    "rental_period": _optional("string", "Tarif à utiliser ; journee par défaut.", enum=["journee", "soiree"]),
    "equipment": _optional("array", "Équipements obligatoires seulement : bar, piste_de_danse, sonorisation_incluse, eclairage_festif_inclus, videoprojecteur.", items={"type": "string"}),
    "space_type": _optional("string", "Espace requis. Les lieux mixtes acceptent intérieur ou extérieur.", enum=["interieur", "exterieur", "les deux"]),
    "ids": _IDS, "limit": _LIMIT,
}, requis=[])

SCHEMA_ASK_USER = tool_schema("ask_user", "Affiche le contenu complet à valider et demande oui/non. Ne réalise aucune action externe.", {
    "message": {"type": "string", "description": "Contenu complet à présenter à l'utilisateur pour validation."},
})

SCHEMA_NEXT_DAY = tool_schema("get_next_day", "Prochaine occurrence du jour strictement après la date de référence, calculée localement.", {
    "day": {"type": "string", "enum": list(DAYS), "description": "Jour de la semaine en anglais."},
    "from_date": _optional("string", "Date de référence YYYY-MM-DD ; aujourd'hui si omise ou null."),
}, requis=["day"])

SCHEMA_METEO = tool_schema("get_meteo", "Prévisions Open-Meteo pour aujourd'hui ou une date future dans les 16 jours, sous réserve de disponibilité réelle.", {
    "day": {"type": "string", "description": "Date au format YYYY-MM-DD."},
    "city": {"type": "string", "description": "Ville de l'événement."},
})
