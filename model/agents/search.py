"""Recherches compactes destinées aux agents ; les recherches publiques de tools gardent leur contrat brut.

Fournit la normalisation des arguments des agents, les contraintes objectives (horaires, fin de musique),
la projection des fiches et search_candidates, qui renvoie des diagnostics explicites sans repli complet.
"""

from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal
import math
import re
from typing import Any

from . import tools
from ..finance import fits_budget


CATALOGS = {
    "venue": ("venues.json", "salles", tools.SCHEMA_VENUES, tools._venue_match),
    "catering": ("caterers.json", "traiteurs", tools.SCHEMA_CATERERS, tools._caterer_match),
    "provider": ("providers.json", "prestataires", tools.SCHEMA_PROVIDERS, tools._provider_match),
}


def normalize_arguments(values: Any, properties: dict[str, Any]) -> Any:
    """Applique les conversions non ambiguës aux arguments des agents ; les outils publics restent inchangés.

    Convertit notamment les nombres écrits en texte, les booléens « oui »/« non », un identifiant seul
    en liste, les niveaux techniques et la casse des valeurs énumérées.

    Args:
        values: Arguments fournis par l'agent ; renvoyés tels quels s'ils ne forment pas un dictionnaire.
        properties: Propriétés du schéma de l'outil (type, enum) qui guident les conversions.

    Returns:
        Copie des arguments convertis, ou values inchangé s'il ne s'agit pas d'un dictionnaire.
    """
    if not isinstance(values, dict):
        return values
    normalized = deepcopy(values)
    for key, value in normalized.items():
        if key in ("sound_level", "light_level", "video_level") and isinstance(value, str):
            value = tools.normalize_level(value)
        spec = properties.get(key, {})
        kind = spec.get("type")
        kind = kind[0] if isinstance(kind, list) else kind
        if kind in ("integer", "number"):
            if isinstance(value, str) and re.fullmatch(r"\d+(?:[.,]\d+)?", value.strip()):
                number = Decimal(value.strip().replace(",", "."))
                if kind == "number":
                    value = float(number)
                elif number == number.to_integral_value():
                    value = int(number)
            elif kind == "integer" and type(value) is float and math.isfinite(value) and value.is_integer():
                value = int(value)
        elif kind == "boolean" and isinstance(value, str):
            value = {"true": True, "false": False, "oui": True, "non": False}.get(value.strip().casefold(), value)
        elif kind == "array" and key == "ids" and isinstance(value, str) and value.strip():
            value = [value.strip()]
        if isinstance(value, str) and "enum" in spec:
            value = next((option for option in spec["enum"] if isinstance(option, str)
                          and tools._normalize(option) == tools._normalize(value)), value)
        normalized[key] = value
    return normalized


def event_type_error(event_type: object, request: str) -> str | None:
    """Détecte un type d'événement incohérent avec la demande (soirée musicale prise pour un concert).

    Args:
        event_type: Type d'événement choisi par l'agent ; ignoré s'il n'est pas un texte.
        request: Demande de l'utilisateur.

    Returns:
        Message d'erreur à renvoyer à l'agent, ou None si le type est acceptable.
    """
    if not isinstance(event_type, str):
        return None
    category, wording = tools._normalize(event_type), tools._normalize(request)
    if category in ("soiree musicale", "soiree electronique"):
        return "Soirée musicale : précisez music_required et rental_period=soiree, sans inventer un type du catalogue."
    musical_party = re.search(r"\bsoiree\b.*\b(musicale|electronique|dj|musique)\b", wording)
    concert = re.search(r"\bconcert\b", wording) and not re.search(r"\b(?:pas|sans) (?:un |de )?concert\b", wording)
    if category == "concert" and musical_party and not concert:
        return "Une soirée musicale ou avec DJ n'est pas un concert demandé : retirez event_type=concert."
    return None


def load_catalogs() -> dict[str, list[dict[str, Any]] | dict[str, str]]:
    """Lit les trois catalogues (venue, catering, provider) ; un catalogue illisible donne un dictionnaire d'erreur."""
    return {category: tools._read_catalog(filename, key)
            for category, (filename, key, _, _) in CATALOGS.items()}


def check_schedule(planning: object) -> tuple[datetime, datetime]:
    """Vérifie le planning de l'événement et renvoie ses horaires de début et de fin.

    Args:
        planning: Dictionnaire contenant uniquement start et end au format YYYY-MM-DDTHH:MM.

    Returns:
        Début et fin de l'événement, en heure locale.

    Raises:
        ValueError: Si le format est invalide ou si la fin n'est pas postérieure au début.
    """
    if not isinstance(planning, dict) or set(planning) != {"start", "end"}:
        raise ValueError("Planning attendu : start et end uniquement.")
    # Horaires locaux explicites : ne pas mélanger dates seules et fuseaux implicites.
    for value in planning.values():
        if not isinstance(value, str) or len(value) != 16 or value[10] != "T":
            raise ValueError("Utilisez YYYY-MM-DDTHH:MM, heure locale de l'événement.")
    start, end = (datetime.fromisoformat(planning[key]) for key in ("start", "end"))
    if start >= end:
        raise ValueError("La fin doit être strictement postérieure au début.")
    return start, end


def compatible(category: str, row: dict[str, Any], context: dict[str, Any]) -> bool:
    """Vérifie les contraintes objectives qui ne figurent pas dans les filtres publics.

    Pour une salle, l'heure de fin de musique doit couvrir la fin de l'événement ou de la musique.

    Args:
        category: Catégorie de la fiche (venue, catering ou provider).
        row: Fiche du catalogue.
        context: Contexte de l'événement (planning, music_end, music_required).

    Returns:
        True si la fiche respecte ces contraintes.
    """
    planning = context.get("planning")
    if category == "venue" and planning:
        start, end = check_schedule(planning)
        # En l'absence de fin de musique distincte, la soirée musicale finit avec l'événement.
        music_end = context.get("music_end")
        if music_end:
            end = datetime.fromisoformat(music_end)
            if not start <= end <= datetime.fromisoformat(planning["end"]):
                return False
        if context.get("music_required", True):
            deadline = datetime.combine(start.date(), datetime.strptime(
                row["heure_fin_musique"], "%H:%M").time())
            if deadline <= start:
                deadline += timedelta(days=1)
            if end > deadline:
                return False
    return True


def project(category: str, row: dict[str, Any]) -> dict[str, Any]:
    """Réduit une fiche aux prix, offres, critères qualitatifs et contraintes, sans le superflu.

    Args:
        category: Catégorie de la fiche (venue, catering ou provider).
        row: Fiche du catalogue.

    Returns:
        Copie de la fiche limitée aux champs utiles à la catégorie.
    """
    fields = {
        "venue": ("id", "nom", "lieux", "type_espace", "capacite", "prix",
                  "types_evenements_adaptes", "equipements", "heure_fin_musique"),
        "catering": ("id", "nom", "lieux", "types_evenements_adaptes", "formules", "options_alimentaires"),
        "provider": ("id", "nom", "lieux", "province", "kits"),
    }
    result = {key: deepcopy(row[key]) for key in fields[category] if key in row}
    return result


def search_candidates(category: str, filters: dict[str, Any] | None = None, *,
                      catalogs: dict[str, list[dict[str, Any]] | dict[str, str]] | None = None,
                      context: dict[str, Any] | None = None,
                      accept: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
    """Recherche les candidats compatibles, sans repli complet, avec un diagnostic explicite.

    Seules les offres (formules, kits) compatibles sont conservées ; les services sont centrés sur la
    commune de la salle retenue et au plus 10 candidats sont affichés.

    Args:
        category: Catégorie recherchée (venue, catering ou provider).
        filters: Filtres fournis par l'agent, normalisés puis validés selon le schéma public.
        catalogs: Catalogues déjà chargés ; lus depuis le disque si None.
        context: Contexte de l'événement (salle retenue, demande, planning, portée géographique…).
        accept: Prédicat supplémentaire qu'une fiche doit respecter.

    Returns:
        Résultat avec status (matched, no_match, invalid_filters ou error), les candidats affichés et,
        selon le cas, le total, les filtres retenus, la recherche géographique et le message d'erreur.
    """
    filename, key, schema, matches = CATALOGS[category]
    rows = catalogs[category] if catalogs is not None else tools._read_catalog(filename, key)
    if isinstance(rows, dict):
        return {"status": "error", **rows, "candidates": []}
    try:
        filters = normalize_arguments(filters, schema["function"]["parameters"]["properties"])
        cleaned, problem = tools._validate_filters(filters, schema)
        if problem:
            return {"status": "invalid_filters", "error": problem, "candidates": []}
        venue = (context or {}).get("venue")
        if category in ("catering", "provider") and venue:
            cleaned["city"] = venue["lieux"]["commune"]
        matching_filters = {key: value for key, value in cleaned.items() if key != "city"}
        problem = event_type_error(cleaned.get("event_type"), (context or {}).get("request", ""))
        if problem:
            return {"status": "invalid_filters", "error": problem, "candidates": []}
        partial_budget = category == "catering" and "max_budget" in cleaned and "guests" not in cleaned
        if partial_budget:
            matching_filters.pop("max_budget", None)  # Prix total inconnu : sélection provisoire, plafond conservé.
        # Une liste d'identifiants imposée vide signifie un conflit, pas l'absence de filtre.
        if filters is not None and filters.get("ids") == []:
            return {"status": "no_match", "error": "Aucun identifiant autorisé.", "candidates": []}
        candidates = []
        for row in rows:
            if not matches(row, matching_filters) or not compatible(category, row, context or {}):
                continue
            if accept is not None and not accept(row):
                continue
            if category == "venue" and not fits_budget(category, row, None, cleaned):
                continue
            candidate = row
            offers_key = {"catering": "formules", "provider": "kits"}.get(category)
            if offers_key:
                candidate = dict(row)
                candidate[offers_key] = [offer for offer in row[offers_key]
                                        if matches({**row, offers_key: [offer]}, matching_filters)
                                        and fits_budget(category, row, offer, matching_filters)]
                if not candidate[offers_key]:
                    continue
            candidates.append(project(category, candidate))
        location = None
        if not (context or {}).get("skip_proximity") or (context or {}).get("location_scope") == "city":
            candidates, location = tools.nearest_candidates(
                filename, candidates, cleaned.get("city"),
                strict=category == "venue" and (context or {}).get("location_scope") == "city")
        # Sous-ensemble explicite : le modèle peut préciser ses critères pour explorer davantage.
        limit = min(cleaned.get("limit") or 5, 10)
        return {"status": "matched" if candidates else "no_match",
                "total": len(candidates), "shown": min(limit, len(candidates)),
                "filters": cleaned,
                **({"budget_note": "Effectif manquant : respect du plafond à vérifier avant validation du coût total."} if partial_budget else {}),
                **({"location_search": location} if location else {}),
                "candidates": candidates[:limit], "availability": "non vérifiée",
                **({"truncated": len(candidates) > limit, "order": "commune compatible la plus proche, sans classement qualitatif"} if candidates else {}),
                **({"error": "Aucune offre ne respecte toutes les contraintes."} if not candidates else {})}
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        return {"status": "error", "error": f"Recherche impossible : {error}", "candidates": []}


def compact_tool(category: str) -> tuple[Callable[..., dict[str, Any]], dict[str, Any]]:
    """Construit l'outil de recherche autonome des spécialistes ; l'orchestrateur ajoute ses contraintes verrouillées.

    Args:
        category: Catégorie recherchée (venue, catering ou provider).

    Returns:
        La fonction de recherche et son schéma d'outil, dont la description annonce le format compact.
    """
    def search(**filters: Any) -> dict[str, Any]:
        """Lance search_candidates pour la catégorie de l'outil avec les filtres de l'agent."""
        return search_candidates(category, filters)

    schema = deepcopy(CATALOGS[category][2])
    schema["function"]["description"] = (
        "Recherche compacte avec statut matched/no_match/invalid_filters/error. "
        "Commune compatible la plus proche à vol d'oiseau ; services centrés sur la salle retenue. "
        "Aucun repli intégral. Offres compatibles seulement ; disponibilité non vérifiée.")
    schema["function"]["parameters"]["properties"]["limit"]["description"] = "Candidats affichés, entre 1 et 10."
    return search, schema
