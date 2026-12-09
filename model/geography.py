"""Permet de classer les villes candidates par distance à vol d'oiseau, grâce aux coordonnées d'Overpass.

Repris de WIP/fonction.py : select_filtered renvoie les villes les plus proches d'une commune,
overpass_endpoint et masked_url préparent l'URL interrogée et sa version affichable dans les traces.
"""

import os
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from math import radians, sin, cos, asin, sqrt, isfinite
from urllib.parse import urlsplit, urlunsplit

import requests
from dotenv import load_dotenv

from data.cities.caterers import CITIES as CATERER_CITIES
from data.cities.providers import CITIES as PROVIDER_CITIES
from data.cities.venues import CITIES as VENUE_CITIES

# Même fichier que model/llm.py, quel que soit le dossier de lancement.
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)  # le .env prime sur le terminal


CITIES = {
    "caterers": CATERER_CITIES,
    "providers": PROVIDER_CITIES,
    "venues": VENUE_CITIES
}


def _city_key(value: str) -> str:
    """Normalise un nom de ville pour la comparaison : minuscules, sans accents ni tirets."""
    return " ".join("".join(char for char in unicodedata.normalize("NFKD", value.casefold())
                            if not unicodedata.combining(char)).replace("-", " ").split())


def distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcule la distance à vol d'oiseau en kilomètres (formule de haversine).

    Args:
        lat1: Latitude du premier point, en degrés.
        lon1: Longitude du premier point, en degrés.
        lat2: Latitude du second point, en degrés.
        lon2: Longitude du second point, en degrés.

    Returns:
        Distance en kilomètres.
    """
    lat1, lon1, lat2, lon2 = map(
        radians, [lat1, lon1, lat2, lon2]
    )

    a = (
        sin((lat2 - lat1) / 2) ** 2
        + cos(lat1) * cos(lat2)
        * sin((lon2 - lon1) / 2) ** 2
    )

    return 6371 * 2 * asin(sqrt(min(1, a)))


def select_filtered(file_name: str, citie: str, x: int = 5, *, cities: list[str] | None = None) -> list[str]:
    """Renvoie les villes candidates les plus proches (WIP/fonction.py adapté aux candidats compatibles).

    Args:
        file_name: Catalogue de villes à utiliser : « caterers », « providers » ou « venues ».
        citie: Commune de départ.
        x: Nombre maximal de villes renvoyées.
        cities: Villes candidates ; celles du catalogue file_name si None.

    Returns:
        Au plus x villes, de la plus proche à la plus éloignée.

    Raises:
        ValueError: Si OVERPASS_URL manque ou si les villes ne sont pas géolocalisées.
        RuntimeError: Si Overpass est injoignable ou renvoie une réponse invalide.
    """
    cities = CITIES[file_name] if cities is None else cities
    citie = citie.strip()
    if x <= 0 or not citie or not cities:
        return []
    citie = next((name for names in CITIES.values() for name in names
                  if _city_key(name) == _city_key(citie)), citie)
    endpoint = os.getenv("OVERPASS_URL", "").strip()
    if not endpoint:
        raise ValueError("OVERPASS_URL est absent du fichier .env.")
    return list(_rank_cities(citie, tuple(sorted(set(cities))), endpoint,
                            os.getenv("OVERPASS_KEY", "")))[:x]


def overpass_endpoint(configured: str) -> str:
    """Renvoie l'URL réellement interrogée à partir de OVERPASS_URL.

    - URL de base (« https://overpass-api.de/api ») : /interpreter est ajouté ;
    - URL complète (« …/api/interpreter », avec ou sans « / » final) : gardée telle quelle ;
    - URL MCP d'un fournisseur (« https://api.overpass.ch/v1/<clé>/mcp ») : ce serveur pour
      assistants IA ne comprend pas l'Overpass QL ; l'interpréteur est au même niveau
      (« …/v1/<clé>/interpreter »). Ajouter /interpreter après /mcp donnait une erreur 404.
    La requête (?…) éventuelle est conservée.

    Args:
        configured: Valeur de OVERPASS_URL.

    Returns:
        URL de l'interpréteur Overpass.
    """
    url = urlsplit(configured.strip())
    path = url.path.rstrip("/")
    if path.endswith("/mcp"):
        path = path[:-len("/mcp")]
    if not path.endswith("/interpreter"):
        path += "/interpreter"
    return urlunsplit(url._replace(path=path))


# Segment de chemin qui ressemble à une clé : long et alphanumérique (avec un chiffre dès 16 caractères).
_SECRET_SEGMENT = re.compile(r"^(?:(?=.*\d)[A-Za-z0-9_\-]{16,}|[A-Za-z0-9_\-]{24,})$")


def masked_url(url: str) -> str:
    """Rend une URL lisible dans les journaux : identifiants, segments type clé et requête masqués.

    Args:
        url: URL à masquer.

    Returns:
        URL sans secret, affichable dans les traces.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    path = "/".join("***" if _SECRET_SEGMENT.match(segment) else segment for segment in parts.path.split("/"))
    return urlunsplit((parts.scheme, host, path, "***" if parts.query else "", ""))


def _trace_endpoint(configured: str, endpoint: str) -> None:
    """Trace l'URL Overpass effective (masquée), en signalant une URL MCP corrigée."""
    from model import trace  # import local : la géographie reste utilisable sans l'affichage Rich

    note = (" (URL MCP de OVERPASS_URL remplacée par l'interpréteur Overpass ; corrigez le .env)"
            if urlsplit(configured.strip()).path.rstrip("/").endswith("/mcp") else "")
    trace.tracer("Overpass", "INFO", f"URL effective : {masked_url(endpoint)}{note}")


@lru_cache(maxsize=128)
def _rank_cities(citie: str, cities: tuple[str, ...], endpoint: str, api_key: str) -> tuple[str, ...]:
    """Interroge Overpass et classe les villes candidates de la plus proche à la plus éloignée de citie.

    Le résultat est mis en cache : les arguments sont hachables (tuple trié des villes).
    """
    # requests n'ajoute pas /interpreter à l'URL de base du serveur.
    configured, endpoint = endpoint, overpass_endpoint(endpoint)
    _trace_endpoint(configured, endpoint)

    names = set((*cities, citie))

    pattern = "^(" + "|".join(map(re.escape, names)) + ")$"
    pattern = json.dumps(pattern, ensure_ascii=False)

    query = f"""
    [out:json][timeout:30];

    area["ISO3166-1"="BE"]["admin_level"="2"]->.belgium;

    (
        node["place"~"^(city|town|village|hamlet|suburb)$"]
            ["name"~{pattern},i](area.belgium);

        node["place"~"^(city|town|village|hamlet|suburb)$"]
            ["name:fr"~{pattern},i](area.belgium);

        node["place"~"^(city|town|village|hamlet|suburb)$"]
            ["name:nl"~{pattern},i](area.belgium);
    );

    out;
    """

    headers = {}

    if api_key:
        headers["X-API-Key"] = api_key

    try:
        response = requests.post(
            endpoint,
            headers=headers,
            data={"data": query},
            timeout=45
        )

        response.raise_for_status()
        data = response.json()

    except requests.HTTPError as error:
        raise RuntimeError(
            f"Overpass a renvoyé une erreur HTTP {error.response.status_code}."
        ) from None
    except requests.RequestException as error:
        # L'URL peut contenir une clé : ne pas l'inclure dans le message.
        raise RuntimeError(
            f"Impossible de joindre Overpass ({type(error).__name__})."
        ) from None
    except ValueError:
        raise RuntimeError("La réponse Overpass n'est pas un JSON valide.") from None

    if not isinstance(data, dict) or not isinstance(data.get("elements", []), list):
        raise RuntimeError("Réponse Overpass invalide.")
    if data.get("remark"):
        raise RuntimeError("Overpass signale une requête incomplète ou en erreur.")

    coordinates = {}

    for element in data.get("elements", []):
        if not isinstance(element, dict):
            raise RuntimeError("Élément Overpass invalide.")
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            raise RuntimeError("Noms de lieu Overpass invalides.")
        if not all(type(element.get(key)) in (int, float) and isfinite(element[key])
                   and abs(element[key]) <= maximum for key, maximum in (("lat", 90), ("lon", 180))):
            continue

        for key in ["name", "name:fr", "name:nl"]:

            name = tags.get(key)

            if isinstance(name, str) and name:
                coordinates.setdefault(
                    _city_key(name),
                    (element["lat"], element["lon"])
                )

    origin = coordinates.get(_city_key(citie))

    if origin is None:
        raise ValueError(f"Ville de départ introuvable dans Overpass : {citie!r}.")

    distances = {}

    for city in cities:

        position = coordinates.get(_city_key(city))

        if position is not None:
            distances[city] = distance(*origin, *position)

    if not distances:
        raise ValueError("Aucune ville candidate géolocalisée par Overpass.")
    return tuple(sorted(distances, key=distances.get))

