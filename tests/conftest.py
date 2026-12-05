"""Fixtures communes à toute la suite de tests, appliquées automatiquement (autouse).

Remplace le classement Overpass des villes par un classement synthétique, aligne la configuration
des agents sur celle de l'orchestrateur et bloque tout appel réseau.
"""
import socket
from collections.abc import Iterable
from typing import Any, NoReturn

import pytest
import requests


@pytest.fixture(autouse=True)
def simulated_city_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Classement synthétique pour les scénarios métier ; Overpass est testé séparément."""
    from model.agents import tools

    def rank(file_name: str, citie: str, x: int = 5, *, cities: Iterable[str] | None = None) -> list[str]:
        """Classe Dinant en tête puis les autres villes par ordre alphabétique ; refuse les fictives."""
        if citie.startswith("Ville "):
            raise ValueError("Ville de départ introuvable dans Overpass.")
        return sorted(cities, key=lambda city: (city != "Dinant", city))[:x]

    monkeypatch.setattr(tools, "select_filtered", rank)


@pytest.fixture(autouse=True)
def agents_follow_orchestrator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rend les tests indépendants du .env local : les agents reprennent la configuration de l'orchestrateur.

    Un test peut toujours définir explicitement un second modèle pour les agents.
    """
    from model import llm

    for name in ("BASE_URL_AGENTS", "API_KEY_AGENTS", "MODELE_AGENTS"):
        monkeypatch.setattr(llm, name, "")
    for name in ("PRIX_ENTREE_AGENTS", "PRIX_SORTIE_AGENTS"):
        monkeypatch.setattr(llm, name, None)
    monkeypatch.setattr(llm, "_clients", {})


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fait échouer immédiatement tout test qui tenterait un appel réseau."""

    def blocked(*args: Any, **kwargs: Any) -> NoReturn:
        """Fait échouer le test en cours dès qu'une connexion réseau est tentée."""
        pytest.fail("Les tests ne doivent effectuer aucun appel réseau.")

    monkeypatch.setattr(requests.sessions.Session, "request", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
