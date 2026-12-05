"""Fabriques des agents spécialisés de l'événement, chacun avec son prompt et ses outils.

Crée les agents budgétaire, rédacteur, planning et décisionnel utilisés par l'orchestrateur.
"""

from ..agent import Agent

from .prompt import PROMPT_BUDGETARY, PROMPT_WRITER, PROMPT_PLANNING, PROMPT_DECISION_MAKING

from .tools import get_meteo, ask_user, get_next_day
from .tools import SCHEMA_METEO, SCHEMA_ASK_USER, SCHEMA_NEXT_DAY
from .search import compact_tool


def create_budgetary_agent() -> Agent:
    """Crée l'agent budgétaire, qui répartit le budget total entre les catégories demandées."""
    return Agent(
        name = "budgetary agent",
        instructions = PROMPT_BUDGETARY
    )


def create_writer_agent() -> Agent:
    """Crée l'agent rédacteur, qui rédige les emails et les fait valider par l'utilisateur (ask_user)."""
    return Agent(
        name = "writer agent",
        instructions= PROMPT_WRITER,
        tools = [(ask_user, SCHEMA_ASK_USER)]
    )


def create_planning_agent() -> Agent:
    """Crée l'agent de planning, qui choisit la date à l'aide du calcul de jours et de la météo."""
    return Agent(
        name = "planning agent",
        instructions = PROMPT_PLANNING,
        tools= [(get_meteo, SCHEMA_METEO), (get_next_day, SCHEMA_NEXT_DAY)],
        # Un éventuel calcul de date puis une consultation météo suffisent : au-delà, réponse exigée.
        max_tool_rounds = 2,
    )


def create_decision_making_agent() -> Agent:
    """Crée l'agent décisionnel, qui choisit salle, traiteur et prestataire avec les recherches compactes."""
    return Agent(
        name = "decision making agent",
        instructions = PROMPT_DECISION_MAKING,
        tools=[compact_tool(category) for category in ("catering", "provider", "venue")]
    )
