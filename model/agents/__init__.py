"""Paquet des agents spécialisés : prompts, outils, recherches et fabriques d'agents.

create_all_agents crée en une fois les quatre agents spécialisés de l'événement.
"""

from ..agent import Agent
from .agents import create_budgetary_agent, create_writer_agent, create_planning_agent, create_decision_making_agent


def create_all_agents() -> list[Agent]:
    """Crée les quatre agents spécialisés : budgétaire, rédacteur, planning et décisionnel (dans cet ordre)."""
    budgetary_agent = create_budgetary_agent()
    writer_agent = create_writer_agent()
    planning_Agent = create_planning_agent()
    decision_making_agent = create_decision_making_agent()

    return [budgetary_agent, writer_agent, planning_Agent, decision_making_agent]