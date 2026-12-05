"""Permet d'afficher dans le terminal, avec Rich, les traces produites par les agents.

Chaque ligne a la forme « NOM DE L'AGENT [ACTION] texte » : un agent garde toujours la même couleur,
chaque type d'action a sa propre couleur. Un écouteur externe (define_listenner) peut recevoir chaque
trace pour construire une interface (Streamlit). Fournit aussi le nettoyage des textes affichés.
"""

# Imports
import json
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()
# Caractères de contrôle C0/C1 sauf tabulation et fins de ligne (\n, \r\n) : ESC ou un \r
# isolé permettraient de masquer ou réécrire du texte dans le terminal (brouillon validé
# partiellement invisible).
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]|\r(?!\n)")
_listenner = None
_colors_agents = {}

# Constantes
COLORS_TYPES = {
    "ASK": "bold white",
    "THINK": "yellow",
    "ACTION": "cyan",
    "OBSERV": "green",
    "RESPONSE": "bold magenta",
    "LLM": "dim",
    "HUMAN": "bold red",
    "INFO": "blue",
}

AGENTS_PALETTE = ["bright_blue", "bright_magenta", "orange1", "bright_cyan",
                  "bright_green", "deep_pink2", "gold1", "medium_purple1"]


def define_listenner(fonction: Callable[[dict[str, Any]], Any] | None) -> None:
    """Enregistre la fonction appelée avec chaque trace émise (None pour la retirer).

    Args:
        fonction: Écouteur qui reçoit un dictionnaire (heure, agent, type, texte et détails).
    """
    global _listenner
    _listenner = fonction


def agent_color(agent: str) -> str:
    """Renvoie la couleur de l'agent, attribuée dans la palette lors de sa première trace.

    Args:
        agent: Nom de l'agent.

    Returns:
        Nom de couleur Rich, toujours le même pour un agent donné.
    """
    if agent not in _colors_agents:
        index = len(_colors_agents) % len(AGENTS_PALETTE)
        _colors_agents[agent] = AGENTS_PALETTE[index]

    return _colors_agents[agent]


def clean_text(text: Any, max_length: int | None = None) -> str:
    """Rend un texte affichable et persistable : sans caractère de contrôle, éventuellement borné.

    Args:
        text: Valeur à nettoyer, convertie en texte.
        max_length: Longueur maximale ; au-delà, le texte est coupé et terminé par « ... ».

    Returns:
        Texte nettoyé.
    """
    text = _CONTROL.sub("", str(text))
    if max_length is not None and len(text) > max_length:
        return text[:max_length].rstrip() + "..."
    return text


def reduce_text(text: str, max_length: int = 400) -> str:
    """Nettoie un texte, retire ses espaces de bord et le coupe s'il est trop long.

    Args:
        text: Texte à réduire.
        max_length: Longueur maximale avant coupure (suivie de « ... »).

    Returns:
        Texte nettoyé et éventuellement raccourci.
    """
    text = clean_text(text).strip()
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text


def tracer(agent: str, type_evenement: str, text: Any, **details: Any) -> None:
    """Affiche une trace colorée dans le terminal et la transmet à l'écouteur éventuel.

    Args:
        agent: Nom de l'agent qui émet la trace.
        type_evenement: Type d'événement (THINK, ACTION, OBSERV, RESPONSE, LLM, INFO...).
        text: Contenu de la trace ; les observations sont raccourcies à l'affichage seulement.
        **details: Informations supplémentaires transmises à l'écouteur (tokens, code...).
    """
    ligne = Text()
    ligne.append(f"{agent:<18}", style=f"bold {agent_color(agent)}")
    ligne.append(f" [{type_evenement}] ", style=COLORS_TYPES.get(type_evenement, "white"))
    # Text.append n'interprète pas les crochets : pas de risque avec du JSON
    style_texte = "dim" if type_evenement == "LLM" else ""
    # Les résultats d'outils peuvent être très longs : on les coupe à l'affichage
    ligne.append(reduce_text(text) if type_evenement in ("OBSERV", "OBSERVATION") else clean_text(text), style=style_texte)
    console.print(ligne)

    if _listenner is not None:
        _listenner({
            "heure": datetime.now().strftime("%H:%M:%S"),
            "agent": agent,
            "type": type_evenement,
            "texte": str(text),
            **details,
        })


# ##### ##### ##### #####
#   événements les plus fréquents
# ##### ##### ##### #####

def think(agent: str, text: Any) -> None:
    """Trace le raisonnement d'un agent (type THINK).

    Args:
        agent: Nom de l'agent.
        text: Raisonnement à afficher.
    """
    tracer(agent, "THINK", text)


def action(agent: str, text: Any) -> None:
    """Trace un appel d'outil d'un agent (type ACTION).

    Args:
        agent: Nom de l'agent.
        text: Description de l'action.
    """
    tracer(agent, "ACTION", text)


def observation(agent: str, result: Any) -> None:
    """Trace le résultat d'un outil (type OBSERV), converti en JSON s'il n'est pas du texte.

    Args:
        agent: Nom de l'agent.
        result: Résultat de l'outil.
    """
    if not isinstance(result, str):
        result = json.dumps(result, ensure_ascii=False)
    tracer(agent, "OBSERV", result)


def response(agent: str, texte: Any) -> None:
    """Trace la réponse finale d'un agent (type RESPONSE).

    Args:
        agent: Nom de l'agent.
        texte: Réponse finale.
    """
    tracer(agent, "RESPONSE", texte)


def title(texte: str) -> None:
    """Affiche un titre sous forme de ligne horizontale dans le terminal.

    Args:
        texte: Titre à afficher (balisage Rich accepté).
    """
    console.rule(f"[bold]{texte}")


def surrond(text: Any, title_surrond: str = "", color: str = "white") -> None:
    """Affiche un texte nettoyé dans un cadre Rich.

    Args:
        text: Contenu du cadre.
        title_surrond: Titre du cadre.
        color: Couleur de la bordure.
    """
    console.print(
        Panel(
            Text(
                clean_text(text)
            ),
            title=title_surrond,
            border_style=color
        )
    )


def usage_table(usage: dict[str, Any] | None) -> None:
    """Affiche les tokens de la dernière demande par agent, et le coût estimé si des prix sont configurés.

    Args:
        usage: Bilan de consommation produit par model.usage.summarize, ou None.
    """
    if not usage or not usage.get("agents"):
        console.print("[dim]Aucun appel au modèle pour cette demande.[/dim]")
        return
    from rich.table import Table

    def money(value: float | None) -> str:
        """Formate un coût à six décimales, ou « n/d » s'il est inconnu."""
        return "n/d" if value is None else f"{value:.6f}"

    total = usage["total"]
    # Colonne de coût dès qu'un agent est chiffré (deux modèles : l'un peut l'être sans l'autre).
    priced = total["cost"] is not None or any(stats.get("cost") is not None for stats in usage["agents"].values())
    table = Table(title="Consommation de la demande" + (f" {usage['demande']}" if usage.get("demande") else ""))
    columns = ["Agent", "Appels", "Tokens entrée", "Tokens sortie"] + (["Coût estimé ($)"] if priced else [])
    for column in columns:
        table.add_column(column, justify="left" if column == "Agent" else "right")
    for agent, stats in usage["agents"].items():
        table.add_row(agent, str(stats["calls"]), str(stats["prompt_tokens"]), str(stats["completion_tokens"]),
                      *([money(stats.get("cost"))] if priced else []))
    table.add_row("TOTAL", str(total["calls"]), str(total["prompt_tokens"]), str(total["completion_tokens"]),
                  *([money(total["cost"])] if priced else []), style="bold")
    console.print(table)
    prices = usage.get("prices") or {}
    # Tarifs réellement appliqués : un par agent si disponible (deux modèles), sinon le tarif commun.
    pairs = {(p.get("input"), p.get("output")) for p in (prices.get("by_agent") or {}).values()}
    pairs = {pair for pair in pairs if None not in pair}
    if not pairs and None not in (prices.get("input"), prices.get("output")):
        pairs = {(prices["input"], prices["output"])}
    if total["cost"] is not None:
        rates = " ; ".join(f"{entree:g} $ (entrée) et {sortie:g} $ (sortie)" for entree, sortie in sorted(pairs))
        console.print(f"[dim]Estimation avec {rates} par million de tokens ; ce n'est pas une facture.[/dim]")
    elif priced:
        console.print("[dim]Coût total non estimé : tarif manquant pour le modèle d'un agent "
                      "(renseignez LLM_PRICE_INPUT_PER_M_AGENTS et LLM_PRICE_OUTPUT_PER_M_AGENTS dans .env).[/dim]")
    else:
        console.print("[dim]Coût non estimé : renseignez LLM_PRICE_INPUT_PER_M_ORCHESTRATOR et "
                      "LLM_PRICE_OUTPUT_PER_M_ORCHESTRATOR (et _AGENTS pour un second modèle) dans .env.[/dim]")
