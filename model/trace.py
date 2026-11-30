"""
display in the terminal the traces made by an agent using Rich library. 

each row will look like this :
    AGENT NAME [ACTION] : summury

- AGENT NAME will always have the same color.
- all ACTION have a different color.

an external listenner car take the informations made by the trace to do an interface (streamlite)
"""

# IMPORTS
import json
import re
from collections.abc import Callable
from datetime import datetime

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

# CONST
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


def define_listenner(fonction: Callable) -> None:
    """save a function to execute in all other function"""
    global _listenner
    _listenner = fonction

def agent_color(agent : str) -> None :
    if agent not in _colors_agents :
        index = len(_colors_agents) % len(AGENTS_PALETTE)
        _colors_agents[agent] = AGENTS_PALETTE[index]

    return _colors_agents[agent]

def clean_text(text, max_length=None) -> str:
    """Texte affichable et persistable : sans caractère de contrôle, éventuellement borné."""
    text = _CONTROL.sub("", str(text))
    if max_length is not None and len(text) > max_length:
        return text[:max_length].rstrip() + "..."
    return text

def reduce_text(text : str, max_length : int = 400) -> str:
    text = clean_text(text).strip()
    if len(text) > max_length :
        return text[:max_length] + "..."
    return text

def tracer(agent, type_evenement, text, **details) :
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
#   most frequent event
# ##### ##### ##### #####

def think(agent, text) :
    tracer(agent, "THINK", text)

def action(agent, text) :
    tracer(agent, "ACTION", text)

def observation(agent, result) :
    if not isinstance(result, str) :
        result = json.dumps(result, ensure_ascii=False)
    tracer(agent, "OBSERV", result)

def response(agent, texte):
    tracer(agent, "RESPONSE", texte)

def title(texte):
    console.rule(f"[bold]{texte}")

def surrond(text, title_surrond="", color="white") :
    console.print(
        Panel(
            Text(
                clean_text(text)
            ),
            title=title_surrond,
            border_style=color
        )
    )

def usage_table(usage) -> None:
    """Tokens de la dernière demande par agent, et coût estimé si des prix sont configurés."""
    if not usage or not usage.get("agents"):
        console.print("[dim]Aucun appel au modèle pour cette demande.[/dim]")
        return
    from rich.table import Table

    def money(value):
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
