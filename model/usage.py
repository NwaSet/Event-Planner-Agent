"""Tokens consommés par demande et coût estimé, sans aucun appel au fournisseur.

Les prix sont des tarifs indicatifs en dollars par million de tokens, choisis par
l'utilisateur (LLM_PRICE_*_PER_M_ORCHESTRATOR et LLM_PRICE_*_PER_M_AGENTS) : un modèle
gratuit peut ainsi être chiffré « comme s'il était payant ». Le coût n'est jamais une
facture réelle.

Usage hors application, à partir du journal data/logs/logs.jsonl :
    python -m model.usage --input 0.20 --output 0.80
    python -m model.usage --input 0.20 --output 0.80 --demande 1a2b3c4d
    python -m model.usage --input 0.20 --output 0.80 --input-agents 0.05 --output-agents 0.10
(--input / --output : Supervisor ; --input-agents / --output-agents : autres agents, s'ils
utilisent un autre modèle. Sans eux, le même tarif vaut pour tous.)
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

PRICE_UNIT = "USD / million de tokens"


def parse_price(value):
    """Prix positif ou nul, sinon None (prix non configuré ou invalide)."""
    if value is None:
        return None
    try:
        price = float(str(value).strip().replace(",", "."))
    except ValueError:
        return None
    return price if math.isfinite(price) and price >= 0 else None


def new_usage():
    return {"agents": {}}


def add_call(usage, agent, prompt_tokens, completion_tokens, model=None):
    stats = usage["agents"].setdefault(str(agent), {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
    stats["calls"] += 1
    stats["prompt_tokens"] += int(prompt_tokens or 0)
    stats["completion_tokens"] += int(completion_tokens or 0)
    if model:
        models = usage.setdefault("models", [])
        if model not in models:
            models.append(model)


def _raw_cost(prompt_tokens, completion_tokens, price_input, price_output):
    if price_input is None or price_output is None:
        return None
    return (prompt_tokens * price_input + completion_tokens * price_output) / 1_000_000


def cost(prompt_tokens, completion_tokens, price_input, price_output):
    """Coût estimé ; None si l'un des deux prix manque."""
    raw = _raw_cost(prompt_tokens, completion_tokens, price_input, price_output)
    return None if raw is None else round(raw, 6)


def summarize(usage, price_input=None, price_output=None, price_for=None):
    """Bilan JSON sérialisable : détail par agent, total et coût éventuel.

    price_for(agent) -> (entrée, sortie) donne le tarif du modèle de chaque agent (orchestrateur
    et agents peuvent utiliser deux modèles) ; sans lui, price_input / price_output valent pour
    tous. Le total additionne les coûts des agents : il n'existe que si chaque agent est chiffré,
    pour ne jamais présenter un total sous-estimé.
    """
    price_for = price_for or (lambda agent: (price_input, price_output))
    agents, raw_costs, by_agent = {}, [], {}
    total = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for agent, stats in (usage or {}).get("agents", {}).items():
        agent_input, agent_output = price_for(agent)
        raw = _raw_cost(stats["prompt_tokens"], stats["completion_tokens"], agent_input, agent_output)
        agents[agent] = {**stats, "cost": None if raw is None else round(raw, 6)}
        raw_costs.append(raw)
        by_agent[agent] = {"input": agent_input, "output": agent_output}
        for key in total:
            total[key] += stats[key]
    total["total_tokens"] = total["prompt_tokens"] + total["completion_tokens"]
    if raw_costs:
        total["cost"] = None if any(raw is None for raw in raw_costs) else round(sum(raw_costs), 6)
    else:  # aucun appel au modèle : coût nul si un tarif est configuré
        total["cost"] = cost(0, 0, price_input, price_output)
    return {"agents": agents, "total": total,
            "models": list((usage or {}).get("models", [])),
            "prices": {"input": price_input, "output": price_output, "unit": PRICE_UNIT, "by_agent": by_agent},
            "estimate": "Coût indicatif calculé avec les prix configurés, pas une facture."}


def read_log(path):
    """Usage regroupé par identifiant de demande ; lignes illisibles ignorées et comptées."""
    requests, invalid = {}, 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            try:
                entry = json.loads(line)
                usage = requests.setdefault(str(entry["demande"]), new_usage())
                add_call(usage, entry["agent"], entry.get("prompt_tokens", 0), entry.get("completion_tokens", 0),
                         entry.get("modele_retourne") or entry.get("modele"))
                usage.setdefault("started_at", entry.get("horodatage"))
            except (ValueError, KeyError, TypeError):
                invalid += 1
    return requests, invalid


def _report(argv=None):
    from rich.console import Console
    from rich.table import Table

    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Coût estimé des demandes enregistrées dans le journal LLM.")
    parser.add_argument("--input", required=True, help="Prix des tokens d'entrée (" + PRICE_UNIT + ").")
    parser.add_argument("--output", required=True, help="Prix des tokens de sortie (" + PRICE_UNIT + ").")
    parser.add_argument("--input-agents", help="Prix d'entrée des agents spécialisés, s'ils utilisent un autre modèle.")
    parser.add_argument("--output-agents", help="Prix de sortie des agents spécialisés, s'ils utilisent un autre modèle.")
    parser.add_argument("--demande", help="Identifiant de demande (8 caractères) ; toutes par défaut.")
    parser.add_argument("--log", default=str(root / "data" / "logs" / "logs.jsonl"))
    options = parser.parse_args(argv)
    price_input, price_output = parse_price(options.input), parse_price(options.output)
    if price_input is None or price_output is None:
        parser.error("prix invalides : nombres positifs ou nuls attendus.")
    agents_given = options.input_agents is not None or options.output_agents is not None
    agents_input, agents_output = parse_price(options.input_agents), parse_price(options.output_agents)
    if agents_given and (agents_input is None or agents_output is None):
        parser.error("--input-agents et --output-agents vont ensemble : nombres positifs ou nuls attendus.")

    def price_for(agent):
        if agents_given and agent != "Supervisor":
            return agents_input, agents_output
        return price_input, price_output

    try:
        requests, invalid = read_log(options.log)
    except OSError as error:
        parser.error(f"journal illisible ({type(error).__name__}).")
    if options.demande:
        requests = {key: value for key, value in requests.items() if key == options.demande}
    console = Console()
    prices = f"{price_input:g} / {price_output:g}" + (f", agents {agents_input:g} / {agents_output:g}" if agents_given else "")
    table = Table(title=f"Coût estimé par demande ({prices} {PRICE_UNIT})")
    for column in ("Demande", "Début", "Appels", "Tokens entrée", "Tokens sortie", "Coût estimé ($)", "Modèles"):
        table.add_column(column, justify="left" if column in ("Demande", "Début", "Modèles") else "right")
    grand = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    for key, usage in requests.items():
        total = summarize(usage, price_input, price_output, price_for=price_for)["total"]
        for field in grand:
            grand[field] += total[field]
        table.add_row(key, str(usage.get("started_at") or ""), str(total["calls"]), str(total["prompt_tokens"]),
                      str(total["completion_tokens"]), f"{total['cost']:.6f}", ", ".join(usage.get("models", [])))
    table.add_row("TOTAL", "", str(grand["calls"]), str(grand["prompt_tokens"]), str(grand["completion_tokens"]),
                  f"{grand['cost']:.6f}", "", style="bold")
    console.print(table)
    if invalid:
        console.print(f"{invalid} ligne(s) illisible(s) ignorée(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_report())
