"""Permet d'afficher l'interface Streamlit, couche de présentation (View) au-dessus du contrôleur existant.

Aucune règle métier ici : la vue n'orchestre pas, ne calcule aucun montant et ne choisit
aucune prestation. Elle appelle `run_conversation` / `continue_conversation` (même chemin que
le terminal), lit les conversations via le DAO et affiche les traces réellement émises par
`model.trace`. Le JSON de `data/conversations` reste la seule source persistante ;
`st.session_state` ne contient que l'état d'affichage.
"""

import os
import re
import threading
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from controller.event_controller import continue_conversation, run_conversation
from dao.conversation_dao import (CONVERSATIONS_DIR, ConversationError, delete_conversation, list_conversations,
                                  load_conversation, rename_conversation)
from model import trace

if TYPE_CHECKING:
    from PIL import Image


APP_TITLE = "Event Planner Agent"
NEW_TITLE = "Nouvelle conversation"
PLACEHOLDER = "Décris ton événement ou pose une question…"
RUNNING_LABEL = "Organisation de votre événement en cours…"
# Hauteur initiale (px) du fil de discussion ; le CSS de STYLE l'ajuste ensuite à la fenêtre.
CHAT_HEIGHT = 600
WELCOME_TITLE = "Organiser votre événement"
BANNER = Path(__file__).resolve().parents[1] / "assets" / "banniere.png"
LOGO = Path(__file__).resolve().parents[1] / "assets" / "logo.png"
# Exemples proposés sur une nouvelle conversation : libellé court -> demande envoyée telle quelle.
EXAMPLES = {
    ":material/nightlife: Soirée à Namur": "Organise une soirée à Namur pour 100 personnes avec un budget de 10 000 €.",
    ":material/cake: Anniversaire à Liège": "Je cherche une salle et un traiteur pour un anniversaire de 40 personnes à Liège.",
    ":material/groups: Afterwork à Mons": "Prépare un afterwork pour 60 collègues à Mons avec de la musique.",
    ":material/mic: Conférence à Wavre": "Organise une conférence de 150 personnes à Wavre avec sonorisation et projection.",
}
STATUS_LABELS = {"running": "Non finalisée", "completed": "Terminée", "partial": "Partielle",
                 "refused": "Validation refusée", "error": "Erreur", "interrupted": "Interrompue",
                 "waiting": "Réponse attendue"}
# Réponses exactes reconnues par `EventRun.resolve_pending` : mêmes opérations que le terminal.
APPROVE, REFUSE = "oui", "non"
# Préfixe d'un refus motivé, reconnu par `refusal_reason` (model/event_state.py).
CORRECTION_PREFIX = "Non. Correction demandée : "

AGENT_LABELS = {"Supervisor": "Supervisor", "planning agent": "Planning Agent",
                "budgetary agent": "Budgetary Agent", "decision making agent": "Decision-Making Agent",
                "writer agent": "Writer Agent"}
# Une couleur Streamlit par agent ; l'orchestrateur garde la sienne.
AGENT_COLORS = {"Supervisor": "violet", "Planning Agent": "blue", "Budgetary Agent": "green",
                "Decision-Making Agent": "orange", "Writer Agent": "red"}
# Une icône Material par agent, affichée comme avatar dans le fil des agents.
AGENT_ICONS = {"Supervisor": ":material/hub:", "Planning Agent": ":material/calendar_month:",
               "Budgetary Agent": ":material/savings:", "Decision-Making Agent": ":material/storefront:",
               "Writer Agent": ":material/edit_note:"}
DEFAULT_ICON = ":material/smart_toy:"
DELEGATION_LABELS = {"planning_agent": "délègue au Planning Agent : date et horaires",
                     "budgetary_agent": "délègue au Budgetary Agent : répartition du budget",
                     "writer_agent": "délègue au Writer Agent : rédaction du document"}
CATEGORY_LABELS = {"venue": "délègue au Decision-Making Agent : recherche d'une salle",
                   "catering": "délègue au Decision-Making Agent : sélection d'un traiteur",
                   "provider": "délègue au Decision-Making Agent : sélection d'un prestataire technique"}
TOOL_LABELS = {"get_venues": "consulte le catalogue des salles",
               "get_caterers": "consulte le catalogue des traiteurs",
               "get_providers": "consulte le catalogue des prestataires",
               "get_next_day": "calcule une date",
               "get_meteo": "consulte la météo",
               "ask_user": "soumet le brouillon à votre validation",
               "clarify": "prépare une question pour vous",
               "revise_event": "met à jour les exigences de l'événement"}

# Le tracer et les compteurs LLM sont des globals de module : une seule exécution à la fois
# évite que deux onglets mélangent leurs étapes. Les autres sessions attendent simplement.
_RUN_LOCK = threading.Lock()

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|$~])")
_LABEL = re.compile(r"^([A-ZÀ-ÖØ-Þ][^:,.!?\n]{0,60}?) : ")


# ##### Fonctions pures (testées sans navigateur) #####

def pending_input(conversation: dict[str, Any] | None) -> dict[str, Any] | None:
    """Renvoie la question ou la validation en attente, telle que l'orchestrateur l'a sauvegardée.

    Args:
        conversation: Conversation chargée depuis le DAO ; None si aucune n'est ouverte.

    Returns:
        L'entrée `pending_input` du workflow, ou None s'il n'y a rien en attente.
    """
    if not conversation:
        return None
    state = conversation.get("event_data") or {}
    workflow = state.get("workflow", state)
    return workflow.get("pending_input") if isinstance(workflow, dict) else None


def to_markdown(text: Any) -> str:
    """Rend un texte du backend lisible : lignes conservées, caractères Markdown neutralisés.

    Seule la mise en forme change (libellés « Clé : » en gras, retraits) ; le contenu est
    affiché tel quel, sans recalcul.

    Args:
        text: Texte produit par le backend (converti en chaîne).

    Returns:
        Texte Markdown prêt à être affiché.
    """
    lines = str(text).replace("\r\n", "\n").split("\n")
    multiline = sum(1 for line in lines if line.strip()) > 1
    output, first = [], True
    for line in lines:
        stripped = line.rstrip()
        if not stripped.strip():
            output.append("")
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        body = _MD_SPECIAL.sub(r"\\\1", stripped.strip())
        if indent == 0:
            if first and multiline and len(body) <= 120 and not _LABEL.match(body):
                body = f"**{body}**"
            elif multiline:
                body = _LABEL.sub(lambda match: f"**{match.group(1)} :** ", body, count=1)
        else:
            body = "&emsp;" + body
        output.append(body + "  ")
        first = False
    return "\n".join(output).strip()


def sort_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trie l'historique par dernière modification d'abord (le DAO trie par création).

    Args:
        entries: Résumés de conversations renvoyés par `list_conversations`.

    Returns:
        Nouvelle liste triée de la plus récente à la plus ancienne modification.
    """
    return sorted(entries, key=lambda entry: (datetime.fromisoformat(entry["updated_at"]), entry["conversation_id"]),
                  reverse=True)


def short_date(value: str | None) -> str:
    """Formate une date ISO en date locale courte « jj/mm/aaaa hh:mm ».

    Args:
        value: Date au format ISO 8601.

    Returns:
        Date formatée, ou chaîne vide si la valeur est absente ou invalide.
    """
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return ""


def progress_step(event: dict[str, Any]) -> tuple[str, str] | None:
    """Traduit une trace réelle en couple lisible (agent, action).

    Args:
        event: Trace émise par `model.trace` (clés « agent », « type », « texte », « code »…).

    Returns:
        Couple (nom affiché de l'agent, action), ou None pour les traces purement techniques.
    """
    agent, kind, text = event.get("agent"), event.get("type"), str(event.get("texte", ""))
    name = AGENT_LABELS.get(agent, agent)
    if kind == "DEMANDE":
        return (name, "analyse la demande" if agent == "Supervisor" else "reçoit sa mission")
    if kind == "ACTION":
        tool = text.split(" : ", 1)[0].strip()
        if tool in DELEGATION_LABELS:
            return (name, DELEGATION_LABELS[tool])
        if tool == "decision_making_agent":
            match = re.search(r"""['"]category['"]\s*:\s*['"](\w+)""", text)
            return (name, CATEGORY_LABELS.get(match.group(1) if match else None,
                                              "délègue au Decision-Making Agent"))
        return (name, TOOL_LABELS.get(tool, f"utilise l'outil {tool}"))
    if kind == "RESPONSE":
        return (name, "rédige la réponse" if agent == "Supervisor" else "rend son résultat")
    if kind == "INFO" and agent == "Supervisor" and text.startswith("État : "):
        return (name, "termine l'orchestration")
    if kind == "INFO" and event.get("code") == "invalid_output":
        return (name, "répond dans un mauvais format : correction demandée")
    if kind == "INFO" and event.get("code") == "tool_budget":
        return (name, "atteint son budget d'outils : réponse finale exigée")
    return None


def step_tokens(step: list[Any]) -> tuple[int, int] | None:
    """Renvoie les tokens (entrée, sortie) des appels au modèle rattachés à une étape.

    Args:
        step: Étape [agent, action] ou [agent, action, tokens entrée, tokens sortie].

    Returns:
        Couple (entrée, sortie), ou None si aucun appel n'est rattaché à l'étape.
    """
    return (int(step[2]), int(step[3])) if len(step) >= 4 else None


class LiveTrace:
    """Fil des agents en direct : étapes réelles et tokens des appels LLM qui les ont produites.

    Un événement « LLM » met de côté les tokens de l'agent ; ils sont rattachés à sa prochaine
    étape visible (l'action que cet appel a décidée). Aucun calcul : valeurs du fournisseur.
    """

    def __init__(self) -> None:
        """Initialise un fil vide : étapes, tokens en attente et totaux par agent."""
        self.steps: list[list[Any]] = []
        self.pending: dict[str, tuple[int, int]] = {}
        self.totals: dict[str, tuple[int, int]] = {}

    def feed(self, event: dict[str, Any]) -> list[Any] | None:
        """Traite une trace et ajoute l'étape visible correspondante au fil.

        Args:
            event: Trace émise par `model.trace`.

        Returns:
            L'étape ajoutée, ou None (tokens mis de côté, étape répétée, trace technique…).
        """
        name = AGENT_LABELS.get(event.get("agent"), event.get("agent"))
        if event.get("type") == "LLM":
            used = (int(event.get("prompt_tokens") or 0), int(event.get("completion_tokens") or 0))
            for store in (self.pending, self.totals):
                previous = store.get(name, (0, 0))
                store[name] = (previous[0] + used[0], previous[1] + used[1])
            return None
        step = progress_step(event)
        if not step:
            return None
        tokens = self.pending.pop(step[0], None)
        if self.steps and self.steps[-1][:2] == list(step):  # même étape répétée : cumuler ses tokens
            if tokens:
                last = step_tokens(self.steps[-1]) or (0, 0)
                self.steps[-1][2:] = [last[0] + tokens[0], last[1] + tokens[1]]
            return None
        entry = list(step) + (list(tokens) if tokens else [])
        self.steps.append(entry)
        return entry

    def flush(self) -> None:
        """Clôt le tour : les appels sans action visible (échec, interruption) restent comptés."""
        for agent, tokens in list(self.pending.items()):
            self.steps.append([agent, "appel au modèle sans action retenue", *tokens])
        self.pending.clear()

    def total(self) -> tuple[int, int]:
        """Renvoie le total (entrée, sortie) des tokens de tous les agents depuis le début du tour."""
        return tuple(sum(values) for values in zip((0, 0), *self.totals.values()))


def group_steps(steps: list[list[Any]]) -> list[tuple[str, list[tuple[str, tuple[int, int] | None]]]]:
    """Regroupe les étapes consécutives d'un même agent : une bulle par prise de parole.

    Chaque action est un couple (texte, tokens) ; tokens vaut None sans appel rattaché.

    Args:
        steps: Étapes du fil, dans l'ordre d'émission.

    Returns:
        Liste de couples (agent, actions) dans l'ordre des prises de parole.
    """
    groups = []
    for step in steps:
        agent, item = step[0], (step[1], step_tokens(step))
        if groups and groups[-1][0] == agent:
            groups[-1][1].append(item)
        else:
            groups.append((agent, [item]))
    return groups


def steps_total(steps: list[list[Any]]) -> tuple[int, int]:
    """Additionne les tokens (entrée, sortie) de toutes les étapes.

    Args:
        steps: Étapes du fil, avec ou sans tokens rattachés.

    Returns:
        Couple (tokens d'entrée, tokens de sortie).
    """
    return tuple(sum(values) for values in zip((0, 0), *(step_tokens(s) for s in steps if step_tokens(s))))


def timeline_label(steps: list[list[Any]], seconds: float, failed: bool) -> str:
    """Compose la ligne affichée une fois le tour terminé (durée mesurée, agents, étapes et tokens réels).

    Args:
        steps: Étapes du fil du tour.
        seconds: Durée mesurée du tour, en secondes.
        failed: Vrai si le tour a échoué ou a été interrompu.

    Returns:
        Libellé résumant le tour.
    """
    agents, count = len({step[0] for step in steps}), len(steps)
    duration = f"{max(1, round(seconds))} s"
    head = f"Échec après {duration}" if failed else f"Organisation terminée en {duration}"
    label = (f"{head} · {agents} agent{'s' if agents > 1 else ''} · "
             f"{count} étape{'s' if count > 1 else ''}")
    prompt, completion = steps_total(steps)
    return label + (f" · {_count(prompt + completion)} tokens" if prompt or completion else "")


def _escape(text: Any) -> str:
    """Neutralise les caractères spéciaux Markdown d'un texte."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


CONFLICT_WARNING = ("Cette conversation a été modifiée dans une autre fenêtre ; elle a été rechargée. "
                    "Renvoyez votre message si nécessaire.")
USAGE_COLUMNS = ("Agent", "Appels", "Tokens entrée", "Tokens sortie")
COST_COLUMN = "Coût estimé (USD)"


def message_usage(message: Any) -> dict[str, Any] | None:
    """Renvoie la consommation sauvegardée d'une réponse (clé « usage »).

    Args:
        message: Message de la conversation.

    Returns:
        Le dictionnaire « usage », ou None pour les anciens messages ou un format invalide.
    """
    usage = message.get("usage") if isinstance(message, dict) else None
    if not isinstance(usage, dict) or not isinstance(usage.get("total"), dict):
        return None
    return usage


def message_timeline(message: Any) -> dict[str, Any] | None:
    """Renvoie le fil des agents sauvegardé avec une réponse (clé « timeline »).

    Chaque réponse garde ainsi son propre fil : les tours précédents restent consultables,
    y compris après la réouverture de la conversation.

    Args:
        message: Message de la conversation.

    Returns:
        Le fil (steps, seconds, failed), ou None pour les anciens messages, un fil vide ou un format invalide.
    """
    timeline = message.get("timeline") if isinstance(message, dict) else None
    if not isinstance(timeline, dict):
        return None
    steps = timeline.get("steps")
    if (not isinstance(steps, list) or not steps
            or any(not isinstance(step, list) or len(step) < 2 or not all(isinstance(part, str) for part in step[:2])
                   for step in steps)
            or not isinstance(timeline.get("seconds"), (int, float)) or not isinstance(timeline.get("failed"), bool)):
        return None
    return timeline


def _count(value: int | float | None) -> str:
    """Formate un nombre entier avec une espace fine comme séparateur de milliers."""
    return f"{int(value or 0):,}".replace(",", "\u202f")  # séparateur de milliers : espace fine


def usage_summary(usage: dict[str, Any]) -> str:
    """Résume en une ligne les appels et tokens d'entrée / sortie, valeurs sauvegardées telles quelles.

    Args:
        usage: Consommation sauvegardée (clé « total » obligatoire).

    Returns:
        Ligne de résumé.
    """
    total = usage["total"]
    calls = int(total.get("calls") or 0)
    return (f"{_count(calls)} appel{'s' if calls > 1 else ''} · {_count(total.get('prompt_tokens'))} tokens en entrée · "
            f"{_count(total.get('completion_tokens'))} tokens en sortie")


def _agent_priced(usage: dict[str, Any]) -> bool:
    """Indique si au moins un agent est chiffré : avec deux modèles, l'un peut avoir un tarif sans l'autre."""
    return any(stats.get("cost") is not None for stats in (usage.get("agents") or {}).values())


def usage_cost(usage: dict[str, Any]) -> str | None:
    """Renvoie le coût estimé sauvegardé, avec sa réserve.

    Args:
        usage: Consommation sauvegardée (clé « total » obligatoire).

    Returns:
        Phrase de coût (ou d'absence de total si un tarif manque), None si aucun prix n'était configuré.
    """
    cost = usage["total"].get("cost")
    if cost is None:
        if _agent_priced(usage):
            return "Coût total non estimé : tarif manquant pour le modèle d'un agent."
        return None
    return f"Coût estimé : {cost:.6f} USD — estimation, pas une facture."


def usage_rows(usage: dict[str, Any]) -> list[dict[str, Any]]:
    """Construit le détail par agent (noms affichés comme dans le fil).

    Args:
        usage: Consommation sauvegardée ou cumulée.

    Returns:
        Une ligne par agent ; colonne de coût dès qu'un agent est chiffré.
    """
    priced = usage["total"].get("cost") is not None or _agent_priced(usage)
    rows = []
    for agent, stats in (usage.get("agents") or {}).items():
        # Le journal garde les noms internes (« planning agent ») ; on affiche « Planning Agent ».
        row = dict(zip(USAGE_COLUMNS, (AGENT_LABELS.get(agent, agent), int(stats.get("calls") or 0), int(stats.get("prompt_tokens") or 0),
                                       int(stats.get("completion_tokens") or 0))))
        if priced:
            row[COST_COLUMN] = stats.get("cost")
        rows.append(row)
    return rows


def conversation_usage(conversation: dict[str, Any] | None) -> dict[str, Any] | None:
    """Cumule les « usage » de toutes les réponses d'une conversation.

    Somme des valeurs sauvegardées, sans aucun prix : le coût cumulé n'existe que si chaque
    demande avait un coût (sinon il serait sous-estimé).

    Args:
        conversation: Conversation chargée ; None si aucune n'est ouverte.

    Returns:
        Dictionnaire {« requests », « agents », « total »}, ou None si aucune réponse n'a de consommation.
    """
    usages = [usage for usage in map(message_usage, (conversation or {}).get("messages", [])) if usage]
    if not usages:
        return None
    keys = ("calls", "prompt_tokens", "completion_tokens")
    agents, total = {}, dict.fromkeys(keys, 0)
    for usage in usages:
        for agent, stats in (usage.get("agents") or {}).items():
            cumul = agents.setdefault(agent, {**dict.fromkeys(keys, 0), "cost": 0.0})
            for key in keys:
                cumul[key] += int(stats.get(key) or 0)
            cumul["cost"] = None if cumul["cost"] is None or stats.get("cost") is None else cumul["cost"] + stats["cost"]
        for key in keys:
            total[key] += int(usage["total"].get(key) or 0)
    costs = [usage["total"].get("cost") for usage in usages]
    total["total_tokens"] = total["prompt_tokens"] + total["completion_tokens"]
    total["cost"] = round(sum(costs), 6) if all(cost is not None for cost in costs) else None
    for cumul in agents.values():
        if cumul["cost"] is not None:
            cumul["cost"] = round(cumul["cost"], 6)
    return {"requests": len(usages), "agents": agents, "total": total}


def is_conflict(error: Exception) -> bool:
    """Indique si l'erreur vient du verrouillage optimiste du DAO (copie en mémoire plus ancienne).

    Args:
        error: Erreur levée par le DAO ou le contrôleur.

    Returns:
        Vrai s'il s'agit d'un conflit de modification.
    """
    return "modifiée ailleurs" in str(error)


def history_signature(directory: Path | str | None = None) -> tuple[tuple[str, int], ...]:
    """Calcule la signature du dossier (noms et dates des fichiers) : le relire seulement s'il a changé.

    Args:
        directory: Dossier des conversations ; celui du projet si None.

    Returns:
        Couples (nom, date de modification en ns) des fichiers JSON triés, ou tuple vide si illisible.
    """
    root = Path(directory) if directory is not None else CONVERSATIONS_DIR
    try:
        with os.scandir(root) as entries:
            return tuple(sorted((entry.name, entry.stat().st_mtime_ns) for entry in entries
                                if entry.name.endswith(".json")))
    except OSError:
        return ()


# ##### État d'interface #####

def _directory() -> str | None:
    """Renvoie le dossier des conversations choisi pour la session (tests), ou None pour celui du projet."""
    return st.session_state.get("conversations_dir")


def _init_state() -> None:
    """Initialise l'état d'affichage au premier passage et rouvre la conversation indiquée dans l'URL."""
    state = st.session_state
    if "conversation" in state:
        return
    state.update(conversation=None, busy=False, queued=None, notice=None, warning=None, traces={}, history=None,
                 dialog=None, refusing=False)
    # Un rechargement du navigateur rouvre la conversation active, sans aucun appel LLM.
    conversation_id = st.query_params.get("c")
    if conversation_id:
        try:
            state.conversation = load_conversation(conversation_id, _directory())
        except ConversationError as error:
            state.notice = str(error)


def _history() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Renvoie l'historique trié et les fichiers illisibles, relus seulement si le dossier a changé."""
    signature = history_signature(_directory())
    cached = st.session_state.history
    if cached is None or cached[0] != signature:
        try:
            history = list_conversations(_directory())
        except ConversationError as error:
            history = {"conversations": [], "errors": [{"file": "", "error": str(error)}]}
        cached = (signature, sort_entries(history["conversations"]), history["errors"])
        st.session_state.history = cached
    return cached[1], cached[2]


def _new_conversation() -> None:
    """Ferme la conversation active pour en commencer une nouvelle (ignoré pendant un traitement)."""
    if st.session_state.busy:
        return
    st.session_state.update(conversation=None, notice=None, warning=None, refusing=False)
    st.query_params.clear()


def _open_conversation(conversation_id: str) -> None:
    """Charge une conversation de l'historique et la rend active, sans aucun appel LLM."""
    state = st.session_state
    if state.busy or (state.conversation and state.conversation["conversation_id"] == conversation_id):
        return
    try:
        state.conversation = load_conversation(conversation_id, _directory())
        state.update(notice=None, warning=None, refusing=False)
        st.query_params["c"] = conversation_id
    except ConversationError as error:
        state.notice = str(error)


MENU_OPTIONS = {"rename": ":material/edit: Renommer", "delete": ":material/delete: Supprimer"}


def _on_menu(conversation_id: str) -> None:
    """Ouvre la boîte de dialogue choisie dans le menu « ⋯ » ; rien n'est modifié sans confirmation."""
    choice = st.session_state.get("menu_" + conversation_id)
    if choice in MENU_OPTIONS and not st.session_state.busy:
        st.session_state.dialog = (choice, conversation_id)


def _close_dialog() -> None:
    """Ferme la boîte de dialogue ouverte."""
    st.session_state.dialog = None


def _is_active(conversation_id: str) -> bool:
    """Indique si la conversation donnée est la conversation active."""
    conversation = st.session_state.conversation
    return bool(conversation) and conversation["conversation_id"] == conversation_id


@st.dialog("Renommer la conversation", on_dismiss=_close_dialog)
def _rename_dialog(conversation_id: str, title: str) -> None:
    """Affiche la boîte de dialogue de renommage et enregistre le nouveau titre via le DAO."""
    with st.form("rename_form", border=False):
        new_title = st.text_input("Nouveau titre", value=title, max_chars=80, key="rename_title")
        submitted = st.form_submit_button("Renommer", type="primary")
    if submitted:
        try:
            renamed = rename_conversation(conversation_id, new_title, _directory())
        except ConversationError as error:
            st.error(str(error))
            return
        if _is_active(conversation_id):
            st.session_state.conversation = renamed
        _close_dialog()
        st.rerun()


@st.dialog("Supprimer la conversation", on_dismiss=_close_dialog)
def _delete_dialog(conversation_id: str, title: str) -> None:
    """Affiche la boîte de dialogue de suppression ; le fichier n'est supprimé qu'après confirmation."""
    st.markdown(f"Supprimer définitivement **{_escape(title)}** ?")
    st.caption("Les messages, décisions et brouillons de cette conversation seront perdus.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Annuler", key="delete_cancel"):
            _close_dialog()
            st.rerun()
        if st.button("Supprimer", type="primary", icon=":material/delete:", key="delete_confirm"):
            try:
                delete_conversation(conversation_id, _directory())
            except ConversationError as error:
                st.error(str(error))
                return
            state = st.session_state
            if _is_active(conversation_id):
                state.conversation = None
                st.query_params.clear()
            state.traces.pop(conversation_id, None)
            _close_dialog()
            st.rerun()


def _dialogs(entries: list[dict[str, Any]]) -> None:
    """Ouvre la boîte de dialogue demandée si sa conversation figure encore dans l'historique."""
    dialog = st.session_state.dialog
    if not dialog or st.session_state.busy:
        return
    kind, conversation_id = dialog
    entry = next((item for item in entries if item["conversation_id"] == conversation_id), None)
    if entry is None:  # supprimée entre-temps (autre onglet, terminal)
        _close_dialog()
        return
    (_rename_dialog if kind == "rename" else _delete_dialog)(conversation_id, entry["title"])


def _queue(text: str | None) -> None:
    """Met un message en file : il est exécuté une seule fois, au prochain passage du script."""
    state = st.session_state
    if state.busy or not isinstance(text, str) or not text.strip():
        return
    state.update(queued=text, busy=True, notice=None, warning=None, refusing=False)


def refusal_message(reason: Any) -> str:
    """Renvoie le message envoyé pour un refus : « non » seul, ou suivi de la correction saisie.

    Args:
        reason: Correction saisie par l'utilisateur (peut être vide).

    Returns:
        « non », ou le préfixe de correction suivi du motif nettoyé.
    """
    text = " ".join(reason.split()) if isinstance(reason, str) else ""
    return CORRECTION_PREFIX + text if text else REFUSE


def _start_refusal() -> None:
    """Affiche le champ de correction sous la validation en attente."""
    if not st.session_state.busy:
        st.session_state.refusing = True


def _cancel_refusal() -> None:
    """Masque le champ de correction sans rien envoyer."""
    st.session_state.refusing = False


def _send_refusal() -> None:
    """Envoie le refus avec la correction saisie, pour que les agents corrigent directement."""
    _queue(refusal_message(st.session_state.get("refusal_reason")))


def _on_chat_submit() -> None:
    """Met en file le message saisi dans la zone de saisie."""
    _queue(st.session_state.get("chat_text"))


# ##### Rendu #####

# Seul CSS de l'application : titres de l'historique alignés à gauche et tronqués.
# Cible uniquement la classe stable `st-key-history` issue de key="history".
STYLE = """
<style>
.st-key-history button, .st-key-history button div, .st-key-history button span {
    justify-content: flex-start; text-align: left; }
.st-key-history button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-history [class*="st-key-open_"] { min-width: 0; }
/* Menu « ⋯ » : seule l'icône, sans la flèche de déroulement (deuxième bloc, aria-hidden). */
[class*="st-key-menu_"] button > div > div[aria-hidden="true"] { display: none; }
/* Fil des agents (conteneurs key="agents_saved" / "agents_live") : bulles rapprochées. */
[class*="st-key-agents_"] [data-testid="stVerticalBlock"] { gap: 0.35rem; }
[class*="st-key-agents_"] [data-testid="stChatMessage"] { padding-top: 0.25rem; padding-bottom: 0.25rem; }
/* Fil de discussion (key="chat_scroll") : la hauteur fixe active le défilement automatique ; son
   parent (seul sélecteur interne utilisé, via :has) occupe la fenêtre entre le titre et la saisie. */
div:has(> .st-key-chat_scroll) { flex: 0 0 auto !important;
                                 height: max(12rem, calc(100dvh - 17.5rem)) !important; }
/* Logo rond de l'accueil, centré au-dessus du titre. */
.st-key-welcome_logo { align-items: center; }
/* Bannière bord à bord en haut de la barre latérale. Les marges latérales de la barre ne sont
   pas réglables (elles dépendent de la barre de défilement) : la barre devient un conteneur
   (seul sélecteur interne utilisé), l'image y est fixée en haut sur 100 % de sa largeur, sous le
   bouton de repli, et `st-key-banner` réserve la hauteur restante sous l'en-tête (3,75rem) moins l'espacement habituel. */
[data-testid="stSidebar"] { container-type: inline-size; }
.st-key-banner { height: max(0.5rem, calc(100cqw / 3 - 5.25rem)) !important;
                 min-height: max(0.5rem, calc(100cqw / 3 - 5.25rem)) !important; flex-shrink: 0 !important; }
.st-key-banner img { position: fixed; top: 0; left: 0; width: 100cqw !important; max-width: none !important;
                     height: calc(100cqw / 3) !important; object-fit: cover; border-radius: 0; z-index: -1; }
</style>
"""


def _sidebar() -> list[dict[str, Any]]:
    """Affiche la barre latérale (bannière, nouvelle conversation, historique) et renvoie l'historique."""
    state = st.session_state
    _banner()
    st.markdown(f"### {APP_TITLE}")
    st.button("Nouvelle conversation", icon=":material/add:", on_click=_new_conversation, type="primary",
              width="stretch", disabled=state.busy, key="new_conversation")
    st.caption("Conversations")
    entries, errors = _history()
    active = state.conversation["conversation_id"] if state.conversation else None
    with st.container(key="history", gap="small"):
        if not entries:
            st.caption("Aucune conversation pour le moment. Décris ton premier événement à droite.")
        for entry in entries:
            cid = entry["conversation_id"]
            selected = cid == active
            with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False):
                st.button(_escape(entry["title"]), key="open_" + cid, width="stretch",
                          type="secondary" if selected else "tertiary", disabled=state.busy,
                          on_click=_open_conversation, args=(cid,),
                          help=f"Modifiée le {short_date(entry['updated_at'])} · {STATUS_LABELS[entry['status']]}")
                st.menu_button("", options=list(MENU_OPTIONS), format_func=MENU_OPTIONS.get,
                               icon=":material/more_horiz:", type="tertiary", key="menu_" + cid,
                               help="Renommer ou supprimer", disabled=state.busy,
                               on_click=_on_menu, args=(cid,))
    if errors:
        with st.expander(f"{len(errors)} fichier(s) illisible(s)"):
            for error in errors:
                st.caption(f"{error['file']} : {error['error']}")
    return entries


@st.cache_resource
def round_logo(size: int = 256, threshold: int = 60) -> "Image.Image | None":
    """Place le logo du projet dans un disque violet (palette de la bannière).

    Args:
        size: Côté de l'image produite, en pixels.
        threshold: Opacité minimale (0-255) d'un pixel pour délimiter le logo lors du recadrage.

    Returns:
        Image RGBA mise en cache, ou None si le fichier du logo manque.
    """
    if not LOGO.exists():
        return None
    from PIL import Image, ImageDraw

    logo = Image.open(LOGO).convert("RGBA")
    logo = logo.crop(logo.getchannel("A").point(lambda alpha: 255 if alpha > threshold else 0).getbbox())
    logo.thumbnail((int(size * 0.74), int(size * 0.74)), Image.LANCZOS)
    big = size * 4  # disque dessiné en grand puis réduit : bord lissé
    disc = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    ImageDraw.Draw(disc).ellipse((0, 0, big - 1, big - 1), fill=(38, 18, 72, 255))
    disc = disc.resize((size, size), Image.LANCZOS)
    disc.alpha_composite(logo, ((size - logo.width) // 2, (size - logo.height) // 2 + size // 40))
    return disc


def agent_avatar(agent: str) -> "Image.Image | str":
    """Choisit l'avatar d'un agent : le logo rond pour l'orchestrateur, une icône Material pour les autres.

    Args:
        agent: Nom affiché de l'agent.

    Returns:
        Image du logo, ou code d'icône Material.
    """
    if agent == "Supervisor":
        logo = round_logo()
        if logo is not None:
            return logo
    return AGENT_ICONS.get(agent, DEFAULT_ICON)


def token_note(tokens: tuple[int, int]) -> str:
    """Formate en gris les tokens d'une action : entrée · sortie.

    Args:
        tokens: Couple (tokens d'entrée, tokens de sortie).

    Returns:
        Texte Markdown Streamlit coloré en gris.
    """
    return f":gray[{_count(tokens[0])} entrée · {_count(tokens[1])} sortie]"


def bubble_markdown(agent: str, actions: list[str | tuple[str, tuple[int, int] | None]],
                    cumulative: tuple[int, int] | None = None) -> str:
    """Compose une bulle : nom coloré (et cumul de l'agent) puis actions, dans un seul bloc Markdown serré.

    Args:
        agent: Nom affiché de l'agent.
        actions: Textes, ou couples (texte, tokens) dont les tokens s'affichent en gris.
        cumulative: Tokens (entrée, sortie) cumulés de l'agent ; aucun cumul affiché si None.

    Returns:
        Bloc Markdown de la bulle.
    """
    header = f":{AGENT_COLORS.get(agent, 'gray')}[**{_escape(agent)}**]"
    if cumulative and any(cumulative):
        header += f" :gray[· cumul {_count(cumulative[0])} entrée · {_count(cumulative[1])} sortie]"
    lines = [header]
    for action in actions:
        text, tokens = (action, None) if isinstance(action, str) else action
        lines.append(_escape(text) + (f" {token_note(tokens)}" if tokens else ""))
    return "  \n".join(lines)


def _timeline(last: dict[str, Any], key: str = "agents_saved") -> None:
    """Affiche le fil des agents d'un tour, replié sur une ligne ; un clic l'ouvre.

    Args:
        last: Fil du tour (steps, seconds, failed).
        key: Clé unique du conteneur : une par réponse affichée.
    """
    status = st.container(key=key).status(
        timeline_label(last["steps"], last["seconds"], last["failed"]), type="compact",
        state="error" if last["failed"] else "complete", expanded=False)
    running = {}  # cumul de chaque agent jusqu'à la fin de la bulle
    for agent, actions in group_steps(last["steps"]):
        before = running.get(agent, (0, 0))
        used = [tokens for _, tokens in actions if tokens]
        running[agent] = tuple(sum(values) for values in zip(before, *used)) if used else before
        status.chat_message(agent, avatar=agent_avatar(agent)).markdown(
            bubble_markdown(agent, actions, running[agent]))


def _usage_details(usage: dict[str, Any], *, label: str) -> None:
    """Affiche totaux, tableau par agent et coût éventuel, lus tels quels dans les valeurs sauvegardées."""
    st.caption(usage_summary(usage))
    rows = usage_rows(usage)
    if rows:
        # Format d'affichage seulement : milliers séparés, coût à 6 décimales comme le terminal.
        column_config = {name: st.column_config.NumberColumn(format="localized") for name in USAGE_COLUMNS[1:]}
        column_config[COST_COLUMN] = st.column_config.NumberColumn(format="%.6f")
        st.dataframe(rows, hide_index=True, column_config=column_config, alt=f"Consommation par agent — {label}")
    cost = usage_cost(usage)
    if cost:
        st.caption(cost)


def _usage_expander(usage: dict[str, Any]) -> None:
    """Affiche la consommation d'une réponse, repliée sous celle-ci."""
    total = usage["total"]
    tokens = int(total.get("prompt_tokens") or 0) + int(total.get("completion_tokens") or 0)
    with st.expander(f"Consommation · {_count(tokens)} tokens", icon=":material/data_usage:"):
        _usage_details(usage, label="cette réponse")
        details = [f"Demande {_escape(usage['demande'])}"] if usage.get("demande") else []
        if usage.get("models"):
            details.append("Modèle" + ("s" if len(usage["models"]) > 1 else "") + " : "
                           + ", ".join(_escape(model) for model in usage["models"]))
        if details:
            st.caption(" · ".join(details))


def _message(role: str, content: str, *, card: str | None = None, timeline: dict[str, Any] | None = None,
             usage: dict[str, Any] | None = None, key: str = "agents_saved") -> None:
    """Affiche un message du chat, avec fil des agents, carte de validation et consommation éventuels."""
    avatar = agent_avatar("Supervisor") if role == "assistant" else None
    with st.chat_message(role, avatar=avatar):
        if timeline:
            _timeline(timeline, key)
        if card:
            with st.container(border=True):
                st.caption(card)
                st.markdown(to_markdown(content))
        else:
            st.markdown(to_markdown(content))
        if usage:
            _usage_expander(usage)


def _pending_controls(conversation: dict[str, Any]) -> None:
    """Affiche les boutons d'approbation ou l'invite de réponse pour la demande en attente."""
    pending = pending_input(conversation)
    if not pending or st.session_state.busy or conversation["status"] != "waiting":
        return
    if pending["kind"] == "clarification":
        st.caption("Le Supervisor attend votre réponse : répondez dans la zone de saisie ci-dessous.")
        return
    labels = {"plan_approval": ("Approuver le plan", "Refuser le plan"),
              "email_approval": ("Approuver ce brouillon", "Refuser ce brouillon")}
    if pending["kind"] not in labels:
        return
    approve, refuse = labels[pending["kind"]]
    if st.session_state.refusing:
        # Refus motivé : la correction est envoyée avec le « non » et appliquée aussitôt.
        with st.form("refusal_form", border=True):
            st.text_area("Pourquoi refusez-vous ? Décrivez la correction souhaitée.", key="refusal_reason",
                         placeholder="Exemple : je préfère une salle à Liège, avec un budget de 3 000 €.")
            left, right = st.columns(2)
            left.form_submit_button("Envoyer la correction", type="primary", icon=":material/send:",
                                    width="stretch", on_click=_send_refusal, key="send_refusal")
            right.form_submit_button("Annuler", width="stretch", on_click=_cancel_refusal, key="cancel_refusal")
        st.caption("Sans correction, le refus est simplement enregistré. Aucun email n'est envoyé.")
        return
    left, right = st.columns(2)
    left.button(approve, type="primary", width="stretch", on_click=_queue, args=(APPROVE,),
                key=f"approve_{pending['kind']}")
    right.button(refuse, width="stretch", on_click=_start_refusal, key=f"refuse_{pending['kind']}")
    st.caption("Refuser permet d'indiquer la correction souhaitée, appliquée directement. "
               "Rien n'est approuvé sans votre clic ; aucun email n'est envoyé.")


def _execute(request: str) -> None:
    """Exécute un tour synchrone via le contrôleur ; chaque trace réelle s'ajoute au fil des agents."""
    state = st.session_state
    events, live, current = [], LiveTrace(), {"agent": None, "slot": None, "actions": []}
    shown = live.steps
    start = time.monotonic()
    with st.chat_message("assistant", avatar=agent_avatar("Supervisor")):
        status = st.container(key="agents_live").status(f":shimmer[{RUNNING_LABEL}]", type="compact", expanded=True)

        def refresh_bubble() -> None:
            """Réaffiche la bulle de l'agent courant avec ses actions et son cumul de tokens."""
            current["slot"].markdown(bubble_markdown(current["agent"], current["actions"],
                                                     live.totals.get(current["agent"])))

        def listen(event: dict[str, Any]) -> None:
            """Reçoit chaque trace : la mémorise (tronquée) et met à jour le fil et les tokens en direct."""
            events.append({key: event.get(key) for key in ("heure", "agent", "type")}
                          | {"texte": trace.reduce_text(event.get("texte", ""), 300)})
            count_before = len(live.steps)
            step = live.feed(event)
            if event.get("type") == "LLM":  # consommation en direct : statut et cumul de la bulle
                prompt, completion = live.total()
                # expanded=True : sans lui, chaque mise à jour du libellé replierait le fil en cours.
                status.update(label=f":shimmer[{RUNNING_LABEL}] · {_count(prompt + completion)} tokens", expanded=True)
                if current["agent"] == AGENT_LABELS.get(event.get("agent"), event.get("agent")):
                    refresh_bubble()
                return
            if step is None:
                if len(live.steps) == count_before and live.steps and current["agent"] == live.steps[-1][0] \
                        and current["actions"]:  # tokens ajoutés à l'étape répétée
                    current["actions"][-1] = (live.steps[-1][1], step_tokens(live.steps[-1]))
                    refresh_bubble()
                return
            if current["agent"] != step[0]:  # un autre agent prend la parole : nouvelle bulle
                bubble = status.chat_message(step[0], avatar=agent_avatar(step[0]))
                current.update(agent=step[0], slot=bubble.empty(), actions=[])
            current["actions"].append((step[1], step_tokens(step)))
            refresh_bubble()

        def annotate(message: dict[str, Any], turn: dict[str, Any]) -> None:
            """Attache le fil de ce tour à la réponse, avant sa sauvegarde : il reste visible ensuite."""
            live.flush()  # appels sans action visible : toujours comptés dans le fil
            if live.steps:
                message["timeline"] = {"steps": deepcopy(live.steps), "seconds": round(time.monotonic() - start, 1),
                                       "failed": turn["status"] in ("error", "interrupted")}

        previous = getattr(trace, "_listenner", None)
        conversation = state.conversation
        with _RUN_LOCK:
            trace.define_listenner(listen)
            try:
                if conversation is None:
                    result = run_conversation(request, directory=_directory(), annotate=annotate)
                else:
                    result = continue_conversation(conversation, request, directory=_directory(), annotate=annotate)
            except ConversationError as error:
                result = error.conversation  # résultat en mémoire si la sauvegarde finale a échoué
                if result is None and conversation is not None and is_conflict(error):
                    _reload_after_conflict(conversation["conversation_id"])
                else:
                    state.notice = str(error)
            finally:
                trace.define_listenner(previous)
        live.flush()  # appels sans action visible : toujours comptés dans le fil
        seconds = time.monotonic() - start
        failed = result is None or result["status"] in ("error", "interrupted")
        status.update(label=timeline_label(shown, seconds, failed),
                      state="error" if failed else "complete", expanded=False)
    if result is not None:
        state.conversation = result
        state.traces[result["conversation_id"]] = {"events": events, "steps": shown, "failed": failed,
                                                   "seconds": seconds}
        st.query_params["c"] = result["conversation_id"]


def _reload_after_conflict(conversation_id: str) -> None:
    """Relit le fichier d'une copie obsolète (autre onglet, terminal), prévient et ne rejoue rien.

    Le message ou la validation n'est jamais renvoyé automatiquement : un « oui » rejoué
    pourrait approuver un contenu différent de celui que l'utilisateur a vu.
    """
    state = st.session_state
    try:
        state.conversation = load_conversation(conversation_id, _directory())
        state.warning = CONFLICT_WARNING
    except ConversationError as error:
        state.notice = str(error)


def _technical_details(conversation: dict[str, Any] | None) -> None:
    """Affiche le contenu du bouton « + » : consommation, traces tronquées et état sauvegardé."""
    if not conversation:
        st.caption("Aucune conversation ouverte.")
        return
    cumul = conversation_usage(conversation)
    if cumul:
        st.caption(f"Consommation de la conversation ({cumul['requests']} demande"
                   f"{'s' if cumul['requests'] > 1 else ''})")
        _usage_details(cumul, label="conversation entière")
        if cumul["total"]["cost"] is None and any(
                (message_usage(m) or {}).get("total", {}).get("cost") is not None for m in conversation["messages"]):
            st.caption("Coût cumulé non affiché : certaines demandes n'ont pas de coût enregistré.")
    events = (st.session_state.traces.get(conversation["conversation_id"]) or {}).get("events")
    if events:
        st.caption("Traces du dernier échange (tronquées)")
        st.code("\n".join(f"{e['heure']} {e['agent']} [{e['type']}] {e['texte']}" for e in events),
                language=None)
    else:
        st.caption("Aucune trace pour cette session ; les journaux complets sont dans data/logs.")
    st.caption("État événementiel sauvegardé")
    st.json(conversation["event_data"], expanded=False)


def _input_bar(conversation: dict[str, Any] | None) -> None:
    """Affiche la barre épinglée en bas de la zone principale : « + » (détails techniques) puis la saisie."""
    with st.bottom:
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            with st.popover("", icon=":material/add:", help="Détails techniques",
                            disabled=st.session_state.busy, key="technical_details"):
                _technical_details(conversation)
            st.chat_input(PLACEHOLDER, key="chat_text", on_submit=_on_chat_submit,
                          disabled=st.session_state.busy)


def _on_example() -> None:
    """Met en file la demande associée à l'exemple cliqué."""
    _queue(EXAMPLES.get(st.session_state.get("examples")))


def _welcome() -> None:
    """Affiche l'accueil d'une nouvelle conversation : titre, exemples cliquables et saisie centrés."""
    st.space("large")
    _, center, _ = st.columns([1, 4, 1])
    with center:
        logo = round_logo()
        if logo is not None:
            with st.container(key="welcome_logo"):
                st.image(logo, width=110, alt="Logo : deux coupes de champagne qui trinquent")
        st.title(WELCOME_TITLE, anchor=False, text_alignment="center")
        st.pills("Exemples de demandes", list(EXAMPLES), key="examples", on_change=_on_example,
                 label_visibility="collapsed", disabled=st.session_state.busy, width="stretch", wrap=True)
        st.chat_input(PLACEHOLDER, key="chat_text", on_submit=_on_chat_submit, disabled=st.session_state.busy)
        st.caption("Le Supervisor coordonne ensuite les agents spécialisés : planning, budget, prestataires et rédaction.",
                   text_alignment="center")


def _banner() -> None:
    """Affiche la bannière en haut de la barre latérale si l'image existe."""
    if BANNER.exists():
        with st.container(key="banner"):
            st.image(str(BANNER), width="stretch", alt="Bannière : guirlande lumineuse, boule disco et coupes de champagne")


def _chat() -> None:
    """Affiche la zone principale : conversation, validations en attente et exécution du message en file."""
    state = st.session_state
    conversation = state.conversation
    if not conversation and not state.queued:
        if state.notice:
            st.error(state.notice)
        _welcome()
        return
    title = _escape(conversation["title"]) if conversation else NEW_TITLE
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("#### " + title)
        if conversation:
            st.badge(STATUS_LABELS[conversation["status"]], color="gray")
    if state.notice:
        st.error(state.notice)
    if state.warning:
        st.warning(state.warning)

    # Saisie déclarée avant l'exécution : elle s'affiche déjà désactivée pendant le traitement.
    _input_bar(conversation)

    # Fil de discussion dans un conteneur à défilement automatique (natif) : il suit le dernier
    # message tant que l'utilisateur est en bas ; dès qu'il fait défiler, il reste où il est, et
    # le suivi reprend quand il revient en bas. La hauteur fixe est requise pour l'activer ; le
    # CSS l'adapte ensuite à la fenêtre (voir STYLE, .st-key-chat_scroll).
    with st.container(height=CHAT_HEIGHT, autoscroll=True, border=False, key="chat_scroll"):
        _conversation_thread(conversation)


def _conversation_thread(conversation: dict[str, Any] | None) -> None:
    """Affiche les messages, la validation en attente et exécute le message en file, dans le fil."""
    state = st.session_state
    pending = pending_input(conversation)
    if conversation:
        messages = conversation["messages"]
        last = state.traces.get(conversation["conversation_id"])
        for index, message in enumerate(messages):
            card, timeline = None, None
            if message["role"] == "assistant":
                # Fil sauvegardé avec chaque réponse ; à défaut (ancien message), celui du dernier tour en mémoire.
                timeline = message_timeline(message)
                if timeline is None and index == len(messages) - 1 and last and last["steps"]:
                    timeline = last
            if (index == len(messages) - 1 and message["role"] == "assistant" and pending
                    and conversation["status"] == "waiting" and message["content"] == pending.get("content")):
                card = {"plan_approval": "Plan à valider", "email_approval": "Brouillon à valider — aucun envoi",
                        "clarification": "Question du Supervisor"}.get(pending["kind"])
            _message(message["role"], message["content"], card=card, timeline=timeline,
                     usage=message_usage(message), key=f"agents_saved_{index}")
        if conversation["status"] == "running" and not state.queued:
            st.warning("Exécution non finalisée : seuls les éléments déjà sauvegardés sont disponibles. "
                       "Vous pouvez envoyer un nouveau message pour reprendre.")
        _pending_controls(conversation)
    if state.queued:
        request = state.queued
        state.queued = None  # retiré avant l'appel : un rerun ne peut pas le rejouer
        _message("user", request)
        try:
            _execute(request)
        finally:
            state.busy = False
        st.rerun()


def render() -> None:
    """Affiche toute l'interface ; point d'entrée de la vue, appelé à chaque passage du script Streamlit.

    Zone gauche : barre latérale native (bannière, puis navigation ; fond légèrement teinté
    via .streamlit/config.toml).
    Zone droite : la conversation avec la saisie épinglée en bas ; une nouvelle conversation
    affiche la saisie au centre avec des exemples.
    """
    _init_state()
    st.html(STYLE)
    with st.sidebar:
        entries = _sidebar()
    _dialogs(entries)
    _chat()
