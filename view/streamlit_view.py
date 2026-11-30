"""Vue Streamlit : couche de présentation au-dessus du contrôleur existant.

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
from datetime import datetime
from pathlib import Path

import streamlit as st

from controller.event_controller import continue_conversation, run_conversation
from dao.conversation_dao import (CONVERSATIONS_DIR, ConversationError, delete_conversation, list_conversations,
                                  load_conversation, rename_conversation)
from model import trace


APP_TITLE = "Event Planner Agent"
NEW_TITLE = "Nouvelle conversation"
PLACEHOLDER = "Décris ton événement ou pose une question…"
RUNNING_LABEL = "Organisation de votre événement en cours…"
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

def pending_input(conversation):
    """Question ou validation en attente, telle que l'orchestrateur l'a sauvegardée."""
    if not conversation:
        return None
    state = conversation.get("event_data") or {}
    workflow = state.get("workflow", state)
    return workflow.get("pending_input") if isinstance(workflow, dict) else None


def to_markdown(text):
    """Rendre un texte du backend lisible : lignes conservées, caractères Markdown neutralisés.

    Seule la mise en forme change (libellés « Clé : » en gras, retraits) ; le contenu est
    affiché tel quel, sans recalcul.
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


def sort_entries(entries):
    """Dernière modification d'abord (le DAO trie par création)."""
    return sorted(entries, key=lambda entry: (datetime.fromisoformat(entry["updated_at"]), entry["conversation_id"]),
                  reverse=True)


def short_date(value):
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return ""


def progress_step(event):
    """(agent, action) lisible d'une trace réelle ; None pour les traces purement techniques."""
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
    return None


def group_steps(steps):
    """Regrouper les étapes consécutives d'un même agent : une bulle par prise de parole."""
    groups = []
    for agent, action in steps:
        if groups and groups[-1][0] == agent:
            groups[-1][1].append(action)
        else:
            groups.append((agent, [action]))
    return groups


def timeline_label(steps, seconds, failed):
    """Ligne unique affichée une fois le tour terminé (durée mesurée, agents et étapes réels)."""
    agents, count = len({agent for agent, _ in steps}), len(steps)
    duration = f"{max(1, round(seconds))} s"
    head = f"Échec après {duration}" if failed else f"Organisation terminée en {duration}"
    return (f"{head} · {agents} agent{'s' if agents > 1 else ''} · "
            f"{count} étape{'s' if count > 1 else ''}")


def _escape(text):
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def history_signature(directory=None):
    """Noms et dates des fichiers : relire le dossier seulement s'il a changé."""
    root = Path(directory) if directory is not None else CONVERSATIONS_DIR
    try:
        with os.scandir(root) as entries:
            return tuple(sorted((entry.name, entry.stat().st_mtime_ns) for entry in entries
                                if entry.name.endswith(".json")))
    except OSError:
        return ()


# ##### État d'interface #####

def _directory():
    return st.session_state.get("conversations_dir")


def _init_state():
    state = st.session_state
    if "conversation" in state:
        return
    state.update(conversation=None, busy=False, queued=None, notice=None, traces={}, history=None, dialog=None)
    # Un rechargement du navigateur rouvre la conversation active, sans aucun appel LLM.
    conversation_id = st.query_params.get("c")
    if conversation_id:
        try:
            state.conversation = load_conversation(conversation_id, _directory())
        except ConversationError as error:
            state.notice = str(error)


def _history():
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


def _new_conversation():
    if st.session_state.busy:
        return
    st.session_state.conversation = None
    st.session_state.notice = None
    st.query_params.clear()


def _open_conversation(conversation_id):
    state = st.session_state
    if state.busy or (state.conversation and state.conversation["conversation_id"] == conversation_id):
        return
    try:
        state.conversation = load_conversation(conversation_id, _directory())
        state.notice = None
        st.query_params["c"] = conversation_id
    except ConversationError as error:
        state.notice = str(error)


MENU_OPTIONS = {"rename": ":material/edit: Renommer", "delete": ":material/delete: Supprimer"}


def _on_menu(conversation_id):
    """Le menu « ⋯ » ouvre une boîte de dialogue ; rien n'est modifié sans confirmation."""
    choice = st.session_state.get("menu_" + conversation_id)
    if choice in MENU_OPTIONS and not st.session_state.busy:
        st.session_state.dialog = (choice, conversation_id)


def _close_dialog():
    st.session_state.dialog = None


def _is_active(conversation_id):
    conversation = st.session_state.conversation
    return bool(conversation) and conversation["conversation_id"] == conversation_id


@st.dialog("Renommer la conversation", on_dismiss=_close_dialog)
def _rename_dialog(conversation_id, title):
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
def _delete_dialog(conversation_id, title):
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


def _dialogs(entries):
    dialog = st.session_state.dialog
    if not dialog or st.session_state.busy:
        return
    kind, conversation_id = dialog
    entry = next((item for item in entries if item["conversation_id"] == conversation_id), None)
    if entry is None:  # supprimée entre-temps (autre onglet, terminal)
        _close_dialog()
        return
    (_rename_dialog if kind == "rename" else _delete_dialog)(conversation_id, entry["title"])


def _queue(text):
    """Mettre un message en file : exécuté une seule fois, au prochain passage du script."""
    state = st.session_state
    if state.busy or not isinstance(text, str) or not text.strip():
        return
    state.update(queued=text, busy=True, notice=None)


def _on_chat_submit():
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


def _sidebar():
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
def round_logo(size=256, threshold=60):
    """Logo du projet dans un disque violet (palette de la bannière) ; None si le fichier manque."""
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


def agent_avatar(agent):
    """Avatar d'un agent : le logo rond pour l'orchestrateur, une icône Material pour les autres."""
    if agent == "Supervisor":
        logo = round_logo()
        if logo is not None:
            return logo
    return AGENT_ICONS.get(agent, DEFAULT_ICON)


def bubble_markdown(agent, actions):
    """Nom coloré puis actions, dans un seul bloc Markdown : interligne serré dans la bulle."""
    lines = [f":{AGENT_COLORS.get(agent, 'gray')}[**{_escape(agent)}**]", *map(_escape, actions)]
    return "  \n".join(lines)


def _timeline(last):
    """Fil des agents du dernier tour, replié sur une ligne ; un clic l'ouvre."""
    status = st.container(key="agents_saved").status(
        timeline_label(last["steps"], last["seconds"], last["failed"]), type="compact",
        state="error" if last["failed"] else "complete", expanded=False)
    for agent, actions in group_steps(last["steps"]):
        status.chat_message(agent, avatar=agent_avatar(agent)).markdown(bubble_markdown(agent, actions))


def _message(role, content, *, card=None, timeline=None):
    avatar = agent_avatar("Supervisor") if role == "assistant" else None
    with st.chat_message(role, avatar=avatar):
        if timeline:
            _timeline(timeline)
        if card:
            with st.container(border=True):
                st.caption(card)
                st.markdown(to_markdown(content))
        else:
            st.markdown(to_markdown(content))


def _pending_controls(conversation):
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
    left, right = st.columns(2)
    left.button(approve, type="primary", width="stretch", on_click=_queue, args=(APPROVE,),
                key=f"approve_{pending['kind']}")
    right.button(refuse, width="stretch", on_click=_queue, args=(REFUSE,), key=f"refuse_{pending['kind']}")
    st.caption("Pour demander une modification, décrivez-la dans la zone de saisie. "
               "Rien n'est approuvé sans votre clic ; aucun email n'est envoyé.")


def _execute(request):
    """Un tour synchrone via le contrôleur existant ; chaque trace réelle s'ajoute au fil des agents."""
    state = st.session_state
    events, shown, current = [], [], {"agent": None, "slot": None, "actions": []}
    start = time.monotonic()
    with st.chat_message("assistant", avatar=agent_avatar("Supervisor")):
        status = st.container(key="agents_live").status(f":shimmer[{RUNNING_LABEL}]", type="compact", expanded=True)

        def listen(event):
            events.append({key: event.get(key) for key in ("heure", "agent", "type")}
                          | {"texte": trace.reduce_text(event.get("texte", ""), 300)})
            step = progress_step(event)
            if not step or (shown and shown[-1] == list(step)):
                return
            shown.append(list(step))
            if current["agent"] != step[0]:  # un autre agent prend la parole : nouvelle bulle
                bubble = status.chat_message(step[0], avatar=agent_avatar(step[0]))
                current.update(agent=step[0], slot=bubble.empty(), actions=[])
            current["actions"].append(step[1])
            current["slot"].markdown(bubble_markdown(step[0], current["actions"]))

        previous = getattr(trace, "_listenner", None)
        conversation = state.conversation
        with _RUN_LOCK:
            trace.define_listenner(listen)
            try:
                if conversation is None:
                    result = run_conversation(request, directory=_directory())
                else:
                    result = continue_conversation(conversation, request, directory=_directory())
            except ConversationError as error:
                result = error.conversation  # résultat en mémoire si la sauvegarde finale a échoué
                state.notice = str(error)
            finally:
                trace.define_listenner(previous)
        seconds = time.monotonic() - start
        failed = result is None or result["status"] in ("error", "interrupted")
        status.update(label=timeline_label(shown, seconds, failed),
                      state="error" if failed else "complete", expanded=False)
    if result is not None:
        state.conversation = result
        state.traces[result["conversation_id"]] = {"events": events, "steps": shown, "failed": failed,
                                                   "seconds": seconds}
        st.query_params["c"] = result["conversation_id"]


def _technical_details(conversation):
    """Contenu du bouton « + » : traces tronquées du dernier échange et état sauvegardé."""
    if not conversation:
        st.caption("Aucune conversation ouverte.")
        return
    events = (st.session_state.traces.get(conversation["conversation_id"]) or {}).get("events")
    if events:
        st.caption("Traces du dernier échange (tronquées)")
        st.code("\n".join(f"{e['heure']} {e['agent']} [{e['type']}] {e['texte']}" for e in events),
                language=None)
    else:
        st.caption("Aucune trace pour cette session ; les journaux complets sont dans data/logs.")
    st.caption("État événementiel sauvegardé")
    st.json(conversation["event_data"], expanded=False)


def _input_bar(conversation):
    """Barre épinglée en bas de la zone principale : « + » (détails techniques) puis la saisie."""
    with st.bottom:
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            with st.popover("", icon=":material/add:", help="Détails techniques",
                            disabled=st.session_state.busy, key="technical_details"):
                _technical_details(conversation)
            st.chat_input(PLACEHOLDER, key="chat_text", on_submit=_on_chat_submit,
                          disabled=st.session_state.busy)


def _on_example():
    _queue(EXAMPLES.get(st.session_state.get("examples")))


def _welcome():
    """Nouvelle conversation : titre, exemples cliquables et saisie centrés dans la page."""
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


def _banner():
    if BANNER.exists():
        with st.container(key="banner"):
            st.image(str(BANNER), width="stretch", alt="Bannière : guirlande lumineuse, boule disco et coupes de champagne")


def _chat():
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

    # Saisie déclarée avant l'exécution : elle s'affiche déjà désactivée pendant le traitement.
    _input_bar(conversation)

    pending = pending_input(conversation)
    if conversation:
        messages = conversation["messages"]
        last = state.traces.get(conversation["conversation_id"])
        for index, message in enumerate(messages):
            card, timeline = None, None
            if index == len(messages) - 1 and message["role"] == "assistant" and last and last["steps"]:
                timeline = last
            if (index == len(messages) - 1 and message["role"] == "assistant" and pending
                    and conversation["status"] == "waiting" and message["content"] == pending.get("content")):
                card = {"plan_approval": "Plan à valider", "email_approval": "Brouillon à valider — aucun envoi",
                        "clarification": "Question du Supervisor"}.get(pending["kind"])
            _message(message["role"], message["content"], card=card, timeline=timeline)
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


def render():
    """Point d'entrée de la vue ; appelé à chaque passage du script Streamlit.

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
