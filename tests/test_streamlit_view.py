"""Interface Streamlit : AppTest sans navigateur, LLM simulés, réseau bloqué (conftest)."""
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from controller import event_controller as controller
from dao import conversation_dao as dao
from model import agent as agent_module, trace
from model.event_orchestrator import create_orchestrator
from model.event_state import EventRun
from view import streamlit_view as view


APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


class FakeOrchestrator:
    """Substitut du Supervisor : émet de vraies traces et renvoie un état choisi par le test."""

    def __init__(self, response="Voici le résultat", *, status="success", event_data=None, actions=(), error=None):
        self.response, self.last_status, self.actions, self.error = response, status, actions, error
        self.event_data, self.event_details, self.calls = event_data or {}, {}, []

    def run(self, request, *, event_data=None, messages=None, interactive=False):
        self.calls.append({"request": request, "event_data": event_data, "messages": messages, "interactive": interactive})
        trace.tracer("Supervisor", "DEMANDE", "contexte")
        for action in self.actions:
            trace.action("Supervisor", action)
        if self.error:
            raise self.error
        trace.tracer("Supervisor", "INFO", f"État : {self.last_status}")
        return self.response


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    """La boucle asyncio de Streamlit crée une paire de sockets locale sous Windows ;
    toute autre connexion reste refusée par `no_network`."""
    blocked = socket.socket.connect

    def connect(self, address, *args, **kwargs):
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return socket._socket.socket.connect(self, address)
        return blocked(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def ui(monkeypatch, tmp_path):
    """Application de test ; `factory` compte chaque création d'orchestrateur (donc chaque tour LLM)."""
    monkeypatch.setattr(trace.console, "print", Mock())
    holder = SimpleNamespace(orchestrator=FakeOrchestrator())
    factory = Mock(side_effect=lambda **kwargs: holder.orchestrator)
    monkeypatch.setattr(controller, "_create_orchestrator", factory)
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["conversations_dir"] = str(tmp_path)
    app.run()
    return SimpleNamespace(app=app, factory=factory, holder=holder, directory=tmp_path)


def send(app, text):
    app.chat_input(key="chat_text").set_value(text).run()
    return app


def chat_texts(app):
    """Conversation principale (vous / Supervisor), sans les bulles des agents du fil replié."""
    texts = []
    for message in app.chat_message:
        if message.name not in ("user", "assistant"):
            continue
        nested = sum(len(inner.markdown) for inner in message.chat_message)
        texts.append((message.name, "\n".join(block.value for block in list(message.markdown)[nested:])))
    return texts


def agent_timeline(app):
    """Fil des agents : (agent, actions) ; une bulle = un seul bloc Markdown (nom puis actions)."""
    timeline = []
    for message in app.chat_message:
        if message.name in ("user", "assistant"):
            continue
        assert len(message.markdown) == 1  # interligne serré : tout dans un seul bloc
        timeline.append((message.name, message.markdown[0].value.split("  " + chr(10))[1:]))
    return timeline


def saved(directory):
    return dao.list_conversations(directory)["conversations"]


def call(name, **args):
    return SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def tool_response(*calls):
    return SimpleNamespace(content=None, tool_calls=list(calls))


def text_response(text):
    return SimpleNamespace(content=text, tool_calls=[])


# ##### Fonctions de présentation #####

def test_markdown_escapes_backend_text_and_keeps_lines():
    rendered = view.to_markdown("Résultat consolidé.\nSalle : *Le Hangar* $10\n  Formule : buffet\n\nCoût : 1 200 €")
    lines = rendered.split("\n")
    assert lines[0] == "**Résultat consolidé.**  "
    assert lines[1] == "**Salle :** \\*Le Hangar\\* \\$10  "
    assert lines[2].startswith("&emsp;Formule : buffet") and lines[3] == ""
    assert "1 200 €" in rendered
    assert view.to_markdown("Combien de personnes ?") == "Combien de personnes ?"


def test_progress_steps_name_each_agent_from_real_trace_events():
    step = lambda agent, kind, text: view.progress_step({"agent": agent, "type": kind, "texte": text})
    assert step("Supervisor", "DEMANDE", "{}") == ("Supervisor", "analyse la demande")
    assert step("planning agent", "DEMANDE", "x") == ("Planning Agent", "reçoit sa mission")
    assert step("Supervisor", "ACTION", "budgetary_agent : {'instruction': 'x'}") \
        == ("Supervisor", "délègue au Budgetary Agent : répartition du budget")
    assert step("Supervisor", "ACTION", "decision_making_agent : {'instruction': 'x', 'category': 'venue'}") \
        == ("Supervisor", "délègue au Decision-Making Agent : recherche d'une salle")
    assert step("decision making agent", "ACTION", "get_caterers : {}") \
        == ("Decision-Making Agent", "consulte le catalogue des traiteurs")
    assert step("writer agent", "ACTION", "ask_user : {}") == ("Writer Agent", "soumet le brouillon à votre validation")
    assert step("budgetary agent", "RESPONSE", "{...}") == ("Budgetary Agent", "rend son résultat")
    assert step("Supervisor", "OBSERV", "{...}") is None and step("Supervisor", "THINk", "...") is None


def test_each_agent_has_its_own_color_and_icon():
    agents = set(view.AGENT_LABELS.values())
    assert set(view.AGENT_COLORS) == set(view.AGENT_ICONS) == agents
    assert len(set(view.AGENT_COLORS.values())) == len(set(view.AGENT_ICONS.values())) == len(agents)


def test_steps_are_grouped_by_speaking_agent_and_summarised_in_one_line():
    steps = [["Supervisor", "analyse la demande"], ["Supervisor", "délègue au Planning Agent : date et horaires"],
             ["Planning Agent", "reçoit sa mission"], ["Planning Agent", "calcule une date"],
             ["Supervisor", "termine l'orchestration"]]
    assert view.group_steps(steps) == [
        ("Supervisor", ["analyse la demande", "délègue au Planning Agent : date et horaires"]),
        ("Planning Agent", ["reçoit sa mission", "calcule une date"]),
        ("Supervisor", ["termine l'orchestration"])]
    assert view.timeline_label(steps, 11.6, False) == "Organisation terminée en 12 s · 2 agents · 5 étapes"
    assert view.timeline_label(steps[:1], 0.2, True) == "Échec après 1 s · 1 agent · 1 étape"


def test_history_is_sorted_by_last_modification():
    entries = [{"conversation_id": "a", "updated_at": "2026-11-01T10:00:00+00:00"},
               {"conversation_id": "b", "updated_at": "2026-11-03T10:00:00+00:00"}]
    assert [entry["conversation_id"] for entry in view.sort_entries(entries)] == ["b", "a"]


# ##### Scénario A — nouvelle conversation #####

def test_new_conversation_calls_supervisor_saves_and_lists(ui):
    app = ui.app
    assert not app.exception and any(block.value == "### Event Planner Agent" for block in app.markdown)
    assert "Aucune conversation" in " ".join(caption.value for caption in app.caption)
    send(app, "Une soirée à Namur pour 100 personnes")
    assert not app.exception
    ui.factory.assert_called_once()
    call_args = ui.holder.orchestrator.calls[0]
    assert call_args["request"] == "Une soirée à Namur pour 100 personnes" and call_args["interactive"] is True
    assert chat_texts(app) == [("user", "Une soirée à Namur pour 100 personnes"), ("assistant", "Voici le résultat")]
    entries = saved(ui.directory)
    assert len(entries) == 1 and entries[0]["status"] == "completed"
    assert app.button(key="open_" + entries[0]["conversation_id"]).label == "Une soirée à Namur pour 100 personnes"
    assert entries[0]["conversation_id"] in app.query_params["c"]
    # Nouvelle conversation : chat vide, ancienne conservée, aucun appel ni fichier créé.
    app.button(key="new_conversation").click().run()
    assert chat_texts(app) == [] and len(saved(ui.directory)) == 1 and ui.factory.call_count == 1


# ##### Scénario B — reprise #####

def test_resume_existing_conversation_continues_with_saved_context(ui):
    conversation = dao.create_conversation("Une fête à Dinant")
    conversation["messages"].append({"role": "assistant", "content": "Salle : La Citadelle"})
    conversation["status"] = "partial"
    conversation["event_data"] = {"results": {"venue": {"id": "salle_001"}}}
    dao.save_conversation(conversation, ui.directory)
    app = ui.app
    app.run()
    app.button(key="open_" + conversation["conversation_id"]).click().run()
    assert ui.factory.call_count == 0
    assert chat_texts(app) == [("user", "Une fête à Dinant"), ("assistant", "Salle : La Citadelle")]
    send(app, "Ajoute un traiteur")
    sent = ui.holder.orchestrator.calls[0]
    assert sent["event_data"] == {"results": {"venue": {"id": "salle_001"}}}
    assert [message["content"] for message in sent["messages"]] == ["Une fête à Dinant", "Salle : La Citadelle"]
    reloaded = dao.load_conversation(conversation["conversation_id"], ui.directory)
    assert [message["content"] for message in reloaded["messages"]][-2:] == ["Ajoute un traiteur", "Voici le résultat"]
    assert len(saved(ui.directory)) == 1


# ##### Scénarios C et D — avec et sans budget #####

def test_budget_steps_and_backend_amounts_are_displayed_verbatim(ui):
    summary = "Résultat consolidé.\nBudget total : 10 000,00 €\nSous-total connu TTC : 7 450,00 €"
    ui.holder.orchestrator = FakeOrchestrator(summary, actions=[
        "budgetary_agent : {'instruction': 'Répartir 10000'}",
        "decision_making_agent : {'instruction': 'x', 'category': 'venue'}"])
    send(ui.app, "Soirée à Namur, 100 personnes, budget 10 000 €")
    assert agent_timeline(ui.app) == [("Supervisor", [
        "analyse la demande", "délègue au Budgetary Agent : répartition du budget",
        "délègue au Decision-Making Agent : recherche d'une salle", "termine l'orchestration"])]
    status = ui.app.status[0]
    assert status.label.startswith("Organisation terminée en ") and status.label.endswith(" · 1 agent · 4 étapes")
    assert "**Sous-total connu TTC :** 7 450,00 €" in chat_texts(ui.app)[-1][1]


def test_without_budget_no_budgetary_step(ui):
    ui.holder.orchestrator = FakeOrchestrator("Résultat consolidé.\nSalle : Le Hangar", actions=[
        "decision_making_agent : {'category': 'venue'}"])
    send(ui.app, "Soirée à Namur, 100 personnes")
    steps = [action for _, actions in agent_timeline(ui.app) for action in actions]
    assert steps and not any("Budgetary" in step for step in steps) and saved(ui.directory)[0]["status"] == "completed"


# ##### Scénarios E et F — vrai Supervisor, LLM simulé #####

@pytest.fixture
def real_supervisor(ui, monkeypatch):
    monkeypatch.setattr(controller, "_create_orchestrator", lambda **kwargs: create_orchestrator())
    seen = []
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))
    return SimpleNamespace(seen=seen, patch=lambda function: monkeypatch.setattr(agent_module, "chat", function))


def test_clarification_is_shown_answered_and_resumed(ui, real_supervisor):
    def simulated(messages, agent=None, **kwargs):
        real_supervisor.seen.append(messages[-1]["content"] if messages else "")
        if len(real_supervisor.seen) == 1:
            return tool_response(call("clarify", question="Combien de personnes participeront ?"))
        return text_response("Merci, 100 personnes : c'est noté.")

    real_supervisor.patch(simulated)
    app = ui.app
    send(app, "Organise une soirée à Namur")
    assert chat_texts(app)[-1] == ("assistant", "Combien de personnes participeront ?")
    assert any("Question du Supervisor" in caption.value for caption in app.caption)
    assert any("attend votre réponse" in caption.value for caption in app.caption)
    entry = saved(ui.directory)[0]
    assert entry["status"] == "waiting"
    send(app, "100")
    assert chat_texts(app)[-1] == ("assistant", "Merci, 100 personnes : c'est noté.")
    state = dao.load_conversation(entry["conversation_id"], ui.directory)
    assert state["event_data"]["workflow"]["pending_input"] is None and len(state["messages"]) == 4
    assert len(real_supervisor.seen) == 2  # reprise sans recommencer l'organisation


@pytest.fixture
def organized_conversation(ui):
    run = EventRun("Une soirée à Namur", interactive=True)
    run.event_data["requirements"].update(city="Namur", location_scope="city")
    run.event_data["results"].update(
        venue={"id": "salle_076"}, catering={"id": "traiteur_098", "formula_id": "formule_04"},
        providers=[{"id": "005", "kit_id": 2}],
        planning={"start": "2026-12-11T19:00", "end": "2026-12-11T23:00"})
    run.event_data["tasks"] = {task: {"status": "success"} for task in ("venue", "catering", "provider", "planning")}
    conversation = dao.create_conversation("Une soirée à Namur")
    conversation["messages"].append({"role": "assistant", "content": "Résultat consolidé."})
    conversation["status"], conversation["event_data"] = "completed", run.event_data
    dao.save_conversation(conversation, ui.directory)
    ui.app.run()
    ui.app.button(key="open_" + conversation["conversation_id"]).click().run()
    return conversation


@pytest.mark.parametrize("approved", [True, False])
def test_writer_plan_and_email_approval_with_buttons(ui, real_supervisor, organized_conversation, approved):
    draft = "Objet : Devis traiteur\nBonjour,\nPouvez-vous nous envoyer un devis ?"

    def simulated(messages, agent=None, **kwargs):
        real_supervisor.seen.append(agent)
        if agent == "Supervisor":
            return tool_response(call("writer_agent", instruction="Rédiger le mail demandé."))
        return tool_response(call("ask_user", message=draft))

    real_supervisor.patch(simulated)
    app, cid = ui.app, organized_conversation["conversation_id"]
    send(app, "Génère le mail pour le traiteur.")
    assert any("Plan à valider" in caption.value for caption in app.caption)
    app.button(key="approve_plan_approval").click().run()
    assert real_supervisor.seen[-1] == "writer agent"
    timeline = agent_timeline(app)
    writer = [actions for agent, actions in timeline if agent == "Writer Agent"]
    assert writer and "soumet le brouillon à votre validation" in writer[0]
    assert any("Brouillon à valider" in caption.value for caption in app.caption)
    assert "Pouvez-vous nous envoyer un devis ?" in chat_texts(app)[-1][1]
    state = dao.load_conversation(cid, ui.directory)
    assert state["event_data"]["workflow"]["pending_input"]["kind"] == "email_approval"
    assert state["event_data"]["results"]["documents"] == []  # rien d'approuvé sans clic
    count = len(real_supervisor.seen)
    app.button(key="approve_email_approval" if approved else "refuse_email_approval").click().run()
    assert len(real_supervisor.seen) == count  # validation sans nouvel appel LLM
    state = dao.load_conversation(cid, ui.directory)
    document = state["event_data"]["results"]["documents"][0]
    assert document["content"] == draft and document["approved"] is approved
    assert [message["content"] for message in state["messages"]][2::2] == ["Génère le mail pour le traiteur.", "oui",
                                                                           "oui" if approved else "non"]
    assert not any(button.key and button.key.startswith("approve_") for button in app.button)


# ##### Scénario G — navigation et reruns #####

def test_navigation_and_reruns_trigger_no_llm_call_nor_duplicate(ui):
    app = ui.app
    send(app, "Première soirée")
    app.button(key="new_conversation").click().run()
    send(app, "Deuxième soirée")
    assert ui.factory.call_count == 2
    first, second = sorted(saved(ui.directory), key=lambda entry: entry["created_at"])
    files = {path.name: path.stat().st_mtime_ns for path in ui.directory.iterdir()}
    for _ in range(2):
        app.button(key="open_" + first["conversation_id"]).click().run()
        assert chat_texts(app) == [("user", "Première soirée"), ("assistant", "Voici le résultat")]
        app.button(key="open_" + second["conversation_id"]).click().run()
        app.run()
        assert chat_texts(app) == [("user", "Deuxième soirée"), ("assistant", "Voici le résultat")]
    assert ui.factory.call_count == 2
    assert {path.name: path.stat().st_mtime_ns for path in ui.directory.iterdir()} == files


def test_reload_restores_active_conversation_from_url_without_running(ui):
    send(ui.app, "Une soirée")
    cid = saved(ui.directory)[0]["conversation_id"]
    fresh = AppTest.from_file(APP, default_timeout=30)
    fresh.session_state["conversations_dir"] = str(ui.directory)
    fresh.query_params["c"] = cid
    fresh.run()
    assert chat_texts(fresh) == [("user", "Une soirée"), ("assistant", "Voici le résultat")]
    assert ui.factory.call_count == 1


def test_pending_validation_is_not_repeated_after_navigation(ui):
    pending = {"workflow": {"pending_input": {"kind": "plan_approval", "content": "Plan à approuver ?", "revision": 0}}}
    ui.holder.orchestrator = FakeOrchestrator("Plan à approuver ?", status="waiting", event_data=pending)
    send(ui.app, "Organise et écris un mail")
    cid = saved(ui.directory)[0]["conversation_id"]
    ui.app.button(key="new_conversation").click().run()
    ui.app.button(key="open_" + cid).click().run()
    assert ui.app.button(key="approve_plan_approval")  # toujours proposée, une seule fois
    assert sum(1 for button in ui.app.button if button.key == "approve_plan_approval") == 1
    assert ui.factory.call_count == 1


# ##### Scénario H — erreurs #####

@pytest.mark.parametrize("orchestrator", [FakeOrchestrator(error=RuntimeError("clé secrète sk-123")),
                                          FakeOrchestrator(response="")])
def test_llm_error_or_invalid_output_is_readable_and_recoverable(ui, orchestrator):
    ui.holder.orchestrator = orchestrator
    send(ui.app, "Une soirée")
    assert not ui.app.exception
    assert ui.app.status[0].label.startswith("Échec après")
    message = chat_texts(ui.app)[-1][1]
    assert "Exécution interrompue" in message and "sk-123" not in message
    entry = saved(ui.directory)[0]
    assert entry["status"] == "error"
    ui.holder.orchestrator = FakeOrchestrator("Reprise réussie")
    send(ui.app, "Réessaie")
    assert chat_texts(ui.app)[-1] == ("assistant", "Reprise réussie")
    assert saved(ui.directory)[0]["status"] == "completed"


def test_storage_error_is_shown_and_chat_stays_usable(ui, monkeypatch):
    real_save = controller.save_conversation
    calls = []

    def failing(conversation, directory=None):
        calls.append(1)
        if len(calls) == 2:
            raise dao.ConversationError("Impossible d'écrire la conversation ; vérifiez le dossier et ses permissions.")
        return real_save(conversation, directory)

    monkeypatch.setattr(controller, "save_conversation", failing)
    send(ui.app, "Une soirée")
    assert "Impossible d'écrire la conversation" in ui.app.error[0].value
    assert chat_texts(ui.app)[-1] == ("assistant", "Voici le résultat")  # résultat en mémoire conservé
    assert not ui.app.chat_input(key="chat_text").disabled


# ##### Renommer et supprimer #####

def test_dao_rename_and_delete(tmp_path):
    conversation = dao.create_conversation("Ancien titre")
    conversation["messages"].append({"role": "assistant", "content": "Réponse"})
    dao.save_conversation(conversation, tmp_path)
    renamed = dao.rename_conversation(conversation["conversation_id"], "  Soirée   de Noël  ", tmp_path)
    reloaded = dao.load_conversation(conversation["conversation_id"], tmp_path)
    assert renamed["title"] == reloaded["title"] == "Soirée de Noël"
    assert reloaded["messages"] == conversation["messages"] and reloaded["event_data"] == conversation["event_data"]
    with pytest.raises(dao.ConversationError):
        dao.rename_conversation(conversation["conversation_id"], "   ", tmp_path)
    dao.delete_conversation(conversation["conversation_id"], tmp_path)
    assert dao.list_conversations(tmp_path)["conversations"] == []
    with pytest.raises(dao.ConversationError):
        dao.delete_conversation(conversation["conversation_id"], tmp_path)
    with pytest.raises(dao.ConversationError):
        dao.delete_conversation("../main", tmp_path)


def test_menu_renames_active_conversation_without_llm_call(ui):
    send(ui.app, "Une soirée")
    cid = saved(ui.directory)[0]["conversation_id"]
    app = ui.app
    app.menu_button(key="menu_" + cid).set_value("rename").run()
    app.text_input(key="rename_title").set_value("Soirée de Noël")
    next(button for button in app.button if button.label == "Renommer").click().run()
    assert saved(ui.directory)[0]["title"] == "Soirée de Noël"
    assert app.button(key="open_" + cid).label == "Soirée de Noël"
    assert any(block.value == "#### Soirée de Noël" for block in app.markdown)
    assert ui.factory.call_count == 1


def test_menu_deletes_only_after_confirmation(ui):
    send(ui.app, "Première")
    ui.app.button(key="new_conversation").click().run()
    send(ui.app, "Deuxième")
    first, second = sorted(saved(ui.directory), key=lambda entry: entry["created_at"])
    app = ui.app
    app.menu_button(key="menu_" + second["conversation_id"]).set_value("delete").run()
    app.button(key="delete_cancel").click().run()
    assert len(saved(ui.directory)) == 2
    app.menu_button(key="menu_" + second["conversation_id"]).set_value("delete").run()
    app.button(key="delete_confirm").click().run()
    assert [entry["conversation_id"] for entry in saved(ui.directory)] == [first["conversation_id"]]
    assert chat_texts(app) == []  # la conversation active supprimée laisse un chat vide
    assert not any(button.key == "open_" + second["conversation_id"] for button in app.button)
    assert ui.factory.call_count == 2


# ##### Nouvelle conversation : accueil centré #####

def test_new_conversation_shows_banner_title_examples_and_centered_input(ui):
    app = ui.app
    assert view.BANNER.exists() and len(app.sidebar.image) == 1
    assert len(app.main.image) == 1  # logo rond au-dessus du titre
    assert [title.value for title in app.title] == ["Organiser votre événement"]
    assert app.pills(key="examples").options == [label.split(": ", 1)[1] for label in view.EXAMPLES]
    assert app.chat_input(key="chat_text").placeholder == view.PLACEHOLDER
    assert len(app.main.chat_input) == 1  # saisie dans la page (au centre), pas épinglée en bas
    assert ui.factory.call_count == 0


def test_clicking_an_example_sends_it_as_first_message(ui):
    label, request = next(iter(view.EXAMPLES.items()))
    app = ui.app
    app.pills(key="examples").set_value(label).run()
    assert ui.holder.orchestrator.calls[0]["request"] == request
    assert chat_texts(app) == [("user", request), ("assistant", "Voici le résultat")]
    assert not app.title and len(app.sidebar.image) == 1  # bannière à gauche conservée, accueil masqué
    assert len(app.chat_input) == 1 and len(app.main.chat_input) == 0  # saisie épinglée en bas
    assert saved(ui.directory)[0]["title"] == request


# ##### Logo de l'orchestrateur #####

def test_round_logo_is_the_orchestrator_avatar_and_other_agents_keep_their_icons():
    logo = view.round_logo()
    assert view.LOGO.exists() and logo.size == (256, 256) and logo.mode == "RGBA"
    assert logo.getpixel((0, 0))[3] == 0 and logo.getpixel((128, 6))[3] == 255  # disque, coins transparents
    assert view.agent_avatar("Supervisor") is logo
    assert view.agent_avatar("Planning Agent") == view.AGENT_ICONS["Planning Agent"]
    assert view.bubble_markdown("Planning Agent", ["calcule une date", "rend son résultat"]) \
        == ":blue[**Planning Agent**]  \ncalcule une date  \nrend son résultat"
