"""Teste l'interface Streamlit avec AppTest, sans navigateur, LLM simulés et réseau bloqué (conftest).

Couvre les fonctions de présentation de `view.streamlit_view`, les scénarios de conversation
(nouvelle, reprise, validations, erreurs), le renommage, la suppression et le verrouillage optimiste.
"""

import json
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any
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

    def __init__(self, response: str = "Voici le résultat", *, status: str = "success",
                 event_data: dict[str, Any] | None = None, actions: tuple[str, ...] | list[str] = (),
                 error: Exception | None = None) -> None:
        """Mémorise la réponse, le statut, l'état, les actions à tracer et l'erreur éventuelle à lever."""
        self.response, self.last_status, self.actions, self.error = response, status, actions, error
        self.event_data, self.event_details, self.calls = event_data or {}, {}, []

    def run(self, request: str, *, event_data: dict[str, Any] | None = None,
            messages: list[dict[str, Any]] | None = None, interactive: bool = False) -> str:
        """Enregistre l'appel, émet les traces prévues puis renvoie la réponse ou lève l'erreur."""
        self.calls.append({"request": request, "event_data": event_data, "messages": messages, "interactive": interactive})
        trace.tracer("Supervisor", "DEMANDE", "contexte")
        for action in self.actions:
            trace.action("Supervisor", action)
        if self.error:
            raise self.error
        trace.tracer("Supervisor", "INFO", f"État : {self.last_status}")
        return self.response


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Autorise les seules connexions locales nécessaires à Streamlit.

    La boucle asyncio de Streamlit crée une paire de sockets locale sous Windows ;
    toute autre connexion reste refusée par `no_network`.
    """
    blocked = socket.socket.connect

    def connect(self: socket.socket, address: Any, *args: Any, **kwargs: Any) -> Any:
        """Laisse passer les connexions vers 127.0.0.1 ou ::1 et délègue les autres au blocage existant."""
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return socket._socket.socket.connect(self, address)
        return blocked(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def ui(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Prépare l'application de test ; `factory` compte chaque création d'orchestrateur (chaque tour LLM)."""
    monkeypatch.setattr(trace.console, "print", Mock())
    holder = SimpleNamespace(orchestrator=FakeOrchestrator())
    factory = Mock(side_effect=lambda **kwargs: holder.orchestrator)
    monkeypatch.setattr(controller, "_create_orchestrator", factory)
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["conversations_dir"] = str(tmp_path)
    app.run()
    return SimpleNamespace(app=app, factory=factory, holder=holder, directory=tmp_path)


def send(app: AppTest, text: str) -> AppTest:
    """Saisit un message dans la zone de saisie, relance le script et renvoie l'application."""
    app.chat_input(key="chat_text").set_value(text).run()
    return app


def chat_texts(app: AppTest) -> list[tuple[str, str]]:
    """Renvoie la conversation principale (vous / Supervisor), sans les bulles des agents du fil replié."""
    texts = []
    for message in app.chat_message:
        if message.name not in ("user", "assistant"):
            continue
        nested = sum(len(inner.markdown) for inner in message.chat_message)
        texts.append((message.name, "\n".join(block.value for block in list(message.markdown)[nested:])))
    return texts


def agent_timeline(app: AppTest) -> list[tuple[str, list[str]]]:
    """Renvoie le fil des agents : (agent, actions) ; une bulle = un seul bloc Markdown (nom puis actions)."""
    timeline = []
    for message in app.chat_message:
        if message.name in ("user", "assistant"):
            continue
        assert len(message.markdown) == 1  # interligne serré : tout dans un seul bloc
        timeline.append((message.name, message.markdown[0].value.split("  " + chr(10))[1:]))
    return timeline


def saved(directory: Path) -> list[dict[str, Any]]:
    """Renvoie les résumés des conversations enregistrées dans le dossier."""
    return dao.list_conversations(directory)["conversations"]


def call(name: str, **args: Any) -> SimpleNamespace:
    """Construit un faux appel d'outil au format du client LLM."""
    return SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def tool_response(*calls: SimpleNamespace) -> SimpleNamespace:
    """Construit une fausse réponse LLM qui ne contient que des appels d'outils."""
    return SimpleNamespace(content=None, tool_calls=list(calls))


def text_response(text: str) -> SimpleNamespace:
    """Construit une fausse réponse LLM textuelle, sans appel d'outil."""
    return SimpleNamespace(content=text, tool_calls=[])


# ##### Fonctions de présentation #####

def test_markdown_escapes_backend_text_and_keeps_lines() -> None:
    """Vérifie que to_markdown neutralise le Markdown, conserve les lignes et met les libellés en gras."""
    rendered = view.to_markdown("Résultat consolidé.\nSalle : *Le Hangar* $10\n  Formule : buffet\n\nCoût : 1 200 €")
    lines = rendered.split("\n")
    assert lines[0] == "**Résultat consolidé.**  "
    assert lines[1] == "**Salle :** \\*Le Hangar\\* \\$10  "
    assert lines[2].startswith("&emsp;Formule : buffet") and lines[3] == ""
    assert "1 200 €" in rendered
    assert view.to_markdown("Combien de personnes ?") == "Combien de personnes ?"


def test_progress_steps_name_each_agent_from_real_trace_events() -> None:
    """Vérifie que chaque trace réelle est traduite en étape lisible nommant l'agent, ou ignorée."""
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


def test_each_agent_has_its_own_color_and_icon() -> None:
    """Vérifie que chaque agent affiché a une couleur et une icône qui lui sont propres."""
    agents = set(view.AGENT_LABELS.values())
    assert set(view.AGENT_COLORS) == set(view.AGENT_ICONS) == agents
    assert len(set(view.AGENT_COLORS.values())) == len(set(view.AGENT_ICONS.values())) == len(agents)


def test_steps_are_grouped_by_speaking_agent_and_summarised_in_one_line() -> None:
    """Vérifie que les étapes sont groupées par prise de parole et résumées en une ligne."""
    steps = [["Supervisor", "analyse la demande"], ["Supervisor", "délègue au Planning Agent : date et horaires"],
             ["Planning Agent", "reçoit sa mission"], ["Planning Agent", "calcule une date"],
             ["Supervisor", "termine l'orchestration"]]
    assert view.group_steps(steps) == [
        ("Supervisor", [("analyse la demande", None), ("délègue au Planning Agent : date et horaires", None)]),
        ("Planning Agent", [("reçoit sa mission", None), ("calcule une date", None)]),
        ("Supervisor", [("termine l'orchestration", None)])]
    assert view.timeline_label(steps, 11.6, False) == "Organisation terminée en 12 s · 2 agents · 5 étapes"
    assert view.timeline_label(steps[:1], 0.2, True) == "Échec après 1 s · 1 agent · 1 étape"


def test_history_is_sorted_by_last_modification() -> None:
    """Vérifie que l'historique est trié par dernière modification d'abord."""
    entries = [{"conversation_id": "a", "updated_at": "2026-11-01T10:00:00+00:00"},
               {"conversation_id": "b", "updated_at": "2026-11-03T10:00:00+00:00"}]
    assert [entry["conversation_id"] for entry in view.sort_entries(entries)] == ["b", "a"]


# ##### Scénario A — nouvelle conversation #####

def test_new_conversation_calls_supervisor_saves_and_lists(ui: SimpleNamespace) -> None:
    """Vérifie qu'une nouvelle conversation appelle le Supervisor, est sauvegardée et listée."""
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

def test_resume_existing_conversation_continues_with_saved_context(ui: SimpleNamespace) -> None:
    """Vérifie que la reprise d'une conversation existante repart du contexte sauvegardé."""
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

def test_budget_steps_and_backend_amounts_are_displayed_verbatim(ui: SimpleNamespace) -> None:
    """Vérifie que les étapes budgétaires et les montants du backend sont affichés tels quels."""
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


def test_without_budget_no_budgetary_step(ui: SimpleNamespace) -> None:
    """Vérifie que sans budget, aucune étape du Budgetary Agent n'apparaît."""
    ui.holder.orchestrator = FakeOrchestrator("Résultat consolidé.\nSalle : Le Hangar", actions=[
        "decision_making_agent : {'category': 'venue'}"])
    send(ui.app, "Soirée à Namur, 100 personnes")
    steps = [action for _, actions in agent_timeline(ui.app) for action in actions]
    assert steps and not any("Budgetary" in step for step in steps) and saved(ui.directory)[0]["status"] == "completed"


def test_each_answer_keeps_its_agent_timeline_after_later_turns_and_reopening(ui: SimpleNamespace) -> None:
    """Vérifie que le fil des agents d'un tour reste visible après le tour suivant et après réouverture."""
    ui.holder.orchestrator = FakeOrchestrator("Plan proposé", actions=["budgetary_agent : {'instruction': 'Répartir'}"])
    send(ui.app, "Soirée à Namur, 100 personnes, budget 10 000 €")
    ui.holder.orchestrator = FakeOrchestrator("Traiteur changé", actions=[
        "decision_making_agent : {'instruction': 'x', 'category': 'catering'}"])
    send(ui.app, "Change le traiteur")
    assert len(ui.app.status) == 2  # un fil replié par réponse, pas seulement le dernier
    steps = [action for _, actions in agent_timeline(ui.app) for action in actions]
    assert "délègue au Budgetary Agent : répartition du budget" in steps
    assert "délègue au Decision-Making Agent : sélection d'un traiteur" in steps
    # Sauvegardé avec chaque réponse : une nouvelle session (sans mémoire) affiche les deux fils.
    conversation = dao.load_conversation(saved(ui.directory)[0]["conversation_id"], ui.directory)
    answers = [message for message in conversation["messages"] if message["role"] == "assistant"]
    assert all(view.message_timeline(message) for message in answers)
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["conversations_dir"] = str(ui.directory)
    app.run()
    app.button(key="open_" + conversation["conversation_id"]).click().run()
    assert len(app.status) == 2 and ui.factory.call_count == 2


def test_message_timeline_ignores_missing_or_invalid_values() -> None:
    """Vérifie que les anciens messages et les fils mal formés n'affichent aucun fil."""
    valid = {"steps": [["Supervisor", "analyse la demande", 10, 2]], "seconds": 1.5, "failed": False}
    assert view.message_timeline({"role": "assistant", "content": "x", "timeline": valid}) == valid
    for timeline in (None, [], {"steps": [], "seconds": 1, "failed": False}, {"steps": [["Supervisor"]], "seconds": 1, "failed": False},
                     {"steps": valid["steps"], "seconds": "1", "failed": False}, {"steps": valid["steps"], "seconds": 1}):
        assert view.message_timeline({"role": "assistant", "content": "x", "timeline": timeline}) is None


def test_failing_annotation_never_blocks_saving_the_answer(tmp_path: Path) -> None:
    """Vérifie qu'une erreur dans le fil attaché à la réponse n'empêche pas la sauvegarde du tour."""
    def annotate(message: dict[str, Any], conversation: dict[str, Any]) -> None:
        """Commence à annoter puis échoue."""
        message["timeline"] = {"steps": "incomplet"}
        raise RuntimeError("affichage")

    result = controller.run_conversation("Une fête", directory=tmp_path, orchestrator_factory=FakeOrchestrator,
                                         annotate=annotate)
    assert result["messages"][-1] == {"role": "assistant", "content": "Voici le résultat"}
    assert dao.load_conversation(result["conversation_id"], tmp_path)["messages"][-1]["content"] == "Voici le résultat"


# ##### Scénarios E et F — vrai Supervisor, LLM simulé #####

@pytest.fixture
def real_supervisor(ui: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Branche le vrai Supervisor avec un LLM qui échoue tant que le test ne le simule pas via `patch`."""
    monkeypatch.setattr(controller, "_create_orchestrator", lambda **kwargs: create_orchestrator())
    seen = []
    monkeypatch.setattr(agent_module, "chat", Mock(side_effect=AssertionError("LLM non simulé")))
    return SimpleNamespace(seen=seen, patch=lambda function: monkeypatch.setattr(agent_module, "chat", function))


def test_clarification_is_shown_answered_and_resumed(ui: SimpleNamespace, real_supervisor: SimpleNamespace) -> None:
    """Vérifie qu'une question de clarification est affichée, répondue puis reprise sans recommencer."""

    def simulated(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le LLM : pose une question au premier appel, puis répond par un texte."""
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
def organized_conversation(ui: SimpleNamespace) -> dict[str, Any]:
    """Enregistre et ouvre une conversation déjà organisée (salle, traiteur, prestataire, planning)."""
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
def test_writer_plan_and_email_approval_with_buttons(ui: SimpleNamespace, real_supervisor: SimpleNamespace,
                                                     organized_conversation: dict[str, Any], approved: bool) -> None:
    """Vérifie que plan et brouillon du Writer Agent sont validés ou refusés par boutons, sans appel LLM."""
    draft = "Objet : Devis traiteur\nBonjour,\nPouvez-vous nous envoyer un devis ?"

    def simulated(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le LLM : le Supervisor délègue au Writer Agent, qui soumet le brouillon."""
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
    if approved:
        app.button(key="approve_email_approval").click().run()
    else:  # « Refuser » ouvre le champ de correction ; l'envoyer vide enregistre un simple « non »
        app.button(key="refuse_email_approval").click().run()
        assert app.text_area(key="refusal_reason") is not None
        app.button(key="send_refusal").click().run()
    assert len(real_supervisor.seen) == count  # validation sans nouvel appel LLM
    state = dao.load_conversation(cid, ui.directory)
    document = state["event_data"]["results"]["documents"][0]
    assert document["content"] == draft and document["approved"] is approved
    assert [message["content"] for message in state["messages"]][2::2] == ["Génère le mail pour le traiteur.", "oui",
                                                                           "oui" if approved else "non"]
    assert not any(button.key and button.key.startswith("approve_") for button in app.button)


def test_refusal_message_keeps_only_a_non_empty_correction() -> None:
    """Vérifie qu'un refus sans motif reste « non » et qu'un motif suit le préfixe de correction."""
    assert view.refusal_message("") == view.refusal_message("   ") == "non"
    assert view.refusal_message(None) == "non"
    assert view.refusal_message("  Plutôt\n à Liège ") == "Non. Correction demandée : Plutôt à Liège"


def test_refusing_a_draft_with_a_reason_rewrites_it_directly(ui: SimpleNamespace, real_supervisor: SimpleNamespace,
                                                             organized_conversation: dict[str, Any]) -> None:
    """Vérifie qu'un refus motivé du brouillon relance aussitôt le Writer avec la correction, sans Supervisor."""
    drafts = ["Objet : Devis\nBonjour,\nUn devis ?", "Objet : Devis\nBonjour,\nUn devis pour 80 personnes ?"]
    instructions = []

    def simulated(messages: list[dict[str, Any]], agent: str | None = None, **kwargs: Any) -> SimpleNamespace:
        """Simule le LLM : le Supervisor délègue au Writer, qui soumet un brouillon par rédaction."""
        real_supervisor.seen.append(agent)
        if agent == "Supervisor":
            return tool_response(call("writer_agent", instruction="Rédiger le mail demandé."))
        instructions.append(messages[1]["content"])
        return tool_response(call("ask_user", message=drafts[len(instructions) - 1]))

    real_supervisor.patch(simulated)
    app, cid = ui.app, organized_conversation["conversation_id"]
    send(app, "Génère le mail pour le traiteur.")
    app.button(key="approve_plan_approval").click().run()
    assert "Un devis ?" in chat_texts(app)[-1][1]
    app.button(key="refuse_email_approval").click().run()
    assert not any(button.key == "approve_email_approval" for button in app.button)  # formulaire à la place
    app.text_area(key="refusal_reason").input("Précise que nous serons 80 personnes.")
    app.button(key="send_refusal").click().run()  # valeur du formulaire transmise à l'envoi
    assert real_supervisor.seen[-2:] == ["writer agent", "writer agent"]  # aucun appel au Supervisor
    assert "nous serons 80 personnes" in instructions[-1]
    state = dao.load_conversation(cid, ui.directory)
    assert state["messages"][-2]["content"] == "Non. Correction demandée : Précise que nous serons 80 personnes."
    assert state["event_data"]["workflow"]["pending_input"]["kind"] == "email_approval"
    assert state["event_data"]["workflow"]["pending_input"]["content"] == drafts[1]
    assert state["event_data"]["results"]["documents"][0]["approved"] is False  # le premier reste refusé
    assert any(button.key == "approve_email_approval" for button in app.button)


def test_cancelling_a_refusal_sends_nothing(ui: SimpleNamespace, real_supervisor: SimpleNamespace,
                                            organized_conversation: dict[str, Any]) -> None:
    """Vérifie qu'annuler un refus masque le champ de correction sans rien envoyer."""
    real_supervisor.patch(lambda messages, agent=None, **kwargs: tool_response(
        call("writer_agent", instruction="Rédiger.")))
    app = ui.app
    send(app, "Génère le mail pour le traiteur.")
    count = len(dao.load_conversation(organized_conversation["conversation_id"], ui.directory)["messages"])
    app.button(key="refuse_plan_approval").click().run()
    app.button(key="cancel_refusal").click().run()
    assert any(button.key == "approve_plan_approval" for button in app.button)
    assert len(dao.load_conversation(organized_conversation["conversation_id"], ui.directory)["messages"]) == count


# ##### Scénario G — navigation et reruns #####

def test_navigation_and_reruns_trigger_no_llm_call_nor_duplicate(ui: SimpleNamespace) -> None:
    """Vérifie que la navigation et les reruns ne déclenchent ni appel LLM ni doublon ni écriture."""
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


def test_reload_restores_active_conversation_from_url_without_running(ui: SimpleNamespace) -> None:
    """Vérifie qu'un rechargement rouvre la conversation de l'URL sans relancer d'exécution."""
    send(ui.app, "Une soirée")
    cid = saved(ui.directory)[0]["conversation_id"]
    fresh = AppTest.from_file(APP, default_timeout=30)
    fresh.session_state["conversations_dir"] = str(ui.directory)
    fresh.query_params["c"] = cid
    fresh.run()
    assert chat_texts(fresh) == [("user", "Une soirée"), ("assistant", "Voici le résultat")]
    assert ui.factory.call_count == 1


def test_pending_validation_is_not_repeated_after_navigation(ui: SimpleNamespace) -> None:
    """Vérifie que la validation en attente reste proposée une seule fois après navigation."""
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
def test_llm_error_or_invalid_output_is_readable_and_recoverable(ui: SimpleNamespace,
                                                                 orchestrator: FakeOrchestrator) -> None:
    """Vérifie qu'une erreur LLM ou une sortie vide est affichée lisiblement, sans secret, et récupérable."""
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


def test_storage_error_is_shown_and_chat_stays_usable(ui: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une erreur d'écriture est affichée et que le chat reste utilisable."""
    real_save = controller.save_conversation
    calls = []

    def failing(conversation: dict[str, Any], directory: Path | str | None = None) -> Path:
        """Fait échouer la deuxième sauvegarde et délègue les autres à la vraie fonction."""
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

def test_dao_rename_and_delete(tmp_path: Path) -> None:
    """Vérifie que le DAO renomme et supprime une conversation et refuse les cas invalides."""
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


def test_menu_renames_active_conversation_without_llm_call(ui: SimpleNamespace) -> None:
    """Vérifie que le menu renomme la conversation active sans appel LLM."""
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


def test_menu_deletes_only_after_confirmation(ui: SimpleNamespace) -> None:
    """Vérifie que le menu ne supprime une conversation qu'après confirmation."""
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

def test_new_conversation_shows_banner_title_examples_and_centered_input(ui: SimpleNamespace) -> None:
    """Vérifie que l'accueil affiche bannière, logo, titre, exemples et saisie centrée."""
    app = ui.app
    assert view.BANNER.exists() and len(app.sidebar.image) == 1
    assert len(app.main.image) == 1  # logo rond au-dessus du titre
    assert [title.value for title in app.title] == ["Organiser votre événement"]
    assert app.pills(key="examples").options == [label.split(": ", 1)[1] for label in view.EXAMPLES]
    assert app.chat_input(key="chat_text").placeholder == view.PLACEHOLDER
    assert len(app.main.chat_input) == 1  # saisie dans la page (au centre), pas épinglée en bas
    assert ui.factory.call_count == 0


def test_clicking_an_example_sends_it_as_first_message(ui: SimpleNamespace) -> None:
    """Vérifie qu'un clic sur un exemple l'envoie comme premier message."""
    label, request = next(iter(view.EXAMPLES.items()))
    app = ui.app
    app.pills(key="examples").set_value(label).run()
    assert ui.holder.orchestrator.calls[0]["request"] == request
    assert chat_texts(app) == [("user", request), ("assistant", "Voici le résultat")]
    assert not app.title and len(app.sidebar.image) == 1  # bannière à gauche conservée, accueil masqué
    assert len(app.chat_input) == 1 and len(app.main.chat_input) == 0  # saisie épinglée en bas
    assert saved(ui.directory)[0]["title"] == request


# ##### Logo de l'orchestrateur #####

def test_round_logo_is_the_orchestrator_avatar_and_other_agents_keep_their_icons() -> None:
    """Vérifie que le logo rond sert d'avatar au Supervisor et que les autres agents gardent leur icône."""
    logo = view.round_logo()
    assert view.LOGO.exists() and logo.size == (256, 256) and logo.mode == "RGBA"
    assert logo.getpixel((0, 0))[3] == 0 and logo.getpixel((128, 6))[3] == 255  # disque, coins transparents
    assert view.agent_avatar("Supervisor") is logo
    assert view.agent_avatar("Planning Agent") == view.AGENT_ICONS["Planning Agent"]
    assert view.bubble_markdown("Planning Agent", ["calcule une date", "rend son résultat"]) \
        == ":blue[**Planning Agent**]  \ncalcule une date  \nrend son résultat"


# ##### Consommation (tokens et coût sauvegardés par le cœur) #####

def make_usage(demande: str = "1a2b3c4d", cost: float | None = 0.0031) -> dict[str, Any]:
    """Construit une consommation au format de messages[i]["usage"] (model.usage.summarize)."""
    agents = {"Supervisor": {"calls": 3, "prompt_tokens": 12000, "completion_tokens": 900,
                             "cost": None if cost is None else 0.0021},
              "planning agent": {"calls": 1, "prompt_tokens": 3000, "completion_tokens": 400,
                                 "cost": None if cost is None else 0.0010}}
    return {"demande": demande, "agents": agents,
            "total": {"calls": 4, "prompt_tokens": 15000, "completion_tokens": 1300, "total_tokens": 16300, "cost": cost},
            "models": ["nvidia/demo-model"],
            "prices": {"input": None, "output": None, "unit": "USD / million de tokens"},
            "estimate": "Coût indicatif calculé avec les prix configurés, pas une facture."}


def test_usage_helpers_read_saved_values_only() -> None:
    """Vérifie que les fonctions de consommation ne lisent que les valeurs sauvegardées."""
    usage = make_usage()
    assert view.message_usage({"role": "assistant", "content": "x"}) is None  # anciens messages
    assert view.message_usage({"role": "assistant", "content": "x", "usage": "invalide"}) is None
    assert view.message_usage({"role": "assistant", "content": "x", "usage": usage}) is usage
    assert view.usage_summary(usage) == "4 appels · 15 000 tokens en entrée · 1 300 tokens en sortie"
    assert view.usage_cost(usage) == "Coût estimé : 0.003100 USD — estimation, pas une facture."
    assert view.usage_cost(make_usage(cost=None)) is None
    assert view.usage_rows(usage)[0] == {"Agent": "Supervisor", "Appels": 3, "Tokens entrée": 12000,
                                         "Tokens sortie": 900, "Coût estimé (USD)": 0.0021}
    assert "Coût estimé (USD)" not in view.usage_rows(make_usage(cost=None))[0]
    assert view.usage_rows(usage)[1]["Agent"] == "Planning Agent"  # nom interne du journal -> nom affiché


def test_conversation_usage_sums_saved_usages_and_never_underestimates_cost() -> None:
    """Vérifie que le cumul additionne les consommations sauvegardées sans jamais sous-estimer le coût."""

    def conversation(*usages: dict[str, Any] | None) -> dict[str, Any]:
        """Construit une conversation dont chaque réponse porte la consommation donnée (ou aucune)."""
        messages = [{"role": "user", "content": "demande"}]
        for usage in usages:
            messages.append({"role": "assistant", "content": "réponse", **({"usage": usage} if usage else {})})
        return {"messages": messages}

    assert view.conversation_usage(conversation(None)) is None
    cumul = view.conversation_usage(conversation(make_usage("a"), None, make_usage("b")))
    assert cumul["requests"] == 2
    assert cumul["total"] == {"calls": 8, "prompt_tokens": 30000, "completion_tokens": 2600,
                              "total_tokens": 32600, "cost": 0.0062}
    assert cumul["agents"]["Supervisor"] == {"calls": 6, "prompt_tokens": 24000, "completion_tokens": 1800,
                                             "cost": 0.0042}
    mixed = view.conversation_usage(conversation(make_usage("a"), make_usage("b", cost=None)))
    assert mixed["total"]["cost"] is None and mixed["agents"]["Supervisor"]["cost"] is None
    assert mixed["total"]["prompt_tokens"] == 30000


def test_usage_is_shown_folded_under_each_answer_and_cumulated_in_details(ui: SimpleNamespace) -> None:
    """Vérifie que la consommation est repliée sous chaque réponse et cumulée dans les détails techniques."""
    ui.holder.orchestrator = FakeOrchestrator("Première réponse")
    ui.holder.orchestrator.last_usage = make_usage("1a2b3c4d")
    send(ui.app, "Une soirée à Namur")
    ui.holder.orchestrator = FakeOrchestrator("Deuxième réponse")
    ui.holder.orchestrator.last_usage = make_usage("5e6f7a8b", cost=None)
    send(ui.app, "Ajoute un traiteur")
    app = ui.app
    saved_messages = dao.load_conversation(saved(ui.directory)[0]["conversation_id"], ui.directory)["messages"]
    assert saved_messages[1]["usage"]["demande"] == "1a2b3c4d"  # valeurs du cœur, conservées telles quelles
    expanders = [expander for expander in app.expander if expander.label.startswith("Consommation")]
    assert [expander.label for expander in expanders] == ["Consommation · 16 300 tokens"] * 2
    first, second = ([caption.value for caption in expander.caption] for expander in expanders)
    assert "4 appels · 15 000 tokens en entrée · 1 300 tokens en sortie" in first
    assert "Coût estimé : 0.003100 USD — estimation, pas une facture." in first
    assert any("Demande 1a2b3c4d" in caption for caption in first)
    assert not any("Coût estimé" in caption for caption in second)  # pas de prix configuré
    assert len(expanders[0].dataframe) == 1
    captions = [caption.value for caption in app.caption]
    assert "Consommation de la conversation (2 demandes)" in captions  # cumul dans « + »
    assert "Coût cumulé non affiché : certaines demandes n'ont pas de coût enregistré." in captions
    assert chat_texts(app)[1] == ("assistant", "Première réponse")


def test_old_answers_without_usage_have_no_consumption_block(ui: SimpleNamespace) -> None:
    """Vérifie que les réponses sans consommation sauvegardée n'affichent aucun bloc de consommation."""
    send(ui.app, "Une soirée")
    assert not [expander for expander in ui.app.expander if expander.label.startswith("Consommation")]
    assert not any("Consommation de la conversation" in caption.value for caption in ui.app.caption)


# ##### Verrouillage optimiste #####

def modify_elsewhere(directory: Path, conversation_id: str, text: str = "Message envoyé depuis le terminal") -> None:
    """Simule une autre fenêtre (onglet, terminal Rich) : charge, ajoute un échange, sauvegarde."""
    other = dao.load_conversation(conversation_id, directory)
    other["messages"] += [{"role": "user", "content": text}, {"role": "assistant", "content": "Réponse du terminal"}]
    dao.save_conversation(other, directory)


def test_conflict_detection_matches_the_dao_message(tmp_path: Path) -> None:
    """Vérifie que is_conflict reconnaît le message de conflit du DAO et lui seul."""
    conversation = dao.create_conversation("Une soirée")
    dao.save_conversation(conversation, tmp_path)
    stale = dict(conversation)
    modify_elsewhere(tmp_path, conversation["conversation_id"])
    with pytest.raises(dao.ConversationError) as raised:
        dao.save_conversation(stale, tmp_path)
    assert view.is_conflict(raised.value) and raised.value.conversation is None
    assert not view.is_conflict(dao.ConversationError("Impossible d'écrire la conversation."))


def test_stale_conversation_is_reloaded_with_a_warning_and_the_message_is_not_replayed(ui: SimpleNamespace) -> None:
    """Vérifie qu'une copie obsolète est rechargée avec un avertissement, sans rejouer le message."""
    app = ui.app
    send(app, "Une soirée")
    cid = saved(ui.directory)[0]["conversation_id"]
    modify_elsewhere(ui.directory, cid)
    send(app, "Ajoute un traiteur")
    assert ui.factory.call_count == 1  # aucun appel LLM : refus dès la première sauvegarde
    assert [warning.value for warning in app.warning] == [view.CONFLICT_WARNING]
    assert not app.error
    texts = [text for _, text in chat_texts(app)]
    assert "Message envoyé depuis le terminal" in texts and "Ajoute un traiteur" not in texts
    stored = dao.load_conversation(cid, ui.directory)
    assert [m["content"] for m in stored["messages"]][-2:] == ["Message envoyé depuis le terminal", "Réponse du terminal"]
    app.run()
    assert ui.factory.call_count == 1  # pas de nouvel essai automatique
    send(app, "Ajoute un traiteur")  # renvoyé volontairement : la copie rechargée est à jour
    assert ui.factory.call_count == 2 and not app.warning
    assert dao.load_conversation(cid, ui.directory)["messages"][-2]["content"] == "Ajoute un traiteur"


def test_validation_click_on_a_stale_copy_is_never_replayed(ui: SimpleNamespace) -> None:
    """Vérifie qu'un clic de validation sur une copie obsolète n'est jamais rejoué."""
    pending = {"workflow": {"pending_input": {"kind": "plan_approval", "content": "Plan à approuver ?", "revision": 0}}}
    ui.holder.orchestrator = FakeOrchestrator("Plan à approuver ?", status="waiting", event_data=pending)
    app = ui.app
    send(app, "Organise et écris un mail")
    cid = saved(ui.directory)[0]["conversation_id"]
    modify_elsewhere(ui.directory, cid, "Finalement nous serons 150")
    app.button(key="approve_plan_approval").click().run()
    assert ui.factory.call_count == 1 and [warning.value for warning in app.warning] == [view.CONFLICT_WARNING]
    stored = dao.load_conversation(cid, ui.directory)
    assert "oui" not in [m["content"] for m in stored["messages"]]
    app.run()
    assert ui.factory.call_count == 1


def test_rename_respects_the_lock_and_keeps_the_active_copy_current(ui: SimpleNamespace) -> None:
    """Vérifie que le renommage respecte le verrou et garde la copie active à jour."""
    app = ui.app
    send(app, "Une soirée")
    cid = saved(ui.directory)[0]["conversation_id"]
    modify_elsewhere(ui.directory, cid)  # rename relit le fichier : il ne perd pas cet échange
    app.menu_button(key="menu_" + cid).set_value("rename").run()
    app.text_input(key="rename_title").set_value("Soirée de Noël")
    next(button for button in app.button if button.label == "Renommer").click().run()
    stored = dao.load_conversation(cid, ui.directory)
    assert stored["title"] == "Soirée de Noël" and stored["messages"][-1]["content"] == "Réponse du terminal"
    send(app, "Ajoute un traiteur")  # la copie active a été remplacée par la version renommée
    assert ui.factory.call_count == 2 and not app.warning
    assert dao.load_conversation(cid, ui.directory)["title"] == "Soirée de Noël"


def test_partial_cost_keeps_the_known_agent_costs_and_explains_the_missing_total() -> None:
    """Vérifie qu'un coût partiel garde les coûts connus par agent et explique l'absence de total."""
    usage = make_usage()
    usage["agents"]["planning agent"]["cost"] = None  # second modèle sans tarif
    usage["total"]["cost"] = None
    assert view.usage_cost(usage) == "Coût total non estimé : tarif manquant pour le modèle d'un agent."
    rows = view.usage_rows(usage)
    assert rows[0]["Coût estimé (USD)"] == 0.0021 and rows[1]["Coût estimé (USD)"] is None


# ##### Tokens en direct dans le fil des agents #####

def llm_event(agent: str, prompt: int, completion: int) -> dict[str, Any]:
    """Construit une trace « LLM » avec les tokens d'entrée et de sortie donnés."""
    return {"agent": agent, "type": "LLM", "texte": "appel au modèle", "prompt_tokens": prompt,
            "completion_tokens": completion}


def test_live_trace_attaches_each_call_tokens_to_the_action_it_produced() -> None:
    """Vérifie que LiveTrace rattache les tokens de chaque appel à l'action qu'il a produite."""
    live = view.LiveTrace()
    assert live.feed(llm_event("Supervisor", 5700, 244)) is None  # mis de côté, pas encore d'action
    step = live.feed({"agent": "Supervisor", "type": "ACTION", "texte": "planning_agent : {'instruction': 'x'}"})
    assert step == ["Supervisor", "délègue au Planning Agent : date et horaires", 5700, 244]
    live.feed({"agent": "planning agent", "type": "DEMANDE", "texte": "{}"})
    live.feed(llm_event("planning agent", 1063, 218))
    live.feed(llm_event("Supervisor", 99, 1))  # un autre agent : ne se mélange pas
    weather = live.feed({"agent": "planning agent", "type": "ACTION", "texte": "get_meteo : {}"})
    assert weather == ["Planning Agent", "consulte la météo", 1063, 218]
    assert live.steps[1] == ["Planning Agent", "reçoit sa mission"]  # étape sans appel : pas de tokens
    assert live.totals == {"Supervisor": (5799, 245), "Planning Agent": (1063, 218)}
    assert live.total() == (6862, 463)


def test_failed_or_repeated_calls_are_never_lost() -> None:
    """Vérifie que les tokens des appels échoués ou répétés ne sont jamais perdus."""
    live = view.LiveTrace()
    live.feed(llm_event("planning agent", 2055, 141))
    assert live.feed({"agent": "planning agent", "type": "INFO", "code": "invalid_output",
                      "texte": "Sortie invalide : Expecting value"}) == \
        ["Planning Agent", "répond dans un mauvais format : correction demandée", 2055, 141]
    live.feed(llm_event("planning agent", 10, 1))
    live.feed({"agent": "planning agent", "type": "INFO", "code": "invalid_output", "texte": "Sortie invalide"})
    assert live.steps[-1][2:] == [2065, 142]  # même étape répétée : tokens cumulés
    live.feed(llm_event("decision making agent", 300, 30))  # appel interrompu, aucune action
    live.flush()
    assert live.steps[-1] == ["Decision-Making Agent", "appel au modèle sans action retenue", 300, 30]
    assert view.progress_step({"agent": "planning agent", "type": "INFO", "code": "tool_budget", "texte": "x"}) \
        == ("Planning Agent", "atteint son budget d'outils : réponse finale exigée")


def test_tokens_are_shown_in_grey_next_to_the_action_with_the_agent_cumulative() -> None:
    """Vérifie que les tokens s'affichent en gris à côté de l'action, avec le cumul de l'agent."""
    markdown = view.bubble_markdown("Planning Agent", [("reçoit sa mission", None), ("consulte la météo", (1063, 218))],
                                    (3000, 450))
    header, first, second = markdown.split("  \n")
    assert header == ":blue[**Planning Agent**] :gray[· cumul 3 000 entrée · 450 sortie]"
    assert first == "reçoit sa mission"
    assert second == "consulte la météo :gray[1 063 entrée · 218 sortie]"
    steps = [["Supervisor", "analyse la demande", 5700, 244], ["Planning Agent", "consulte la météo", 1063, 218]]
    assert view.timeline_label(steps, 4, False) == \
        "Organisation terminée en 4 s · 2 agents · 2 étapes · 7 225 tokens"


class TokenOrchestrator(FakeOrchestrator):
    """Comme le Supervisor réel : chaque appel au modèle est tracé avant l'action qu'il décide."""

    def run(self, request: str, *, event_data: dict[str, Any] | None = None,
            messages: list[dict[str, Any]] | None = None, interactive: bool = False) -> str:
        """Émet une séquence de traces avec tokens (Supervisor puis Planning Agent) et renvoie la réponse."""
        trace.tracer("Supervisor", "DEMANDE", "contexte")
        trace.tracer("Supervisor", "LLM", "appel", prompt_tokens=5700, completion_tokens=244)
        trace.action("Supervisor", "planning_agent : {'instruction': 'x'}")
        trace.tracer("planning agent", "DEMANDE", "{}")
        trace.tracer("planning agent", "LLM", "appel", prompt_tokens=1063, completion_tokens=218)
        trace.action("planning agent", "get_next_day : {}")
        trace.tracer("planning agent", "LLM", "appel", prompt_tokens=1298, completion_tokens=86)
        trace.response("planning agent", '{"start": "2026-12-12T20:00", "end": "2026-12-12T23:59"}')
        trace.tracer("Supervisor", "INFO", "État : success")
        return self.response


def test_streamlit_thread_shows_live_tokens_per_action_and_cumulative(ui: SimpleNamespace) -> None:
    """Vérifie que le fil Streamlit affiche en direct les tokens par action et le cumul par agent."""
    ui.holder.orchestrator = TokenOrchestrator("Résultat consolidé.")
    send(ui.app, "Une soirée à Namur")
    bubbles = [(m.name, m.markdown[0].value.split("  " + chr(10))) for m in ui.app.chat_message
               if m.name not in ("user", "assistant")]
    supervisor, planning = bubbles[0], bubbles[1]
    assert supervisor[1][2] == "délègue au Planning Agent : date et horaires :gray[5 700 entrée · 244 sortie]"
    assert planning[1][0] == ":blue[**Planning Agent**] :gray[· cumul 2 361 entrée · 304 sortie]"
    assert planning[1][2] == "calcule une date :gray[1 063 entrée · 218 sortie]"
    assert planning[1][3] == "rend son résultat :gray[1 298 entrée · 86 sortie]"
    assert ui.app.status[0].label.endswith("· 8 609 tokens")
