"""Tokens et coût estimé par demande ; correctifs de l'audit de sécurité. Réseau et LLM simulés."""

import json
from datetime import date
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rich.console import Console

import main as app
from controller.event_controller import continue_conversation, run_conversation
from dao.conversation_dao import ConversationError, load_conversation, save_conversation
from model import agent as agent_module, event_state, llm, trace, usage
from model.agents import tools
from model.event_orchestrator import create_orchestrator


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    class Today(date):
        @classmethod
        def today(cls):
            return cls(2026, 11, 25)

    monkeypatch.setattr(event_state, "date", Today)
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(llm, "FICHIER_TRACES", tmp_path / "logs.jsonl")
    monkeypatch.setattr(tools, "ask_user", Mock(side_effect=AssertionError("Aucune saisie bloquante")))


def message(content=None, *calls):
    return SimpleNamespace(content=content, tool_calls=list(calls) or None)


def call(name, **args):
    return SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def first_choice(messages):
    payload = json.loads(messages[1]["content"])
    row = payload["search"]["candidates"][0]
    return message(json.dumps({"id": row["id"]}))


def provider_response(content="Réponse directe.", prompt_tokens=100, completion_tokens=20):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content, tool_calls=None, refusal=None))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, completion_tokens_details=None),
        model="fournisseur/modele-test")


def fake_client(monkeypatch, responses):
    client = Mock()
    client.chat.completions.create.side_effect = responses
    monkeypatch.setattr(llm, "client", lambda *_: client)
    return client


def initial_venue(monkeypatch, tmp_path):
    def fake(messages, tools=None, agent=None):
        if agent == "Supervisor":
            return message(None, call("decision_making_agent", instruction="Salle", category="venue", tasks=["venue"],
                                      requirements={"guests": 100, "venue_constraints": {"ids": ["salle_010"]}}))
        return first_choice(messages)
    monkeypatch.setattr(agent_module, "chat", fake)
    return run_conversation("Salle à Namur", directory=tmp_path, orchestrator_factory=create_orchestrator)


# ---------- Tokens et coût par demande ----------

def test_price_parsing_and_cost_formula():
    assert usage.parse_price("0,20") == 0.2 and usage.parse_price(" 1.5 ") == 1.5
    assert usage.parse_price("") is None and usage.parse_price("-1") is None and usage.parse_price("nan") is None
    assert usage.cost(1_000_000, 500_000, 0.2, 0.8) == 0.6
    assert usage.cost(10, 10, None, 0.8) is None


def test_summary_per_agent_and_total():
    current = usage.new_usage()
    usage.add_call(current, "Supervisor", 1000, 200, "m1")
    usage.add_call(current, "Supervisor", 500, 100, "m1")
    usage.add_call(current, "planning agent", 300, 50, "m2")
    result = usage.summarize(current, 1.0, 2.0)
    assert result["agents"]["Supervisor"] == {"calls": 2, "prompt_tokens": 1500, "completion_tokens": 300, "cost": 0.0021}
    assert result["total"] == {"calls": 3, "prompt_tokens": 1800, "completion_tokens": 350,
                               "total_tokens": 2150, "cost": 0.0025}
    assert result["models"] == ["m1", "m2"]
    assert usage.summarize(current)["total"]["cost"] is None


def test_each_turn_saves_and_displays_its_tokens_and_estimated_cost(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "PRIX_ENTREE", 1.0)
    monkeypatch.setattr(llm, "PRIX_SORTIE", 2.0)
    fake_client(monkeypatch, [provider_response()])
    monkeypatch.setattr(agent_module, "chat", llm.chat)
    conversation = run_conversation("Combien de salles à Namur ?", directory=tmp_path, orchestrator_factory=create_orchestrator)
    saved = load_conversation(conversation["conversation_id"], tmp_path)["messages"][-1]["usage"]
    assert saved["agents"]["Supervisor"]["calls"] == 1
    assert saved["total"]["prompt_tokens"] == 100 and saved["total"]["completion_tokens"] == 20
    assert saved["total"]["cost"] == 0.00014 and saved["prices"]["input"] == 1.0
    assert saved["models"] == ["fournisseur/modele-test"] and saved["demande"] == llm.demande_en_cours

    output = StringIO()
    monkeypatch.setattr(app.trace, "console", Console(file=output, width=160, color_system=None))
    app.show_result(conversation)
    assert "Consommation de la demande" in output.getvalue() and "0.000140" in output.getvalue()


def test_usage_without_prices_shows_tokens_only(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "PRIX_ENTREE", None)
    monkeypatch.setattr(llm, "PRIX_SORTIE", None)
    fake_client(monkeypatch, [provider_response()])
    monkeypatch.setattr(agent_module, "chat", llm.chat)
    conversation = run_conversation("Bonjour", directory=tmp_path, orchestrator_factory=create_orchestrator)
    assert conversation["messages"][-1]["usage"]["total"]["cost"] is None
    output = StringIO()
    monkeypatch.setattr(app.trace, "console", Console(file=output, width=160, color_system=None))
    trace.usage_table(conversation["messages"][-1]["usage"])
    assert "LLM_PRICE_INPUT_PER_M" in output.getvalue() and "Coût estimé" not in output.getvalue()


def test_log_report_groups_requests_and_applies_chosen_prices(tmp_path, capsys):
    log = tmp_path / "logs.jsonl"
    log.write_text("\n".join(json.dumps(entry) for entry in [
        {"demande": "aaaa1111", "agent": "Supervisor", "prompt_tokens": 1000, "completion_tokens": 100, "modele_retourne": "m"},
        {"demande": "aaaa1111", "agent": "planning agent", "prompt_tokens": 500, "completion_tokens": 50, "modele_retourne": "m"},
        {"demande": "bbbb2222", "agent": "Supervisor", "prompt_tokens": 2000, "completion_tokens": 0},
    ]) + "\nligne illisible\n", encoding="utf-8")
    requests, invalid = usage.read_log(log)
    assert invalid == 1 and set(requests) == {"aaaa1111", "bbbb2222"}
    assert usage.summarize(requests["aaaa1111"], 1.0, 1.0)["total"]["cost"] == 0.00165
    assert usage._report(["--input", "1", "--output", "1", "--log", str(log), "--demande", "aaaa1111"]) == 0
    assert "aaaa1111" in capsys.readouterr().out


# ---------- VULN-01 : aucun paramètre caché ----------

def test_hidden_task_parameter_is_refused_and_no_wrong_agent_runs(monkeypatch, tmp_path):
    seen = []

    def fake(messages, tools=None, agent=None):
        if agent == "Supervisor":
            if not any(item.get("role") == "tool" for item in messages):
                return message(None, call("planning_agent", instruction="Choisir", task="venue"))
            seen.append(json.loads(messages[-1]["content"]))
            return message("fin")
        pytest.fail("Aucun spécialiste ne doit être exécuté")

    monkeypatch.setattr(agent_module, "chat", fake)
    conversation = run_conversation("Salle à Namur pour 100 personnes", directory=tmp_path, orchestrator_factory=create_orchestrator)
    assert seen[0]["code"] == "invalid_arguments" and "task" in seen[0]["error"]
    assert conversation["event_data"]["results"]["venue"] is None
    assert "planning" not in conversation["event_data"]["tasks"]  # appel refusé : aucune tâche annoncée


def test_legacy_delegation_arguments_remain_accepted(monkeypatch, tmp_path):
    conversation = initial_venue(monkeypatch, tmp_path)  # demande, tasks et requirements d'anciennes traces
    assert conversation["event_data"]["results"]["venue"]["id"] == "salle_010"


# ---------- VULN-02 : texte validé = texte affiché ----------

def test_terminal_control_sequences_are_removed_from_draft_and_display(monkeypatch, tmp_path):
    conversation = initial_venue(monkeypatch, tmp_path)

    def fake(messages, tools=None, agent=None):
        if agent == "Supervisor":
            return message(None, call("writer_agent", instruction="Rédiger"))
        return message(None, call("ask_user", message="Devis\x1b[8m clause cachée\x1b[0m\rFIN\r\nMerci"))

    monkeypatch.setattr(agent_module, "chat", fake)
    conversation = continue_conversation(conversation, "Rédige un email à la salle", directory=tmp_path,
                                         orchestrator_factory=create_orchestrator)
    conversation = continue_conversation(conversation, "oui", directory=tmp_path, orchestrator_factory=create_orchestrator)
    pending = conversation["event_data"]["workflow"]["pending_input"]
    assert pending["kind"] == "email_approval"
    assert pending["content"] == "Devis[8m clause cachée[0mFIN\r\nMerci"
    assert conversation["messages"][-1]["content"] == pending["content"]
    assert trace.clean_text("a\x1b[2Jb\x07c\x9bd") == "a[2Jbcd"


# ---------- VULN-03 : état rechargé ----------

def test_unusable_saved_state_gives_a_clear_message(monkeypatch, tmp_path):
    conversation = initial_venue(monkeypatch, tmp_path)
    conversation["event_data"]["tasks"] = []
    save_conversation(conversation, tmp_path)
    result = continue_conversation(load_conversation(conversation["conversation_id"], tmp_path), "bonjour",
                                   directory=tmp_path, orchestrator_factory=create_orchestrator)
    assert result["status"] == "error"
    assert "« tasks » doit être un objet" in result["messages"][-1]["content"]


def test_malformed_pending_input_no_longer_blocks_the_conversation(monkeypatch, tmp_path):
    conversation = initial_venue(monkeypatch, tmp_path)
    conversation["event_data"]["workflow"]["pending_input"] = {"kind": "email_approval"}
    conversation["status"] = "waiting"
    save_conversation(conversation, tmp_path)
    monkeypatch.setattr(agent_module, "chat", lambda *args, **kwargs: message("Bonjour."))
    result = continue_conversation(load_conversation(conversation["conversation_id"], tmp_path), "bonjour",
                                   directory=tmp_path, orchestrator_factory=create_orchestrator)
    assert result["status"] == "completed" and result["event_data"]["workflow"]["pending_input"] is None


def test_selection_missing_from_catalog_is_reopened_and_invalid_requirement_dropped(monkeypatch, tmp_path):
    conversation = initial_venue(monkeypatch, tmp_path)
    conversation["event_data"]["results"]["venue"] = {"id": "salle_disparue"}
    conversation["event_data"]["requirements"]["guests"] = "beaucoup"
    save_conversation(conversation, tmp_path)
    monkeypatch.setattr(agent_module, "chat", lambda *args, **kwargs: message("Bonjour."))
    result = continue_conversation(load_conversation(conversation["conversation_id"], tmp_path), "bonjour",
                                   directory=tmp_path, orchestrator_factory=create_orchestrator)
    data = result["event_data"]
    assert data["results"]["venue"] is None and "guests" not in data["requirements"]
    assert data["tasks"]["venue"]["status"] == "pending" and "introuvable" in data["tasks"]["venue"]["error"]
    assert data["workflow"]["decision_archive"][-1]["result"] == {"id": "salle_disparue"}


# ---------- VULN-04 : texte libre des spécialistes borné ----------

def test_specialist_error_text_is_bounded_and_cleaned(monkeypatch, tmp_path):
    def fake(messages, tools=None, agent=None):
        if agent == "Supervisor":
            if not any(item.get("role") == "tool" for item in messages):
                return message(None, call("decision_making_agent", instruction="Salle", category="venue", tasks=["venue"],
                                          requirements={"guests": 100}))
            return message("fin")
        return message(json.dumps({"error": "\x1b[2J" + "X" * 2000}))

    monkeypatch.setattr(agent_module, "chat", fake)
    conversation = run_conversation("Salle à Namur", directory=tmp_path, orchestrator_factory=create_orchestrator)
    error = conversation["event_data"]["tasks"]["venue"]["error"]
    assert "\x1b" not in error and len(error) <= event_state.SPECIALIST_TEXT_LIMIT + 3


# ---------- VULN-06 et erreurs du fournisseur ----------

def test_unexpected_exception_text_is_not_shown_or_saved(monkeypatch, tmp_path):
    def fake(*args, **kwargs):
        raise RuntimeError("detail-brut-du-fournisseur")
    monkeypatch.setattr(agent_module, "chat", fake)
    conversation = run_conversation("Salle à Namur", directory=tmp_path, orchestrator_factory=create_orchestrator)
    content = conversation["messages"][-1]["content"]
    assert "detail-brut-du-fournisseur" not in content and "RuntimeError" in content


def test_server_error_is_retried_once_then_reported_without_body(monkeypatch):
    import httpx2 as httpx
    error = llm.openai.InternalServerError("corps-brut", body=None,
                                           response=httpx.Response(503, request=httpx.Request("POST", "https://example.test")))
    client = fake_client(monkeypatch, [error, error])
    monkeypatch.setattr(llm.time, "sleep", Mock())
    with pytest.raises(llm.ErreurLLM) as raised:
        llm.chat([{"role": "user", "content": "test"}])
    assert "503" in str(raised.value) and "corps-brut" not in str(raised.value)
    assert client.chat.completions.create.call_count == 2


def test_server_error_then_success_returns_the_answer(monkeypatch):
    import httpx2 as httpx
    error = llm.openai.InternalServerError("x", body=None,
                                           response=httpx.Response(502, request=httpx.Request("POST", "https://example.test")))
    fake_client(monkeypatch, [error, provider_response("ok")])
    monkeypatch.setattr(llm.time, "sleep", Mock())
    assert llm.chat([{"role": "user", "content": "test"}]).content == "ok"


def test_bad_request_body_is_not_copied(monkeypatch):
    import httpx2 as httpx
    error = llm.openai.BadRequestError("secret-du-corps", body=None,
                                       response=httpx.Response(400, request=httpx.Request("POST", "https://example.test")))
    fake_client(monkeypatch, [error])
    with pytest.raises(llm.ErreurLLM) as raised:
        llm.chat([{"role": "user", "content": "test"}])
    assert "400" in str(raised.value) and "secret-du-corps" not in str(raised.value)


# ---------- VULN-08 : copie obsolète ----------

def test_stale_copy_cannot_overwrite_a_newer_turn(monkeypatch, tmp_path):
    conversation = initial_venue(monkeypatch, tmp_path)
    first = load_conversation(conversation["conversation_id"], tmp_path)
    second = load_conversation(conversation["conversation_id"], tmp_path)
    monkeypatch.setattr(agent_module, "chat", lambda *args, **kwargs: message("Réponse."))
    continue_conversation(first, "Premier onglet", directory=tmp_path, orchestrator_factory=create_orchestrator)
    with pytest.raises(ConversationError, match="modifiée ailleurs"):
        continue_conversation(second, "Second onglet", directory=tmp_path, orchestrator_factory=create_orchestrator)
    messages = load_conversation(conversation["conversation_id"], tmp_path)["messages"]
    assert [item["content"] for item in messages if item["role"] == "user"][-1] == "Premier onglet"


# ---------- VULN-11 : météo limitée aux communes connues ----------

def test_weather_is_not_requested_for_an_unknown_city(monkeypatch):
    run = event_state.EventRun("Une soirée", interactive=True)
    monkeypatch.setattr(tools, "get_meteo", Mock(side_effect=AssertionError("Aucun appel réseau")))
    result = run.observe_weather("2026-11-30", "texte arbitraire envoyé à un service externe")
    assert result["code"] == "unknown_city" and run.event_data["results"]["weather"] == []
    monkeypatch.setattr(tools, "get_meteo", Mock(return_value={"error": "indisponible", "code": "api_error"}))
    assert run.observe_weather("2026-11-30", "namur")["status"] == "unavailable"
    tools.get_meteo.assert_called_once()
