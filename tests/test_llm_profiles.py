"""Teste les deux profils LLM : orchestrateur (Supervisor) et agents spécialisés, configurés par le .env.

Couvre le choix du fournisseur, de la clé et du modèle de chaque agent, ainsi que la tarification séparée
des deux profils (résumé d'usage, tableau du terminal et rapport des journaux).
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from model import llm, trace


def response(model: str = "modele-renvoye") -> SimpleNamespace:
    """Construit une fausse réponse de l'API OpenAI, terminée normalement et avec un usage de jetons."""
    message = SimpleNamespace(content="ok", tool_calls=None, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)], model=model,
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, completion_tokens_details=None))


@pytest.fixture
def two_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Orchestrateur sur OpenRouter, agents sur un autre fournisseur avec leur propre clé."""
    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(llm, "FICHIER_TRACES", tmp_path / "logs.jsonl")
    monkeypatch.setattr(llm, "JOURNAL", [])
    monkeypatch.setattr(llm, "BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm, "API_KEY", "cle-orchestrateur")
    monkeypatch.setattr(llm, "MODELE", "modele-orchestrateur")
    monkeypatch.setattr(llm, "BASE_URL_AGENTS", "https://agents.example/v1")
    monkeypatch.setattr(llm, "API_KEY_AGENTS", "cle-agents")
    monkeypatch.setattr(llm, "MODELE_AGENTS", "modele-agents")
    created = []

    def fake_openai(**kwargs: Any) -> SimpleNamespace:
        """Simule le constructeur OpenAI en mémorisant ses arguments et l'API simulée qu'il renvoie."""
        api = Mock(return_value=response())
        created.append({**kwargs, "api": api})
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api)))

    monkeypatch.setattr(llm.openai, "OpenAI", fake_openai)
    return created


def test_env_prefers_new_names_then_legacy_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que _env préfère le nouveau nom de variable non vide et se rabat sinon sur l'ancien nom."""
    monkeypatch.delenv("LLM_MODEL_ORCHESTRATOR", raising=False)
    monkeypatch.setenv("LLM_MODEL", "ancien-nom")
    assert llm._env("LLM_MODEL_ORCHESTRATOR", "LLM_MODEL") == "ancien-nom"
    monkeypatch.setenv("LLM_MODEL_ORCHESTRATOR", "  nouveau-nom  ")
    assert llm._env("LLM_MODEL_ORCHESTRATOR", "LLM_MODEL") == "nouveau-nom"
    monkeypatch.setenv("LLM_MODEL_ORCHESTRATOR", "   ")
    assert llm._env("LLM_MODEL_ORCHESTRATOR", "LLM_MODEL") == "ancien-nom"


def test_agents_reuse_the_orchestrator_configuration_when_their_lines_are_empty(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que les agents reprennent la configuration de l'orchestrateur si leurs variables sont vides."""
    monkeypatch.setattr(llm, "BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm, "API_KEY", "cle-orchestrateur")
    monkeypatch.setattr(llm, "MODELE", "modele-unique")
    supervisor, planning = llm.configuration("Supervisor"), llm.configuration("planning agent")
    assert supervisor["profil"] == "orchestrateur" and planning["profil"] == "agents"
    assert {key: planning[key] for key in ("base_url", "api_key", "model")} == \
           {"base_url": "https://openrouter.ai/api/v1", "api_key": "cle-orchestrateur", "model": "modele-unique"}
    monkeypatch.setattr(llm, "MODELE_AGENTS", "modele-agents")  # seul le modèle change : même fournisseur
    planning = llm.configuration("planning agent")
    assert planning["model"] == "modele-agents" and planning["api_key"] == "cle-orchestrateur"


def test_orchestrator_key_is_never_sent_to_another_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que la clé de l'orchestrateur n'est jamais envoyée au fournisseur distinct des agents."""
    monkeypatch.setattr(llm, "BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm, "API_KEY", "cle-orchestrateur")
    monkeypatch.setattr(llm, "MODELE", "m")
    monkeypatch.setattr(llm, "BASE_URL_AGENTS", "https://agents.example/v1")
    assert llm.configuration("writer agent")["api_key"] == ""
    problem = llm.verifier_configuration()
    assert "les agents" in problem and "LLM_API_KEY_AGENTS" in problem
    assert llm.verifier_configuration("Supervisor") is None
    with pytest.raises(llm.ErreurLLM, match="LLM_API_KEY_AGENTS"):
        llm.client("writer agent")
    monkeypatch.setattr(llm, "BASE_URL_AGENTS", "http://localhost:11434/v1")  # Ollama local : pas de clé requise
    assert llm.verifier_configuration() is None


def test_each_agent_calls_its_own_model_and_provider(two_models: list[dict[str, Any]]) -> None:
    """Vérifie que chaque agent appelle le modèle et le fournisseur de son profil, journal compris."""
    llm.chat([], agent="Supervisor")
    llm.chat([], agent="planning agent")
    llm.chat([], agent="budgetary agent")
    assert [(c["base_url"], c["api_key"]) for c in two_models] == [
        ("https://openrouter.ai/api/v1", "cle-orchestrateur"), ("https://agents.example/v1", "cle-agents")]
    orchestrator, agents = (c["api"] for c in two_models)
    assert orchestrator.call_args.kwargs["model"] == "modele-orchestrateur"
    assert [call.kwargs["model"] for call in agents.call_args_list] == ["modele-agents", "modele-agents"]
    assert [entry["modele"] for entry in llm.JOURNAL] == ["modele-orchestrateur", "modele-agents", "modele-agents"]


def test_decision_limit_and_openrouter_extensions_follow_the_agents_provider(
        two_models: list[dict[str, Any]]) -> None:
    """Vérifie que la limite de décision s'applique sans extensions OpenRouter chez un autre fournisseur."""
    llm.chat([], agent="decision making agent")
    kwargs = two_models[0]["api"].call_args.kwargs
    assert kwargs["max_tokens"] == llm.MAX_TOKENS_DECISION == 2048
    assert not {"response_format", "extra_body"} & kwargs.keys()  # fournisseur des agents ≠ OpenRouter


def test_provider_errors_name_the_variables_of_the_right_profile(
        two_models: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une erreur d'authentification nomme la variable de clé du profil de l'agent appelant."""
    import httpx2 as httpx  # client HTTP du SDK openai épinglé (comme dans test_orchestration)

    request = httpx.Request("POST", "https://agents.example/v1")
    error = llm.openai.AuthenticationError("401", response=httpx.Response(401, request=request), body=None)

    def refuse(**kwargs: Any) -> None:
        """Simule un appel à l'API refusé pour clé invalide."""
        raise error

    monkeypatch.setattr(llm, "client", lambda *_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=refuse))))
    with pytest.raises(llm.ErreurLLM, match="LLM_API_KEY_AGENTS"):
        llm.chat([], agent="planning agent")
    with pytest.raises(llm.ErreurLLM, match="LLM_API_KEY_ORCHESTRATOR"):
        llm.chat([], agent="Supervisor")


# ---------- Deux tarifs : orchestrateur et agents ----------


def two_model_usage() -> dict[str, Any]:
    """Construit un usage avec un appel de l'orchestrateur et un appel de l'agent de planification."""
    from model import usage as usages

    current = usages.new_usage()
    usages.add_call(current, "Supervisor", 1000, 200, "modele-orchestrateur")
    usages.add_call(current, "planning agent", 3000, 500, "modele-agents")
    return current


def test_each_agent_is_priced_with_its_own_model_and_the_total_is_their_sum() -> None:
    """Vérifie que chaque agent est facturé au tarif de son modèle et que le total est la somme des coûts."""
    from model import usage as usages

    rates = {"Supervisor": (1.0, 2.0), "planning agent": (0.1, 0.2)}
    result = usages.summarize(two_model_usage(), 1.0, 2.0, price_for=rates.get)
    assert result["agents"]["Supervisor"]["cost"] == 0.0014        # 1000×1 + 200×2
    assert result["agents"]["planning agent"]["cost"] == 0.0004    # 3000×0,1 + 500×0,2
    assert result["total"]["cost"] == 0.0018
    assert result["prices"]["by_agent"] == {"Supervisor": {"input": 1.0, "output": 2.0},
                                            "planning agent": {"input": 0.1, "output": 0.2}}
    # Un seul tarif pour tous (ancien comportement) : (1000 + 3000) × 1 + (200 + 500) × 2,
    # soit 0,0054 USD au lieu de 0,0018 : le modèle des agents serait surfacturé.
    assert usages.summarize(two_model_usage(), 1.0, 2.0)["total"]["cost"] == 0.0054


def test_a_missing_agent_rate_never_produces_an_underestimated_total() -> None:
    """Vérifie qu'un tarif d'agent inconnu rend le total inconnu plutôt que sous-estimé."""
    from model import usage as usages

    rates = {"Supervisor": (1.0, 2.0), "planning agent": (None, None)}
    result = usages.summarize(two_model_usage(), 1.0, 2.0, price_for=rates.get)
    assert result["agents"]["Supervisor"]["cost"] == 0.0014
    assert result["agents"]["planning agent"]["cost"] is None and result["total"]["cost"] is None


def test_agents_reuse_the_orchestrator_rate_only_for_the_same_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que les agents ne reprennent le tarif de l'orchestrateur que s'ils utilisent le même modèle."""
    monkeypatch.setattr(llm, "BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm, "MODELE", "modele-orchestrateur")
    monkeypatch.setattr(llm, "PRIX_ENTREE", 1.0)
    monkeypatch.setattr(llm, "PRIX_SORTIE", 2.0)
    assert llm.prix("Supervisor") == (1.0, 2.0)
    assert llm.prix("planning agent") == (1.0, 2.0)            # même modèle : même tarif
    monkeypatch.setattr(llm, "MODELE_AGENTS", "modele-agents")
    assert llm.prix("planning agent") == (None, None)          # autre modèle sans tarif : inconnu
    monkeypatch.setattr(llm, "PRIX_ENTREE_AGENTS", 0.1)
    monkeypatch.setattr(llm, "PRIX_SORTIE_AGENTS", 0.2)
    assert llm.prix("planning agent") == (0.1, 0.2) and llm.prix("Supervisor") == (1.0, 2.0)


def test_rate_variables_accept_new_and_legacy_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que les variables de tarif acceptent le nouveau et l'ancien nom, avec virgule décimale."""
    monkeypatch.delenv("LLM_PRICE_INPUT_PER_M_ORCHESTRATOR", raising=False)
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M", "0,20")
    assert llm.usages.parse_price(llm._env("LLM_PRICE_INPUT_PER_M_ORCHESTRATOR", "LLM_PRICE_INPUT_PER_M")) == 0.2
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M_ORCHESTRATOR", "0.5")
    assert llm.usages.parse_price(llm._env("LLM_PRICE_INPUT_PER_M_ORCHESTRATOR", "LLM_PRICE_INPUT_PER_M")) == 0.5


def test_orchestrator_saves_costs_computed_with_each_agent_rate(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Vérifie que la conversation enregistrée contient les coûts calculés avec le tarif de chaque agent."""
    from controller.event_controller import run_conversation
    from dao.conversation_dao import load_conversation
    from model import agent as agent_module
    from model.event_orchestrator import create_orchestrator

    monkeypatch.setattr(trace, "tracer", Mock())
    monkeypatch.setattr(llm, "FICHIER_TRACES", tmp_path / "logs.jsonl")
    monkeypatch.setattr(llm, "prix", lambda agent: (9.0, 9.0) if agent == "Supervisor" else (None, None))
    api = Mock(return_value=response())
    monkeypatch.setattr(llm, "client", lambda *_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api))))
    monkeypatch.setattr(agent_module, "chat", llm.chat)
    conversation = run_conversation("Bonjour", directory=tmp_path / "conv", orchestrator_factory=create_orchestrator)
    saved = load_conversation(conversation["conversation_id"], tmp_path / "conv")["messages"][-1]["usage"]
    assert saved["prices"]["by_agent"]["Supervisor"] == {"input": 9.0, "output": 9.0}
    assert saved["agents"]["Supervisor"]["cost"] == saved["total"]["cost"] == 0.000108  # (10 + 2) × 9 / 1e6


def test_terminal_table_shows_partial_costs_and_each_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que le tableau du terminal affiche les coûts partiels, les tarifs manquants et chaque tarif."""
    from io import StringIO

    from rich.console import Console
    from model import usage as usages

    output = StringIO()
    monkeypatch.setattr(trace, "console", Console(file=output, width=200, color_system=None))
    partial = usages.summarize(two_model_usage(), 1.0, 2.0, price_for={"Supervisor": (1.0, 2.0),
                                                                       "planning agent": (None, None)}.get)
    trace.usage_table(partial)
    text = output.getvalue()
    assert "0.001400" in text and "n/d" in text and "LLM_PRICE_INPUT_PER_M_AGENTS" in text
    output.truncate(0), output.seek(0)
    full = usages.summarize(two_model_usage(), 1.0, 2.0, price_for={"Supervisor": (1.0, 2.0),
                                                                    "planning agent": (0.1, 0.2)}.get)
    trace.usage_table(full)
    text = output.getvalue()
    assert "0.001800" in text and "0.1 $ (entrée) et 0.2 $ (sortie)" in text and "1 $ (entrée) et 2 $ (sortie)" in text


def test_log_report_accepts_a_separate_agents_rate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Vérifie que le rapport des journaux accepte un tarif d'agents séparé et exige ses deux prix."""
    import json

    from model import usage as usages

    log = tmp_path / "logs.jsonl"
    log.write_text("\n".join(json.dumps(entry) for entry in [
        {"demande": "aaaa1111", "agent": "Supervisor", "prompt_tokens": 1000, "completion_tokens": 200},
        {"demande": "aaaa1111", "agent": "planning agent", "prompt_tokens": 3000, "completion_tokens": 500},
    ]) + "\n", encoding="utf-8")
    assert usages._report(["--input", "1", "--output", "2", "--input-agents", "0.1", "--output-agents", "0.2",
                           "--log", str(log)]) == 0
    assert "0.001800" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        usages._report(["--input", "1", "--output", "2", "--input-agents", "0.1", "--log", str(log)])


# ---------- Température par profil et message d'erreur 400 ----------

def test_temperature_is_sent_only_when_configured_for_the_profile(
        two_models: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une température vide n'est pas envoyée et que chaque profil garde la sienne."""
    monkeypatch.setattr(llm, "TEMPERATURE", "")
    monkeypatch.setattr(llm, "TEMPERATURE_AGENTS", "0,3")  # virgule décimale acceptée
    llm.chat([], agent="Supervisor")
    llm.chat([], agent="planning agent")
    orchestrator, agents = (c["api"] for c in two_models)
    assert "temperature" not in orchestrator.call_args.kwargs
    assert agents.call_args.kwargs["temperature"] == 0.3


def test_invalid_temperature_names_the_variable_of_the_profile(
        two_models: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie qu'une température invalide est refusée avant l'appel, en nommant la bonne variable."""
    monkeypatch.setattr(llm, "TEMPERATURE", "chaud")
    monkeypatch.setattr(llm, "TEMPERATURE_AGENTS", "3")
    with pytest.raises(llm.ErreurLLM, match="LLM_TEMPERATURE_ORCHESTRATOR"):
        llm.chat([], agent="Supervisor")
    with pytest.raises(llm.ErreurLLM, match="LLM_TEMPERATURE_AGENTS"):
        llm.chat([], agent="writer agent")
    assert two_models == []  # aucun client créé, donc aucun appel envoyé


def test_bad_request_shows_only_the_provider_message_with_a_temperature_hint(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'erreur 400 reprend le seul message du fournisseur et conseille la bonne variable."""
    import httpx2 as httpx

    body = {"error": {"code": "invalid_request_error", "message": "`temperature` is deprecated for this model.",
                      "type": "invalid_request_error", "param": "secret-du-corps"}}
    error = llm.openai.BadRequestError("texte-brut", body=body,
                                       response=httpx.Response(400, request=httpx.Request("POST", "https://example.test")))

    def refuse(**kwargs: Any) -> None:
        """Simule un appel refusé par le fournisseur (erreur 400)."""
        raise error

    monkeypatch.setattr(llm, "TEMPERATURE", "0.3")
    monkeypatch.setattr(llm, "client", lambda *_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=refuse))))
    with pytest.raises(llm.ErreurLLM) as raised:
        llm.chat([], agent="Supervisor")
    text = str(raised.value)
    assert "`temperature` is deprecated for this model." in text and "LLM_TEMPERATURE_ORCHESTRATOR" in text
    assert "secret-du-corps" not in text and "invalid_request_error" not in text and "texte-brut" not in text
