"""Planning sans sur-utilisation d'outils : calendrier fourni par Python et budget de tours d'outils."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from model import agent as agent_module, trace
from model.agent import Agent
from model.agents import tools
from model.agents.agents import create_planning_agent
from model.event_state import EventRun


def call(name, **args):
    return SimpleNamespace(id=f"{name}-{len(args)}-{json.dumps(args, sort_keys=True)}",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def answer(content=None, *calls):
    return SimpleNamespace(content=content, tool_calls=list(calls) or None)


def test_calendar_lists_the_next_fridays_and_saturdays_strictly_after_today():
    calendar = tools.upcoming_dates("2026-11-30")  # lundi
    assert list(calendar.items())[:4] == [("2026-12-04", "fri"), ("2026-12-05", "sat"),
                                          ("2026-12-11", "fri"), ("2026-12-12", "sat")]
    assert len(calendar) == 8 and all(day > "2026-11-30" for day in calendar)
    assert tools.upcoming_dates("2026-12-05", "saturday", weeks=2) == {"2026-12-12": "sat", "2026-12-19": "sat"}
    assert tools.upcoming_dates("2026-11-30", "Friday") == {"2026-12-04": "fri", "2026-12-11": "fri",
                                                            "2026-12-18": "fri", "2026-12-25": "fri"}
    assert tools.weather_available_until("2026-11-30") == "2026-12-15"  # 16 jours, aujourd'hui inclus


def test_planning_context_carries_calendar_and_weather_horizon():
    run = EventRun("Organise une soirée à Namur samedi.", interactive=True)
    run.today = "2026-11-30"
    run.event_data["requirements"].update(city="Namur", weekday="saturday")
    context = run.get_planning_context()
    assert context["calendar"] == tools.upcoming_dates("2026-11-30", "saturday")
    assert context["weather_available_until"] == "2026-12-15"


def test_planning_agent_has_a_two_round_tool_budget():
    assert create_planning_agent().max_tool_rounds == 2
    assert Agent("x", "y").max_tool_rounds is None  # les autres agents sont inchangés


def test_model_looping_on_get_next_day_is_forced_to_answer_after_two_rounds(monkeypatch):
    """Rejoue le journal du 30/11 : DeepSeek cherchait les samedis un par un (8 à 11 appels)."""
    monkeypatch.setattr(trace, "tracer", Mock())
    looping = iter(["2026-11-30", "2026-12-05", "2026-12-12", "2026-12-19", "2026-12-26"])
    seen_tools = []

    def chat(messages, tools=None, agent=None, **kwargs):
        seen_tools.append(tools)
        if tools is None:  # plus d'outils : le modèle doit conclure
            return answer('{"start": "2026-12-12T20:00", "end": "2026-12-12T23:59"}')
        return answer(None, call("get_next_day", day="saturday", from_date=next(looping)))

    monkeypatch.setattr(agent_module, "chat", chat)
    planning = create_planning_agent()
    result = planning.run("{}", validate=json.loads)
    assert json.loads(result) == {"start": "2026-12-12T20:00", "end": "2026-12-12T23:59"}
    assert len(seen_tools) == 3  # 2 tours d'outils + la réponse, au lieu d'une boucle jusqu'à 10
    assert seen_tools[0] and seen_tools[1] and seen_tools[2] is None
    assert planning.last_status == "success"


def test_budget_message_is_sent_once_and_traced(monkeypatch):
    tracer = Mock()
    monkeypatch.setattr(trace, "tracer", tracer)
    captured = []

    def chat(messages, tools=None, agent=None, **kwargs):
        captured.append([dict(m) if isinstance(m, dict) else m for m in messages])
        if tools is None:
            return answer('{"start": "2026-12-12T20:00", "end": "2026-12-12T23:59"}')
        return answer(None, call("get_next_day", day="friday", from_date=f"2026-12-0{len(captured)}"))

    monkeypatch.setattr(agent_module, "chat", chat)
    create_planning_agent().run("{}", validate=json.loads)
    final_messages = captured[-1]
    budget = [m for m in final_messages if isinstance(m, dict) and m.get("role") == "user"
              and "Tool budget reached" in m.get("content", "")]
    assert len(budget) == 1
    assert any(c.args[1] == "INFO" and "Budget d'outils atteint" in c.args[2] for c in tracer.call_args_list)


def test_agent_answering_within_budget_is_unchanged(monkeypatch):
    monkeypatch.setattr(trace, "tracer", Mock())
    calls = []

    def chat(messages, tools=None, agent=None, **kwargs):
        calls.append(tools)
        return answer('{"start": "2026-12-12T20:00", "end": "2026-12-12T23:59"}')

    monkeypatch.setattr(agent_module, "chat", chat)
    create_planning_agent().run("{}", validate=json.loads)
    assert len(calls) == 1 and calls[0]  # un seul appel, outils proposés
