"""Teste l'extraction de l'objet JSON final des réponses de spécialistes rédigées avant cet objet.

Cas réels issus de DeepSeek V4 Flash (journal du 30/11) : texte libre suivi d'un bloc ```json.
"""
import json
from typing import Any

import pytest

from model.event_state import EventRun, TaskImpossible, load_json_object, parse_object

# Réponses finales réelles du Planning Agent, refusées auparavant (« Expecting value: line 1 column 1 »).
DEEPSEEK_FENCED = (" Since no specific preferences were given, I'll choose a Friday evening that allows enough "
                   "preparation time. 2026-12-18 is a Friday, about 2.5 weeks away - that's reasonable.\n\n"
                   "For a soirée, let's go with 19:00 start and 23:00 end.\n\n"
                   "```json\n{\"start\": \"2026-12-18T19:00\", \"end\": \"2026-12-18T23:00\"}\n```")
DEEPSEEK_MULTILINE = (" slightly more common for evening events.\n\nLet me go with 20:00 to 23:59 on December 19, 2026.\n\n"
                      "```json\n{\n  \"start\": \"2026-12-19T20:00\",\n  \"end\": \"2026-12-19T23:59\"\n}\n```")


def test_pure_json_is_unchanged() -> None:
    """Vérifie qu'une réponse en JSON pur est analysée telle quelle."""
    assert parse_object('{"start": "2026-12-18T19:00", "end": "2026-12-18T23:00"}') == \
        {"start": "2026-12-18T19:00", "end": "2026-12-18T23:00"}


@pytest.mark.parametrize("text, expected", [
    (DEEPSEEK_FENCED, {"start": "2026-12-18T19:00", "end": "2026-12-18T23:00"}),
    (DEEPSEEK_MULTILINE, {"start": "2026-12-19T20:00", "end": "2026-12-19T23:59"}),
    ("Je propose cette répartition :\n{\"venue\": 0.4, \"catering\": 0.3, \"provider\": 0.3}",
     {"venue": 0.4, "catering": 0.3, "provider": 0.3}),
    ("Choix : {\"id\": \"traiteur_076\", \"formula_id\": \"formule_02\", \"meta\": {\"x\": 1}}  \n",
     {"id": "traiteur_076", "formula_id": "formule_02", "meta": {"x": 1}}),
    ("```\n{\"id\": \"salle_054\"}\n```", {"id": "salle_054"}),
])
def test_final_object_of_a_written_answer_is_extracted(text: str, expected: dict[str, Any]) -> None:
    """Vérifie que l'objet JSON final d'une réponse rédigée est extrait, avec ou sans bloc de code."""
    assert parse_object(text) == expected


def test_only_the_last_block_or_the_trailing_object_is_used() -> None:
    """Vérifie que seul le dernier bloc ou l'objet final est retenu, jamais un objet au milieu du texte."""
    two_blocks = "Brouillon : ```json\n{\"id\": \"salle_010\"}\n``` puis final : ```json\n{\"id\": \"salle_054\"}\n```"
    assert load_json_object(two_blocks) == {"id": "salle_054"}
    middle = "J'hésite avec {\"id\": \"salle_010\"} mais je n'ai pas conclu."
    with pytest.raises(ValueError):  # un objet perdu au milieu du texte n'est jamais retenu
        load_json_object(middle)


@pytest.mark.parametrize("text", ["Aucune date possible.", "", "```json\n{invalide}\n```", "[1, 2]"])
def test_answers_without_a_valid_object_are_still_refused(text: str) -> None:
    """Vérifie qu'une réponse sans objet JSON valide est toujours refusée."""
    with pytest.raises(ValueError):
        parse_object(text)


def test_business_error_inside_a_written_answer_is_still_a_task_impossible() -> None:
    """Vérifie qu'une erreur métier dans une réponse rédigée lève toujours TaskImpossible."""
    with pytest.raises(TaskImpossible, match="Aucune salle"):
        parse_object('Après recherche :\n```json\n{"error": "Aucune salle compatible."}\n```')


def test_planning_validation_accepts_the_logged_deepseek_answer_and_keeps_its_rules() -> None:
    """Vérifie que la validation du planning accepte la réponse DeepSeek journalisée et ses règles."""
    run = EventRun("Organise une soirée à Namur pour 100 personnes.")
    run.today = "2026-11-30"
    run.validate_planning(DEEPSEEK_FENCED)  # même règles qu'avant : format, date future…
    past = DEEPSEEK_FENCED.replace("2026-12-18", "2026-11-01")
    with pytest.raises(ValueError, match="passée"):
        run.validate_planning(past)
    assert json.loads(json.dumps(parse_object(DEEPSEEK_FENCED)))  # sérialisable tel quel
