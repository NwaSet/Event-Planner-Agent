"""Permet de tenir l'état métier d'un événement et de contrôler chaque tour de conversation.

Couche Model : la classe EventRun conserve exigences, tâches, résultats et workflow (validations,
archives), vérifie les sorties des spécialistes et produit les bilans ; la persistance est assurée par le DAO.
Les fonctions du module normalisent les exigences, résument un plan et lisent les objets JSON des agents.
"""

import json
import math
import re
from collections.abc import Callable
from copy import deepcopy
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from . import trace
from .agents import tools
from .llm import description_erreur
from .finance import amount, money, venue_cost, catering_cost, provider_cost, financial_lines
from .agents.search import (CATALOGS, check_schedule, compact_tool, load_catalogs, search_candidates,
                            normalize_arguments, event_type_error)

if TYPE_CHECKING:
    from .agent import Agent


PENDING = ("pending", "invalidated")
TASKS = ("planning", "budget", "venue", "catering", "provider", "documents")
# Entreprises écartées par un remplacement explicite, sur le modèle de rejected_venues pour les salles.
REJECTED_SUPPLIERS = {"catering": "rejected_caterers", "provider": "rejected_providers"}


def supplier_selection(results: dict[str, Any], category: str) -> dict[str, Any] | None:
    """Renvoie la sélection enregistrée d'un traiteur ou d'un prestataire.

    Args:
        results: Résultats de l'événement (event_data["results"]).
        category: catering ou provider.

    Returns:
        Sélection {id, formula_id|kit_id}, ou None sans sélection.
    """
    if category == "provider":
        return results["providers"][0] if results["providers"] else None
    return results[category]
# Question ajoutée d'office à la réponse finale du Supervisor (voir EventRun.request_validation).
VALIDATION_QUESTION = ("Validez-vous cette proposition ? Répondez « oui » pour l'approuver, "
                       "ou « non » suivi de la correction souhaitée.")
# « non » suivi d'un motif : « non, plutôt à Liège », « Non. Correction demandée : … ».
_REFUSAL = re.compile(r"^\s*(?:non|no|n)\b[\s,.;:!?\-–—]*(.*\S)", re.IGNORECASE | re.DOTALL)


def refusal_reason(text: str) -> str | None:
    """Renvoie la correction qui accompagne un refus (« non, … »), ou None sans motif.

    Args:
        text: Réponse de l'utilisateur à une validation.

    Returns:
        Motif du refus nettoyé, ou None si le texte n'est pas un refus motivé.
    """
    match = _REFUSAL.match(text) if isinstance(text, str) else None
    reason = match.group(1).strip(" .!?,;:-–—") if match else ""
    return trace.clean_text(reason) if reason else None
REQUIREMENT_PROPERTIES = {
    "city": {"type": "string"}, "province": {"type": "string"},
    "location_scope": {"type": "string", "enum": ["city", "nearest", "province_fallback"],
                       "description": "nearest par défaut : commune compatible la plus proche ; city seulement pour une commune strictement imposée ; province_fallback limite aux villes de la même province."},
    "event_type": {"type": "string", "description": "Catégorie précise du catalogue seulement."},
    "guests": {"type": "integer", "minimum": 1},
    "budget_total": {"type": ["number", "null"], "minimum": 0},
    "date": {"type": "string", "description": "Date imposée YYYY-MM-DD."},
    "weekday": {"type": "string", "enum": list(tools.DAYS), "description": "Jour demandé, sans inventer une date."},
    "rental_period": {"type": "string", "enum": ["journee", "soiree"]},
    "space_type": {"type": "string", "enum": ["interieur", "exterieur", "les deux"], "description": "Type d'espace explicitement imposé, jamais une valeur par défaut."},
    "planning": {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
                 "required": ["start", "end"], "additionalProperties": False},
    "music_required": {"type": "boolean", "description": "Exigence musicale explicite ; omettre si inconnue."},
    "music_end": {"type": "string", "description": "Fin de musique imposée YYYY-MM-DDTHH:MM si distincte."},
    "preferences": {"type": "string"},
    "document_kind": {"type": "string", "enum": ["email", "synthesis"]},
    **{category + "_constraints": {"type": "object", "additionalProperties": False,
                                  "description": "Exigences métier explicites : plafond propre au service, IDs autorisés, caractéristiques imposées.",
                                  # Types et valeurs permises seulement : les descriptions des outils de recherche,
                                  # déjà connues de Decision-Making, alourdiraient chaque appel du Supervisor.
                                  "properties": {key: {field: content for field, content in value.items() if field != "description"}
                                                 for key, value in schema["function"]["parameters"]["properties"].items() if key != "limit"}}
       for category, (_, _, schema, _) in CATALOGS.items()},
}


def business_requirements(requirements: Any) -> Any:
    """Normalise les exigences métier en lisant les anciens noms, sans paramètres techniques de pagination.

    Args:
        requirements: Exigences à normaliser ; une valeur qui n'est pas un dict est renvoyée telle quelle.

    Returns:
        Copie des exigences avec les filtres `<catégorie>_filters` renommés en `<catégorie>_constraints`
        et sans les anciens paramètres de facturation ni de pagination.
    """
    if not isinstance(requirements, dict):
        return requirements
    result = deepcopy(requirements)
    # Anciens paramètres de facturation sans effet sur les catalogues académiques.
    for field in ("catering_distance_km", "provider_distance_km", "provider_vehicles", "provider_vat_rate", "accessible", "seated"):
        result.pop(field, None)
    for category in CATALOGS:
        legacy = result.pop(category + "_filters", None)
        key = category + "_constraints"
        if legacy is not None:
            result[key] = {**legacy, **result.get(key, {})} if isinstance(legacy, dict) else legacy
        if isinstance(result.get(key), dict):
            for field in ("limit", "accessible", "seated", "provider_id"):
                result[key].pop(field, None)
            if not result[key]:
                result.pop(key)
    return result


def compact_plan(plan: dict[str, Any], revision: int) -> dict[str, Any]:
    """Photographie un plan pour un accord : contraintes et identifiants, jamais les fiches catalogue.

    Args:
        plan: État de l'événement (ou ancien plan à plat) dont on extrait les décisions.
        revision: Numéro de révision du plan auquel l'accord se rattache.

    Returns:
        Plan compact : exigences, planning, budget, identifiants retenus, météo et révision.
    """
    results = plan.get("results", plan)
    providers = results.get("providers", [results["provider"]] if results.get("provider") else [])

    def selection(value: dict[str, Any] | None, *keys: str) -> dict[str, Any] | None:
        """Renvoie les seules clés demandées d'une sélection, ou None si elle est vide."""
        return {key: value[key] for key in keys if key in value} if value else None
    return {"requirements": business_requirements(plan.get("requirements", {})),
            "planning": results.get("planning"), "budget": results.get("budget"),
            "venue": selection(results.get("venue"), "id"),
            "catering": selection(results.get("catering"), "id", "formula_id"),
            "providers": [selection(item, "id", "kit_id") for item in providers],
            "weather": results.get("weather", []), "revision": revision}


def encode(value: Any) -> str:
    """Sérialise une valeur en JSON compact, stable (clés triées) et sans échappement ASCII.

    Args:
        value: Valeur sérialisable en JSON.

    Returns:
        Texte JSON compact.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def first_weekday_date(text: str, today: str) -> str | None:
    """Résout « premier samedi de décembre » depuis la date du tour, sans année inventée.

    Args:
        text: Demande de l'utilisateur.
        today: Date du tour au format YYYY-MM-DD.

    Returns:
        Date ISO résolue (année suivante si la date est déjà passée), ou None sans formulation reconnue.
    """
    weekdays = "lundi mardi mercredi jeudi vendredi samedi dimanche".split()
    months = "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre".split()
    match = re.search(r"\bpremier (" + "|".join(weekdays) + r") (?:de |d['’])?(" + "|".join(months) + r")(?:\s+(20\d{2}))?\b", tools._normalize(text))
    if not match:
        return None
    day, month, year = match.groups()
    reference = date.fromisoformat(today)
    start = date(int(year) if year else reference.year, months.index(month) + 1, 1)
    result = start + timedelta(days=(weekdays.index(day) - start.weekday()) % 7)
    if not year and result < reference:
        start = date(reference.year + 1, start.month, 1)
        result = start + timedelta(days=(weekdays.index(day) - start.weekday()) % 7)
    return result.isoformat()


def describe_filters(filters: dict[str, Any]) -> str:
    """Décrit en français lisible les filtres de recherche appliqués.

    Args:
        filters: Filtres de recherche d'une catégorie (la clé `limit` est ignorée).

    Returns:
        Description « libellé : valeur » séparée par des points-virgules, ou « critères demandés ».
    """
    labels = {"city": "ville", "province": "province", "event_type": "type d'événement",
              "guests": "effectif", "max_budget": "plafond en EUR", "rental_period": "location",
              "ids": "identifiants autorisés",
              "space_type": "espace"}

    def display(value: Any) -> str:
        """Renvoie l'affichage français d'une valeur de filtre (liste, booléen ou code)."""
        if isinstance(value, list):
            return ", ".join(display(item) for item in value) or "aucun"
        if isinstance(value, bool):
            return "oui" if value else "non"
        return {"soiree_etudiante": "soirée étudiante", "soiree": "soirée", "journee": "journée"}.get(
            str(value), str(value).replace("_", " "))

    return "; ".join(f"{labels.get(key, key.replace('_', ' '))} : {display(value)}"
                     for key, value in filters.items() if key != "limit") or "critères demandés"


def normalize_preferences(value: Any) -> Any:
    """Ramène les préférences au seul format transmis aux agents : du texte, sans perdre les clés.

    Args:
        value: Préférences fournies (texte ou objet).

    Returns:
        Le JSON compact d'un objet, ou la valeur inchangée dans les autres cas.
    """
    return encode(value) if isinstance(value, dict) else value


class TaskImpossible(Exception):
    """Signale un conflit explicite rapporté par un spécialiste : aucune réparation JSON à tenter."""


class ConstraintRevisionRequired(ValueError):
    """Signale qu'une délégation tente de modifier implicitement une exigence persistante."""


class InvalidSavedState(ValueError):
    """Signale un état sauvegardé inutilisable ; user_message est présentable tel quel par le contrôleur."""

    def __init__(self, message: str) -> None:
        """Construit l'exception et le message destiné à l'utilisateur.

        Args:
            message: Description du problème de l'état sauvegardé.
        """
        super().__init__(message)
        self.user_message = (message + " La conversation ne peut pas être reprise ; "
                             "ouvrez une nouvelle conversation (l'historique reste consultable).")


# Texte libre d'un spécialiste persisté puis relu par le Supervisor : borné et sans contrôle.
SPECIALIST_TEXT_LIMIT = 300


def specialist_text(text: str) -> str:
    """Nettoie et borne un texte libre de spécialiste avant sa persistance.

    Args:
        text: Texte fourni par le spécialiste.

    Returns:
        Texte sans caractères de contrôle, limité à SPECIALIST_TEXT_LIMIT caractères.
    """
    return trace.clean_text(text, SPECIALIST_TEXT_LIMIT).strip()


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def load_json_object(text: str) -> Any:
    """Lit du JSON pur, sinon l'objet final d'une réponse rédigée (« … ```json {…}``` » ou « … {…} »).

    Certains modèles (DeepSeek…) écrivent leur raisonnement avant l'objet demandé. On ne retient
    que le dernier bloc ```json``` ou l'objet qui termine la réponse : jamais un objet perdu au
    milieu du texte. Le contenu est ensuite validé par les mêmes règles strictes.

    Args:
        text: Réponse brute du modèle.

    Returns:
        Valeur JSON décodée.

    Raises:
        ValueError: Si aucun JSON valide n'est trouvé (erreur de décodage du texte d'origine).
    """
    try:
        return json.loads(text)
    except ValueError as error:
        original = error
    fenced = _JSON_FENCE.findall(text)
    if fenced:
        return json.loads(fenced[-1])
    stripped, decoder = text.rstrip(), json.JSONDecoder()
    for start in (index for index, char in enumerate(stripped) if char == "{"):
        try:
            value, end = decoder.raw_decode(stripped, start)
        except ValueError:
            continue
        if end == len(stripped):  # l'objet le plus englobant qui termine la réponse
            return value
    raise original


def parse_object(text: str) -> dict[str, Any]:
    """Décode la réponse d'un spécialiste en objet JSON, en traduisant son champ `error` en impossibilité.

    Args:
        text: Réponse brute du spécialiste.

    Returns:
        Objet JSON décodé.

    Raises:
        ValueError: Si la réponse n'est pas un objet JSON.
        TaskImpossible: Si l'objet contient un champ `error` non vide.
    """
    value = load_json_object(text)
    if not isinstance(value, dict):
        raise ValueError("Un objet JSON est attendu.")
    if isinstance(value.get("error"), str) and value["error"].strip():
        raise TaskImpossible(specialist_text(value["error"]))
    return value


class EventRun:
    """Porte l'état métier d'un événement pendant un tour et contrôle les délégations aux spécialistes.

    L'état (exigences, tâches, résultats, workflow) est rechargé, validé puis enrichi par le Supervisor ;
    Python vérifie chaque sortie, calcule les coûts et rédige les bilans sans faire de choix qualitatif.
    """

    def __init__(self, request: str, max_llm_calls: int = 24, max_delegations: int = 8, *,
                 event_data: dict[str, Any] | None = None, interactive: bool = False,
                 messages: list[dict[str, Any]] | None = None) -> None:
        """Construit l'état du tour, en restaurant et réparant un état sauvegardé si fourni.

        Args:
            request: Demande de l'utilisateur pour ce tour.
            max_llm_calls: Nombre maximal d'appels au modèle pendant le tour.
            max_delegations: Nombre maximal de délégations aux spécialistes pendant le tour.
            event_data: État sauvegardé de l'événement à reprendre ; nouvel événement si None.
            interactive: True en mode conversationnel (validations au message suivant).
            messages: Historique de la conversation ; seuls les messages utilisateur sont relus.

        Raises:
            InvalidSavedState: Si l'état sauvegardé a une structure irréparable.
        """
        self.interactive = interactive
        self.turn_request = request
        self.user_requests = [item["content"] for item in messages or [] if item.get("role") == "user"] + [request]
        self.turn_actions = False
        self.direct_reply = None
        self.answered_question = None
        self.resume_writer = None
        self.deferred_validation = None  # validation d'office mise de côté pendant une nouvelle demande
        self.search_filters = {}  # Essais de recherche du tour, jamais des exigences persistantes.
        self.event_data = {"requirements": {},
                           "results": {"planning": None, "budget": None, "venue": None, "catering": None,
                                       "providers": [], "documents": [], "weather": []},
                           "tasks": {}, "workflow": {"request": request, "plan_approval": None,
                           "location_search": None, "pending_input": None, "revision": 0,
                           "document_archive": [], "decision_archive": [], "approval_archive": [],
                           "rejected_venues": [], "rejected_caterers": [], "rejected_providers": [],
                           "venue_replacement_pending": False,
                           "budget_categories": None}}
        if event_data:
            restored = deepcopy(event_data)
            results = restored.pop("results", {})
            for key in self.event_data["results"]:
                if key in restored:
                    results[key] = restored.pop(key)
            workflow = restored.pop("workflow", {})
            for key in self.event_data["workflow"]:
                if key in restored:
                    workflow[key] = restored.pop(key)
            self.event_data["results"].update(results)
            self.event_data["workflow"].update(workflow)
            for key in ("requirements", "tasks"):
                if key in restored:
                    self.event_data[key] = restored[key]
            self._check_restored_shape()
        self.event_data["requirements"] = {key: value for key, value in business_requirements(self.event_data["requirements"]).items()
                                           if key in REQUIREMENT_PROPERTIES}
        if event_data:
            self._drop_invalid_requirements()
        workflow = self.event_data["workflow"]
        for approval in [workflow["plan_approval"], workflow["pending_input"], *workflow["approval_archive"]]:
            if approval and "plan" in approval:
                approval["plan"] = compact_plan(approval["plan"], approval.get("revision", workflow["revision"]))
        for task, outcome in self.event_data["tasks"].items():
            for key in ("task", "result", "details"):
                outcome.pop(key, None)
            if outcome.get("status") == "no_match":
                outcome["retryable"] = False
            if outcome.get("status") == "invalidated":
                outcome["status"] = "pending"  # Lecture des conversations antérieures.
            if (event_data and self.interactive and outcome.get("status") == "error"
                    and outcome.get("code") in ("invalid_output", "interrupted_output", "execution_error", "llm_error")):
                outcome["retryable"] = True  # Nouveau tour humain : le spécialiste peut être relancé, sans invalider les succès.
        self.catalogs = load_catalogs()
        # Garde-fou ciblé : conserver une catégorie explicitement nommée dans la demande.
        # Les autres interprétations et les choix qualitatifs restent confiés aux agents.
        wording = tools._normalize(request) if not event_data else ""
        student_event = r"\b(?:soirees? etudiantes?|evenements? etudiants?)\b"
        if re.search(student_event, wording) and not re.search(
                r"\b(?:pas|sans|hors|non) (?:une? |de |des? )?" + student_event, wording):
            self.event_data["requirements"]["event_type"] = "soiree_etudiante"
        # Filet ciblé pour les faits littéraux omis par le Supervisor. Pas de choix
        # qualitatif ni d'interprétation des formulations ambiguës ici.
        req = self.event_data["requirements"]
        cities = {row["lieux"]["commune"] for row in self.catalogs["venue"]} if isinstance(self.catalogs["venue"], list) else set()
        mentioned = [city for city in cities
                     if re.search(r"\ba\s+" + re.escape(tools._normalize(city)) + r"\b", wording)
                     and not re.search(r"\b(?:pas|sauf)\s+a\s+" + re.escape(tools._normalize(city)) + r"\b", wording)]
        if len(mentioned) == 1:
            req["city"] = mentioned[0]
        locations = []
        for city in cities:
            name = re.escape(tools._normalize(city)) + r"\b"
            strict = re.search(r"\b(?:uniquement a |obligatoirement (?:dans la commune de |a )|pas en dehors de )" + name, wording)
            soft = re.search(r"\b(?:dans le coin de |autour de |pres de |dans les environs de )" + name, wording)
            negated = re.search(r"\b(?:pas |sans )(?:dans le coin de |autour de |pres de |dans les environs de )" + name, wording)
            if strict or (soft and not negated):
                locations.append((city, "city" if strict else "nearest"))
        if len(locations) == 1 and ("city" not in req or req["city"] == locations[0][0]):
            req["city"], req["location_scope"] = locations[0]
        headcounts = re.findall(r"\b(?:pour|de)\s+(\d+)\s+(?:personnes|invites|participants|convives)\b", wording)
        if len(set(headcounts)) == 1 and int(headcounts[0]) > 0:
            req["guests"] = int(headcounts[0])
        if re.search(r"\bpour (?:un |une? )?anniversaire\b", wording):
            req.setdefault("event_type", "anniversaire")
        # Une rédaction explicitement demandée ne peut disparaître de la liste des tâches.
        email_requested = re.search(r"\b(?:redige|rediger|ecris|ecrire|prepare|preparer)\s+(?:un |une? |l')?(?:e-?mail|courriel)\b", wording)
        if not self.interactive and email_requested and not re.search(r"\b(?:ne|pas|sans)\s+(?:\w+\s+){0,2}(?:redige|rediger|ecris|ecrire|prepare|preparer)\b", wording):
            req["document_kind"] = "email"
            self.event_data["tasks"]["documents"] = {"status": "pending"}
            if re.search(r"\b(?:une|la) salle\b", wording):
                self.event_data["tasks"]["venue"] = {"status": "pending"}
        # Un compteur et le dernier contexte utile par tâche, sans cache de résultats.
        self.attempts = {}
        self.scope_declared = False
        self.today = date.today().isoformat()
        self.counters = {"llm_calls": 0, "delegations": 0,
                         "max_llm_calls": max_llm_calls, "max_delegations": max_delegations}
        if event_data:
            self._repair_selections()
        if self.interactive:
            self.register_document_request()
        self.reconcile_budget_task()
        document = self.event_data["tasks"].get("documents", {}).get("document")
        if document and not document.get("recipient"):
            document["recipient"] = self.describe_document(document["request"])["recipient"]
        stored_type = self.event_data["requirements"].get("event_type")
        if event_data and isinstance(stored_type, str) and tools._normalize(stored_type) in ("afterwork", "after work"):
            correction = {"event_type": tools.normalize_event_type(stored_type)}
            previous = self.event_data["requirements"].get("catering_constraints", {})
            if messages:
                verified = self.requested_catering_filters(previous, verify_source=True)
                correction["catering_constraints"] = {key: None for key in previous if key not in verified}
                resolved = next((value for text in reversed(self.user_requests)
                                 if (value := first_weekday_date(text, self.today))), None)
                stored_date = self.event_data["requirements"].get("date", self.today)
                if resolved and stored_date < self.today and stored_date[:4] not in " ".join(self.user_requests):
                    correction["date"] = resolved
            self.revise_event(requirements=correction)

    # --- Contrôle de l'état rechargé : le JSON est une donnée, pas une garantie de forme ---

    PENDING_KINDS = ("clarification", "plan_approval", "email_approval")

    def _check_restored_shape(self) -> None:
        """Vérifie la structure indispensable de l'état rechargé.

        Une incohérence irréparable donne un message clair (InvalidSavedState), pas une exception brute ;
        un accord ou une attente illisible est simplement abandonné.
        """
        data, problems = self.event_data, []
        for key in ("requirements", "tasks", "results", "workflow"):
            if not isinstance(data[key], dict):
                raise InvalidSavedState(f"État sauvegardé incompatible : « {key} » doit être un objet.")
        for task, outcome in data["tasks"].items():
            if task not in TASKS or not isinstance(outcome, dict) or not isinstance(outcome.get("status"), str):
                problems.append(f"tâche « {task} »")
        results, workflow = data["results"], data["workflow"]
        problems += [key for key in ("providers", "documents", "weather") if not isinstance(results.get(key), list)]
        problems += [key for key in ("document_archive", "decision_archive", "approval_archive", "rejected_venues",
                                     *REJECTED_SUPPLIERS.values())
                     if not isinstance(workflow.get(key), list)]
        if type(workflow.get("revision")) is not int:
            problems.append("revision")
        for key in ("venue", "catering"):
            if results.get(key) is not None and not (isinstance(results[key], dict) and "id" in results[key]):
                problems.append(key)
        if isinstance(results.get("providers"), list) and any(not isinstance(item, dict) or "id" not in item
                                                               for item in results["providers"]):
            problems.append("providers")
        if problems:
            raise InvalidSavedState("État sauvegardé incompatible : " + ", ".join(dict.fromkeys(problems)) + ".")
        approval = workflow.get("plan_approval")
        if approval is not None and not (isinstance(approval, dict) and isinstance(approval.get("approved"), bool)):
            workflow["plan_approval"] = None  # Un accord illisible ne vaut jamais accord.
        pending = workflow.get("pending_input")
        if pending is not None and not self._valid_pending(pending):
            # Sans contenu exact, une validation ne peut pas être présentée : elle est abandonnée
            # plutôt que de bloquer la conversation à chaque message.
            workflow["pending_input"] = None
            trace.tracer("EventRun", "INFO", "Question ou validation en attente illisible : ignorée.")

    def _valid_pending(self, pending: Any) -> bool:
        """Indique si une question ou validation en attente rechargée est complète et présentable."""
        if not isinstance(pending, dict) or pending.get("kind") not in self.PENDING_KINDS:
            return False
        if not isinstance(pending.get("content"), str) or not pending["content"].strip():
            return False
        if pending["kind"] == "clarification":
            return True
        if type(pending.get("revision")) is not int:
            return False
        # resume vaut None pour une validation demandée d'office (aucune rédaction à reprendre).
        return pending["kind"] == "email_approval" or (isinstance(pending.get("plan"), dict)
                                                       and isinstance(pending.get("resume", False), (dict, type(None))))

    def _drop_invalid_requirements(self) -> None:
        """Retire (et signale) chaque exigence rechargée invalide au lieu de l'utiliser."""
        requirements = self.event_data["requirements"]
        for key, value in list(requirements.items()):
            spec = REQUIREMENT_PROPERTIES[key]
            kinds = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
            if key.endswith("_constraints"):
                valid = isinstance(value, dict) and tools._validate_filters(value, CATALOGS[key[:-12]][2])[1] is None
            elif key == "planning":
                try:
                    check_schedule(value)
                    valid = True
                except (ValueError, TypeError):
                    valid = False
            else:
                valid = ((value is None and "null" in kinds)
                         or ("string" in kinds and isinstance(value, str) and bool(value.strip()))
                         or ("integer" in kinds and type(value) is int and value >= spec.get("minimum", 0))
                         or ("number" in kinds and type(value) in (int, float) and math.isfinite(value) and value >= 0)
                         or ("boolean" in kinds and type(value) is bool))
                if valid and "enum" in spec:
                    valid = value in spec["enum"]
            if not valid:
                requirements.pop(key)
                trace.tracer("EventRun", "INFO", f"Exigence sauvegardée invalide ignorée : {key}.")

    def _repair_selections(self) -> None:
        """Rouvre la sélection dont la fiche a disparu du catalogue (catalogue modifié) au lieu de bloquer."""
        for category in CATALOGS:
            rows = self.catalogs[category]
            if not isinstance(rows, list):
                continue
            field = "providers" if category == "provider" else category
            value = self.event_data["results"][field]
            selection = (value[0] if value else None) if category == "provider" else value
            if not selection:
                continue
            row = next((item for item in rows if item.get("id") == selection.get("id")), None)
            offer_key, offers = {"catering": ("formula_id", "formules"), "provider": ("kit_id", "kits")}.get(category, (None, None))
            valid = row is not None and (offer_key is None or any(
                offer.get("id") == selection.get(offer_key) for offer in row.get(offers, [])))
            if not valid:
                self.invalidate(category, "Fiche du catalogue introuvable : une nouvelle sélection est nécessaire.")

    def reconcile_budget_task(self) -> None:
        """Aligne la tâche budget sur le plafond global, dont l'absence rend la répartition inutile.

        Une répartition ne bloque jamais un événement sans plafond global.
        """
        tasks = self.event_data["tasks"]
        if self.event_data["requirements"].get("budget_total") is None:
            if "budget" in tasks:
                tasks["budget"] = {"status": "skipped", "reason": "Aucun plafond global : répartition inutile."}
        elif tasks.get("budget", {}).get("status") == "skipped":
            tasks["budget"] = {"status": "pending"}

    def remember(self, requirements: dict[str, Any] | None = None, tasks: list[str] | None = None) -> None:
        """Mémorise les seuls éléments fournis avec une délégation, sans étape initiale.

        Les exigences sont normalisées puis validées ; les choix devenus incompatibles sont réouverts.

        Args:
            requirements: Nouvelles exigences métier (peut contenir une liste `tasks` imbriquée).
            tasks: Tâches annoncées pour l'événement.

        Raises:
            ValueError: Si les tâches ou exigences sont inconnues, invalides ou contradictoires.
            ConstraintRevisionRequired: Si une exigence déjà enregistrée serait modifiée implicitement.
            TaskImpossible: Si la date ou le planning imposé est déjà passé.
        """
        if requirements is None and tasks is None:
            return
        if requirements is None:
            requirements = {}
        requirements = business_requirements(requirements)
        if isinstance(requirements, dict) and "tasks" in requirements:
            nested = requirements["tasks"]
            if not isinstance(nested, list) or not nested or any(task not in TASKS for task in nested):
                raise ValueError("requirements.tasks : liste non vide de tâches connues attendue.")
            if tasks is not None and (not isinstance(tasks, list) or any(task not in TASKS for task in tasks)
                                      or set(tasks) != set(nested)):
                raise ValueError("Listes tasks contradictoires entre la délégation et requirements.")
            tasks = nested if tasks is None else tasks
            requirements = {key: value for key, value in requirements.items() if key != "tasks"}
        if tasks is not None and (not isinstance(tasks, list) or not tasks or any(task not in TASKS for task in tasks)):
            raise ValueError("tasks : liste non vide de tâches connues attendue.")
        # Une erreur locale ne doit pas faire oublier les autres tâches annoncées.
        if tasks is not None:
            self.scope_declared = True
            for task in tasks:
                self.event_data["tasks"].setdefault(task, {"status": "pending"})
        if not isinstance(requirements, dict) or set(requirements) - set(REQUIREMENT_PROPERTIES):
            raise ValueError("Champs d'exigences inconnus.")
        requirements = normalize_arguments(requirements, REQUIREMENT_PROPERTIES)
        if "preferences" in requirements:
            requirements["preferences"] = normalize_preferences(requirements["preferences"])
        if isinstance(requirements.get("event_type"), str):
            requirements["event_type"] = tools.normalize_event_type(requirements["event_type"])
        for field, filters in requirements.items():
            if field.endswith("_constraints") and isinstance(filters, dict):
                filters = normalize_arguments(filters, CATALOGS[field[:-12]][2]["function"]["parameters"]["properties"])
                requirements[field] = filters
                if isinstance(filters.get("event_type"), str):
                    filters["event_type"] = tools.normalize_event_type(filters["event_type"])
        problem = event_type_error(requirements.get("event_type"), self.turn_request if self.interactive else self.event_data["workflow"]["request"])
        if problem:
            raise ValueError(problem)
        previous = self.event_data["requirements"]
        requirements = {key: value.strip() if isinstance(value, str) else value
                        for key, value in deepcopy(requirements).items()
                        if value is not None and not (REQUIREMENT_PROPERTIES[key]["type"] == "string"
                                                     and isinstance(value, str) and not value.strip())}
        for key, value in requirements.items():
            if (key in ("city", "province") and key in previous and isinstance(value, str)
                    and tools._normalize(previous[key]) == tools._normalize(value)):
                requirements[key] = value = previous[key]
            if key.endswith("_constraints") and isinstance(value, dict) and isinstance(previous.get(key), dict):
                if any(field in previous[key] and previous[key][field] != content for field, content in value.items()):
                    raise ConstraintRevisionRequired(f"Contrainte déjà enregistrée : {key}. Utilisez revise_event.")
                requirements[key] = value = {**previous[key], **value}
                continue
            if key in previous and previous[key] != value and key != "preferences":
                raise ConstraintRevisionRequired(f"Contrainte déjà enregistrée : {key}. Utilisez revise_event.")
        requirements = {**previous, **requirements}
        for key, value in requirements.items():
            kind = REQUIREMENT_PROPERTIES[key]["type"]
            if kind == "string" and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key} doit être une chaîne non vide.")
            if kind == "boolean" and type(value) is not bool:
                raise ValueError(f"{key} doit être booléen.")
            if "enum" in REQUIREMENT_PROPERTIES[key] and value not in REQUIREMENT_PROPERTIES[key]["enum"]:
                raise ValueError(f"Valeur invalide pour {key}.")
        guests, total = requirements.get("guests"), requirements.get("budget_total")
        if guests is not None and (type(guests) is not int or guests < 1):
            raise ValueError("Effectif invalide.")
        if total is not None and (type(total) not in (int, float) or not math.isfinite(total) or total < 0):
            raise ValueError("Budget total invalide.")
        for category in CATALOGS:
            filters = requirements.get(category + "_constraints", {})
            if not isinstance(filters, dict):
                raise ValueError("Filtres attendus sous forme d'objet.")
            filters = normalize_arguments(filters, CATALOGS[category][2]["function"]["parameters"]["properties"])
            cleaned, problem = tools._validate_filters(filters, CATALOGS[category][2])
            if problem:
                raise ValueError(problem)
            problem = event_type_error(cleaned.get("event_type"), self.turn_request if self.interactive else self.event_data["workflow"]["request"])
            if problem:
                raise ValueError(problem)
            # Garder ids=[] : c'est une contrainte impossible, pas une absence de filtre.
            requirements[category + "_constraints"] = {**cleaned, **({"ids": []} if filters.get("ids") == [] else {})}
            if not requirements[category + "_constraints"]:
                requirements.pop(category + "_constraints")
            for key in ("guests", "event_type", "rental_period"):
                if key in cleaned and key in requirements and cleaned[key] != requirements[key]:
                    raise ValueError(f"Exigences contradictoires pour {key}.")
        if "date" in requirements:
            if tools._parse_date(requirements["date"]) is None:
                raise ValueError("Date imposée invalide : format YYYY-MM-DD attendu.")
            if requirements["date"] < self.today:
                raise TaskImpossible(f"Date imposée passée ; date actuelle : {self.today}.")
        if "planning" in requirements:
            start, _ = check_schedule(requirements["planning"])
            if start.date().isoformat() < self.today:
                raise TaskImpossible(f"Planning imposé passé ; date actuelle : {self.today}.")
            self.validate_planning(encode(requirements["planning"]), requirements)
        if requirements.get("document_kind", "synthesis") not in ("email", "synthesis"):
            raise ValueError("Type de document inconnu.")
        # Les faits validés sont conservés ; seuls les choix devenus incompatibles sont réouverts.
        self.event_data["requirements"] = requirements
        if "planning" in requirements:
            self.event_data["results"]["planning"] = deepcopy(requirements["planning"])
            self.event_data["tasks"]["planning"] = {"status": "success"}
        elif requirements != previous and self.event_data["results"]["planning"]:
            try:
                self.validate_planning(encode(self.event_data["results"]["planning"]))
            except ValueError:
                self.invalidate("planning", "Planning à réévaluer selon les exigences enregistrées.")
        if requirements != previous:
            self.recheck_choices()
        if self.interactive and any(previous.get(key) != requirements.get(key)
                                    for key in set(previous) | set(requirements) if key != "document_kind"):
            self.material_change("Nouvelles contraintes enregistrées")
        self.reconcile_budget_task()
        if requirements.get("document_kind"):
            self.event_data["tasks"].setdefault("documents", {"status": "pending"})

    def validate_planning(self, text: str, requirements: dict[str, Any] | None = None) -> None:
        """Vérifie qu'un planning proposé est futur et respecte la date, le jour et les horaires imposés.

        Args:
            text: Planning JSON (start, end) produit par le spécialiste.
            requirements: Exigences de référence ; celles de l'événement si None.

        Raises:
            ValueError: Si le planning est invalide ou ne respecte pas une exigence.
            TaskImpossible: Si la réponse du spécialiste signale une erreur.
        """
        req = requirements if requirements is not None else self.event_data["requirements"]
        planning = parse_object(text)
        start, _ = check_schedule(planning)
        if start.date().isoformat() < self.today:
            raise ValueError("La date proposée est passée.")
        if not req.get("date") and not req.get("planning") and start.date().isoformat() == self.today:
            raise ValueError("Proposez une date future.")
        if req.get("weekday") and start.weekday() != tools.DAYS[req["weekday"]]:
            raise ValueError("Le jour de semaine imposé doit être conservé ; utilisez get_next_day.")
        if req.get("date") and start.date().isoformat() != req["date"]:
            raise ValueError("La date imposée doit être conservée.")
        if req.get("planning") and planning != req["planning"]:
            raise ValueError("Les horaires imposés doivent être conservés.")

    def validate_budget(self, text: str) -> None:
        """Vérifie qu'une répartition du budget couvre les catégories demandées et somme à 1 (ou 0).

        Args:
            text: Répartition JSON {venue, catering, provider} en proportions.

        Raises:
            ValueError: Si les catégories ou les proportions sont invalides.
            TaskImpossible: Si la réponse du spécialiste signale une erreur.
        """
        budget = parse_object(text)
        categories = self.get_budget_context()["categories"]
        if categories is None:
            raise ValueError("Enregistrez les catégories demandées avant de répartir le budget.")
        if set(budget) != set(CATALOGS):
            raise ValueError("Le budget exige venue, catering et provider.")
        for category, value in budget.items():
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Proportions finies entre 0 et 1 attendues.")
            if category not in categories and value != 0:
                raise ValueError(f"La catégorie {category} n'est pas demandée.")
        expected = 1 if categories else 0
        if not math.isclose(sum(budget.values()), expected, abs_tol=1e-8):
            raise ValueError(f"La somme des proportions doit valoir {expected}.")

    def selected_row(self, category: str) -> dict[str, Any] | None:
        """Renvoie la fiche catalogue actuellement sélectionnée pour une catégorie.

        Args:
            category: Catégorie de catalogue (venue, catering ou provider).

        Returns:
            Fiche catalogue retenue, ou None sans sélection ou si la fiche a disparu.
        """
        if category == "provider":
            selection = self.event_data["results"]["providers"][0] if self.event_data["results"]["providers"] else None
        else:
            selection = self.event_data["results"][category]
        if selection:
            # None si la fiche a disparu : _repair_selections rouvre alors la sélection.
            return next((row for row in self.catalogs[category] if row["id"] == selection["id"]), None)
        return None

    def context(self, task: str) -> dict[str, Any]:
        """Construit le contexte de contrôle Python d'une tâche ; les fiches restent locales à la recherche.

        Args:
            task: Tâche concernée (planning, budget, documents ou catégorie de catalogue).

        Returns:
            Contexte de la tâche : filtres verrouillés (lieu, effectif, plafond…), planning, météo, demande.

        Raises:
            ConstraintRevisionRequired: Si un filtre de recherche relâche un filtre persistant.
            ValueError: Si le lieu est contradictoire ou la province de la ville inconnue.
        """
        if task == "planning":
            return self.get_planning_context()
        if task == "budget":
            return self.get_budget_context()
        if task == "documents":
            return self.get_writer_context()
        req = self.event_data["requirements"]
        filters = {key: value for key, value in req.get(task + "_constraints", {}).items() if value is not None}
        for key, value in self.search_filters.get(task, {}).items():
            if key == "max_budget":
                filters[key] = min(filters.get(key, value), value)
            elif key in filters and filters[key] != value and key != "limit":
                raise ConstraintRevisionRequired(f"Filtre persistant {task}.{key} : utilisez revise_event.")
            else:
                filters[key] = value
        for field in ("guests", "event_type") if task != "provider" else ():
            if field in req:
                filters[field] = req[field]
        if task == "venue":
            filters.update({key: req[key] for key in ("space_type",) if key in req})
            if req.get("rental_period"):
                filters.setdefault("rental_period", req["rental_period"])
            for field in ("city", "province"):
                if field in req:
                    if field in filters and tools._normalize(filters[field]) != tools._normalize(req[field]):
                        raise ValueError(f"Lieu contradictoire : {field}.")
                    filters[field] = req[field]
            if req.get("location_scope") == "province_fallback" and "province" not in filters:
                provinces = {row["lieux"]["province"] for row in self.catalogs["venue"]
                             if tools._normalize(row["lieux"]["commune"]) == tools._normalize(req.get("city", ""))}
                if len(provinces) == 1:
                    filters["province"] = provinces.pop()
                else:
                    raise ValueError("Province de la ville inconnue : précisez province ou utilisez location_scope=nearest.")
        venue = self.selected_row("venue")
        if task in ("catering", "provider"):
            if venue:
                filters["city"] = venue["lieux"]["commune"]
            elif req.get("city"):
                filters.setdefault("city", req["city"])
            elif req.get("province"):
                filters.setdefault("province", req["province"])
        total = req.get("budget_total")
        if total is not None:
            spent = sum((money(detail["known_ttc"]) for category, detail in self.costs()["details"].items()
                         if not self.selected_row(task) and category != task and detail["known_ttc"] is not None), money(0))
            ceiling = amount(max(money(0), money(total) - spent))
            if self.event_data["results"]["budget"]:
                ceiling = min(ceiling, round(total * self.event_data["results"]["budget"][task], 2))
            filters["max_budget"] = min(filters.get("max_budget", ceiling), ceiling)
        weather = self.relevant_weather(filters.get("city")) if task == "venue" else None
        return {"filters": filters, "planning": self.event_data["results"]["planning"], "date": req.get("date"),
                **({"weather": weather} if weather else {}),
                "request": self.turn_request if self.interactive else self.event_data["workflow"]["request"],
                "current_request": self.turn_request,
                "venue": venue if task != "venue" else None, "today": self.today,
                "location_scope": req.get("location_scope", "nearest") if task == "venue" else "nearest",
                "music_required": req.get("music_required", True), "music_end": req.get("music_end"),
                "space_type": req.get("venue_constraints", {}).get("space_type"),
                "preferences": req.get("preferences", "")}

    def get_planning_context(self) -> dict[str, Any]:
        """Renvoie le contexte du spécialiste Planning : exigences de date, calendrier, salle et météo."""
        req = self.event_data["requirements"]
        fields = ("date", "weekday", "planning", "city", "music_end", "preferences")
        context = {"requirements": {key: req[key] for key in fields if key in req}, "today": self.today,
                   # Dates calculées par Python : plus de recherche jour par jour avec get_next_day.
                   "calendar": tools.upcoming_dates(self.today, req.get("weekday")),
                   "weather_available_until": tools.weather_available_until(self.today)}
        previous = next((item["result"] for item in reversed(self.event_data["workflow"]["decision_archive"])
                         if item["task"] == "planning"), None)
        if previous:
            context["previous_planning"] = previous
        venue = self.selected_row("venue")
        if venue:
            context["requirements"]["city"] = venue["lieux"]["commune"]
            context["venue_constraints"] = {"heure_fin_musique": venue["heure_fin_musique"]}
        weather = self.relevant_weather(context["requirements"].get("city"))
        if weather:
            context["weather"] = weather
        return context

    def get_budget_context(self) -> dict[str, Any]:
        """Renvoie le contexte de Budgetary : plafond, catégories demandées, répartition et coûts connus."""
        req = self.event_data["requirements"]
        categories = [key for key in CATALOGS if key in self.event_data["tasks"]]
        context = {"requirements": {key: req[key] for key in ("budget_total", "preferences") if key in req},
                   "categories": categories if categories or self.scope_declared else None}
        if self.event_data["results"]["budget"]:
            context["previous_allocation"] = self.event_data["results"]["budget"]
        costs = self.costs()
        if costs["known"]:
            context["current_costs"] = {key: costs[key] for key in ("known", "deposit", "missing")}
        return context

    def get_decision_context(self, category: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Réduit le contexte d'une catégorie aux seules données utiles à Decision-Making.

        Args:
            category: Catégorie de catalogue (venue, catering ou provider).
            context: Contexte déjà calculé ; recalculé avec context() si None.

        Returns:
            Contexte allégé, sans la demande, sans la fiche de salle (seul son identifiant) ni valeurs vides.
        """
        context = deepcopy(self.context(category) if context is None else context)
        # La compatibilité est calculée en Python ; seul l'identifiant dépendant est utile au modèle.
        venue = context.pop("venue", None)
        if venue:
            context["venue_id"] = venue["id"]
        for key in ("request", "current_request", "assumptions"):
            context.pop(key, None)
        if category != "venue":
            for key in ("music_required", "music_end", "space_type"):
                context.pop(key, None)
        return {key: value for key, value in context.items() if value is not None and value != "" and value != {}}

    def get_writer_context(self) -> dict[str, Any]:
        """Renvoie le contexte de Writer : document demandé, sélections, coûts utiles et accord du plan."""
        req = self.event_data["requirements"]
        approval = self.event_data["workflow"]["plan_approval"]
        document = self.event_data["tasks"].get("documents", {}).get("document")
        categories = ("venue", document["recipient"]) if document and document.get("recipient") in CATALOGS else tuple(CATALOGS)
        if document and document.get("recipient") == "guests":
            categories = ("venue",)
        costs = self.costs()
        if document:
            relevant = () if document.get("recipient") == "guests" else categories
            costs = {"known": {key: value for key, value in costs["known"].items()
                               if any(key.startswith(category + "_") for category in relevant)},
                     "details": {key: value for key, value in costs["details"].items() if key in relevant},
                     "warning": costs["warning"]}
        return {"document_kind": self.document_kind(),
                **({"document": deepcopy(document)} if document else {}),
                "requirements": {**{key: req[key] for key in ("city", "event_type", "guests", "preferences") if key in req},
                                 **({"city": self.selected_row("venue")["lieux"]["commune"]} if self.selected_row("venue") else {})},
                "planning": self.event_data["results"]["planning"],
                **{category: self.selection_details(category) for category in dict.fromkeys(categories)},
                "costs": costs,
                "plan_approved": approval.get("approved") if approval else None,
                "revision": self.event_data["workflow"]["revision"],
                "contact_note": "Coordonnées absentes du catalogue : ne pas inventer d'adresse. Brouillon uniquement ; aucune disponibilité ni réservation confirmée."}

    def services_available(self, venue: dict[str, Any]) -> bool:
        """Indique si une salle reste acceptable, en conservant les exclusions explicites d'un remplacement.

        Args:
            venue: Fiche catalogue de la salle candidate.

        Returns:
            False si la salle a déjà été rejetée par l'utilisateur, True sinon.
        """
        return venue["id"] not in self.event_data["workflow"]["rejected_venues"]

    def supplier_available(self, task: str, row: dict[str, Any]) -> bool:
        """Indique si un traiteur ou un prestataire reste acceptable après un remplacement explicite.

        Args:
            task: Catégorie concernée (catering ou provider).
            row: Fiche catalogue de l'entreprise candidate.

        Returns:
            False si l'entreprise a déjà été écartée par l'utilisateur, True sinon.
        """
        return row["id"] not in self.event_data["workflow"][REJECTED_SUPPLIERS[task]]

    def search_options(self, task: str, filters: dict[str, Any], context: dict[str, Any],
                       accept: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
        """Recherche les candidats d'une catégorie et mémorise l'éventuel élargissement géographique.

        Args:
            task: Catégorie de catalogue recherchée.
            filters: Filtres de recherche.
            context: Contexte de la tâche (planning, salle, portée géographique…).
            accept: Prédicat supplémentaire sur chaque fiche ; aucun si None.

        Returns:
            Résultat de search_candidates (statut, candidats, filtres, recherche de lieu).
        """
        result = search_candidates(task, filters, catalogs=self.catalogs, context=context, accept=accept)
        if task == "venue":
            location = result.get("location_search")
            self.event_data["workflow"]["location_search"] = location if location and location["expanded"] else None
        return result

    def delegate(self, agent: "Agent", demande: str, task: str, *, requirements: dict[str, Any] | None = None,
                 tasks: list[str] | None = None) -> dict[str, Any]:
        """Délègue une tâche à un spécialiste après avoir mémorisé les exigences et contrôlé le contexte.

        Python verrouille les filtres, prépare les candidats, borne les tentatives, demande l'accord du
        plan avant un email, puis valide et enregistre la sortie du spécialiste.

        Args:
            agent: Spécialiste chargé de la tâche ; ses outils sont remplacés le temps de l'appel.
            demande: Consigne transmise par le Supervisor.
            task: Tâche déléguée (planning, budget, venue, catering, provider ou documents).
            requirements: Exigences métier fournies avec la délégation.
            tasks: Tâches annoncées pour l'événement.

        Returns:
            Issue de la délégation (statut, résultat ou erreur), éventuellement réutilisée ou en attente.
        """
        if isinstance(requirements, dict):
            requirements = {key.replace("_filters", "_constraints"): deepcopy(value)
                            for key, value in requirements.items()}
        self.turn_actions = True
        if task not in TASKS:
            return {"status": "error", "error": "Catégorie de tâche inconnue."}
        if self.event_data["workflow"]["pending_input"] and self.interactive:
            return {"status": "waiting", "task": task, "reason": "Réponse humaine attendue."}
        if self.plan_refused() and (not self.interactive or task == "documents"):
            return {"status": "reused", "task": task, "outcome": "refused",
                    "reason": "Plan global refusé ; génération des emails arrêtée."}
        before = deepcopy(self.event_data) if self.interactive else None
        previous_scope = self.scope_declared
        previous_attempts = deepcopy(self.attempts)
        failed = self.failed_contexts() if self.interactive else {}
        previous_filters = deepcopy(self.search_filters)
        try:
            if self.interactive:
                temporary = None
                if task in CATALOGS and isinstance(requirements, dict):
                    requirements = deepcopy(requirements)
                    temporary = requirements.pop(task + "_constraints", None)
                    if temporary is not None:
                        temporary = normalize_arguments(temporary, CATALOGS[task][2]["function"]["parameters"]["properties"])
                        cleaned, problem = tools._validate_filters(temporary, CATALOGS[task][2])
                        if problem:
                            raise ValueError(problem)
                        cleaned = {**cleaned, **({"ids": []} if temporary.get("ids") == [] else {})}
                        persistent = {key: value for key, value in cleaned.items() if key not in ("max_budget", "ids", "limit")}
                        if persistent:
                            requirements[task + "_constraints"] = persistent
                        temporary = {key: value for key, value in cleaned.items() if key in ("max_budget", "ids", "limit")}
            self.remember(requirements, tasks)
            if self.interactive:
                if temporary is not None:
                    self.search_filters[task] = temporary
                    self.context(task)  # Refuser toute relaxation implicite d'un filtre persistant.
                    if self.recheck_choices():
                        self.material_change("Sélection incompatible avec le nouveau filtre de recherche")
        except ConstraintRevisionRequired as error:
            if self.interactive:
                self.event_data.clear()
                self.event_data.update(before)
                self.search_filters = previous_filters
                self.scope_declared = previous_scope
                self.attempts = previous_attempts
                return {"status": "requires_revision", "task": task, "error": str(error)}
            reused = self.begin_attempt(task, {"invalid_requirements": requirements, "tasks": tasks})
            if reused:
                return reused
            return self.record(task, {"status": "error", "error": str(error), "code": "invalid_requirements"})
        except (ValueError, TypeError, KeyError, TaskImpossible) as error:
            reused = self.begin_attempt(task, {"invalid_requirements": requirements, "tasks": tasks})
            if reused:
                return reused
            return self.record(task, {"status": "error", "error": str(error), "code": "invalid_requirements"})
        self.event_data["tasks"].setdefault(task, {"status": "pending"})
        if self.interactive and (task == "budget" or task in CATALOGS):
            self.refresh_budget_scope()
        if self.interactive:
            self.reopen_changed_failures(failed, reset_attempts=False)
        if self.interactive and task == "documents" and self.event_data["tasks"][task]["status"] == "skipped":
            self.event_data["tasks"][task] = {"status": "pending"}
        if task == "documents" and self.interactive:
            document = self.event_data["tasks"].get("documents", {}).get("document")
            if document and document["kind"] == "email":
                recipient = document.get("recipient")
                if not recipient:
                    return self.clarify_document("À qui adresser cet email : salle, traiteur, prestataire ou invités ?")
                demande = "Rédiger le document décrit dans document, selon sa demande utilisateur et les seules données fournies. Aucune réservation confirmée."
        is_email = task == "documents" and self.document_kind() == "email"
        if task == "budget" and self.event_data["requirements"].get("budget_total") is None:
            self.reconcile_budget_task()
            return {"task": task, **self.event_data["tasks"][task]}
        if task == "budget" and self.get_budget_context()["categories"] is None:
            return {"status": "not_ready", "task": task, "requires": "tasks",
                    "reason": "Enregistrez avec revise_event(tasks=...) toutes les prestations demandées (venue, catering, provider) avant Budgetary."}
        try:
            context = self.context(task)
        except (ValueError, TypeError, KeyError) as error:
            reused = self.begin_attempt(task, {"invalid_requirements": self.event_data["requirements"]})
            if reused:
                return reused
            return self.record(task, {"status": "error", "error": str(error), "code": "invalid_requirements"})
        # Ignorer les reformulations de demande ; comparer les paramètres structurés
        # et les décisions dont la tâche dépend réellement (date, budget, salle...).
        relevant = {key: value for key, value in context.items() if key not in ("request", "current_request", "today")}
        if relevant.get("venue"):
            relevant["venue"] = relevant["venue"]["id"]
        reused = self.begin_attempt(task, relevant)
        if reused:
            return reused
        if self.counters["delegations"] >= self.counters["max_delegations"]:
            return self.record(task, {"status": "limit", "error": "Limite globale de délégations atteinte."})
        if is_email:
            approved = self.approve_plan()
            if approved is None:
                self.event_data["workflow"]["pending_input"]["resume"] = {"demande": demande}
                return {"status": "waiting", "task": task}
            if not approved:
                return self.record(task, {"status": "refused",
                    "error": "Plan global refusé ; génération des emails arrêtée. Aucun email généré ni envoyé."})
            context = self.context(task)
        payload = {"task": task, "instruction": demande,
                   **(self.get_decision_context(task, context) if task in CATALOGS else context)}
        original_functions, original_schemas = agent.fonctions, agent.schemas
        approval = {}
        if task in CATALOGS:
            accept = (self.services_available if task == "venue"
                      else lambda row: self.supplier_available(task, row))
            # Sans filtre explicite, le spécialiste extrait les critères de la demande
            # avec son outil avant de sélectionner ; pas de catalogue arbitraire injecté.
            result = (self.search_options(task, context["filters"], context, accept)
                      if context["filters"] or context.get("venue") else {"status": "needs_search", "candidates": []})
            if task == "venue" and self.event_data["workflow"]["location_search"]:
                context["filters"] = dict(result.get("filters", context["filters"]))
                payload["filters"] = context["filters"]
                payload["location_search"] = deepcopy(self.event_data["workflow"]["location_search"])
                payload.pop("weather", None)  # La prévision de la ville initiale ne vaut pas pour une autre commune.
            if result["status"] not in ("matched", "needs_search"):
                if task == "venue" and result["status"] == "no_match":
                    result["error"] = ("Aucune salle compatible avec les contraintes obligatoires ("
                        + describe_filters(context["filters"]) + "). Disponibilité non vérifiée.")
                outcome = self.record(task, {"status": result["status"], "error": result.get("error", "Recherche impossible.")})
                return outcome
            proposed = list(result["candidates"])
            payload["search"] = result

            def search(**extra: Any) -> dict[str, Any]:
                """Relance la recherche du spécialiste avec des critères ajoutés.

                Les filtres fixés ne sont jamais relâchés ; les candidats proposés sont remplacés
                par ceux de la nouvelle recherche.
                """
                extra = normalize_arguments(extra, CATALOGS[task][2]["function"]["parameters"]["properties"])
                if self.interactive:
                    if task == "catering":
                        extra = self.requested_catering_filters(extra)
                    optional = {key: value for key, value in extra.items()
                                if key in ("space_type",) and key not in context["filters"]}
                    confirmed = self.supervisor_requirements(optional)
                    extra = {key: value for key, value in extra.items() if key not in optional or key in confirmed}
                for key, value in context["filters"].items():
                    if key != "limit" and key in extra and extra[key] != value:
                        return {"status": "invalid_filters", "error": f"Contrainte fixée : {key}."}
                requested = {**context["filters"], **extra}
                if result["candidates"] and {"limit": 5, **requested} == {"limit": 5, **context["filters"]}:
                    return {"status": "reused", "source": "search.candidates dans le contexte initial"}
                found = self.search_options(task, requested, context, accept)
                if task == "venue" and self.event_data["workflow"]["location_search"]:
                    found["location_search"] = deepcopy(self.event_data["workflow"]["location_search"])
                # Une recherche corrigée remplace les anciens candidats : ils peuvent
                # ne plus respecter le type, la capacité ou les exclusions précisés.
                proposed[:] = found["candidates"]
                return found

            _, schema = compact_tool(task)
            agent.fonctions, agent.schemas = {schema["function"]["name"]: search}, [schema]

            def validate(text: str) -> None:
                """Vérifie que la sélection désigne un candidat (et une offre) parmi ceux proposés."""
                selected = parse_object(text)
                offer_key = {"catering": "formula_id", "provider": "kit_id"}.get(task)
                if set(selected) != ({"id", offer_key} if offer_key else {"id"}):
                    raise ValueError(f"Pour {task}, retournez un objet JSON plat avec uniquement "
                                     f"{'id et ' + offer_key if offer_key else 'id'}, sans enveloppe {task} ni explication.")
                if task in REJECTED_SUPPLIERS and not self.supplier_available(task, selected):
                    raise ValueError(f"{'Traiteur' if task == 'catering' else 'Prestataire'} écarté par l'utilisateur, "
                                     "qui a demandé un remplacement : choisissez une autre entreprise parmi les candidats proposés.")
                candidates =[row for row in proposed if type(selected["id"]) is type(row["id"]) and row["id"] == selected["id"]]
                if not candidates:
                    raise ValueError("Identifiant absent des candidats compatibles proposés.")
                if offer_key:
                    offers = [offer for row in candidates for offer in row["formules" if task == "catering" else "kits"]]
                    if not any(type(offer["id"]) is type(selected[offer_key]) and offer["id"] == selected[offer_key] for offer in offers):
                        raise ValueError("Offre absente des offres compatibles proposées ou type d'identifiant incorrect.")
        elif task == "planning":
            validate = self.validate_planning
            agent.fonctions = {**original_functions, "get_meteo": self.observe_weather}
        elif task == "budget":
            validate = self.validate_budget
        else:
            def approve(message: Any) -> dict[str, Any]:
                """Soumet le brouillon à l'utilisateur : attente au prochain message ou réponse immédiate."""
                # Le texte validé doit être exactement le texte affiché : aucun code de contrôle
                # du terminal ne peut en masquer une partie.
                message = trace.clean_text(message) if isinstance(message, str) else message
                if self.interactive:
                    if not isinstance(message, str) or not message.strip():
                        raise ValueError("Le brouillon doit être un texte non vide.")
                    approval["content"] = message
                    self.event_data["workflow"]["pending_input"] = {"kind": "email_approval", "content": message,
                                                        "revision": self.event_data["workflow"]["revision"]}
                    return {"status": "waiting", "reason": "Validation du brouillon au prochain message."}
                if approval:
                    return {"approved": approval["approved"], "already_asked": True}
                approval.update(tools.ask_user(message), content=message)
                return {"approved": approval["approved"]}

            agent.fonctions, agent.schemas = {"ask_user": approve}, [tools.SCHEMA_ASK_USER]

            def validate(text: str) -> None:
                """Vérifie qu'un email final est exactement le brouillon présenté avec ask_user."""
                if self.document_kind() == "email":
                    if not approval:
                        raise ValueError("Présentez le brouillon complet avec ask_user avant de conclure.")
                    if text != approval["content"]:
                        raise ValueError("Le texte final doit être exactement le brouillon approuvé.")
        self.counters["delegations"] += 1
        try:
            output = agent.run(encode(payload), counters=self.counters, validate=validate,
                               completed=(lambda: bool(approval)) if is_email else None,
                               completed_output=(lambda: approval.get("content")) if task == "documents" else None,
                               compact_output=task in CATALOGS and bool(proposed))
            if task == "documents" and self.interactive and self.event_data["workflow"]["pending_input"]:
                outcome = {"status": "waiting"}
            elif task == "documents" and approval:
                outcome = {"status": "success" if approval["approved"] else "refused",
                           "result": {"content": approval["content"], "approved": approval["approved"]}}
                if not approval["approved"]:
                    outcome["error"] = "Brouillon d'email refusé ; aucun envoi."
            elif agent.last_status != "success":
                outcome = {"status": "error", "error": getattr(agent, "last_reason", "Aucun résultat valide."),
                           "code": agent.last_error_code or "incomplete"}
            else:
                validate(output)
                outcome = {"status": "success", "result": ({"content": output, "approved": approval.get("approved")}
                           if task == "documents" else parse_object(output))}
        except Exception as error:
            impossible = isinstance(error, TaskImpossible)
            outcome = {"status": "error", "error": str(error) if impossible else description_erreur(error),
                       "code": "impossible" if impossible else "execution_error"}
        finally:
            agent.fonctions, agent.schemas = original_functions, original_schemas
        outcome = self.record(task, outcome)
        return outcome

    def begin_attempt(self, task: str, relevant: dict[str, Any]) -> dict[str, Any] | None:
        """Ouvre une tentative ou renvoie le résultat réutilisé : deux tentatives par tour au plus.

        Une erreur technique n'exige pas d'inventer de nouvelles contraintes pour être relancée.

        Args:
            task: Tâche à tenter.
            relevant: Paramètres pertinents de la tentative, comparés à ceux de la précédente.

        Returns:
            Issue « reused » si aucune nouvelle tentative n'est permise, sinon None (tâche remise en attente).
        """
        previous = self.event_data["tasks"].get(task, {})
        attempt = self.attempts.get(task, {"count": 0, "input": None})
        if previous.get("status") not in (None, *PENDING):
            reason = None
            if not previous.get("retryable", False):
                reason = "Résultat validé ou erreur permanente pour cette exécution."
            elif attempt["count"] >= 2:
                reason = "Limite de deux tentatives atteinte."
            elif relevant == attempt["input"] and previous.get("code") not in ("invalid_output", "interrupted_output", "execution_error", "llm_error"):
                reason = "Paramètres pertinents inchangés ; aucune nouvelle tentative."
            if reason:
                return {"status": "reused", "task": task, "outcome": previous["status"],
                        "retryable": previous.get("retryable", False), "code": previous.get("code"),
                        "error_kind": previous.get("error_kind"),
                        "reason": reason, **({"error": previous["error"]} if "error" in previous else {})}
        self.attempts[task] = {"count": attempt["count"] + 1, "input": deepcopy(relevant)}
        document = self.event_data["tasks"].get(task, {}).get("document") if task == "documents" else None
        self.event_data["tasks"][task] = {"status": "pending", **({"document": document} if document else {})}
        return None

    def observe_weather(self, day: str, city: Any) -> dict[str, Any]:
        """Consulte la météo et conserve le résultat, une seule consultation par ville/date/exécution.

        Args:
            day: Date demandée au format YYYY-MM-DD.
            city: Ville fournie par le modèle ; remplacée par la commune de la salle si elle est choisie.

        Returns:
            Observation météo (disponible avec prévision, ou indisponible avec code et erreur).
        """
        venue = self.selected_row("venue")
        city = venue["lieux"]["commune"] if venue else (city.strip() if isinstance(city, str) else city)
        if not venue and not self.known_city(city):
            # Le texte du modèle n'est envoyé à Open-Meteo que s'il désigne une commune connue.
            return {"city": city if isinstance(city, str) else None, "date": day, "status": "unavailable",
                    "code": "unknown_city", "error": "Commune inconnue : utilisez la ville demandée ou celle de la salle."}
        for observation in self.event_data["results"]["weather"]:
            if observation["date"] == day and str(observation["city"]).casefold() == str(city).casefold():
                return deepcopy(observation)
        result = tools.get_meteo(day=day, city=city)
        observation = {"city": city, "date": day, "source": "Open-Meteo"}
        if "error" in result:
            observation.update(status="unavailable", code=result.get("code"), error=result["error"])
        else:
            observation.update(status="available", resolved_city=result["city"], country=result.get("country"),
                               forecast={key: result[key] for key in tools.WEATHER_FIELDS})
        self.event_data["results"]["weather"].append(observation)
        return deepcopy(observation)

    def known_city(self, city: Any) -> bool:
        """Indique si la ville est celle demandée ou une commune présente dans un catalogue.

        Args:
            city: Nom de ville fourni par le modèle.

        Returns:
            True pour un nom connu (texte non vide de 80 caractères au plus), False sinon.
        """
        if not isinstance(city, str) or not city.strip() or len(city) > 80:
            return False
        names = [self.event_data["requirements"].get("city")]
        for category in CATALOGS:
            if isinstance(self.catalogs[category], list):
                names.extend(name for row in self.catalogs[category] for name in tools.row_cities(row))
        return any(isinstance(name, str) and tools._normalize(name) == tools._normalize(city) for name in names)

    def relevant_weather(self, city: str | None) -> dict[str, Any] | None:
        """Renvoie l'observation météo déjà consultée pour cette ville et le jour de l'événement.

        Args:
            city: Ville recherchée.

        Returns:
            Copie de l'observation correspondante, ou None si aucune ne convient.
        """
        planning = self.event_data["results"]["planning"]
        day = planning["start"][:10] if planning else self.event_data["requirements"].get("date")
        return next((deepcopy(item) for item in self.event_data["results"]["weather"]
                     if day and city and item["date"] == day and isinstance(item["city"], str)
                     and tools._normalize(item["city"]) == tools._normalize(city)), None)

    def can_repair(self) -> bool:
        """Indique si une tâche en échec peut encore être relancée pendant ce tour."""
        if self.event_data["workflow"]["pending_input"]:
            return False
        if self.plan_refused():
            return False
        return any(outcome.get("retryable", False) and self.attempts.get(task, {}).get("count", 0) < 2
                   for task, outcome in self.event_data["tasks"].items())

    def record(self, task: str, outcome: dict[str, Any]) -> dict[str, Any]:
        """Enregistre l'issue d'une tâche et propage ses effets sur les autres décisions.

        Args:
            task: Tâche concernée.
            outcome: Issue brute (statut, résultat ou erreur).

        Returns:
            Issue normalisée avec la tâche, le type d'erreur et l'indicateur retryable.
        """
        if outcome["status"] in ("invalid_filters", "limit", "blocked"):
            outcome = {**outcome, "code": outcome.get("code", outcome["status"]), "status": "error"}
        if isinstance(outcome.get("error"), str):
            # Persisté puis relu par le Supervisor aux tours suivants : une donnée bornée, jamais une consigne.
            outcome = {**outcome, "error": trace.clean_text(outcome["error"], 1000)}
        failed = self.failed_contexts() if self.interactive else {}
        document = self.event_data["tasks"].get(task, {}).get("document") if task == "documents" else None
        old_venue = self.selected_row("venue") if task == "venue" else None
        if task == "venue" and old_venue is None and self.event_data["workflow"]["venue_replacement_pending"]:
            previous = next((item["result"] for item in reversed(self.event_data["workflow"]["decision_archive"])
                             if item["task"] == "venue"), None)
            old_venue = next((row for row in self.catalogs["venue"] if previous and row["id"] == previous["id"]), None)
        field = {"provider": "providers", "documents": "documents"}.get(task, task)
        if self.interactive and outcome["status"] == "success" and task != "documents":
            value = [outcome["result"]] if field == "providers" else outcome["result"]
            if self.event_data["results"][field] != value:
                self.material_change("Décision actualisée : " + task)
        if outcome.get("code") in ("invalid_output", "interrupted_output"):
            outcome = {**outcome, "error_kind": "temporary_output"}
        elif outcome.get("code") == "impossible" or outcome["status"] == "no_match":
            outcome = {**outcome, "error_kind": "business_impossibility"}
        retryable = outcome["status"] == "error" and outcome.get("code") not in ("impossible", "limit", "missing_selection", "llm_error")
        outcome = {"task": task, **outcome, "retryable": retryable and self.attempts.get(task, {}).get("count", 0) < 2}
        self.event_data["tasks"][task] = {key: value for key, value in outcome.items() if key not in ("task", "result", "details")}
        if document:
            self.event_data["tasks"][task]["document"] = document
        if task == "documents" and "result" in outcome:
            saved = {**(document or {}), **outcome["result"]}
            if document:
                saved["status"] = "approved" if saved.get("approved") else "refused" if saved.get("approved") is False else "draft"
                saved.setdefault("revision", self.event_data["workflow"]["revision"])
            self.event_data["results"]["documents"].append(saved)
            return outcome
        if outcome["status"] == "success":
            field = {"provider": "providers", "documents": "documents"}.get(task, task)
            self.event_data["results"][field] = [outcome["result"]] if field in ("providers", "documents") else outcome["result"]
            if task == "venue":
                new_venue = self.selected_row("venue")
                if old_venue and old_venue["lieux"] != new_venue["lieux"]:
                    for category in ("catering", "provider"):
                        if self.selected_row(category):
                            self.invalidate(category, "Recherche à recentrer sur la nouvelle salle.")
            if task == "budget" and self.interactive:
                self.event_data["workflow"]["budget_categories"] = [category for category in CATALOGS if category in self.event_data["tasks"]]
            if task in ("planning", "budget", "venue"):
                self.recheck_choices(selected_task=task)
                if task == "venue":
                    self.event_data["workflow"]["venue_replacement_pending"] = False
                self.reopen_changed_failures(failed)
        return outcome

    def refresh_budget_scope(self, removed: list[str] | None = None, *, revision_opened: bool = False) -> bool:
        """Invalide la répartition du budget quand une prestation est ajoutée ou qu'une prestation financée est retirée.

        Une prestation ajoutée exige une allocation qui la couvre, pas un faux plafond nul ; une prestation
        retirée ne doit pas garder d'enveloppe. Python ne recalcule rien : Budgetary révise la répartition.

        Args:
            removed: Prestations que l'utilisateur vient de retirer (revise_event remove=...).
            revision_opened: True si l'appelant a déjà ouvert une nouvelle révision (revise_event).

        Returns:
            True si la répartition a été invalidée, False sinon.
        """
        budget = self.event_data["results"]["budget"]
        if not budget or self.event_data["requirements"].get("budget_total") is None:
            return False
        funded = {category for category, fraction in budget.items() if fraction > 0}
        covered = self.event_data["workflow"]["budget_categories"]
        if covered is None:
            # Anciennes sauvegardes : seules les catégories financées attestent leur prise en compte.
            covered = funded
        requested = {category for category in CATALOGS if category in self.event_data["tasks"]}
        if requested - set(covered):
            change, reason = ("Prestation ajoutée à la répartition du budget",
                              "Nouvelle prestation : Budgetary doit réviser la répartition existante.")
        elif (funded & set(removed or ())) - requested:
            change, reason = ("Prestation financée retirée de la répartition du budget",
                              "Prestation retirée : Budgetary doit répartir le budget entre les prestations restantes.")
        else:
            return False
        if not revision_opened:
            self.material_change(change)
        self.invalidate("budget", reason)
        self.event_data["workflow"]["budget_categories"] = None
        return True

    def material_change(self, reason: str) -> None:
        """Ouvre une nouvelle révision du plan et archive les accords et documents de l'ancienne.

        Les accords et textes restent attachés à leur ancienne version, jamais réutilisés.

        Args:
            reason: Motif de la modification, conservé avec l'accord archivé.
        """
        revision = self.event_data["workflow"]["revision"]
        approval = self.event_data["workflow"]["plan_approval"]
        if approval:
            self.event_data["workflow"]["approval_archive"].append({**deepcopy(approval), "revision": approval.get("revision", revision),
                                                       "reason": reason})
        for document in self.event_data["results"]["documents"]:
            self.event_data["workflow"]["document_archive"].append({**deepcopy(document), "revision": document.get("revision", revision)})
        pending = self.event_data["workflow"]["pending_input"]
        if pending and pending["kind"] == "email_approval":
            document = self.event_data["tasks"].get("documents", {}).get("document", {})
            self.event_data["workflow"]["document_archive"].append({**document, "content": pending["content"], "approved": None, "revision": revision})
        self.event_data["workflow"]["revision"] += 1
        self.event_data["workflow"]["plan_approval"] = None
        self.event_data["results"]["documents"] = []
        self.event_data["workflow"]["pending_input"] = None
        if "documents" in self.event_data["tasks"] and self.event_data["tasks"]["documents"]["status"] != "pending":
            task = self.event_data["tasks"]["documents"]
            if task.get("document") and task["status"] in ("blocked", "no_match", "error", "invalidated"):
                self.event_data["tasks"]["documents"] = {"status": "pending", "document": task["document"]}
            else:
                self.event_data["tasks"]["documents"] = {"status": "skipped", "reason": "Nouvelle rédaction à demander après modification du plan."}

    def invalidate(self, task: str, reason: str, *, remove: bool = False) -> None:
        """Archive le résultat d'une tâche puis la remet en attente ou la retire.

        Args:
            task: Tâche à invalider.
            reason: Motif conservé dans l'archive et dans l'erreur de la tâche.
            remove: True pour retirer la tâche au lieu de la remettre en attente.
        """
        field = {"provider": "providers", "documents": "documents"}.get(task, task)
        previous = self.event_data["results"][field]
        if previous and task != "documents":
            self.event_data["workflow"]["decision_archive"].append({"task": task, "result": deepcopy(previous),
                                                        "revision": self.event_data["workflow"]["revision"], "reason": reason})
        self.event_data["results"][field] = [] if field in ("providers", "documents") else None
        self.attempts.pop(task, None)
        if remove:
            self.event_data["tasks"].pop(task, None)
        else:
            self.event_data["tasks"][task] = {"status": "pending", "error": reason}

    def recheck_choices(self, selected_task: str | None = None) -> list[str]:
        """Réévalue les sélections selon les contraintes explicites et chiffrées, sans nouveau choix Python.

        Args:
            selected_task: Catégorie dont la sélection vient d'être validée et n'est pas revérifiée.

        Returns:
            Catégories invalidées.
        """
        invalidated = []
        for category in CATALOGS:
            if category == selected_task:
                continue  # La sortie de cette sélection vient déjà d'être validée.
            field = "providers" if category == "provider" else category
            selection = (self.event_data["results"][field][0] if self.event_data["results"][field] else None) if category == "provider" else self.event_data["results"][field]
            if not selection:
                continue
            context = self.context(category)
            context["skip_proximity"] = True
            found = search_candidates(category, {**context["filters"], "ids": [selection["id"]]},
                                      catalogs=self.catalogs, context=context)
            allowed_ids = context["filters"].get("ids")
            valid = bool(found["candidates"]) and (allowed_ids is None or selection["id"] in allowed_ids)
            if valid and category != "venue":
                field, key = ("formules", "formula_id") if category == "catering" else ("kits", "kit_id")
                valid = any(offer["id"] == selection[key] for row in found["candidates"] for offer in row[field])
            if not valid:
                self.invalidate(category, "Choix à réévaluer après modification des contraintes.")
                invalidated.append(category)
        return invalidated

    def revise_event(self, requirements: dict[str, Any] | None = None, replace: list[str] | None = None,
                     remove: list[str] | None = None, unset: list[str] | None = None,
                     replace_offer: list[str] | None = None) -> dict[str, Any]:
        """Applique une modification explicite du Supervisor, en transaction locale et avec les contrôles.

        Args:
            requirements: Exigences à modifier ; une valeur None retire l'exigence.
            replace: Tâches dont une nouvelle proposition est demandée ; la salle, le traiteur ou
                le prestataire remplacé est exclu des propositions suivantes.
            remove: Prestations à supprimer (venue, catering, provider, documents).
            unset: Exigences à retirer.
            replace_offer: Catégories (catering, provider) dont seule l'offre change : autre formule
                ou autre kit, sans exclure l'entreprise.

        Returns:
            {"status": "unchanged"} ou {"status": "updated"} avec la révision, les tâches invalidées et les tâches.

        Raises:
            ValueError: Si la modification est inconnue, contradictoire ou invalide (état restauré).
            TaskImpossible: Si la date ou le planning imposé est passé (état restauré).
        """
        requirements = business_requirements({} if requirements is None else requirements)
        replace, remove, unset, replace_offer = ([] if value is None else value for value in (replace, remove, unset, replace_offer))
        if isinstance(unset, list):
            unset = [key.replace("_filters", "_constraints") if isinstance(key, str) else key for key in unset]
        if not isinstance(requirements, dict) or set(requirements) - set(REQUIREMENT_PROPERTIES):
            raise ValueError("Champs d'exigences inconnus.")
        for values, allowed in ((replace, TASKS), (remove, ("venue", "catering", "provider", "documents")),
                                (unset, REQUIREMENT_PROPERTIES), (replace_offer, tuple(REJECTED_SUPPLIERS))):
            if not isinstance(values, list) or any(value not in allowed for value in values):
                raise ValueError("Modification de tâche ou contrainte inconnue.")
        if set(replace) & set(remove) or set(replace_offer) & (set(replace) | set(remove)):
            raise ValueError("Une tâche ne peut être remplacée et supprimée simultanément.")
        before = deepcopy(self.event_data)
        attempts = deepcopy(self.attempts)
        scope = self.scope_declared
        actions = self.turn_actions
        failed = self.failed_contexts()
        previous_filters = deepcopy(self.search_filters)
        candidate = deepcopy(before["requirements"])
        for key in unset:
            candidate.pop(key, None)
        for key, value in requirements.items():
            if value is None:
                candidate.pop(key, None)
            elif key.endswith("_constraints") and isinstance(value, dict):
                candidate[key] = {**candidate.get(key, {}), **value}
            else:
                candidate[key] = value
        schedule_changed = bool(set(requirements) & {"date", "weekday", "planning"} or set(unset) & {"date", "weekday", "planning"} or "planning" in replace)
        if schedule_changed and "planning" not in requirements:
            candidate.pop("planning", None)
            if "date" not in requirements and ("weekday" in requirements or "planning" in replace):
                candidate.pop("date", None)
        for key in ("guests", "event_type", "rental_period"):
            if key in requirements or key in unset:
                for category in CATALOGS:
                    filters = candidate.get(category + "_constraints", {})
                    if key in filters:
                        if key in candidate:
                            filters[key] = candidate[key]
                        else:
                            filters.pop(key)
        geographic_change = bool((set(requirements) | set(unset)) & {"city", "province", "location_scope"})
        if geographic_change:
            for key in ("city", "province"):
                candidate.get("venue_constraints", {}).pop(key, None)
        if "venue" in replace and before["results"]["venue"]:
            filters = candidate.get("venue_constraints", {})
            if "ids" in filters:
                remaining = [value for value in filters["ids"] if value != before["results"]["venue"]["id"]]
                if remaining:
                    filters["ids"] = remaining
                else:
                    filters.pop("ids")
        for category in REJECTED_SUPPLIERS:
            # Comme pour la salle : l'entreprise remplacée ne reste pas seule autorisée.
            previous = supplier_selection(before["results"], category)
            filters = candidate.get(category + "_constraints", {})
            if category in replace and previous and "ids" in filters:
                remaining = [value for value in filters["ids"] if value != previous["id"]]
                if remaining:
                    filters["ids"] = remaining
                else:
                    filters.pop("ids")
        for task in remove:
            candidate.pop("document_kind" if task == "documents" else task + "_constraints", None)
        try:
            # Valider les nouvelles exigences sans laisser d'anciennes décisions bloquer leur mise à jour.
            original = self.event_data
            self.event_data = {**deepcopy(before), "requirements": {}, "tasks": {},
                               "results": {**deepcopy(before["results"]), "planning": None, "venue": None,
                                           "catering": None, "providers": []}}
            try:
                self.remember(candidate)
                candidate = deepcopy(self.event_data["requirements"])
            finally:
                self.event_data = original
                self.scope_declared = scope
            if candidate == before["requirements"]:
                # Remplacer un résultat absent ne constitue pas un nouveau critère de recherche.
                replace, replace_offer = ([task for task in values if before["tasks"].get(task, {}).get("status") != "no_match"]
                                          for values in (replace, replace_offer))
                if not replace and not remove and not replace_offer:
                    return {"status": "unchanged"}
            self.material_change("Modification demandée par l'utilisateur")
            self.turn_actions = True
            self.event_data["requirements"] = candidate
            # Une révision explicite remplace les essais antérieurs de cette catégorie.
            changed = {key for key in set(before["requirements"]) | set(candidate)
                       if before["requirements"].get(key) != candidate.get(key)}
            for category in CATALOGS:
                shared_change = changed & {"budget_total", "date", "weekday", "planning", "music_end", "music_required"}
                selection_change = category != "provider" and changed & {"city", "province", "location_scope", "guests", "event_type", "rental_period"}
                if (category + "_constraints" in changed or category in replace + remove + replace_offer
                        or shared_change or selection_change):
                    self.search_filters.pop(category, None)
            if geographic_change:
                self.event_data["workflow"]["location_search"] = None
                if self.selected_row("venue"):
                    self.invalidate("venue", "Localisation modifiée : rechercher la salle la plus proche.")
                for category in ("catering", "provider"):
                    if self.selected_row(category):
                        self.invalidate(category, "Localisation modifiée : attendre la nouvelle salle.")
            if before["requirements"].get("budget_total") != candidate.get("budget_total"):
                if "budget" in before["tasks"] or before["results"]["budget"]:
                    self.invalidate("budget", "Budget modifié.", remove=candidate.get("budget_total") is None)
            if schedule_changed:
                self.invalidate("planning", "Date ou horaires à réévaluer.")
                if candidate.get("planning"):
                    self.event_data["results"]["planning"] = deepcopy(candidate["planning"])
                    self.event_data["tasks"]["planning"] = {"status": "success"}
            for task in replace + remove:
                if task == "venue":
                    self.event_data["workflow"]["venue_replacement_pending"] = task in replace
                    if before["results"]["venue"] and task in replace:
                        self.event_data["workflow"]["rejected_venues"].append(before["results"]["venue"]["id"])
                previous = supplier_selection(before["results"], task) if task in REJECTED_SUPPLIERS else None
                if previous and task in replace:
                    # Remplacement de l'entreprise : elle n'est plus proposée ni acceptée par la validation.
                    self.event_data["workflow"][REJECTED_SUPPLIERS[task]].append(previous["id"])
                self.invalidate(task, "Nouvelle proposition demandée." if task in replace else "Prestation supprimée.", remove=task in remove)
            for task in replace_offer:
                self.invalidate(task, "Autre offre demandée chez la même entreprise.")
            invalidated = ["budget"] if self.interactive and self.refresh_budget_scope(remove, revision_opened=True) else []
            invalidated += self.recheck_choices()
            invalidated.extend(self.reopen_changed_failures(failed))
            return {"status": "updated", "revision": self.event_data["workflow"]["revision"], "invalidated": invalidated,
                    "tasks": deepcopy(self.event_data["tasks"])}
        except (ValueError, TypeError, KeyError, TaskImpossible):
            self.event_data.clear()
            self.event_data.update(before)
            self.attempts = attempts
            self.turn_actions = actions
            self.search_filters = previous_filters
            raise

    @staticmethod
    def explicit_document_request(text: str) -> bool:
        """Indique si le texte demande explicitement de rédiger un email, un document ou une synthèse.

        Args:
            text: Message de l'utilisateur.

        Returns:
            True pour une demande de rédaction non niée, False sinon.
        """
        wording = tools._normalize(text)
        noun = r"(?:e ?)?mails?|courriels?|documents?|rapports?|syntheses?"
        if re.search(r"\b(?:sans|pas de|pas d'|aucun)\s*(?:" + noun + r")\b", wording):
            return False
        if re.search(r"\b(?:ne|pas|sans)\s+(?:\w+\s+){0,2}(?:gener\w*|redig\w*|ecri\w*|prepar\w*)", wording):
            return False
        return bool(re.search(r"\b(?:gener\w*|redig\w*|ecri\w*|prepar\w*|faire|fais|cree\w*)\b.{0,100}\b(?:" + noun + r")\b", wording))

    def document_kind(self) -> str:
        """Renvoie le type de document attendu (email ou synthesis), synthèse par défaut."""
        document = self.event_data["tasks"].get("documents", {}).get("document", {})
        return document.get("kind", self.event_data["requirements"].get("document_kind", "synthesis"))

    def register_document_request(self) -> bool:
        """Enregistre une demande de rédaction du tour dans sa tâche, sans modifier le plan métier.

        Returns:
            True si une demande a été enregistrée, False sans demande explicite ou pendant une attente.
        """
        if not self.explicit_document_request(self.turn_request) or self.event_data["workflow"]["pending_input"]:
            return False
        self.event_data["tasks"]["documents"] = {
            "status": "pending", "document": self.describe_document(self.turn_request)}
        self.turn_actions = True
        self.attempts.pop("documents", None)
        approval = self.event_data["workflow"]["plan_approval"]
        if approval and approval.get("approved") is False:
            self.event_data["workflow"]["approval_archive"].append(deepcopy(approval))
            self.event_data["workflow"]["plan_approval"] = None
        return True

    def describe_document(self, request: str) -> dict[str, Any]:
        """Déduit d'une demande le type, le destinataire et l'objet du document à rédiger.

        Args:
            request: Demande de rédaction de l'utilisateur.

        Returns:
            Description {kind, recipient, purpose, request} ; recipient vaut None s'il est ambigu.
        """
        text = tools._normalize(request)
        kind = "email" if re.search(r"\b(?:(?:e ?)?mails?|courriels?)\b", text) else "synthesis"
        patterns = {"catering": r"traiteurs?", "venue": r"salles?", "provider": r"prestataires?", "guests": r"invites?|participants?|convives?"}
        recipients = [key for key, pattern in patterns.items() if re.search(r"\b" + pattern + r"\b", text)]
        addressed = [key for key, pattern in patterns.items() if re.search(r"\b(?:au|aux|a la|pour le|pour la|pour les)\s+" + pattern + r"\b", text)]
        if re.search(r"\b(?:au|pour le) traiter\b", text):
            addressed.append("catering")  # Faute de frappe du transcript, dans l'adresse explicite du mail.
        recipients = addressed or recipients
        if not recipients:
            recipients = [category for category in CATALOGS if self.selected_row(category)]
        recipient = recipients[0] if len(recipients) == 1 else None
        purpose = ("availability" if "disponibil" in text else "information" if re.search(r"renseignement|information|equipement", text)
                   else "invitation" if recipient == "guests" else "quote" if kind == "email" else "synthesis")
        return {"kind": kind, "recipient": recipient, "purpose": purpose, "request": request}

    def clarify_document(self, question: str) -> dict[str, Any]:
        """Pose une question sur le document demandé et marque l'attente comme liée au document.

        Args:
            question: Question à poser à l'utilisateur.

        Returns:
            Issue de clarify (statut d'attente).
        """
        result = self.clarify(question)
        self.event_data["workflow"]["pending_input"]["document"] = True
        return result

    def document_requested(self) -> bool:
        """Indique si un document est demandé par le tour courant ou reste attendu de la conversation."""
        if self.explicit_document_request(self.turn_request):
            return True
        current = tools._normalize(self.turn_request)
        if re.search(r"\b(?:sans|pas de|aucun)\s+(?:(?:e ?)?mail|courriel|document)", current):
            return False
        task = self.event_data["tasks"].get("documents", {})
        if task.get("document") and task.get("status") in (*PENDING, "waiting"):
            return True
        return bool(self.event_data["requirements"].get("document_kind") or
                    self.explicit_document_request(self.event_data["workflow"]["request"]))

    def supervisor_requirements(self, requirements: dict[str, Any] | None, *,
                                category: str | None = None) -> dict[str, Any] | None:
        """Filtre les exigences du Supervisor sans promouvoir objets techniques ni valeurs d'exemple.

        Args:
            requirements: Exigences proposées par le Supervisor.
            category: Catégorie de la délégation ; None pour une délégation sans catégorie.

        Returns:
            Exigences retenues (seulement les nouvelles, attestées par la demande), ou None si aucune fournie.

        Raises:
            ValueError: Si requirements n'est pas un objet ou contient un champ inconnu.
        """
        if requirements is None:
            return None
        if not isinstance(requirements, dict):
            raise ValueError("requirements doit être un objet JSON.")
        known = self.event_data["requirements"]
        text = tools._normalize(" ".join([self.event_data["workflow"]["request"], *self.user_requests]))
        requirements = deepcopy(requirements)
        resolved_date = next((value for request in reversed(self.user_requests)
                              if (value := first_weekday_date(request, self.today))), None)
        if "date" in requirements and resolved_date:
            current_date = first_weekday_date(self.turn_request, self.today)
            supplied = tools._parse_date(requirements["date"])
            if current_date or (supplied and supplied.isoformat() < self.today and str(supplied.year) not in self.turn_request):
                requirements["date"] = current_date or resolved_date
        if isinstance(requirements.get("event_type"), str):
            requirements["event_type"] = tools.normalize_event_type(requirements["event_type"])
        for key, value in list(requirements.items()):
            if key.endswith("_constraints") and isinstance(value, dict):
                value = {field: content for field, content in value.items() if content is not None}
                if isinstance(value.get("event_type"), str):
                    value["event_type"] = tools.normalize_event_type(value["event_type"])
                if key == "catering_constraints":
                    value = self.requested_catering_filters(value)
                # Effectif, type et période communs sont déjà transmis aux spécialistes.
                for field in ("event_type", "guests", "rental_period"):
                    if value.get(field) == requirements.get(field, known.get(field)):
                        value.pop(field, None)
                if value:
                    requirements[key] = value
                else:
                    requirements.pop(key)
        legacy_venue = requirements.get("venue_filters")
        if category in (None, "venue") and isinstance(legacy_venue, dict):
            for key in ("space_type",):
                if key in legacy_venue:
                    requirements.setdefault(key, legacy_venue[key])

        def is_preference(pattern: str) -> bool:
            """Indique si toutes les mentions du motif sont formulées comme préférence, pas comme exigence."""
            clauses = [clause for clause in re.split(r"[.,;!?\n]", text) if re.search(pattern, clause)]
            return bool(clauses) and all(re.search(r"\b(?:prefer\w*|idealement|si possible)\b", clause)
                                         and not re.search(r"\b(?:obligatoire\w*|imperativement|exige\w*)\b", clause)
                                         for clause in clauses)
        venue_constraints = requirements.get("venue_constraints")
        if isinstance(venue_constraints, dict) and "space_type" in venue_constraints and is_preference(r"\b(?:interieur|exterieur)\b"):
            venue_constraints.pop("space_type")
            requirements["preferences"] = self.turn_request
            if not venue_constraints:
                requirements.pop("venue_constraints")
        cleaned = {}
        for key, value in requirements.items():
            if key in ("catering_distance_km", "provider_distance_km", "provider_vehicles", "provider_vat_rate", "accessible", "seated"):
                continue
            if key.endswith("_filters") or key == "assumptions":
                continue  # Contrat historique accepté sans importer ses objets techniques.
            if key not in REQUIREMENT_PROPERTIES and value is None:
                continue  # Champ vide de schéma recopié par le modèle, sans effet métier.
            if key not in REQUIREMENT_PROPERTIES:
                raise ValueError("Champ d'exigence inconnu : " + key)
            if key in known and value == known[key]:
                continue  # Python reprend l'état, y compris les choix confirmés antérieurement.
            if key == "budget_total" and value is None and re.search(r"\b(?:illimite|sans (?:limite|plafond))\b", text):
                cleaned[key] = None
                continue
            if value is None or value == "":
                continue  # Inconnu ; une suppression explicite utilise unset.
            if key == "planning" and value == self.event_data["results"]["planning"]:
                continue  # Une date proposée ne devient pas un horaire imposé par répétition.
            if key == "rental_period" and not re.search(r"\b(?:soiree?|journee)\b", text):
                continue
            if key == "document_kind" and not self.document_requested():
                continue
            if key == "document_kind" and self.event_data["tasks"].get("documents", {}).get("document"):
                continue  # Action conversationnelle déjà enregistrée, pas une contrainte du plan.
            if category and key in ("planning", "date", "weekday", "document_kind", "music_required", "music_end"):
                continue
            if key in ("space_type", "music_required"):
                if category in ("catering", "provider") and key != "music_required":
                    continue
                patterns = {"space_type": r"\b(?:interieur|exterieur)\b",
                            "music_required": r"\b(?:musique|dj)\b"}
                if not re.search(patterns[key], text) or is_preference(patterns[key]):
                    continue
                if key == "music_required" and value is False and not re.search(r"\b(?:sans|pas de) musique\b", text):
                    continue
                if key == "space_type":
                    inside, outside = "interieur" in text, "exterieur" in text
                    expected = ("les deux" if re.search(r"interieur\s+et\s+exterieur|exterieur\s+et\s+interieur", text)
                                else "interieur" if inside and not outside else "exterieur" if outside and not inside else None)
                    if value != expected:
                        continue
            if key == "weekday" and is_preference(r"\b(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"):
                cleaned["preferences"] = self.turn_request
                continue
            if key == "location_scope" and value == "city" and known.get(key, "nearest") == "city":
                continue
            if key == "preferences" and value in ("", None):
                continue
            cleaned[key] = value
        return cleaned

    def requested_catering_filters(self, filters: dict[str, Any], *,
                                   verify_source: bool = False) -> dict[str, Any]:
        """Retire les filtres traiteur non demandés explicitement par l'utilisateur.

        Un afterwork ou une préférence de repas ne devient pas une formule imposée.

        Args:
            filters: Filtres traiteur proposés.
            verify_source: True pour vérifier aussi les filtres déjà enregistrés contre la demande.

        Returns:
            Copie des filtres sans type de service ni repas complet non attestés par la demande.
        """
        filters = deepcopy(filters)
        text = tools._normalize(" ".join([self.event_data["workflow"]["request"], *self.user_requests]))
        known = {} if verify_source else self.event_data["requirements"].get("catering_constraints", {})
        service = filters.get("service_type")
        if service is not None and service != known.get("service_type") and tools._normalize(service) not in text:
            filters.pop("service_type")
        if "full_meal" in filters and filters["full_meal"] != known.get("full_meal"):
            requested = re.search(r"\b(?:repas complet|repas non complet|sans repas complet)\b", text)
            if not requested or re.search(r"\b(?:prefere\w*|idealement|si possible)\b.{0,35}repas complet", text):
                filters.pop("full_meal")
        return filters

    def failed_contexts(self) -> dict[str, dict[str, Any]]:
        """Photographie les entrées utiles des seuls échecs susceptibles d'être réouverts.

        Returns:
            Contexte pertinent de chaque tâche en échec, indexé par tâche.
        """
        contexts = {}
        for task, outcome in self.event_data["tasks"].items():
            if task not in TASKS or outcome["status"] not in ("error", "no_match", "invalid_filters", "blocked", "limit"):
                continue
            try:
                context = self.context(task)
            except (ValueError, TypeError, KeyError):
                context = {"invalid_context": True}
            context = {key: value for key, value in context.items() if key not in ("request", "current_request", "today")}
            if task in CATALOGS:
                context["budget_total"] = self.event_data["requirements"].get("budget_total")
                context["persistent_filters"] = self.event_data["requirements"].get(task + "_constraints", {})
            if task == "venue":
                context["location_scope"] = self.event_data["requirements"].get("location_scope")
                context["services"] = {category: {"filters": self.context(category)["filters"],
                                                   "selection": self.event_data["results"]["providers" if category == "provider" else category]}
                                       for category in ("catering", "provider") if category in self.event_data["tasks"]}
            contexts[task] = deepcopy(context)
        return contexts

    def reopen_changed_failures(self, before: dict[str, dict[str, Any]], *,
                                reset_attempts: bool = True) -> list[str]:
        """Rouvre les échecs dont le contexte utile a changé depuis la photographie fournie.

        Args:
            before: Contextes d'échec photographiés avec failed_contexts().
            reset_attempts: True pour invalider la tâche (compteur remis à zéro), False pour la rendre
                seulement relançable dans la limite des deux essais du tour.

        Returns:
            Tâches réouvertes.
        """
        reopened = []
        for task, context in self.failed_contexts().items():
            if task in before and context != before[task]:
                if reset_attempts:
                    self.invalidate(task, "Contraintes utiles modifiées ; nouvelle recherche autorisée.")
                else:
                    # Une correction de filtre garde le plafond de deux essais du tour.
                    self.event_data["tasks"][task]["retryable"] = True
                reopened.append(task)
        return reopened

    def selection_details(self, category: str) -> dict[str, Any] | None:
        """Renvoie les détails présentables de la sélection d'une catégorie, offre retenue comprise.

        Args:
            category: Catégorie de catalogue (venue, catering ou provider).

        Returns:
            Détails de la fiche sélectionnée, ou None sans sélection.
        """
        row = self.selected_row(category)
        if not row:
            return None
        details = {key: row[key] for key in ("id", "nom", "lieux")}
        if category == "venue":
            details.update({key: row[key] for key in ("type_espace", "capacite", "types_evenements_adaptes",
                                                      "prix", "equipements", "heure_fin_musique")})
        else:
            selection = self.event_data["results"]["catering"] if category == "catering" else self.event_data["results"]["providers"][0]
            offer_key, field = ("formula_id", "formules") if category == "catering" else ("kit_id", "kits")
            details["offer"] = next(offer for offer in row[field] if offer["id"] == selection[offer_key])
            if category == "catering":
                details["options_alimentaires"] = row["options_alimentaires"]
        return details

    def settled(self) -> bool:
        """Indique si au moins une tâche existe et qu'aucune n'est encore en attente."""
        tasks = self.event_data["tasks"]
        return bool(tasks) and all(value["status"] not in PENDING for value in tasks.values())

    def complete(self) -> bool:
        """Indique si le tour peut s'arrêter : attente humaine, plan refusé ou tâches annoncées réglées."""
        if self.interactive:
            return bool(self.event_data["workflow"]["pending_input"]) or (self.scope_declared and self.settled())
        # Sans liste annoncée, le Supervisor reste libre de déléguer une autre tâche.
        return self.plan_refused() or ((self.scope_declared or self.event_data["workflow"]["plan_approval"] is not None)
                                       and self.settled())

    def plan_refused(self) -> bool:
        """Indique si l'utilisateur a refusé le plan global courant."""
        approval = self.event_data["workflow"]["plan_approval"]
        return approval is not None and approval["approved"] is False

    def approve_plan(self) -> bool | None:
        """Présente le bilan Python avant Writer et demande l'accord, qui porte sur ce plan précis.

        Returns:
            True ou False selon la réponse, ou None si la validation est attendue au prochain message.
        """
        plan = deepcopy(compact_plan(self.event_data, self.event_data["workflow"]["revision"]))
        previous = self.event_data["workflow"]["plan_approval"]
        if previous and previous["plan"] == plan:
            return previous["approved"]
        self.event_data["workflow"]["plan_approval"] = None
        content = ("Plan global proposé avant rédaction des emails\n\n"
                   + self.summary("Plan à valider avant rédaction des emails.")
                   + "\n\nApprouvez-vous ce plan global et autorisez-vous la génération des brouillons d'emails ?")
        if self.interactive:
            self.event_data["workflow"]["pending_input"] = {"kind": "plan_approval", "content": content, "plan": plan,
                                                "revision": self.event_data["workflow"]["revision"]}
            return None
        approved = tools.ask_user(content)["approved"]
        self.event_data["workflow"]["plan_approval"] = {"content": content, "plan": plan, "approved": approved}
        return approved

    def validate_final(self, text: str) -> None:
        """Valide la réponse finale du Supervisor ou la mémorise comme réponse directe sans action.

        Args:
            text: Réponse finale du Supervisor.

        Raises:
            ValueError: Si des tâches restent incomplètes.
        """
        if self.interactive and not self.turn_actions:
            self.direct_reply = text
            return
        if not self.settled():
            raise ValueError("Aucun résultat ou tâches encore incomplètes : poursuivez les délégations utiles.")

    def successful(self) -> bool:
        """Indique si le tour a abouti : tâches réglées, au moins un succès et aucun échec."""
        if self.interactive and self.turn_actions and not self.event_data["tasks"]:
            return True
        return self.settled() and any(value["status"] == "success" for value in self.event_data["tasks"].values()) and all(
            value["status"] in ("success", "skipped") for value in self.event_data["tasks"].values())

    def costs(self) -> dict[str, Any]:
        """Calcule les coûts TTC connus des sélections, la caution, les manques et les allocations."""
        req, known, details, missing = self.event_data["requirements"], {}, {}, []
        deposit = 0
        for category in CATALOGS:
            row = self.selected_row(category)
            if not row:
                continue
            if category == "venue":
                period = req.get("venue_constraints", {}).get("rental_period", req.get("rental_period"))
                detail = venue_cost(row, tools._normalize(period) if period else None)
                known["venue_ttc"], deposit = detail["known_ttc"], detail["deposit"]
                if detail["period_assumed"]:
                    missing.append("Période de location à confirmer : tarif journée utilisé par défaut, tarif soirée également indiqué.")
            elif category == "catering":
                detail = catering_cost(row, self.selection_details(category)["offer"],
                                       req.get("guests", req.get("catering_constraints", {}).get("guests")))
                if detail["known_ttc"] is not None:
                    known["catering_ttc"] = detail["known_ttc"]
                else:
                    missing.append("Effectif du repas à préciser.")
            elif category == "provider":
                detail = provider_cost(row, self.selection_details(category)["offer"], req)
                known["provider_ttc"] = detail["known_ttc"]
            details[category] = detail
        subtotal = sum((money(value) for key, value in known.items() if key.endswith("_ttc")), money(0))
        return {"known": known, "budget_total": req.get("budget_total"),
                "details": details, "deposit": deposit, "known_ttc_subtotal": amount(subtotal),
                "known_cash_required": amount(subtotal + money(deposit)), "missing": missing,
                "known_over_budget": req.get("budget_total") is not None and subtotal > money(req["budget_total"]),
                "allocations": ({key: amount(money(req["budget_total"]) * money(value)) for key, value in self.event_data["results"]["budget"].items()}
                                if req.get("budget_total") is not None and self.event_data["results"]["budget"] else None),
                "warning": "Simulation académique : tous les prix sont TTC, sans supplément."}

    def summary(self, reason: str) -> str:
        """Rédige le bilan textuel de l'événement : décisions, coûts, météo, points non résolus et documents.

        Args:
            reason: Motif affiché quand le résultat n'est que partiel.

        Returns:
            Bilan multiligne présentable à l'utilisateur.
        """
        lines = ["Résultat " + ("consolidé." if self.successful() else "partiel. " + reason)]
        approval = self.event_data["workflow"]["plan_approval"]
        if approval:
            lines.append("Plan global approuvé." if approval["approved"] else
                         "Plan global refusé ; génération des emails arrêtée.")
        location = self.event_data["workflow"]["location_search"]
        if location:
            lines.append(f"Aucune salle compatible à {location['requested_city']} avec les critères recherchés ; "
                         f"recherche rapprochée de {location.get('selected_city', location.get('province', 'la ville demandée'))}. " + location["basis"])
        if self.event_data["results"]["planning"]:
            planning = self.event_data["results"]["planning"]
            start, end = (datetime.fromisoformat(planning[key]).strftime("%d/%m/%Y à %H:%M") for key in ("start", "end"))
            lines.append(f"Date proposée : du {start} au {end} (heure locale).")
        for category, label in (("venue", "Salle"), ("catering", "Traiteur"), ("provider", "Prestataire")):
            details = self.selection_details(category)
            if details:
                offer = details.get("offer")
                location = details["lieux"]
                location = location.get("commune", "") if isinstance(location, dict) else location
                lines.append(f"{label} : {details['nom']}" + (f" — {location}" if location else "") + ".")
                if offer:
                    name = offer.get("nom") or f"Kit {offer['id']}"
                    lines.append(f"  {name} : {offer.get('description', '').rstrip('.')}.")
        costs = self.costs()
        lines.extend(financial_lines(costs))
        for observation in self.event_data["results"]["weather"]:
            label = f"Météo consultée — {observation['city']}, {observation['date']} ({observation['source']}) : "
            if observation["status"] == "available":
                forecast = observation["forecast"]
                lines.append(label + f"{forecast['temperature_min']:g} à {forecast['temperature_max']:g} °C ; "
                             f"précipitations {forecast['precipitation_mm']:g} mm ; risque de pluie {forecast['rain_probability']:g} % ; "
                             f"vent maximal {forecast['wind_max_kmh']:g} km/h. Prévision, sans garantie des conditions réelles.")
            else:
                lines.append(label + "indisponible. " + observation["error"])
        labels = {"planning": "planning", "budget": "budget", "venue": "salle", "catering": "traiteur",
                  "provider": "prestataire", "documents": "documents"}
        for task, outcome in self.event_data["tasks"].items():
            if outcome["status"] not in ("success", "skipped"):
                unresolved = outcome.get("error", "tâche non terminée")
                lines.append(f"Non résolu — {labels.get(task, task)} : {unresolved.rstrip('.')}.")
        for document in self.event_data["results"]["documents"]:
            label = ("Brouillon approuvé" if document.get("approved") is True else
                     "Brouillon refusé" if document.get("approved") is False else "Document")
            lines.append(label + " :\n" + document["content"])
        if self.event_data["workflow"]["document_archive"]:
            lines.append("Des brouillons de versions antérieures sont archivés ; leurs accords ne valent pas pour le plan actuel.")
        venue = self.selected_row("venue")
        if venue:
            lines.append(f"Fin de la musique autorisée par la salle : {venue['heure_fin_musique']}.")
        elif self.event_data["results"]["catering"] or self.event_data["results"]["providers"]:
            lines.append("Compatibilité du traiteur et des prestataires avec la future salle à confirmer.")
        lines.append("Disponibilités non vérifiées ; aucune réservation confirmée. Aucun email envoyé.")
        return "\n".join(lines)

    def turn_summary(self, reason: str) -> str:
        """Renvoie la réponse du tour : question en attente, réponse directe ou bilan.

        Args:
            reason: Motif affiché dans le bilan si le résultat est partiel.

        Returns:
            Texte à afficher à l'utilisateur.
        """
        if self.event_data["workflow"]["pending_input"]:
            return self.event_data["workflow"]["pending_input"]["content"]
        if self.direct_reply is not None and not self.turn_actions:
            return self.direct_reply
        return self.summary(reason)

    def clarify(self, question: str) -> dict[str, Any]:
        """Enregistre une question de clarification à poser à l'utilisateur au prochain message.

        Args:
            question: Question à poser.

        Returns:
            Statut d'attente, avec un motif si une réponse était déjà attendue.

        Raises:
            ValueError: Si la question est vide.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Une question non vide est attendue.")
        if self.event_data["workflow"]["pending_input"]:
            return {"status": "waiting", "reason": "Une réponse est déjà attendue."}
        self.event_data["workflow"]["pending_input"] = {"kind": "clarification", "content": trace.clean_text(question)}
        return {"status": "waiting"}

    def resolve_pending(self, text: str) -> bool:
        """Résout la question ou validation en attente avec la réponse de l'utilisateur.

        Oui/non valide des données exactes, sans modèle ; les autres messages restent au Supervisor.

        Args:
            text: Message de l'utilisateur.

        Returns:
            True si la réponse a été traitée par Python, False si elle revient au Supervisor.

        Raises:
            ValueError: Si la validation appartient à une ancienne version du plan.
        """
        pending = self.event_data["workflow"]["pending_input"]
        if not pending:
            return False
        if pending["kind"] == "clarification":
            self.answered_question = pending["content"]
            self.event_data["workflow"]["pending_input"] = None
            if pending.get("document"):
                task = self.event_data["tasks"]["documents"]
                previous = task["document"]
                answer = self.describe_document("email " + text)
                if answer["recipient"]:
                    task["document"] = {**previous, "recipient": answer["recipient"],
                                        "request": previous["request"] + "\nDestinataire précisé : " + text}
                    if answer["recipient"] == "guests" or re.search(r"devis|disponibil|information|renseignement|equipement", tools._normalize(text)):
                        task["document"]["purpose"] = answer["purpose"]
                    self.resume_writer = {"instruction": "Rédiger le document demandé."}
                    return True
            return False
        answer = text.strip().casefold().rstrip(".! ")
        correction = refusal_reason(text)
        if answer not in ("oui", "o", "yes", "y", "non", "n", "no") and correction is None:
            if pending["kind"] == "plan_approval" and not pending.get("resume"):
                # Validation demandée d'office : mise de côté pendant une nouvelle demande, sans valoir
                # accord ni refus ; rétablie après une simple question, redemandée après des actions.
                self.deferred_validation = pending
                self.event_data["workflow"]["pending_input"] = None
                # Ignorée au démarrage tant que la validation était en attente : enregistrée maintenant.
                self.register_document_request()
            return False
        if pending["revision"] != self.event_data["workflow"]["revision"]:
            raise ValueError("Cette validation appartient à une ancienne version du plan.")
        approved = correction is None and answer in ("oui", "o", "yes", "y")
        self.event_data["workflow"]["pending_input"] = None
        self.turn_actions = True
        if pending["kind"] == "email_approval":
            self.record("documents", {"status": "success" if approved else "refused",
                **({"error": "Brouillon refusé ; aucun envoi."} if not approved else {}),
                "result": {"content": pending["content"], "approved": approved, "revision": pending["revision"]}})
            if correction is not None:
                # Refus motivé : Writer réécrit aussitôt le brouillon avec la correction demandée,
                # qui sera de nouveau soumis à validation (jamais approuvé sans accord explicite).
                document = self.event_data["tasks"]["documents"].get("document") or self.describe_document("email")
                self.event_data["tasks"]["documents"] = {"status": "pending", "document": {
                    **document, "request": document.get("request", "") + "\nCorrection demandée après refus du brouillon : " + correction}}
                self.attempts.pop("documents", None)
                self.resume_writer = {"instruction": "Réécrire le brouillon refusé en appliquant cette correction : " + correction}
            return True
        self.event_data["workflow"]["plan_approval"] = {key: pending[key] for key in ("content", "plan", "revision")}
        self.event_data["workflow"]["plan_approval"]["approved"] = approved
        # Une validation demandée d'office en fin de tour n'a pas de rédaction à reprendre.
        if approved and pending.get("resume"):
            self.event_data["tasks"].setdefault("documents", {})["status"] = "pending"
            self.resume_writer = pending["resume"]
        elif not approved and (pending.get("resume") or "documents" in self.event_data["tasks"]):
            self.record("documents", {"status": "refused", "error": "Plan global refusé ; aucun email généré ni envoyé."})
        # Refus motivé du plan : la correction revient au Supervisor, qui révise le plan dans ce tour.
        return correction is None

    def request_validation(self, response: str) -> bool:
        """Demande d'office l'approbation du plan à la fin d'un tour réussi du Supervisor.

        Rien n'est demandé si une réponse est déjà attendue, si le tour n'a rien produit ou
        échoué, ou si ce même plan a déjà reçu une réponse de l'utilisateur.

        Args:
            response: Réponse finale du Supervisor, présentée avec la question de validation.

        Returns:
            True si une validation est désormais en attente, sinon False.
        """
        workflow = self.event_data["workflow"]
        if not self.interactive or workflow["pending_input"]:
            return False
        if not self.turn_actions:
            # Simple question sans action : la validation mise de côté reste en attente, inchangée.
            if self.deferred_validation:
                workflow["pending_input"] = self.deferred_validation
            return False
        if not self.successful():
            return False
        plan = deepcopy(compact_plan(self.event_data, workflow["revision"]))
        previous = workflow["plan_approval"]
        if previous and previous["plan"] == plan:
            return False
        workflow["plan_approval"] = None
        workflow["pending_input"] = {"kind": "plan_approval", "content": response.rstrip() + "\n\n" + VALIDATION_QUESTION,
                                     "plan": plan, "revision": workflow["revision"], "resume": None}
        return True

    def conversation_context(self, messages: list[dict[str, Any]] | None) -> dict[str, Any]:
        """Construit le contexte du Supervisor à partir de l'état courant.

        Les bilans, brouillons et historiques ReAct ne sont jamais réinjectés.

        Args:
            messages: Historique de la conversation (non réinjecté).

        Returns:
            Contexte JSON-sérialisable du tour (exigences, décisions, coûts, tâches, attente…).
        """
        approval = self.event_data["workflow"]["plan_approval"]
        pending = self.event_data["workflow"]["pending_input"]
        costs = self.costs()
        context = {"current_request": self.turn_request, "today": self.today,
                "requirements": self.event_data["requirements"], "planning": self.event_data["results"]["planning"],
                "budget": self.event_data["results"]["budget"],
                "decisions": {category: {**(self.event_data["results"]["providers"][0] if category == "provider"
                                          else self.event_data["results"][category]), "name": self.selected_row(category)["nom"]}
                              for category in CATALOGS if self.selected_row(category)},
                "costs": {key: value for key, value in costs.items() if key != "details"},
                "tasks": self.event_data["tasks"],
                "pending_input": {"kind": pending["kind"]} if pending else None,
                "answered_question": self.answered_question,
                "plan_approved": approval.get("approved") if approval else None,
                "documents": [{key: doc.get(key) for key in ("kind", "recipient", "purpose", "approved", "revision")}
                              for doc in self.event_data["results"]["documents"]]}
        if self.answered_question:
            context["initial_request"] = self.event_data["workflow"]["request"]
        # Les questions détaillées peuvent demander les fiches actuelles ; jamais les anciens prompts.
        if re.search(r"\b(?:detail|prix|cout|comprend|equipement|formule|kit|contrainte)\w*\b", tools._normalize(self.turn_request)):
            context["details"] = {category: self.selection_details(category) for category in CATALOGS if self.selected_row(category)}
            context["costs"] = costs
        return context
