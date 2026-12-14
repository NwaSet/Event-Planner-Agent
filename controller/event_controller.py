"""Contrôleur : exécute les tours de conversation avec l'orchestrateur et sauvegarde leur résultat.

Fait le lien entre les vues (terminal, Streamlit), le modèle (orchestrateur) et le DAO des conversations ;
ne contient aucune interface.
"""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dao.conversation_dao import ConversationError, create_conversation, save_conversation
from model.trace import clean_text

if TYPE_CHECKING:
    from model.agent import Agent


def _create_orchestrator(*, require_configuration: bool = True) -> "Agent":
    """Vérifie la configuration LLM, démarre le suivi d'une nouvelle demande et crée l'orchestrateur.

    Une configuration incomplète n'est bloquante que si require_configuration est vrai (les réponses
    traitées uniquement en Python n'en ont pas besoin).
    """
    # Les imports LLM et la configuration ne sont nécessaires qu'à une nouvelle exécution.
    from model import llm
    from model.event_orchestrator import create_orchestrator

    problem = llm.verifier_configuration()
    if not llm.BASE_URL.strip() or not llm.MODELE.strip():
        problem = "Renseignez LLM_BASE_URL_ORCHESTRATOR et LLM_MODEL_ORCHESTRATOR dans le fichier .env."
    if problem and require_configuration:
        raise ConversationError(problem)
    llm.nouvelle_demande()
    return create_orchestrator()


def run_conversation(request: str, *, directory: Path | str | None = None,
                     orchestrator_factory: Callable[[], Any] | None = None,
                     annotate: Callable[[dict[str, Any], dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Crée une conversation puis traite son premier message.

    Args:
        request: Première demande de l'utilisateur.
        directory: Dossier des conversations ; celui du projet si None.
        orchestrator_factory: Fabrique d'orchestrateur (utilisée par les tests) ; l'orchestrateur réel si None.
        annotate: Fonction appelée avec (message, conversation) juste avant la sauvegarde finale ;
            la vue Streamlit y attache le fil des agents du tour (clé « timeline »).

    Returns:
        Conversation mise à jour avec la réponse, le statut et l'état de l'événement.

    Raises:
        ConversationError: Si la demande est vide ou si la conversation ne peut pas être sauvegardée.
    """
    conversation = create_conversation(request)
    return _run_turn(conversation, request, directory, orchestrator_factory, annotate)


def continue_conversation(conversation: dict[str, Any], request: str, *, directory: Path | str | None = None,
                          orchestrator_factory: Callable[[], Any] | None = None,
                          annotate: Callable[[dict[str, Any], dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Exécute un nouveau tour dans le même fichier ; charger seul ne déclenche aucune exécution.

    Args:
        conversation: Conversation existante ; elle est copiée, l'original n'est pas modifié.
        request: Nouveau message de l'utilisateur.
        directory: Dossier des conversations ; celui du projet si None.
        orchestrator_factory: Fabrique d'orchestrateur (utilisée par les tests) ; l'orchestrateur réel si None.
        annotate: Fonction appelée avec (message, conversation) juste avant la sauvegarde finale ;
            la vue Streamlit y attache le fil des agents du tour (clé « timeline »).

    Returns:
        Copie de la conversation mise à jour avec la réponse, le statut et l'état de l'événement.

    Raises:
        ConversationError: Si le message est vide ou si la conversation ne peut pas être sauvegardée.
    """
    if not isinstance(request, str) or not request.strip():
        raise ConversationError("Le message doit être non vide.")
    conversation = deepcopy(conversation)
    conversation["messages"].append({"role": "user", "content": request})
    return _run_turn(conversation, request, directory, orchestrator_factory, annotate)


def _run_turn(conversation: dict[str, Any], request: str, directory: Path | str | None,
              orchestrator_factory: Callable[[], Any] | None,
              annotate: Callable[[dict[str, Any], dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Exécute un tour de l'orchestrateur, détermine le statut et sauvegarde la conversation avant et après.

    Les erreurs et interruptions deviennent une réponse et un statut ; une ConversationError levée par la
    sauvegarde finale transporte la conversation en mémoire dans son attribut conversation.
    """
    conversation["status"] = "running"
    save_conversation(conversation, directory)  # conserver la demande avant tout appel LLM
    orchestrator = None
    try:
        state = conversation["event_data"]
        pending = state.get("workflow", state).get("pending_input") or {}
        answer = request.strip().casefold().rstrip(".! ")
        python_only = (pending.get("kind") == "email_approval" and answer in ("oui", "o", "yes", "y", "non", "n", "no")
                       or pending.get("kind") == "plan_approval" and answer in ("non", "n", "no"))
        orchestrator = orchestrator_factory() if orchestrator_factory else _create_orchestrator(require_configuration=not python_only)
        response = orchestrator.run(request, event_data=deepcopy(conversation["event_data"]),
                                    messages=conversation["messages"][:-1], interactive=True)
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Réponse finale absente.")
        data = orchestrator.event_data
        workflow = data.get("workflow", data)
        refused = ((workflow.get("plan_approval") or {}).get("approved") is False
                   or any(item.get("status") == "refused" for item in data.get("tasks", {}).values()))
        conversation["status"] = ("waiting" if workflow.get("pending_input") else "refused" if refused else
                                  {"success": "completed", "partial": "partial"}.get(orchestrator.last_status, "error"))
    except (KeyboardInterrupt, EOFError):
        conversation["status"] = "interrupted"
        response = "Exécution interrompue. Les décisions déjà enregistrées sont conservées."
    except Exception as error:
        conversation["status"] = "error"
        # Les exceptions de fournisseur peuvent contenir des données techniques sensibles ;
        # seules les erreurs prévues pour l'utilisateur (user_message) sont affichées telles quelles.
        explained = str(error) if isinstance(error, ConversationError) else getattr(error, "user_message", None)
        response = explained or f"Exécution interrompue ({type(error).__name__}). Les décisions déjà enregistrées sont conservées."
    message = {"role": "assistant", "content": clean_text(response)}
    usage = getattr(orchestrator, "last_usage", None)
    if isinstance(usage, dict):
        message["usage"] = deepcopy(usage)  # tokens et coût estimé de ce tour, conservés avec la réponse
    conversation["messages"].append(message)
    if orchestrator is not None:
        conversation["event_data"] = deepcopy(getattr(orchestrator, "event_data", conversation["event_data"]))
        conversation["event_details"] = deepcopy(getattr(orchestrator, "event_details", conversation.get("event_details", {})))
    if annotate is not None:
        try:
            annotate(message, conversation)
        except Exception:  # un affichage annexe ne doit jamais empêcher la sauvegarde de la réponse
            message.pop("timeline", None)
    try:
        save_conversation(conversation, directory)
    except ConversationError as error:
        error.conversation = conversation
        raise
    return conversation
