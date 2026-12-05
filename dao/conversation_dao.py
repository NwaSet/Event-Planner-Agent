"""DAO des conversations : lecture, écriture atomique, renommage, suppression et liste des fichiers JSON locaux.

Chaque conversation est un fichier data/conversations/<identifiant>.json validé à chaque lecture et écriture ;
aucune dépendance aux agents ou à l'interface.
"""

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


CONVERSATIONS_DIR = Path(__file__).resolve().parents[1] / "data" / "conversations"
STATUSES = {"running", "completed", "partial", "refused", "error", "interrupted", "waiting"}


class ConversationError(Exception):
    """Erreur de stockage/format présentable à l'utilisateur."""

    def __init__(self, message: str, *, conversation: dict[str, Any] | None = None) -> None:
        """Initialise l'erreur avec son message et, éventuellement, la conversation restée en mémoire.

        Args:
            message: Message présentable à l'utilisateur.
            conversation: Résultat en mémoire quand la sauvegarde finale a échoué.
        """
        super().__init__(message)
        self.conversation = conversation  # résultat en mémoire si la sauvegarde finale échoue


def _now() -> str:
    """Renvoie l'instant présent en UTC au format ISO 8601 avec fuseau."""
    return datetime.now(timezone.utc).isoformat()


def _path(conversation_id: object, directory: Path | str | None = None) -> Path:
    """Renvoie le chemin du fichier d'une conversation après avoir vérifié l'identifiant et le dossier.

    Refuse un identifiant mal formé, un lien symbolique ou un chemin sortant du dossier (ConversationError).
    """
    if not isinstance(conversation_id, str) or not re.fullmatch(r"[0-9a-f]{32}", conversation_id):
        raise ConversationError("Identifiant de conversation invalide.")
    root = Path(directory) if directory is not None else CONVERSATIONS_DIR
    target = root / (conversation_id + ".json")
    if target.is_symlink() or target.resolve().parent != root.resolve():
        raise ConversationError("Chemin de conversation non autorisé.")
    return target


def _json_types(value: object) -> None:
    """Vérifie récursivement que la valeur ne contient que des types JSON natifs.

    Évite de convertir silencieusement des objets ou des identifiants en chaînes ; lève ValueError sinon.
    """
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Les clés JSON doivent être des chaînes.")
        for item in value.values():
            _json_types(item)
    elif isinstance(value, list):
        for item in value:
            _json_types(item)
    elif value is not None and type(value) not in (str, int, float, bool):
        raise ValueError(f"Type non sérialisable : {type(value).__name__}.")


def _validate(conversation: object) -> None:
    """Vérifie le format complet d'une conversation (version, identifiant, titre, dates, statut, messages, état).

    Lève ConversationError en cas de format invalide.
    """
    try:
        if not isinstance(conversation, dict) or type(conversation.get("schema_version")) is not int or conversation["schema_version"] != 1:
            raise ValueError("Version de conversation incompatible (version 1 attendue).")
        if not isinstance(conversation["conversation_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", conversation["conversation_id"]):
            raise ValueError("Identifiant invalide.")
        if not isinstance(conversation["title"], str) or not conversation["title"].strip():
            raise ValueError("Titre manquant.")
        timestamps = [datetime.fromisoformat(conversation[key]) for key in ("created_at", "updated_at")]
        if any(value.utcoffset() is None for value in timestamps) or timestamps[1] < timestamps[0]:
            raise ValueError("Dates ISO 8601 avec fuseau et ordre chronologique attendues.")
        if conversation["status"] not in STATUSES:
            raise ValueError("Statut inconnu.")
        messages = conversation["messages"]
        if not isinstance(messages, list) or not messages or any(
                not isinstance(message, dict) or message.get("role") not in ("user", "assistant")
                or not isinstance(message.get("content"), str) for message in messages):
            raise ValueError("Historique de messages invalide.")
        if not isinstance(conversation["event_data"], dict) or not isinstance(conversation.get("event_details", {}), dict):
            raise ValueError("État événement invalide.")
        _json_types(conversation)
        json.dumps(conversation, allow_nan=False)  # rejette aussi NaN/Infinity, sans default=str
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        raise ConversationError(f"Format de conversation invalide : {error}") from error


def create_conversation(request: str) -> dict[str, Any]:
    """Crée un enregistrement de conversation indépendant en mémoire, sans LLM ni écriture.

    Args:
        request: Première demande de l'utilisateur ; elle sert aussi de titre (tronqué à 80 caractères).

    Returns:
        Nouvelle conversation au statut running, contenant le premier message.

    Raises:
        ConversationError: Si la demande n'est pas un texte non vide.
    """
    if not isinstance(request, str) or not request.strip():
        raise ConversationError("La demande doit être un texte non vide.")
    now = _now()
    title = " ".join(request.split())
    return {"schema_version": 1, "conversation_id": uuid4().hex,
            "title": title if len(title) <= 80 else title[:77] + "...",
            "created_at": now, "updated_at": now, "status": "running",
            "messages": [{"role": "user", "content": request}], "event_data": {}, "event_details": {}}


def _stored_version(target: Path) -> str | None:
    """Renvoie updated_at du fichier existant ; None s'il est absent ou illisible (il sera remplacé)."""
    try:
        with target.open(encoding="utf-8") as stream:
            value = json.load(stream).get("updated_at")
        return value if isinstance(value, str) else None
    except (OSError, ValueError, AttributeError, RecursionError):
        return None


def save_conversation(conversation: dict[str, Any], directory: Path | str | None = None) -> Path:
    """Écrit la conversation dans un fichier temporaire voisin puis remplace atomiquement le JSON.

    Un verrouillage optimiste refuse d'écraser un fichier modifié ailleurs depuis son ouverture ;
    en cas de succès, updated_at est mis à jour dans la conversation reçue.

    Args:
        conversation: Conversation complète à enregistrer.
        directory: Dossier des conversations ; celui du projet si None.

    Returns:
        Chemin du fichier écrit.

    Raises:
        ConversationError: Si le format est invalide, le fichier modifié ailleurs ou l'écriture impossible.
    """
    _validate(conversation)
    saved = {**conversation, "updated_at": _now()}
    _validate(saved)
    temporary = None
    try:
        target = _path(saved["conversation_id"], directory)
        if _stored_version(target) not in (None, conversation["updated_at"]):
            # Verrouillage optimiste : une copie obsolète (autre fenêtre, autre onglet) ne doit
            # pas effacer les tours enregistrés entre-temps.
            raise ConversationError("La conversation a été modifiée ailleurs depuis son ouverture ; "
                                    "rouvrez-la depuis l'historique avant de continuer.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=target.parent,
                                         prefix=".conversation-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(saved, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        conversation["updated_at"] = saved["updated_at"]
        return target
    except OSError as error:
        raise ConversationError("Impossible d'écrire la conversation ; vérifiez le dossier et ses permissions.") from error
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # le JSON précédent reste intact même si le nettoyage du temporaire échoue


def load_conversation(conversation_id: str, directory: Path | str | None = None) -> dict[str, Any]:
    """Charge une conversation, sans agents, calculs ni modification de fichier.

    Args:
        conversation_id: Identifiant hexadécimal de 32 caractères.
        directory: Dossier des conversations ; celui du projet si None.

    Returns:
        Conversation validée.

    Raises:
        ConversationError: Si le fichier est introuvable, illisible, invalide ou ne correspond pas à l'identifiant.
    """
    try:
        target = _path(conversation_id, directory)
        with target.open(encoding="utf-8") as stream:
            conversation = json.load(stream)
    except FileNotFoundError as error:
        raise ConversationError("Conversation introuvable.") from error
    except (json.JSONDecodeError, UnicodeError, RecursionError) as error:
        raise ConversationError("Fichier de conversation corrompu : JSON illisible.") from error
    except OSError as error:
        raise ConversationError("Impossible de lire la conversation.") from error
    _validate(conversation)
    if conversation["conversation_id"] != conversation_id:
        raise ConversationError("L'identifiant du fichier ne correspond pas à la conversation.")
    return conversation


def _short_title(title: object) -> str:
    """Normalise les espaces d'un titre et le tronque à 80 caractères ; lève ConversationError s'il est vide."""
    if not isinstance(title, str) or not title.strip():
        raise ConversationError("Le titre doit être un texte non vide.")
    title = " ".join(title.split())
    return title if len(title) <= 80 else title[:77] + "..."


def rename_conversation(conversation_id: str, title: str, directory: Path | str | None = None) -> dict[str, Any]:
    """Change uniquement le titre d'une conversation ; messages et état restent identiques.

    Args:
        conversation_id: Identifiant de la conversation.
        title: Nouveau titre, tronqué à 80 caractères.
        directory: Dossier des conversations ; celui du projet si None.

    Returns:
        Conversation renommée et sauvegardée.

    Raises:
        ConversationError: Si le titre est vide ou si la lecture ou l'écriture échoue.
    """
    conversation = load_conversation(conversation_id, directory)
    conversation["title"] = _short_title(title)
    save_conversation(conversation, directory)
    return conversation


def delete_conversation(conversation_id: str, directory: Path | str | None = None) -> None:
    """Supprime définitivement le fichier JSON d'une conversation.

    Args:
        conversation_id: Identifiant de la conversation.
        directory: Dossier des conversations ; celui du projet si None.

    Raises:
        ConversationError: Si l'identifiant est invalide, le fichier introuvable ou la suppression impossible.
    """
    target = _path(conversation_id, directory)
    try:
        target.unlink()
    except FileNotFoundError as error:
        raise ConversationError("Conversation introuvable.") from error
    except OSError as error:
        raise ConversationError("Impossible de supprimer la conversation.") from error


def list_conversations(directory: Path | str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Liste les métadonnées des conversations, triées par création décroissante, et les fichiers illisibles.

    Args:
        directory: Dossier des conversations ; celui du projet si None.

    Returns:
        Dictionnaire avec conversations (identifiant, titre, dates, statut) et errors (fichier, message).

    Raises:
        ConversationError: Si le dossier des conversations ne peut pas être consulté.
    """
    root = Path(directory) if directory is not None else CONVERSATIONS_DIR
    entries, errors = [], []
    try:
        files = list(root.iterdir()) if root.exists() else []
    except OSError as error:
        raise ConversationError("Impossible de consulter le dossier des conversations.") from error
    for path in files:
        if path.suffix != ".json":
            continue
        try:
            conversation = load_conversation(path.stem, root)
            entries.append({key: conversation[key] for key in
                            ("conversation_id", "title", "created_at", "updated_at", "status")})
        except ConversationError as error:
            errors.append({"file": path.name, "error": str(error)})
    entries.sort(key=lambda entry: (datetime.fromisoformat(entry["created_at"]), entry["conversation_id"]), reverse=True)
    return {"conversations": entries, "errors": errors}
