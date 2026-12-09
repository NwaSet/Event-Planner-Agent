"""Permet aux agents d'appeler le modèle de langage (API compatible OpenAI) et d'en suivre la consommation.

Gère la configuration des deux profils (orchestrateur et agents) lue dans le .env, les nouvelles tentatives
(429, 5xx), les messages d'erreur clairs (ErreurLLM), le journal des tokens (data/logs/logs.jsonl) et les
utilitaires d'outils (tool_schema, lire_arguments, tool_message) utilisés par model/agent.py.
"""

import json
import os
import sys
import time
import uuid
from collections import deque
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

import openai
from dotenv import load_dotenv
from rich.markup import escape
from rich.table import Table

from model import trace as traces
from model import usage as usages

# --- Configuration ----------------------------------------------------------

RACINE = Path(__file__).resolve().parent.parent
# override=True : le fichier .env l'emporte sur les variables déjà présentes dans le terminal
# (VS Code, avec python.terminal.useEnvFile, y copie le .env à l'ouverture et garderait sinon
# d'anciennes valeurs après une modification du fichier).
load_dotenv(RACINE / ".env", override=True)

ORCHESTRATEUR = "Supervisor"  # seul agent servi par la configuration « orchestrateur »
# Plafond de sortie du Decision-Making Agent : une sélection ne contient que quelques IDs.
MAX_TOKENS_DECISION = 2048


def _env(*noms: str) -> str:
    """Renvoie la première variable d'environnement non vide parmi `noms` (espaces ignorés), sinon ""."""
    for nom in noms:
        valeur = os.getenv(nom, "").strip()
        if valeur:
            return valeur
    return ""


# Orchestrateur (Supervisor). Les anciens noms LLM_BASE_URL / LLM_API_KEY / LLM_MODEL restent acceptés.
BASE_URL = _env("LLM_BASE_URL_ORCHESTRATOR", "LLM_BASE_URL")
API_KEY = _env("LLM_API_KEY_ORCHESTRATOR", "LLM_API_KEY")
MODELE = _env("LLM_MODEL_ORCHESTRATOR", "LLM_MODEL")
# Agents spécialisés (Planning, Budgetary, Decision-Making, Writer). Une valeur vide reprend
# celle de l'orchestrateur ; la résolution a lieu à chaque appel (voir configuration()).
BASE_URL_AGENTS = _env("LLM_BASE_URL_AGENTS")
API_KEY_AGENTS = _env("LLM_API_KEY_AGENTS")
MODELE_AGENTS = _env("LLM_MODEL_AGENTS")


def configuration(agent: str = ORCHESTRATEUR) -> dict[str, str]:
    """Renvoie l'URL, la clé et le modèle de cet agent : profil « orchestrateur » ou « agents ».

    Args:
        agent: Nom de l'agent ; seul le Supervisor utilise le profil « orchestrateur ».

    Returns:
        Configuration : profil, suffixe des variables du .env, base_url, api_key et model.
    """
    if agent == ORCHESTRATEUR:
        return {"profil": "orchestrateur", "suffixe": "_ORCHESTRATOR",
                "base_url": BASE_URL, "api_key": API_KEY, "model": MODELE}
    base_url = BASE_URL_AGENTS or BASE_URL
    # La clé de l'orchestrateur n'est reprise que pour le même fournisseur : jamais envoyée ailleurs.
    api_key = API_KEY_AGENTS or (API_KEY if base_url == BASE_URL else "")
    return {"profil": "agents", "suffixe": "_AGENTS",
            "base_url": base_url, "api_key": api_key, "model": MODELE_AGENTS or MODELE}


# Tarifs indicatifs en dollars par million de tokens, pour chiffrer une demande comme si
# le modèle était payant. Absents ou invalides : les tokens sont affichés sans coût.
# Orchestrateur : les anciens noms LLM_PRICE_INPUT_PER_M / LLM_PRICE_OUTPUT_PER_M restent acceptés.
PRIX_ENTREE = usages.parse_price(_env("LLM_PRICE_INPUT_PER_M_ORCHESTRATOR", "LLM_PRICE_INPUT_PER_M"))
PRIX_SORTIE = usages.parse_price(_env("LLM_PRICE_OUTPUT_PER_M_ORCHESTRATOR", "LLM_PRICE_OUTPUT_PER_M"))
# Agents : tarif du modèle des agents (None = non configuré, voir prix()).
PRIX_ENTREE_AGENTS = usages.parse_price(_env("LLM_PRICE_INPUT_PER_M_AGENTS"))
PRIX_SORTIE_AGENTS = usages.parse_price(_env("LLM_PRICE_OUTPUT_PER_M_AGENTS"))


def prix(agent: str = ORCHESTRATEUR) -> tuple[float | None, float | None]:
    """Renvoie le tarif (entrée, sortie) en USD par million de tokens du modèle de cet agent.

    Sans tarif propre, les agents ne reprennent celui de l'orchestrateur que s'ils utilisent le
    même modèle chez le même fournisseur : un autre modèle n'est jamais chiffré au mauvais prix.

    Args:
        agent: Nom de l'agent.

    Returns:
        Couple (prix d'entrée, prix de sortie) ; None pour un prix inconnu.
    """
    if agent == ORCHESTRATEUR:
        return PRIX_ENTREE, PRIX_SORTIE
    agents, orchestrateur = configuration(agent), configuration(ORCHESTRATEUR)
    meme_modele = (agents["model"], agents["base_url"]) == (orchestrateur["model"], orchestrateur["base_url"])
    entree = PRIX_ENTREE_AGENTS if PRIX_ENTREE_AGENTS is not None else (PRIX_ENTREE if meme_modele else None)
    sortie = PRIX_SORTIE_AGENTS if PRIX_SORTIE_AGENTS is not None else (PRIX_SORTIE if meme_modele else None)
    return entree, sortie


# Température d'échantillonnage de chaque profil. Vide : le paramètre n'est pas envoyé et le
# modèle garde son réglage par défaut (obligatoire pour Claude Opus/Sonnet 4.7 et plus récents,
# qui refusent toute température inférieure à 1). Pas de reprise entre profils : les deux
# fournisseurs n'acceptent pas forcément les mêmes valeurs.
TEMPERATURE = _env("LLM_TEMPERATURE_ORCHESTRATOR")
TEMPERATURE_AGENTS = _env("LLM_TEMPERATURE_AGENTS")


def temperature(agent: str = ORCHESTRATEUR) -> float | None:
    """Renvoie la température configurée pour le profil de cet agent, ou None si elle n'est pas envoyée.

    Args:
        agent: Nom de l'agent.

    Returns:
        Température entre 0 et 2, ou None si la variable du profil est vide.

    Raises:
        ErreurLLM: Si la valeur du .env n'est pas un nombre entre 0 et 2.
    """
    texte = TEMPERATURE if agent == ORCHESTRATEUR else TEMPERATURE_AGENTS
    if not texte:
        return None
    try:
        valeur = float(texte.replace(",", "."))
    except ValueError:
        valeur = -1.0
    if not 0 <= valeur <= 2:
        raise ErreurLLM(f"LLM_TEMPERATURE{configuration(agent)['suffixe']} doit être un nombre entre 0 et 2 "
                        "(ex. 0.3), ou rester vide pour ne pas envoyer de température.")
    return valeur


FICHIER_TRACES = RACINE / "data/logs/logs.jsonl"
JOURNAL = deque(maxlen=1000)                 # derniers appels du processus, mémoire bornée
ATTENTES_429 = [2, 5, 10, 20, 30, 60]        # secondes d'attente entre les essais si 429
ATTENTES_5XX = [2]                           # une seule nouvelle tentative après une erreur serveur

# Identifiant de la "demande utilisateur" en cours (pour calculer un coût par demande)
demande_en_cours = uuid.uuid4().hex[:8]


class ErreurLLM(Exception):
    """Erreur de configuration ou d'appel au LLM, avec un message clair en français."""


class SortieInterrompue(ErreurLLM):
    """Sortie tronquée : une réparation compacte est possible, sans exécuter ses outils."""


class RunLimit(ErreurLLM):
    """Le budget global de la demande est épuisé."""


def description_erreur(erreur: BaseException, max_length: int = 500) -> str:
    """Renvoie un message présentable : texte des erreurs applicatives, seulement le type sinon.

    Les exceptions inattendues (fournisseur, bibliothèques) peuvent contenir des chemins
    ou des réponses brutes : elles ne sont ni affichées, ni persistées, ni renvoyées au LLM.

    Args:
        erreur: Exception à décrire.
        max_length: Longueur maximale du message.

    Returns:
        Message nettoyé des caractères de contrôle.
    """
    if isinstance(erreur, (ErreurLLM, ValueError, TypeError, KeyError)):
        return traces.clean_text(erreur, max_length)
    return f"erreur interne ({type(erreur).__name__})"


run_counters = ContextVar("run_counters", default=None)
# Tokens cumulés de la demande en cours, tous agents confondus (voir model/usage.py).
run_usage = ContextVar("run_usage", default=None)


def _detail_erreur(erreur: openai.APIStatusError) -> str:
    """Renvoie le seul message d'erreur du fournisseur, nettoyé et tronqué ("" s'il n'y en a pas).

    Le corps brut n'est jamais recopié : seul son champ « message » (format OpenAI ou Anthropic)
    est repris, car il nomme le paramètre refusé sans détail technique.
    """
    corps = getattr(erreur, "body", None)
    if isinstance(corps, dict) and isinstance(corps.get("error"), dict):
        corps = corps["error"]
    message = corps.get("message") if isinstance(corps, dict) else None
    return traces.clean_text(message, 300) if isinstance(message, str) and message.strip() else ""


def count_llm_call() -> None:
    """Compte un appel au modèle dans les compteurs de la demande en cours.

    Raises:
        RunLimit: Si la limite globale d'appels LLM de la demande est atteinte.
    """
    counters = run_counters.get()
    if counters is not None:
        if counters["llm_calls"] >= counters["max_llm_calls"]:
            raise RunLimit("Limite globale d'appels LLM atteinte.")
        counters["llm_calls"] += 1


def nouvelle_demande() -> str:
    """Attribue un nouvel identifiant de demande ; à appeler au début de chaque demande de l'utilisateur."""
    global demande_en_cours
    demande_en_cours = uuid.uuid4().hex[:8]
    return demande_en_cours


def verifier_configuration(agent: str | None = None) -> str | None:
    """Vérifie qu'une clé API est configurée pour le profil de l'agent.

    Sans agent : vérifie l'orchestrateur puis les agents (les deux servent à chaque demande).

    Args:
        agent: Nom de l'agent à vérifier ; les deux profils si None.

    Returns:
        None si la configuration semble correcte, sinon un message d'erreur.
    """
    for nom in [agent] if agent else [ORCHESTRATEUR, "agents"]:
        config = configuration(nom)
        en_local = "localhost" in config["base_url"] or "127.0.0.1" in config["base_url"]
        if not en_local and (not config["api_key"] or "collez-votre-cle" in config["api_key"]):
            return (f"Aucune clé API trouvée pour {'l’orchestrateur' if config['profil'] == 'orchestrateur' else 'les agents'}.\n"
                    "  1. Copiez le fichier .env.example en .env (à la racine du projet)\n"
                    f"  2. Collez votre clé dans LLM_API_KEY{config['suffixe']}=...\n")
    return None


_clients = {}


def client(agent: str = ORCHESTRATEUR) -> openai.OpenAI:
    """Renvoie le client OpenAI du profil de cet agent, créé une fois par fournisseur et clé.

    Args:
        agent: Nom de l'agent.

    Returns:
        Client OpenAI, sans nouvelle tentative automatique (gérées par chat()).

    Raises:
        ErreurLLM: Si la clé API du profil manque.
    """
    config = configuration(agent)
    cle = (config["base_url"], config["api_key"])
    if cle not in _clients:
        probleme = verifier_configuration(agent)
        if probleme:
            raise ErreurLLM(probleme)
        _clients[cle] = openai.OpenAI(
            base_url=config["base_url"],
            api_key=config["api_key"] or "ollama",
            max_retries=0,
            timeout=120,
        )
    return _clients[cle]


# --- Appel au modèle --------------------------------------------------------

def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, agent: str = "?") -> Any:
    """Envoie la conversation `messages` au modèle et renvoie son message de réponse.

    Les erreurs 429 et 5xx donnent lieu à de nouvelles tentatives ; les autres erreurs du
    fournisseur deviennent des ErreurLLM au message clair.

    Args:
        messages: Historique de la conversation au format Chat Completions.
        tools: Liste de schémas d'outils (format OpenAI), ou None.
        agent: Nom de l'agent qui fait l'appel (pour le profil, la température, les traces et les coûts).

    Returns:
        Message du modèle, avec deux attributs utiles :
        .content (texte de la réponse, peut être vide) et
        .tool_calls (liste des outils que le modèle veut appeler, ou None).

    Raises:
        ErreurLLM: Si l'appel échoue, est refusé ou filtré.
        SortieInterrompue: Si la réponse est tronquée (finish_reason « length »).
        RunLimit: Si la limite globale d'appels LLM de la demande est atteinte.
    """
    config = configuration(agent)
    modele, base_url, suffixe = config["model"], config["base_url"], config["suffixe"]
    parametres = {"model": modele, "messages": messages}
    temperature_profil = temperature(agent)
    if temperature_profil is not None:
        parametres["temperature"] = temperature_profil
    if agent == "decision making agent":
        # Une sélection contient quelques IDs ; le plafond couvre aussi sa réparation.
        parametres["max_tokens"] = MAX_TOKENS_DECISION
        if urlsplit(base_url).hostname == "openrouter.ai":
            # JSON mode conserve aussi le retour métier {"error": ...} et les outils ReAct.
            parametres["response_format"] = {"type": "json_object"}
            parametres["extra_body"] = {"reasoning": {"effort": "low"},
                                         "provider": {"require_parameters": True}}
    if tools:
        parametres["tools"] = tools
        parametres["tool_choice"] = "auto"

    essais_429 = erreurs_serveur = 0
    while True:
        # Le premier essai est compté par Agent, les retries HTTP ici.
        if essais_429 or erreurs_serveur:
            count_llm_call()
        debut = time.time()
        try:
            reponse = client(agent).chat.completions.create(**parametres)
            break
        except openai.RateLimitError:
            counters = run_counters.get()
            if counters is not None and counters["llm_calls"] >= counters["max_llm_calls"]:
                raise RunLimit("Limite globale d'appels LLM atteinte.") from None
            if essais_429 == len(ATTENTES_429):
                raise ErreurLLM("Limite de débit (erreur 429) toujours atteinte après plusieurs essais.\n"
                                "  Attendez une minute, ou changez de fournisseur dans le .env.")
            attente = ATTENTES_429[essais_429]
            essais_429 += 1
            traces.tracer(agent, "INFO", f"Erreur 429 (trop de requêtes) : nouvelle tentative dans {attente} s...")
            time.sleep(attente)
        except openai.AuthenticationError:
            raise ErreurLLM("Clé API refusée (erreur 401).\n"
                            f"  Vérifiez LLM_API_KEY{suffixe} dans le fichier .env (pas d'espace, pas de guillemets)\n"
                            f"  et que la clé correspond bien au fournisseur de LLM_BASE_URL{suffixe}.") from None
        except openai.PermissionDeniedError:
            raise ErreurLLM("Accès refusé (erreur 403) : votre compte n'a pas accès à ce modèle\n"
                            f"  ({modele}). Vérifiez LLM_MODEL{suffixe} ou les droits de votre plan.") from None
        except openai.NotFoundError:
            raise ErreurLLM(f"Modèle ou adresse introuvable (erreur 404) : modèle '{modele}' sur {base_url}.\n"
                            f"  Vérifiez LLM_MODEL{suffixe} et LLM_BASE_URL{suffixe}. Avec Ollama : ollama pull <modèle>.") from None
        except openai.APIConnectionError:
            raise ErreurLLM(f"Impossible de joindre {base_url}.\n"
                            "  Vérifiez votre connexion internet (ou, avec Ollama, que 'ollama serve' tourne).") from None
        except openai.BadRequestError as erreur:
            # Une erreur sémantique ne se corrige pas en renvoyant la même requête.
            # Seul le message du fournisseur est repris (voir _detail_erreur), jamais le corps brut.
            detail = _detail_erreur(erreur)
            if "temperature" in detail.lower():
                conseil = (f"  Ce modèle refuse la température envoyée : laissez LLM_TEMPERATURE{suffixe}\n"
                           "  vide dans le .env (les modèles Claude récents n'acceptent que leur réglage par défaut).")
            else:
                conseil = ("  Vérifiez que ce modèle sait appeler des outils (tools) et accepte les paramètres\n"
                           f"  envoyés (LLM_TEMPERATURE{suffixe}), sinon choisissez-en un autre dans le .env.")
            raise ErreurLLM(f"Requête refusée par le fournisseur (erreur 400)"
                            f"{' : ' + detail if detail else '.'}\n{conseil}") from None
        except openai.InternalServerError as erreur:
            # Panne passagère du fournisseur : une seule nouvelle tentative, puis message neutre.
            if erreurs_serveur == len(ATTENTES_5XX):
                raise ErreurLLM(f"Erreur du fournisseur (erreur {erreur.status_code}) après une nouvelle tentative.") from None
            attente = ATTENTES_5XX[erreurs_serveur]
            erreurs_serveur += 1
            traces.tracer(agent, "INFO", f"Erreur {erreur.status_code} du fournisseur : nouvelle tentative dans {attente} s...")
            time.sleep(attente)
        except openai.APIStatusError as erreur:
            raise ErreurLLM(f"Erreur du fournisseur (erreur {erreur.status_code}).") from None

    duree = time.time() - debut
    if not getattr(reponse, "choices", None):
        raise ErreurLLM("Réponse du fournisseur sans contenu exploitable.")
    _enregistrer_usage(reponse, agent, duree, modele)
    if reponse.choices[0].finish_reason == "length":
        raise SortieInterrompue("Réponse du modèle interrompue : length")
    if reponse.choices[0].finish_reason == "content_filter":
        raise ErreurLLM("Réponse du modèle interrompue : " + reponse.choices[0].finish_reason)
    refusal = getattr(reponse.choices[0].message, "refusal", None)
    if isinstance(refusal, str) and refusal.strip():
        raise ErreurLLM("Refus du fournisseur : " + refusal)
    return reponse.choices[0].message


def _enregistrer_usage(reponse: Any, agent: str, duree: float, modele: str | None = None) -> None:
    """Note les tokens consommés dans JOURNAL, la demande en cours et logs.jsonl (modèle demandé)."""
    modele = modele or configuration(agent)["model"]
    usage = reponse.usage
    message = reponse.choices[0].message
    token_details = getattr(usage, "completion_tokens_details", None)
    entree = {
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "demande": demande_en_cours,
        "agent": agent,
        "modele": modele,
        "modele_retourne": getattr(reponse, "model", modele),
        "finish_reason": getattr(reponse.choices[0], "finish_reason", None),
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
        "reasoning_tokens": getattr(token_details, "reasoning_tokens", None),
        # Réponse brute utile au diagnostic, sans messages entrants ni raisonnement privé.
        "response": message_assistant(message),
        "refusal": getattr(message, "refusal", None),
        "duree_s": round(duree, 2),
    }
    JOURNAL.append(entree)
    courant = run_usage.get()
    if courant is not None:
        usages.add_call(courant, agent, entree["prompt_tokens"], entree["completion_tokens"], entree["modele_retourne"])
    try:
        with open(FICHIER_TRACES, "a", encoding="utf-8") as fichier:
            fichier.write(json.dumps(entree, ensure_ascii=False) + "\n")
    except OSError:
        pass  # pas grave si le fichier ne peut pas être écrit

    traces.tracer(agent, "LLM",
                  f"appel au modèle : {entree['prompt_tokens']} tokens envoyés, "
                  f"{entree['completion_tokens']} reçus, {entree['duree_s']} s",
                  prompt_tokens=entree["prompt_tokens"],
                  completion_tokens=entree["completion_tokens"])


def tool_schema(nom: str, description: str, proprietes: dict[str, Any],
                requis: list[str] | None = None) -> dict[str, Any]:
    """Construit la description d'un outil au format attendu par le modèle.

    Chat Completions utilise ici le mode non strict ; les paramètres facultatifs
    peuvent être omis, et leurs schémas autorisent null si la fonction l'accepte.

    Args:
        nom: Nom de l'outil.
        description: Description de l'outil pour le modèle.
        proprietes: Paramètres, par exemple {"ville": {"type": "string", "description": "..."}, ...}.
        requis: Paramètres obligatoires (par défaut : tous) ; [] si tous sont facultatifs.

    Returns:
        Schéma de l'outil au format OpenAI (type « function »).
    """
    return {
        "type": "function",
        "function": {
            "name": nom,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": proprietes,
                "required": list(proprietes) if requis is None else requis,
                "additionalProperties": False,
            },
        },
    }


def lire_arguments(appel: Any) -> dict[str, Any]:
    """Renvoie les arguments JSON d'un appel d'outil ou une erreur structurée invalid_arguments.

    Args:
        appel: Appel d'outil (tool_call) renvoyé par le modèle.

    Returns:
        Arguments décodés, ou {"error": ..., "code": "invalid_arguments"} s'ils sont invalides.
    """
    try:
        raw = appel.function.arguments
        arguments = json.loads("{}" if raw is None or raw == "" else raw)
        if isinstance(arguments, dict):
            return arguments
        return {"error": "Les arguments doivent être un objet JSON.", "code": "invalid_arguments"}
    except (ValueError, TypeError, RecursionError) as erreur:
        return {"error": f"Arguments JSON invalides : {erreur}", "code": "invalid_arguments"}


def message_assistant(message: Any) -> dict[str, Any]:
    """Convertit le message du modèle en dictionnaire à remettre dans l'historique.

    Args:
        message: Message renvoyé par chat().

    Returns:
        Message « assistant » avec son contenu et ses éventuels appels d'outils.
    """
    resultat = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        resultat["tool_calls"] = [
            {"id": appel.id, "type": "function",
             "function": {"name": appel.function.name, "arguments": appel.function.arguments}}
            for appel in message.tool_calls
        ]
    return resultat


def tool_message(appel: Any, resultat: Any) -> dict[str, Any]:
    """Construit le message qui renvoie au modèle le résultat d'un outil.

    Le message contient tool_call_id ET name : certains fournisseurs, dont Mistral, exigent les deux.

    Args:
        appel: Appel d'outil (tool_call) auquel on répond.
        resultat: Résultat de l'outil, sérialisé en JSON s'il n'est pas du texte.

    Returns:
        Message de rôle « tool ».
    """
    if not isinstance(resultat, str):
        resultat = json.dumps(resultat, ensure_ascii=False)
    return {"role": "tool", "tool_call_id": appel.id, "name": appel.function.name, "content": resultat}


# --- Coûts ------------------------------------------------------------------

def resume_couts(prix_input_par_million: float | None = None, prix_output_par_million: float | None = None) -> float:
    """Affiche les tokens consommés depuis le lancement du script, agent par agent, et le coût estimé.

    Prix en dollars par million de tokens : ceux passés en argument valent pour tous les agents ;
    sinon chaque agent utilise le tarif de son modèle (prix(), 0 s'il est absent).

    Args:
        prix_input_par_million: Prix commun des tokens d'entrée, ou None.
        prix_output_par_million: Prix commun des tokens de sortie, ou None.

    Returns:
        Coût total estimé en dollars.
    """
    def tarif(agent: str) -> tuple[float, float]:
        """Renvoie le tarif (entrée, sortie) appliqué à l'agent, 0 pour un prix inconnu."""
        entree, sortie = prix(agent)
        return (prix_input_par_million if prix_input_par_million is not None else entree or 0,
                prix_output_par_million if prix_output_par_million is not None else sortie or 0)

    par_agent = {}
    for entree in JOURNAL:
        stats = par_agent.setdefault(entree["agent"], {"appels": 0, "in": 0, "out": 0})
        stats["appels"] += 1
        stats["in"] += entree["prompt_tokens"]
        stats["out"] += entree["completion_tokens"]

    agents = configuration("agents")["model"]
    modeles = f"modèle : {MODELE}" if agents == MODELE else f"orchestrateur : {MODELE} · agents : {agents}"
    tableau = Table(title=f"Consommation ({modeles})")
    for colonne in ["Agent", "Appels", "Tokens entrée", "Tokens sortie", "Coût estimé ($)"]:
        tableau.add_column(colonne, justify="left" if colonne == "Agent" else "right")

    total = {"appels": 0, "in": 0, "out": 0, "cout": 0.0}
    for agent, stats in par_agent.items():
        prix_entree, prix_sortie = tarif(agent)
        cout = (stats["in"] * prix_entree + stats["out"] * prix_sortie) / 1_000_000
        tableau.add_row(agent, str(stats["appels"]), str(stats["in"]), str(stats["out"]), f"{cout:.6f}")
        total["appels"] += stats["appels"]
        total["in"] += stats["in"]
        total["out"] += stats["out"]
        total["cout"] += cout
    tableau.add_row("TOTAL", str(total["appels"]), str(total["in"]), str(total["out"]),
                    f"{total['cout']:.6f}", style="bold")
    traces.console.print(tableau)
    return total["cout"]


# --- Messages d'erreur lisibles ----------------------------------------------

def _afficher_erreur(type_erreur: type[BaseException], erreur: BaseException, pile: TracebackType | None) -> None:
    """Remplace la longue pile d'erreur Python par un message clair pour nos erreurs."""
    if isinstance(erreur, ErreurLLM):
        traces.console.print(f"\n[bold red]Problème avec le LLM :[/] {escape(str(erreur))}")
    elif isinstance(erreur, NotImplementedError):
        traces.console.print(f"\n[bold yellow]À compléter :[/] {escape(str(erreur))}")
    elif isinstance(erreur, KeyboardInterrupt):
        traces.console.print("\n[dim]Interrompu.[/]")
    else:
        sys.__excepthook__(type_erreur, erreur, pile)


sys.excepthook = _afficher_erreur
