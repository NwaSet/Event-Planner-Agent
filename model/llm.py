import json
import os
import sys
import time
import uuid
from collections import deque
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import openai
from dotenv import load_dotenv
from rich.markup import escape
from rich.table import Table

from model import trace as traces
from model import usage as usages

# --- Configuration ----------------------------------------------------------

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

BASE_URL = os.getenv("LLM_BASE_URL", "")
API_KEY = os.getenv("LLM_API_KEY", "")
MODELE = os.getenv("LLM_MODEL", "")
# Tarifs indicatifs en dollars par million de tokens, pour chiffrer une demande comme si
# le modèle était payant. Absents ou invalides : les tokens sont affichés sans coût.
PRIX_ENTREE = usages.parse_price(os.getenv("LLM_PRICE_INPUT_PER_M"))
PRIX_SORTIE = usages.parse_price(os.getenv("LLM_PRICE_OUTPUT_PER_M"))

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


def description_erreur(erreur, max_length=500):
    """Message présentable : texte des erreurs applicatives, seulement le type sinon.

    Les exceptions inattendues (fournisseur, bibliothèques) peuvent contenir des chemins
    ou des réponses brutes : elles ne sont ni affichées, ni persistées, ni renvoyées au LLM.
    """
    if isinstance(erreur, (ErreurLLM, ValueError, TypeError, KeyError)):
        return traces.clean_text(erreur, max_length)
    return f"erreur interne ({type(erreur).__name__})"


run_counters = ContextVar("run_counters", default=None)
# Tokens cumulés de la demande en cours, tous agents confondus (voir model/usage.py).
run_usage = ContextVar("run_usage", default=None)


def count_llm_call():
    counters = run_counters.get()
    if counters is not None:
        if counters["llm_calls"] >= counters["max_llm_calls"]:
            raise RunLimit("Limite globale d'appels LLM atteinte.")
        counters["llm_calls"] += 1


def nouvelle_demande():
    """À appeler au début de chaque nouvelle demande de l'utilisateur."""
    global demande_en_cours
    demande_en_cours = uuid.uuid4().hex[:8]
    return demande_en_cours


def verifier_configuration():
    """Renvoie None si la configuration semble correcte, sinon un message d'erreur."""
    en_local = "localhost" in BASE_URL or "127.0.0.1" in BASE_URL
    if not en_local and (not API_KEY or "collez-votre-cle" in API_KEY):
        return ("Aucune clé API trouvée.\n"
                "  1. Copiez le fichier .env.example en .env (dans le dossier code/)\n"
                "  2. Collez votre clé dans LLM_API_KEY=...\n"
)
    return None


_client = None


def client():
    """Crée le client une seule fois (on vérifie d'abord la configuration)."""
    global _client
    if _client is None:
        probleme = verifier_configuration()
        if probleme:
            raise ErreurLLM(probleme)
        _client = openai.OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY or "ollama",
            max_retries=0,
            timeout=120,
        )
    return _client


# --- Appel au modèle --------------------------------------------------------

def chat(messages, tools=None, agent="?", temperature=0.3):
    """
    Envoie la conversation `messages` au modèle et renvoie son message de réponse.

    - tools : liste de schémas d'outils (format OpenAI), ou None
    - agent : nom de l'agent qui fait l'appel (pour les traces et les coûts)

    Le message renvoyé a deux attributs utiles :
        .content     -> le texte de la réponse (peut être vide)
        .tool_calls  -> la liste des outils que le modèle veut appeler (ou None)
    """
    parametres = {"model": MODELE, "messages": messages, "temperature": temperature}
    if agent == "decision making agent":
        # Une sélection contient quelques IDs ; le plafond couvre aussi sa réparation.
        parametres["max_tokens"] = 1024
        if urlsplit(BASE_URL).hostname == "openrouter.ai":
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
            reponse = client().chat.completions.create(**parametres)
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
                            "  Vérifiez LLM_API_KEY dans le fichier .env (pas d'espace, pas de guillemets)\n"
                            "  et que la clé correspond bien au fournisseur de LLM_BASE_URL.") from None
        except openai.PermissionDeniedError:
            raise ErreurLLM("Accès refusé (erreur 403) : votre compte n'a pas accès à ce modèle\n"
                            f"  ({MODELE}). Vérifiez LLM_MODEL ou les droits de votre plan.") from None
        except openai.NotFoundError:
            raise ErreurLLM(f"Modèle ou adresse introuvable (erreur 404) : modèle '{MODELE}' sur {BASE_URL}.\n"
                            "  Vérifiez LLM_MODEL et LLM_BASE_URL. Avec Ollama : ollama pull <modèle>.") from None
        except openai.APIConnectionError:
            raise ErreurLLM(f"Impossible de joindre {BASE_URL}.\n"
                            "  Vérifiez votre connexion internet (ou, avec Ollama, que 'ollama serve' tourne).") from None
        except openai.BadRequestError:
            # Une erreur sémantique ne se corrige pas en renvoyant la même requête.
            # Le corps de la réponse n'est pas recopié : il peut contenir des détails techniques.
            raise ErreurLLM("Requête refusée par le fournisseur (erreur 400).\n"
                            "  Vérifiez que ce modèle sait appeler des outils (tools),\n"
                            "  sinon choisissez-en un autre dans le .env.") from None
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
    _enregistrer_usage(reponse, agent, duree)
    if reponse.choices[0].finish_reason == "length":
        raise SortieInterrompue("Réponse du modèle interrompue : length")
    if reponse.choices[0].finish_reason == "content_filter":
        raise ErreurLLM("Réponse du modèle interrompue : " + reponse.choices[0].finish_reason)
    refusal = getattr(reponse.choices[0].message, "refusal", None)
    if isinstance(refusal, str) and refusal.strip():
        raise ErreurLLM("Refus du fournisseur : " + refusal)
    return reponse.choices[0].message


def _enregistrer_usage(reponse, agent, duree):
    """Note les tokens consommés dans JOURNAL et dans traces.jsonl."""
    usage = reponse.usage
    message = reponse.choices[0].message
    token_details = getattr(usage, "completion_tokens_details", None)
    entree = {
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "demande": demande_en_cours,
        "agent": agent,
        "modele": MODELE,
        "modele_retourne": getattr(reponse, "model", MODELE),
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


def tool_schema(nom, description, proprietes, requis=None):
    """
    Construit la description d'un outil au format attendu par le modèle.
    proprietes : {"ville": {"type": "string", "description": "..."}, ...}
    requis     : liste des paramètres obligatoires (par défaut : tous)
                 Passer [] pour un outil dont tous les paramètres sont facultatifs.
    Chat Completions utilise ici le mode non strict ; les paramètres facultatifs
    peuvent être omis, et leurs schémas autorisent null si la fonction l'accepte.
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


def lire_arguments(appel):
    """Renvoie les arguments JSON ou une erreur structurée invalid_arguments."""
    try:
        raw = appel.function.arguments
        arguments = json.loads("{}" if raw is None or raw == "" else raw)
        if isinstance(arguments, dict):
            return arguments
        return {"error": "Les arguments doivent être un objet JSON.", "code": "invalid_arguments"}
    except (ValueError, TypeError, RecursionError) as erreur:
        return {"error": f"Arguments JSON invalides : {erreur}", "code": "invalid_arguments"}


def message_assistant(message):
    """Convertit le message du modèle en dictionnaire à remettre dans l'historique."""
    resultat = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        resultat["tool_calls"] = [
            {"id": appel.id, "type": "function",
             "function": {"name": appel.function.name, "arguments": appel.function.arguments}}
            for appel in message.tool_calls
        ]
    return resultat


def tool_message(appel, resultat):
    """Message qui renvoie au modèle le résultat d'un outil (tool_call_id ET name : certains fournisseurs, dont Mistral, exigent les deux)."""
    if not isinstance(resultat, str):
        resultat = json.dumps(resultat, ensure_ascii=False)
    return {"role": "tool", "tool_call_id": appel.id, "name": appel.function.name, "content": resultat}

# --- Coûts ------------------------------------------------------------------

def resume_couts(prix_input_par_million=None, prix_output_par_million=None):
    """
    Affiche les tokens consommés depuis le lancement du script, agent par agent,
    et le coût estimé. Prix en dollars par million de tokens ; par défaut ceux de
    LLM_PRICE_INPUT_PER_M et LLM_PRICE_OUTPUT_PER_M (0 s'ils sont absents).
    Renvoie le coût total estimé.
    """
    if prix_input_par_million is None:
        prix_input_par_million = PRIX_ENTREE or 0
    if prix_output_par_million is None:
        prix_output_par_million = PRIX_SORTIE or 0
    par_agent = {}
    for entree in JOURNAL:
        stats = par_agent.setdefault(entree["agent"], {"appels": 0, "in": 0, "out": 0})
        stats["appels"] += 1
        stats["in"] += entree["prompt_tokens"]
        stats["out"] += entree["completion_tokens"]

    tableau = Table(title=f"Consommation (modèle : {MODELE})")
    for colonne in ["Agent", "Appels", "Tokens entrée", "Tokens sortie", "Coût estimé ($)"]:
        tableau.add_column(colonne, justify="left" if colonne == "Agent" else "right")

    total = {"appels": 0, "in": 0, "out": 0, "cout": 0.0}
    for agent, stats in par_agent.items():
        cout = (stats["in"] * prix_input_par_million + stats["out"] * prix_output_par_million) / 1_000_000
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

def _afficher_erreur(type_erreur, erreur, pile):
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
