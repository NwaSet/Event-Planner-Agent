"""Permet de faire fonctionner un agent ReAct : appels au modèle, exécution des outils et réponse finale.

La classe Agent est la base de tous les agents du Model (Supervisor et spécialistes) : elle gère les
corrections de sortie, le budget d'outils, la détection de stagnation et la transformation d'un agent
en outil délégable (as_tool).
"""

import json
from collections.abc import Callable
from typing import Any

from model import trace
from model.llm import (chat, lire_arguments, message_assistant, tool_message, description_erreur,
                       tool_schema, count_llm_call, run_counters, ErreurLLM, SortieInterrompue)


class Agent:
    """Agent ReAct qui dialogue avec le modèle et exécute les outils qu'il demande."""

    def __init__(self, name: str, instructions: str,
                 tools: list[tuple[Callable[..., Any], dict[str, Any]]] | None = None,
                 max_iterations: int = 10, max_tool_rounds: int | None = None) -> None:
        """Initialise l'agent avec ses instructions et ses outils.

        Args:
            name: Nom de l'agent, utilisé dans les traces et pour choisir le profil LLM.
            instructions: Prompt système de l'agent.
            tools: Couples (fonction Python, schéma d'outil) mis à disposition du modèle.
            max_iterations: Nombre maximal d'appels au modèle dans la boucle ReAct.
            max_tool_rounds: Nombre maximal de tours d'outils avant d'exiger la réponse finale ; None = illimité.
        """
        self.name = name
        self.instructions = instructions
        self.max_iterations = max_iterations
        # Nombre maximal de tours d'outils ; ensuite les outils sont retirés et la réponse finale
        # est exigée (None = seulement max_iterations). Évite les recherches en boucle.
        self.max_tool_rounds = max_tool_rounds
        tools = tools or []
        # nom de l'outil -> fonction Python à exécuter
        self.fonctions = {schema["function"]["name"]: fonction for fonction, schema in tools}
        # descriptions envoyées au modèle
        self.schemas = [schema for _, schema in tools]

    def run(self, request: str, *, counters: dict[str, int] | None = None,
            validate: Callable[[str], Any] | None = None, completed: Callable[[], bool] | None = None,
            summary: Callable[[str], str] | None = None, compact_output: bool = False,
            completed_output: Callable[[], str | None] | None = None) -> str:
        """Traite une demande et renvoie la réponse finale (texte).

        Args:
            request: Demande transmise à l'agent.
            counters: Compteurs globaux de la demande (appels LLM et limite) ; ceux du contexte si None.
            validate: Fonction qui lève ValueError, TypeError ou KeyError si la réponse finale est invalide.
            completed: Fonction qui indique si toutes les tâches attendues sont terminées.
            summary: Fonction qui produit le bilan Python à renvoyer à la place du texte du modèle.
            compact_output: True pour exiger, en cas de correction, un objet JSON compact sans outil.
            completed_output: Fonction qui renvoie un contenu validé par l'humain terminant la délégation, ou None.

        Returns:
            Réponse finale, bilan Python ou instantané JSON partiel.
        """
        token = run_counters.set(counters) if counters is not None else None
        try:
            return self._run(request, validate, completed, summary, compact_output, completed_output)
        finally:
            if token is not None:
                run_counters.reset(token)

    def _run(self, request: str, validate: Callable[[str], Any] | None, completed: Callable[[], bool] | None,
             summary: Callable[[str], str] | None, compact_output: bool,
             completed_output: Callable[[], str | None] | None) -> str:
        """Exécute la boucle ReAct : appels au modèle, outils, corrections et finalisation.

        Met à jour last_status, last_reason et last_error_code pour le diagnostic de l'appelant.
        """
        messages = [
            {"role": "system", "content": self.instructions},
            {"role": "user", "content": request},
        ]
        trace.tracer(self.name, "DEMANDE", request)

        cache = {}
        observations = []
        corrections = 0
        stagnant = 0
        tool_rounds = 0
        reason = "Limite d'itérations atteinte."
        allow_final = True
        self.last_status = "running"
        self.last_reason = ""
        self.last_error_code = None
        for _ in range(self.max_iterations):
            tools_exhausted = self.max_tool_rounds is not None and tool_rounds >= self.max_tool_rounds
            try:
                count_llm_call()
                message = chat(messages, tools=None if (compact_output and corrections) or tools_exhausted
                               else self.schemas or None, agent=self.name)
            except SortieInterrompue as error:
                reason = str(error)
                self.last_error_code = "interrupted_output"
                if compact_output and corrections < 1:
                    corrections += 1
                    messages.append({"role": "user", "content": reason +
                        ". Retournez uniquement l'objet JSON compact de sélection parmi les candidats fournis. Aucun outil ni explication."})
                    continue
                allow_final = False
                break
            except ErreurLLM as error:
                reason = str(error)
                self.last_error_code = "llm_error"
                allow_final = False
                break

            if compact_output and corrections and message.tool_calls:
                reason = "Réparation invalide : un objet JSON final est attendu, sans appel d'outil."
                self.last_error_code = "invalid_output"
                allow_final = False
                break
            # Pas d'outil demandé : c'est la réponse finale
            if not message.tool_calls:
                texte = message.content or ""
                try:
                    if not texte.strip():
                        raise ValueError("Réponse vide.")
                    if validate:
                        validate(texte)
                    if completed and not summary and not completed():
                        raise ValueError("Tâches encore incomplètes : poursuivez les délégations utiles.")
                except (ValueError, TypeError, KeyError) as error:
                    reason = f"Sortie invalide : {error}"
                    trace.tracer(self.name, "INFO", reason, code="invalid_output")
                    self.last_error_code = "invalid_output"
                    if corrections >= 1:
                        allow_final = False
                        break
                    corrections += 1
                    messages.extend([{"role": "assistant", "content": texte},
                                     {"role": "user", "content": reason + " Corrigez une seule fois." +
                                      (" Retournez uniquement l'objet JSON compact de sélection parmi les candidats fournis. Aucun outil ni explication."
                                       if compact_output else "")}])
                    continue
                self.last_status = "success"
                if summary:
                    texte = summary("Certaines tâches n'ont pas abouti.")
                trace.response(self.name, texte)
                return texte

            # Le modèle a parfois écrit son raisonnement avant d'appeler un outil
            if message.content:
                trace.think(self.name, message.content)

            self.prepare_tool_batch(message.tool_calls)
            messages.append(message_assistant(message))
            progress = False
            for appel in message.tool_calls:
                arguments = lire_arguments(appel)
                key = (appel.function.name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
                function = self.fonctions.get(appel.function.name)
                delegation = getattr(function, "is_delegation", False) is True
                if key in cache and not delegation:
                    # La première observation reste dans l'historique, sans recopier son JSON.
                    resultat = json.dumps({"status": "reused", "tool_call_id": cache[key][0]})
                else:
                    resultat = self.execute_tool(appel)
                    previous = cache.get(key)
                    progress |= previous is None or previous[1] != resultat
                    cache[key] = (appel.id, resultat)
                    observations.append({"tool": appel.function.name, "result": resultat})
                messages.append(tool_message(appel, resultat))
                if completed_output:
                    # Un contenu validé par l'humain termine immédiatement la délégation.
                    texte = completed_output()
                    if texte is not None:
                        self.last_status = "success"
                        self.last_error_code = None
                        trace.response(self.name, texte)
                        return texte
                if completed and completed():
                    # Répondre aux autres tool_call_id sans lancer de travail devenu inutile.
                    for skipped in message.tool_calls[message.tool_calls.index(appel) + 1:]:
                        messages.append(tool_message(skipped, {"status": "skipped", "reason": "Tâches terminées."}))
                    break
            stagnant = 0 if progress else stagnant + 1
            if completed and completed():
                reason = "Tâches terminées."
                break
            if stagnant >= 2:
                reason = "Arrêt : appels répétés sans information nouvelle."
                break
            tool_rounds += 1
            if self.max_tool_rounds is not None and tool_rounds == self.max_tool_rounds:
                # Budget d'outils épuisé : plus aucun outil n'est proposé au prochain appel.
                trace.tracer(self.name, "INFO", f"Budget d'outils atteint ({tool_rounds} tours) : réponse finale exigée.",
                             code="tool_budget")
                messages.append({"role": "user", "content":
                    "Tool budget reached: do not call any more tools. Return the final answer now, "
                    "using only the observations above."})

        # Le bilan Python du Supervisor est déjà validé : aucune réécriture LLM.
        # Un spécialiste sans bilan conserve son dernier tour de restitution.
        self.last_status = "partial"
        self.last_reason = reason
        if summary:
            return summary(reason)
        snapshot = json.dumps({"status": "partial", "reason": reason,
                               "observations": observations}, ensure_ascii=False)
        final_messages = messages + [{"role": "user", "content":
            "Restituez les résultats obtenus. Aucun nouvel outil. Si incomplet, dites-le explicitement."}]
        if not allow_final or (compact_output and corrections):
            return snapshot
        try:
            count_llm_call()
            final = chat(final_messages, tools=None, agent=self.name)
            if final.tool_calls or not final.content:
                raise ValueError("Finalisation absente.")
            if validate:
                validate(final.content)
            if completed and not summary and not completed():
                # L'état Python fait foi : pas de faux succès en texte libre.
                return snapshot
            self.last_status = "success"
            return final.content
        except (ErreurLLM, ValueError, TypeError, KeyError) as error:
            self.last_reason = str(error)
            self.last_error_code = ("interrupted_output" if isinstance(error, SortieInterrompue)
                                    else "llm_error" if isinstance(error, ErreurLLM) else "invalid_output")
            return snapshot

    def unexpected_arguments(self, nom_outil: str, arguments: dict[str, Any]) -> list[str]:
        """Renvoie les arguments hors schéma, hors compatibilité déclarée par la fonction (legacy_arguments).

        Args:
            nom_outil: Nom de l'outil appelé.
            arguments: Arguments fournis par le modèle.

        Returns:
            Noms des arguments non autorisés, triés ; liste vide si l'outil est inconnu.
        """
        schema = next((item for item in self.schemas if item["function"]["name"] == nom_outil), None)
        function = self.fonctions.get(nom_outil)
        if schema is None or function is None:
            return []
        allowed = set(schema["function"].get("parameters", {}).get("properties", {}))
        legacy = getattr(function, "legacy_arguments", ())
        allowed |= set(legacy) if isinstance(legacy, (tuple, list, set, frozenset)) else set()
        return sorted(key for key in arguments if key not in allowed)

    def prepare_tool_batch(self, appels: list[Any]) -> None:
        """Sert de point d'extension avant un lot d'outils ; les agents ordinaires n'annoncent aucune tâche.

        Args:
            appels: Appels d'outils (tool_calls) du message du modèle.
        """

    def execute_tool(self, appel: Any) -> str:
        """Exécute l'outil demandé par le modèle et renvoie le résultat sous forme de texte.

        Les erreurs (outil inconnu, arguments non autorisés, exception) sont renvoyées au modèle
        sous forme d'objet JSON avec un code, au lieu d'interrompre l'agent.

        Args:
            appel: Appel d'outil (tool_call) renvoyé par le modèle.

        Returns:
            Résultat de l'outil, sérialisé en JSON compact s'il n'est pas déjà du texte.
        """
        nom_outil = appel.function.name
        arguments = lire_arguments(appel)
        trace.action(self.name, f"{nom_outil} : {arguments}")

        unexpected = self.unexpected_arguments(nom_outil, arguments)
        if arguments.get("code") == "invalid_arguments":
            resultat = arguments
        elif nom_outil not in self.fonctions:
            resultat = {"error": f"Outil inconnu : {nom_outil}", "code": "unknown_tool"}
        elif unexpected:
            # Le schéma fait foi : aucun paramètre caché (par exemple task) ne peut détourner un outil.
            resultat = {"error": f"Paramètres non autorisés pour {nom_outil} : {', '.join(unexpected)}",
                        "code": "invalid_arguments"}
        else:
            try:
                resultat = self.fonctions[nom_outil](**arguments)
            except Exception as erreur:  # on renvoie l'erreur au modèle au lieu de planter
                resultat = {"error": f"Erreur pendant l'exécution de {nom_outil} : {description_erreur(erreur)}",
                            "code": "tool_execution_error"}

        if not isinstance(resultat, str):
            resultat = json.dumps(resultat, ensure_ascii=False, separators=(",", ":"))
        trace.observation(self.name, resultat)
        return resultat

    def as_tool(self, nom_outil: str, description: str, *, handler: Callable[..., Any] | None = None,
                properties: dict[str, Any] | None = None, required: list[str] | None = None,
                legacy_arguments: tuple[str, ...] = ()) -> tuple[Callable[..., Any], dict[str, Any]]:
        """Transforme cet agent en outil utilisable par un autre agent (pattern Supervisor).

        Args:
            nom_outil: Nom de l'outil exposé au modèle.
            description: Description de l'outil pour le modèle.
            handler: Fonction appelée avec (agent, demande, **arguments) ; sinon l'agent traite la demande.
            properties: Propriétés du schéma ; un seul paramètre « demande » si None.
            required: Paramètres obligatoires ; tous si None.
            legacy_arguments: Anciens noms encore acceptés en plus du schéma (traces rejouées).

        Returns:
            Couple (fonction, schéma), comme les autres outils.
        """
        def delegate(demande: str | None = None, *, instruction: str | None = None, **kwargs: Any) -> Any:
            """Délègue la demande à l'agent ; instruction remplace demande, sauf contradiction."""
            if instruction is not None:
                if demande is not None and instruction != demande:
                    raise ValueError("Instructions de délégation contradictoires.")
                demande = instruction
            return handler(self, demande, **kwargs) if handler else self.run(demande)

        delegate.is_delegation = True
        delegate.legacy_arguments = ("demande", *legacy_arguments)

        schema = tool_schema(nom_outil, description, properties or {
            "demande": {"type": "string",
                        "description": "La demande complète et précise à transmettre à cet agent."},
        }, requis=required)
        return delegate, schema
