"""Permet de calculer les coûts TTC à partir des prix du catalogue, sans inventer de taux fiscal ni de trajet.

Fournit l'arrondi monétaire (money, amount), le coût de la salle, du traiteur et du prestataire,
le contrôle du budget plafond utilisé par la recherche et les lignes financières du bilan (Model).
"""

from decimal import Decimal, ROUND_HALF_UP
from typing import Any


def money(value: float | int | str | Decimal) -> Decimal:
    """Convertit un montant en Decimal arrondi au centime (arrondi commercial).

    Args:
        value: Montant à convertir (nombre, texte numérique ou Decimal).

    Returns:
        Montant arrondi à deux décimales.
    """
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def amount(value: float | int | str | Decimal) -> float:
    """Renvoie le montant arrondi au centime sous forme de nombre flottant.

    Args:
        value: Montant à convertir (nombre, texte numérique ou Decimal).

    Returns:
        Montant arrondi à deux décimales, en float sérialisable en JSON.
    """
    return float(money(value))


def venue_cost(row: dict[str, Any], period: str | None = None) -> dict[str, Any]:
    """Calcule le coût TTC de location d'une salle pour la période demandée.

    Args:
        row: Fiche de la salle dans le catalogue (avec sa clé « prix »).
        period: Période de location (« journee » ou « soiree ») ; journée supposée si None.

    Returns:
        Détail du coût : période, location, montant connu, somme à mobiliser et tarif soirée.
    """
    # Garder la forme des montants pour les lecteurs d'anciens états : frais et caution à zéro.
    prices = row["prix"]
    selected = period or "journee"
    rental = money(prices[f"location_{selected}_ttc"])
    return {"period": selected, "period_assumed": period is None,
            "rental_ttc": amount(rental), "cleaning_ttc": 0,
            "known_ttc": amount(rental), "deposit": 0,
            "cash_required": amount(rental),
            "evening_ttc": amount(prices["location_soiree_ttc"])}


def catering_cost(row: dict[str, Any], offer: dict[str, Any], guests: int | None = None,
                  distance: float | None = None) -> dict[str, Any]:
    """Calcule le coût TTC du repas d'un traiteur pour l'effectif connu.

    Args:
        row: Fiche du traiteur dans le catalogue (conservée pour compatibilité, non utilisée).
        offer: Formule choisie, avec son « prix_par_personne_ttc ».
        guests: Nombre de convives ; le coût du repas reste inconnu si None.
        distance: Ancienne distance de livraison, ignorée (aucun trajet n'est facturé).

    Returns:
        Détail du coût : prix unitaire, effectif, repas, livraison, trajet et montant connu.
    """
    meal = money(Decimal(str(offer["prix_par_personne_ttc"])) * guests) if guests is not None else None
    return {"unit_ttc": amount(offer["prix_par_personne_ttc"]), "guests": guests,
            "meal_ttc": amount(meal) if meal is not None else None,
            "delivery_ttc": 0, "travel_ttc": 0,
            "known_ttc": amount(meal) if meal is not None else None}


def provider_cost(row: dict[str, Any], offer: dict[str, Any], inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Renvoie le prix fictif TTC tout compris du kit d'un prestataire.

    Les anciens paramètres fiscaux n'ajoutent rien au prix.

    Args:
        row: Fiche du prestataire dans le catalogue (non utilisée).
        offer: Kit choisi, avec son « prix_ttc ».
        inputs: Anciennes contraintes fiscales ou logistiques, ignorées.

    Returns:
        Détail du coût : prix du kit et montant connu.
    """
    kit = amount(offer["prix_ttc"])
    return {"kit_ttc": kit, "known_ttc": kit}


def fits_budget(category: str, row: dict[str, Any], offer: dict[str, Any] | None, filters: dict[str, Any]) -> bool:
    """Compare les frais calculables au plafond, sans certifier les frais inconnus.

    Args:
        category: Catégorie du candidat : « venue », « catering » ou « provider ».
        row: Fiche du candidat dans le catalogue.
        offer: Offre évaluée (formule ou kit) ; None pour une salle.
        filters: Filtres de recherche, dont éventuellement « max_budget », « rental_period » et « guests ».

    Returns:
        True sans plafond ou si le coût connu le respecte ; False si le coût est inconnu ou le dépasse.
    """
    if "max_budget" not in filters:
        return True
    if category == "venue":
        price = venue_cost(row, filters.get("rental_period"))["known_ttc"]
    elif category == "catering":
        price = catering_cost(row, offer, filters.get("guests"))["known_ttc"]
    else:
        price = provider_cost(row, offer)["known_ttc"]
    return price is not None and money(price) <= money(filters["max_budget"])


def euros(value: float | int | str | Decimal) -> str:
    """Formate un montant à la française, par exemple « 1 234,50 EUR ».

    Args:
        value: Montant à formater.

    Returns:
        Montant avec séparateur de milliers, virgule décimale et devise.
    """
    return f"{amount(value):,.2f}".replace(",", " ").replace(".", ",") + " EUR"


def financial_lines(costs: dict[str, Any]) -> list[str]:
    """Rédige les lignes financières du bilan à partir des coûts calculés.

    Args:
        costs: Coûts de l'événement (budget, répartition, détails, sous-totaux, manques, avertissement).

    Returns:
        Lignes de texte en français, prêtes à être ajoutées au bilan.
    """
    lines = []
    if costs["budget_total"] is not None:
        lines.append("Budget plafond : " + euros(costs["budget_total"]) + ".")
    if costs["allocations"]:
        labels = {"venue": "salle", "catering": "traiteur", "provider": "prestataire"}
        lines.append("Répartition : " + "; ".join(f"{labels[key]} {euros(value)}" for key, value in costs["allocations"].items()) + ".")
    for category, detail in costs["details"].items():
        if category == "venue":
            period = "soirée" if detail["period"] == "soiree" else "journée"
            lines.append(f"Salle ({period}) : {euros(detail['known_ttc'])} TTC, tout compris.")
            if detail["period_assumed"]:
                lines.append(f"Période à confirmer : le tarif soirée serait de {euros(detail['evening_ttc'])} TTC.")
        elif category == "catering":
            lines.append(f"Traiteur : {euros(detail['unit_ttc'])} TTC par personne.")
            if detail["meal_ttc"] is not None:
                lines.append(f"Repas pour {detail['guests']} personnes : {euros(detail['meal_ttc'])} TTC.")
        else:
            lines.append(f"Kit prestataire : {euros(detail['kit_ttc'])} TTC, tout compris.")
    if costs["details"]:
        has_ttc = any(key.endswith("_ttc") for key in costs["known"])
        incomplete = bool(costs["missing"])
        if has_ttc:
            qualifier = " (partiel)" if incomplete else ""
            lines.append(f"Sous-total des postes TTC connus{qualifier} : {euros(costs['known_ttc_subtotal'])}.")
            lines.append(f"Somme{' partielle' if incomplete else ' connue'} à mobiliser sur ces seuls postes : "
                         f"{euros(costs['known_cash_required'])}.")
        else:
            lines.append("Aucun sous-total TTC calculable sur les postes sélectionnés.")
        if incomplete or not has_ttc:
            lines.append("Coût TTC total : non déterminable avec les informations disponibles.")
        lines.extend(costs["missing"])
        if costs["known_over_budget"]:
            lines.append("Attention : les seuls postes TTC connus dépassent déjà le budget plafond.")
        lines.append(costs["warning"])
    return lines
