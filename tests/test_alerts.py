"""Clinical alert detection: whole-word, negation-aware."""

import pytest

from app.alert_detector import detect_alerts


@pytest.mark.parametrize("text, level, category", [
    ("Allergie : pénicilline (urticaire).", "CRITIQUE", "ALLERGIE"),
    ("Interaction warfarine-aspirine : risque hémorragique.", "CRITIQUE", "INTERACTION"),
    ("Transfert en réanimation immédiat.", "URGENCE", "URGENCE"),
])
def test_affirmed_findings_raise_alerts(text, level, category):
    result = detect_alerts(text)
    assert result.level == level and category in result.categories


@pytest.mark.parametrize("text", [
    "Aucune allergie connue.",
    "Pas d'allergie à la pénicilline.",
    "Pas d'interaction médicamenteuse retrouvée.",
    "No known drug interaction.",
    "Patient sans allergie.",
    # "ni" keeps the negation active in the following coordinated item
    "Aucune allergie aux AINS ni à la pénicilline",
    # English allergy negations (must stay silent once English keywords exist)
    "No known allergy.",
    "No allergies.",
    "Patient denies any allergy.",
])
def test_negated_findings_do_not_alert(text):
    result = detect_alerts(text)
    assert not result.has_alert and result.level == "AUCUNE"


@pytest.mark.parametrize("text", [
    # English allergy after a negated earlier clause
    "No fever, but allergic to penicillin.",
    # Direct English allergy phrasing
    "The patient is allergic to penicillin.",
    "Known allergy to iodine.",
])
def test_english_allergy_findings_raise_alerts(text):
    result = detect_alerts(text)
    assert result.has_alert and result.level == "CRITIQUE" and "ALLERGIE" in result.categories


@pytest.mark.parametrize("text, level, category", [
    # Comma + contrast word: negation applies only to fever, not to allergy
    ("Pas de fièvre, mais allergie à la pénicilline.", "CRITIQUE", "ALLERGIE"),
    # Comma alone separates clauses
    ("Pas de fièvre, allergie à la pénicilline.", "CRITIQUE", "ALLERGIE"),
    # English contrast conjunction with an existing English keyword
    ("No fever, but drug interaction with warfarin.", "CRITIQUE", "INTERACTION"),
    # Semicolon separates clauses
    ("Aucun antécédent cardiaque ; allergie à la pénicilline.", "CRITIQUE", "ALLERGIE"),
    # Contrast word without comma still ends the negation scope
    ("Pas de fièvre mais allergie à la pénicilline.", "CRITIQUE", "ALLERGIE"),
    # Colon ends the negation scope
    ("Pas de fièvre : allergie à la pénicilline.", "CRITIQUE", "ALLERGIE"),
])
def test_negation_stops_at_clause_boundary(text, level, category):
    result = detect_alerts(text)
    assert result.has_alert and result.level == level and category in result.categories


def test_high_risk_drug_and_its_negation():
    assert "warfarine" in detect_alerts("Traitement : warfarine 5 mg.").high_risk_drugs_found
    assert detect_alerts("Pas de warfarine.").high_risk_drugs_found == []


def test_short_words_match_whole_words_only():
    # "inr" must not fire inside an unrelated word
    assert "SURVEILLANCE" not in detect_alerts("Voir le compte rendu de Inrid.").categories
