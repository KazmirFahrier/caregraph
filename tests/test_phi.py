from caregraph.phi import PHIRedactor
from caregraph.phi.redactor import PHILeakError

import pytest


def test_redacts_common_identifiers() -> None:
    r = PHIRedactor()
    report = r.redact("SSN 123-45-6789, call 555-123-4567 or jane@x.com, MRN: 0099887")
    assert "[SSN]" in report.text
    assert "[PHONE]" in report.text
    assert "[EMAIL]" in report.text
    assert "[MRN]" in report.text
    assert report.found_phi


def test_clean_text_reports_no_phi() -> None:
    r = PHIRedactor()
    assert not r.redact("Blood pressure target is below 130/80 mmHg.").found_phi


def test_assert_clean_blocks_leakage() -> None:
    r = PHIRedactor()
    with pytest.raises(PHILeakError):
        r.assert_clean("contact 555-123-4567")


# --- Regression tests for AUDIT.md H2 (both directions) ---

def test_iso_dates_are_redacted() -> None:
    # FHIR effectiveDateTime format — a HIPAA Safe Harbor identifier that the old
    # slash-only DATE rule missed entirely.
    r = PHIRedactor()
    assert "[DATE]" in r.redact("Observed on 2026-06-01").text
    assert "[DATE]" in r.redact("At 2026-06-01T09:30:00 in clinic").text


def test_bare_five_digit_clinical_values_are_not_over_redacted() -> None:
    # Specimen ids, dosages, and lab values must survive — the old ZIP rule mangled
    # every \d{5} into [ZIP], corrupting the answer.
    r = PHIRedactor()
    out = r.redact("Specimen 45213 shows glucose 12000 units").text
    assert "45213" in out and "12000" in out
    assert "[ZIP]" not in out
    assert not r.redact("Specimen 45213").found_phi


def test_zip_still_caught_with_context() -> None:
    r = PHIRedactor()
    assert "[ZIP]" in r.redact("Patient lives in MA 02139").text
    assert "[ZIP]" in r.redact("postal code 02139-1234").text


def test_non_state_abbreviations_are_not_over_redacted() -> None:
    # AUDIT3 A3-L2: only real USPS state codes gate a ZIP; medical abbreviations
    # followed by 5-digit values must survive.
    r = PHIRedactor()
    assert "50000" in r.redact("IV 50000 units heparin").text
    assert "40000" in r.redact("PO 40000 daily").text
    assert "[ZIP]" not in r.redact("IV 50000 units").text


@pytest.mark.parametrize("text", [
    "MRN: 0099887", "MRN is 0099887", "medical record 0099887", "Medical record number: 0099887"])
def test_record_numbers_are_redacted(text: str) -> None:
    assert PHIRedactor().redact(text).text == "[MRN]"


@pytest.mark.parametrize("text, expected", [
    ("At 2026-06-01T09:30:00Z", "At [DATE]"),
    ("At 2026-06-01T09:30:00.000+05:30 in clinic", "At [DATE] in clinic"),
    ("Since 2026-06", "Since [DATE]"),
    ("Seen June 1, 2026", "Seen [DATE]"),
    ("Seen 1st Jun 2026", "Seen [DATE]"),
    ("Seen in June 2026", "Seen in [DATE]"),
    ("The 5th of June 2026", "The [DATE]"),
    ("Seen June 1, feels well", "Seen [DATE], feels well"),
    ("Seen on 1 June", "Seen on [DATE]"),
    ("Seen 1-Jun-2026", "Seen [DATE]"),
    ("Seen 2026/06/01", "Seen [DATE]"),
    ("Seen 06.01.2026", "Seen [DATE]"),
    ("Seen in may 2026", "Seen in [DATE]"),
])
def test_dates_are_removed_whole(text: str, expected: str) -> None:
    assert PHIRedactor().redact(text).text == expected


@pytest.mark.parametrize("text", [
    "The 2023 guideline", "eGFR of 45 to 59 mL/min", "LOINC 8480-6", "range 2000-20",
    "CKD stage 3 may progress", "The dose may 2000 mg exceed"])
def test_years_and_ranges_are_kept(text: str) -> None:
    assert PHIRedactor().redact(text).text == text
