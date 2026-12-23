import math

import pytest

from caregraph.data import load_bundle, synthetic_patient
from caregraph.tools import ToolServer, register_clinical_tools


def _server() -> ToolServer:
    server = ToolServer()
    patient = load_bundle(synthetic_patient())
    register_clinical_tools(server, {patient.patient_id: patient})
    return server


def test_lists_tools_in_mcp_shape() -> None:
    tools = _server().list_tools()
    names = {t["name"] for t in tools}
    assert names == {"fhir_lookup", "problem_list", "icd10_lookup", "calc_egfr", "calc_chadsvasc"}
    assert all("inputSchema" in t for t in tools)


def test_icd10_resolves_display_variants() -> None:
    # Regression for AUDIT2 A2-M1: "Essential hypertension" must resolve, not fail.
    s = _server()
    assert s.call_tool("icd10_lookup", {"term": "Essential hypertension"}).data["icd10"] == "I10"
    assert s.call_tool("icd10_lookup", {"term": "Atrial fibrillation"}).data["icd10"] == "I48.91"
    assert not s.call_tool("icd10_lookup", {"term": "broken leg"}).ok  # honest miss


def test_problem_list_reads_codes_from_record() -> None:
    res = _server().call_tool("problem_list", {"patient_id": "synthetic-0001"})
    assert res.ok
    assert res.data["Essential hypertension"] == "I10"


def test_fhir_lookup_returns_latest_observation() -> None:
    res = _server().call_tool("fhir_lookup", {"patient_id": "synthetic-0001", "loinc": "33914-3"})
    assert res.ok
    assert res.data["value"] == 38.0


def test_unknown_tool_is_typed_error_not_exception() -> None:
    res = _server().call_tool("does_not_exist", {})
    assert not res.ok and "unknown tool" in (res.error or "")


def test_egfr_ckd_epi_2021_matches_reference() -> None:
    # Female, age 55, Scr 1.0 -> ~66.5 mL/min/1.73m2 by CKD-EPI 2021.
    res = _server().call_tool("calc_egfr", {"creatinine_mg_dl": 1.0, "age": 55, "sex": "female"})
    assert res.ok
    assert math.isclose(res.data["egfr"], 66.5, abs_tol=1.5)


def test_chadsvasc_score() -> None:
    # HTN(1) + age 69 (1) + female (1) = 3, recommended because she has AF.
    res = _server().call_tool("calc_chadsvasc", {
        "chf": False, "hypertension": True, "age": 69, "diabetes": False,
        "stroke_history": False, "vascular_disease": False, "female": True,
        "atrial_fibrillation": True})
    assert res.data["chadsvasc"] == 3
    assert res.data["anticoagulation"] == "recommended"


@pytest.mark.parametrize("term", ["no heart failure", "pulmonary hypertension",
                                  "family history of diabetes", "diabetes insipidus"])
def test_icd10_does_not_code_part_of_a_term(term: str) -> None:
    assert not _server().call_tool("icd10_lookup", {"term": term}).ok


def test_icd10_tells_diabetes_types_apart() -> None:
    s = _server()
    assert s.call_tool("icd10_lookup", {"term": "Type 1 diabetes"}).data["icd10"] == "E10.9"
    assert s.call_tool("icd10_lookup", {"term": "Type 2 diabetes"}).data["icd10"] == "E11.9"


@pytest.mark.parametrize("arguments, problem", [
    ({"creatinine_mg_dl": 1.0, "age": 55}, "sex is missing"),
    ({"creatinine_mg_dl": 1.0, "age": None, "sex": "female"}, "age is missing"),
    ({"creatinine_mg_dl": "1.0", "age": 55, "sex": "female"}, "creatinine_mg_dl must be"),
    ({"creatinine_mg_dl": True, "age": 55, "sex": "female"}, "creatinine_mg_dl must be"),
    ({"creatinine_mg_dl": 1.0, "age": 55, "sex": "female", "race": "x"}, "race is not an input"),
    ({"creatinine_mg_dl": 1.0, "age": 55, "sex": "unknown"}, "recorded sex"),
    ({"creatinine_mg_dl": 0, "age": 55, "sex": "female"}, "creatinine above 0"),
])
def test_bad_arguments_are_named(arguments: dict, problem: str) -> None:
    res = _server().call_tool("calc_egfr", arguments)
    assert not res.ok
    assert problem in (res.error or "")


@pytest.mark.parametrize("scr, age, sex, expected", [
    (1.0, 55, "female", 66.5), (0.6, 40, "female", 116.3), (1.4, 69, "female", 40.7),
    (1.0, 55, "male", 88.9), (2.5, 70, "male", 27.0)])
def test_egfr_reference_values(scr: float, age: int, sex: str, expected: float) -> None:
    res = _server().call_tool("calc_egfr", {"creatinine_mg_dl": scr, "age": age, "sex": sex})
    assert math.isclose(res.data["egfr"], expected, abs_tol=0.1)


@pytest.mark.parametrize("age, female, expected", [
    (64, False, "not indicated"), (65, False, "consider"), (75, False, "recommended"),
    (64, True, "not indicated"), (65, True, "consider"), (75, True, "recommended")])
def test_anticoagulation_threshold_depends_on_sex(age: int, female: bool, expected: str) -> None:
    res = _server().call_tool("calc_chadsvasc", {
        "chf": False, "hypertension": False, "age": age, "diabetes": False,
        "stroke_history": False, "vascular_disease": False, "female": female,
        "atrial_fibrillation": True})
    assert res.data["anticoagulation"].startswith(expected)
