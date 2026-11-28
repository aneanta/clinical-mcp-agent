import sys
import unittest
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from backend.lupus.knowledge_base import EULAR_ACR_2019
from backend.lupus.numeric_evaluator import NumericMeasurement
from backend.lupus.requirement_evaluator import EvaluationStatus
from backend.lupus.fhir_evidence_adapter import (
    LOINC_REQUIREMENT_MAP,
    evaluate_lab_observation,
    process_lab_history_response,
)


BACKEND_DIR = Path(__file__).resolve().parent
PATIENT_ID = "synthetic-001"
AS_OF = "2025-03-10"
LOINC_SYSTEM = "http://loinc.org"
UCUM_SYSTEM = "http://unitsofmeasure.org"


def requirement_for(requirement_id):
    return next(
        criterion.evidence_requirement
        for criterion in EULAR_ACR_2019.weighted_criteria
        if criterion.evidence_requirement.requirement_id == requirement_id
    )


def make_observation(
    observation_id="observation-1",
    code="6690-2",
    code_system=LOINC_SYSTEM,
    value=3.2,
    unit="10*3/uL",
    unit_code="10*3/uL",
    unit_system=UCUM_SYSTEM,
    **updates,
):
    observation = {
        "observation_id": observation_id,
        "full_url": (
            f"https://example.org/fhir/Observation/{observation_id}"
            if observation_id
            else None
        ),
        "code": code,
        "code_system": code_system,
        "display": "display is not used to map requirements",
        "value": value,
        "unit": unit,
        "unit_code": unit_code,
        "unit_system": unit_system,
        "effective_date": "2024-04-12",
        "issued": "2024-04-12T12:00:00Z",
        "status": "final",
        "subject_reference": (
            "https://example.org/fhir/Patient/synthetic-001"
        ),
        "encounter_reference": (
            "https://example.org/fhir/Encounter/encounter-20240412"
        ),
        "comparator": None,
        "value_quantity_metadata": {},
    }
    observation.update(updates)
    return observation


def make_response(observations, patient_id=PATIENT_ID, as_of=AS_OF):
    return {
        "patient_id": patient_id,
        "as_of": as_of,
        "observations": observations,
        "warning": "MCP warning",
        "limitations": [],
    }


class TestFHIRLabEvidenceAdapter(unittest.TestCase):

    def test_explicit_loinc_mapping_is_immutable_and_uses_knowledge_objects(self):
        self.assertEqual(
            LOINC_REQUIREMENT_MAP,
            {
                (LOINC_SYSTEM, "6690-2"):
                    "leukopenia_wbc_count_requirement",
                (LOINC_SYSTEM, "777-3"):
                    "thrombocytopenia_platelet_count_requirement",
            },
        )
        with self.assertRaises(TypeError):
            LOINC_REQUIREMENT_MAP[(LOINC_SYSTEM, "6690-2")] = "other"

        for loinc_code, requirement_id in (
            ("6690-2", "leukopenia_wbc_count_requirement"),
            ("777-3", "thrombocytopenia_platelet_count_requirement"),
        ):
            adapted, _ = evaluate_lab_observation(
                PATIENT_ID,
                make_observation(code=loinc_code),
            )
            self.assertEqual(adapted.requirement_id, requirement_id)
            self.assertEqual(
                adapted.evaluation.requirement_id,
                requirement_for(requirement_id).requirement_id,
            )

    def test_rejects_wrong_system_and_unsupported_codes_without_text_matching(self):
        wrong_system, _ = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(
                code_system="http://snomed.info/sct",
                display="Leukocytes",
            ),
        )
        unsupported_code, _ = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(
                code="99999-9",
                display="Leukocytes",
            ),
        )

        self.assertEqual(wrong_system.outcome, "unsupported")
        self.assertIsNone(wrong_system.evaluation)
        self.assertEqual(unsupported_code.outcome, "unsupported")
        self.assertIsNone(unsupported_code.evaluation)

    def test_adapts_ucum_unit_without_changing_original_value(self):
        adapted, evidence = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(),
        )

        self.assertIsInstance(adapted.measurement, NumericMeasurement)
        self.assertEqual(adapted.value, 3.2)
        self.assertEqual(adapted.unit, "10*3/uL")
        self.assertEqual(adapted.unit_code, "10*3/uL")
        self.assertEqual(adapted.unit_system, UCUM_SYSTEM)
        self.assertEqual(adapted.evaluator_unit, "10^3/uL")
        self.assertEqual(adapted.measurement.value, 3.2)
        self.assertEqual(adapted.measurement.unit, "10^3/uL")
        self.assertEqual(
            adapted.evaluation.status,
            EvaluationStatus.SATISFIED,
        )
        self.assertIsNotNone(evidence)

    def test_unknown_or_missing_unit_metadata_is_indeterminate(self):
        cases = (
            make_observation(unit_code="cells/uL"),
            make_observation(unit_system="http://example.org/units"),
            make_observation(unit_code=None),
            make_observation(unit_system=None),
        )
        for observation in cases:
            with self.subTest(observation=observation):
                adapted, _ = evaluate_lab_observation(
                    PATIENT_ID,
                    observation,
                )
                self.assertEqual(adapted.outcome, "indeterminate")
                self.assertEqual(
                    adapted.evaluation.status,
                    EvaluationStatus.INDETERMINATE,
                )
                self.assertIsNone(adapted.evaluator_unit)

    def test_comparator_is_never_evaluated_as_an_exact_value(self):
        observation = make_observation(comparator="<")
        adapted, evidence = evaluate_lab_observation(
            PATIENT_ID,
            observation,
        )

        self.assertEqual(adapted.comparator, "<")
        self.assertIsNone(adapted.measurement)
        self.assertEqual(
            adapted.evaluation.status,
            EvaluationStatus.INDETERMINATE,
        )
        self.assertEqual(
            adapted.evaluation.evidence_refs,
            (adapted.evidence_id,),
        )
        self.assertIn("< 3.2", evidence["text"])
        self.assertEqual(evidence["metadata"]["comparator"], "<")

    def test_comparator_in_quantity_metadata_is_also_preserved(self):
        adapted, _ = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(
                value_quantity_metadata={"comparator": ">"},
            ),
        )
        self.assertEqual(adapted.comparator, ">")
        self.assertEqual(
            adapted.evaluation.status,
            EvaluationStatus.INDETERMINATE,
        )

    def test_missing_and_invalid_values_remain_non_definitive(self):
        missing, _ = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(value=None),
        )
        invalid, _ = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(value="not-a-number"),
        )

        self.assertEqual(missing.evaluation.status, EvaluationStatus.UNKNOWN)
        self.assertEqual(missing.outcome, "indeterminate")
        self.assertEqual(
            invalid.evaluation.status,
            EvaluationStatus.INDETERMINATE,
        )
        self.assertEqual(invalid.outcome, "indeterminate")

    def test_missing_stable_identity_cannot_produce_a_definitive_result(self):
        adapted, evidence = evaluate_lab_observation(
            PATIENT_ID,
            make_observation(observation_id=None),
        )

        self.assertIsNone(adapted.evidence_id)
        self.assertIsNone(evidence)
        self.assertEqual(adapted.evaluation.evidence_refs, ())
        self.assertEqual(
            adapted.evaluation.status,
            EvaluationStatus.INDETERMINATE,
        )

    def test_stable_reference_and_local_evidence_preserve_provenance(self):
        observation = make_observation(
            "wbc-on-20240412",
            value_quantity_metadata={"precision": 1},
        )
        adapted, evidence = evaluate_lab_observation(
            PATIENT_ID,
            observation,
        )
        expected_reference = (
            "mcp:get_lab_history:synthetic-001:wbc-on-20240412"
        )

        self.assertEqual(adapted.evidence_id, expected_reference)
        self.assertEqual(
            adapted.evaluation.evidence_refs,
            (expected_reference,),
        )
        self.assertEqual(evidence["source_type"], "mcp_fact")
        self.assertEqual(evidence["source_name"], "get_lab_history")
        self.assertEqual(evidence["value"], 3.2)
        self.assertEqual(
            evidence["metadata"]["value_quantity_metadata"],
            {"precision": 1},
        )
        for key in (
            "observation_id",
            "full_url",
            "code",
            "code_system",
            "value",
            "unit",
            "unit_code",
            "unit_system",
            "effective_date",
            "issued",
            "status",
            "subject_reference",
            "encounter_reference",
        ):
            self.assertEqual(
                getattr(adapted, key),
                observation.get(key),
            )
        self.assertEqual(adapted.patient_id, PATIENT_ID)

    def test_response_rejects_patient_and_as_of_mismatches(self):
        with self.assertRaisesRegex(ValueError, "paciente"):
            process_lab_history_response(
                make_response([], patient_id="synthetic-other"),
                PATIENT_ID,
                AS_OF,
            )
        with self.assertRaisesRegex(ValueError, "as_of"):
            process_lab_history_response(
                make_response([], as_of="2024-01-15"),
                PATIENT_ID,
                AS_OF,
            )

    def test_duplicate_observation_ids_are_rejected(self):
        response = make_response(
            [
                make_observation("duplicate"),
                make_observation("duplicate", code="777-3"),
            ]
        )
        with self.assertRaisesRegex(ValueError, "duplicados"):
            process_lab_history_response(response, PATIENT_ID, AS_OF)

    def test_empty_response_is_successful_but_not_a_negative_conclusion(self):
        processed = process_lab_history_response(
            make_response([]),
            PATIENT_ID,
            AS_OF,
        )

        self.assertEqual(
            processed["recovery_status"],
            "success_without_observations",
        )
        self.assertEqual(processed["observations"], [])
        self.assertEqual(processed["evidence_registry"], {})
        self.assertIn("no implica ausencia", processed["message"])
        self.assertEqual(processed["warning"], "MCP warning")

    def test_recovery_error_is_not_converted_to_a_negative_result(self):
        response = make_response([])
        response["error"] = {
            "code": "source_unavailable",
            "message": "source unavailable",
        }
        processed = process_lab_history_response(
            response,
            PATIENT_ID,
            AS_OF,
        )

        self.assertEqual(processed["recovery_status"], "error")
        self.assertEqual(processed["error"]["code"], "source_unavailable")
        self.assertEqual(processed["observations"], [])
        self.assertNotIn("ausencia", processed["message"])

    def test_response_separates_unsupported_and_indeterminate_observations(self):
        processed = process_lab_history_response(
            make_response(
                [
                    make_observation("supported"),
                    make_observation("unknown-code", code="88888-8"),
                    make_observation(
                        "unknown-unit",
                        unit_system=None,
                    ),
                ]
            ),
            PATIENT_ID,
            AS_OF,
        )

        self.assertEqual(
            processed["recovery_status"],
            "success_with_observations",
        )
        self.assertEqual(len(processed["observations"]), 3)
        self.assertEqual(
            [item.observation_id for item in processed["unsupported_observations"]],
            ["unknown-code"],
        )
        self.assertEqual(
            [item.observation_id for item in processed["indeterminate_observations"]],
            ["unknown-unit"],
        )
        for item in processed["observations"]:
            if item.evaluation is not None:
                for evidence_ref in item.evaluation.evidence_refs:
                    self.assertIn(
                        evidence_ref,
                        processed["evidence_registry"],
                    )


class TestFHIRLabEvidenceAdapterMCPIntegration(
    unittest.IsolatedAsyncioTestCase
):

    async def test_real_mcp_history_is_adapted_individually(self):
        transport = StdioTransport(
            command=sys.executable,
            args=["mcp_server.py"],
            cwd=str(BACKEND_DIR),
        )
        async with Client(transport, timeout=20) as client:
            result = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": PATIENT_ID,
                    "loinc_codes": ["6690-2", "777-3"],
                    "as_of": AS_OF,
                },
            )

        self.assertFalse(result.is_error)
        processed = process_lab_history_response(
            result.data,
            PATIENT_ID,
            AS_OF,
        )
        self.assertEqual(
            processed["recovery_status"],
            "success_with_observations",
        )
        self.assertEqual(len(processed["observations"]), 6)
        self.assertEqual(len(processed["evidence_registry"]), 6)

        expected_statuses = {
            "observation-20240412-leukocytes": EvaluationStatus.SATISFIED,
            "observation-20240412-platelets": EvaluationStatus.NOT_SATISFIED,
            "observation-20250120-leukocytes": EvaluationStatus.NOT_SATISFIED,
            "observation-20250120-platelets": EvaluationStatus.SATISFIED,
            "observation-20250217-leukocytes": EvaluationStatus.NOT_SATISFIED,
            "observation-20250217-platelets": EvaluationStatus.NOT_SATISFIED,
        }
        actual_statuses = {
            item.observation_id: item.evaluation.status
            for item in processed["observations"]
        }
        self.assertEqual(actual_statuses, expected_statuses)
        self.assertEqual(
            len(
                {
                    item.evidence_id
                    for item in processed["observations"]
                }
            ),
            6,
        )
        for item in processed["observations"]:
            self.assertEqual(
                item.evaluation.evidence_refs,
                (item.evidence_id,),
            )
            self.assertIn(
                item.evidence_id,
                processed["evidence_registry"],
            )

    async def test_historical_cuts_do_not_create_evidence_for_future_results(self):
        transport = StdioTransport(
            command=sys.executable,
            args=["mcp_server.py"],
            cwd=str(BACKEND_DIR),
        )
        async with Client(transport, timeout=20) as client:
            for as_of, expected_count in (
                ("2024-01-15", 0),
                ("2024-09-18", 2),
                ("2025-01-20", 4),
            ):
                with self.subTest(as_of=as_of):
                    result = await client.call_tool(
                        "get_lab_history",
                        {
                            "patient_id": PATIENT_ID,
                            "loinc_codes": ["6690-2", "777-3"],
                            "as_of": as_of,
                        },
                    )
                    self.assertFalse(result.is_error)
                    processed = process_lab_history_response(
                        result.data,
                        PATIENT_ID,
                        as_of,
                    )
                    self.assertEqual(
                        len(processed["observations"]),
                        expected_count,
                    )
                    self.assertEqual(
                        len(processed["evidence_registry"]),
                        expected_count,
                    )
                    returned_ids = {
                        item.observation_id
                        for item in processed["observations"]
                    }
                    self.assertFalse(
                        any(
                            observation_id.startswith(
                                ("observation-20250120", "observation-20250217")
                            )
                            for observation_id in returned_ids
                        )
                        if as_of != "2025-01-20"
                        else any(
                            observation_id.startswith("observation-20250217")
                            for observation_id in returned_ids
                        )
                    )


if __name__ == "__main__":
    unittest.main()
