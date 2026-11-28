import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from backend import fhir_repository, mcp_server
from backend.mcp_server import _safe_history_response


BACKEND_DIR = Path(__file__).resolve().parent
PATIENT_REFERENCE = (
    "https://example.org/fhir/Patient/synthetic-001"
)


def create_client():
    transport = StdioTransport(
        command=sys.executable,
        args=["mcp_server.py"],
        cwd=str(BACKEND_DIR),
    )
    return Client(transport, timeout=20)


class TestMCPHistoryResponseFiltering(unittest.TestCase):

    def test_as_of_response_drops_exclusion_metadata(self):
        response = _safe_history_response(
            {
                "patient_id": "synthetic-001",
                "as_of": "2024-01-15",
                "observations": [],
                "excluded_observations": [
                    {
                        "observation_id": "future-observation-secret",
                        "full_url": (
                            "https://example.org/fhir/"
                            "Observation/future-observation-secret"
                        ),
                        "reason": "after_as_of",
                        "details": ["issued"],
                    }
                ],
                "recovery_issues": [
                    {
                        "observation_id": "future-observation-secret",
                        "reason": "subject_reference_unresolved",
                    }
                ],
                "limitations": [
                    {
                        "observation_id": "future-observation-secret",
                        "reason": "clinical_time_unavailable_or_unsupported",
                    }
                ],
            }
        )
        serialized = json.dumps(response)

        self.assertNotIn("excluded_observations", response)
        self.assertNotIn("recovery_issues", response)
        self.assertNotIn("limitations", response)
        self.assertNotIn("future-observation-secret", serialized)
        self.assertNotIn("Observation/", serialized)
        self.assertIn("warning", response)

    def test_no_as_of_preserves_safe_limits_without_other_patient_or_paths(self):
        response = _safe_history_response(
            {
                "patient_id": "synthetic-001",
                "as_of": None,
                "observations": [],
                "excluded_observations": [
                    {
                        "observation_id": "target-unsupported",
                        "full_url": (
                            "https://example.org/fhir/Observation/"
                            "target-unsupported"
                        ),
                        "reason": "unsupported_status",
                    },
                    {
                        "observation_id": "other-patient-secret",
                        "full_url": "C:\\private\\patient.json",
                        "reason": "subject_patient_mismatch",
                    },
                ],
                "recovery_issues": [
                    {
                        "observation_id": "other-patient-secret",
                        "full_url": "C:\\private\\patient.json",
                        "reason": "subject_reference_unresolved",
                    }
                ],
                "limitations": [
                    {
                        "observation_id": "target-without-date",
                        "full_url": "C:\\private\\patient.json",
                        "reason": "clinical_time_unavailable_or_unsupported",
                    }
                ],
            }
        )
        serialized = json.dumps(response)

        self.assertEqual(
            response["excluded_observations"],
            [
                {
                    "observation_id": "target-unsupported",
                    "reason": "unsupported_status",
                }
            ],
        )
        self.assertEqual(
            response["limitations"],
            [
                {
                    "observation_id": "target-without-date",
                    "reason": "clinical_time_unavailable_or_unsupported",
                }
            ],
        )
        self.assertNotIn("other-patient-secret", serialized)
        self.assertNotIn("C:\\private", serialized)

    def test_errors_are_sanitized_without_paths(self):
        response = _safe_history_response(
            {
                "patient_id": "synthetic-001",
                "as_of": None,
                "observations": [],
                "error": {
                    "code": "bundle_recovery_error",
                    "message": "failed at C:\\private\\fixture.json",
                },
            }
        )

        self.assertEqual(
            response["error"],
            {
                "code": "bundle_recovery_error",
                "message": "No se pudo leer o recuperar el Bundle solicitado.",
            },
        )
        self.assertNotIn("C:\\private", json.dumps(response))


class TestMCPServerIntegration(unittest.IsolatedAsyncioTestCase):

    async def test_real_stdio_server_discovers_four_tools_and_schema(self):
        async with create_client() as client:
            tools = await client.list_tools()

        by_name = {tool.name: tool for tool in tools}
        self.assertEqual(
            set(by_name),
            {
                "get_patient",
                "get_medications",
                "get_lab_results",
                "get_lab_history",
            },
        )
        schema = by_name["get_lab_history"].input_schema
        properties = schema["properties"]
        self.assertTrue(
            {"patient_id", "loinc_codes", "as_of"}.issubset(properties)
        )
        self.assertNotIn("as_of", schema.get("required", []))

    async def test_real_stdio_history_queries_and_preserves_observations(self):
        async with create_client() as client:
            all_results = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["6690-2", "777-3"],
                },
            )
            leukocytes = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["6690-2"],
                },
            )
            as_of_results = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["6690-2", "777-3"],
                    "as_of": "2024-09-18",
                },
            )

        self.assertFalse(all_results.is_error)
        self.assertFalse(leukocytes.is_error)
        self.assertFalse(as_of_results.is_error)
        all_data = all_results.data
        self.assertEqual(len(all_data["observations"]), 6)
        self.assertEqual(len(leukocytes.data["observations"]), 3)
        self.assertEqual(len(as_of_results.data["observations"]), 2)

        expected = {
            "observation-20240412-leukocytes": (
                "6690-2",
                3.2,
                "2024-04-12",
            ),
            "observation-20240412-platelets": (
                "777-3",
                230,
                "2024-04-12",
            ),
            "observation-20250120-leukocytes": (
                "6690-2",
                4.8,
                "2025-01-20",
            ),
            "observation-20250120-platelets": (
                "777-3",
                85,
                "2025-01-20",
            ),
            "observation-20250217-leukocytes": (
                "6690-2",
                5.6,
                "2025-02-17",
            ),
            "observation-20250217-platelets": (
                "777-3",
                190,
                "2025-02-17",
            ),
        }
        self.assertEqual(
            {
                item["observation_id"]: (
                    item["code"],
                    item["value"],
                    item["effective_date"],
                )
                for item in all_data["observations"]
            },
            expected,
        )
        for item in all_data["observations"]:
            self.assertEqual(item["code_system"], "http://loinc.org")
            self.assertEqual(item["unit"], "10*3/uL")
            self.assertEqual(item["unit_code"], "10*3/uL")
            self.assertEqual(
                item["unit_system"],
                "http://unitsofmeasure.org",
            )
            self.assertEqual(
                item["subject_reference"],
                PATIENT_REFERENCE,
            )
            self.assertTrue(item["encounter_reference"])
        self.assertEqual(all_data["excluded_observations"], [])

    async def test_as_of_response_hides_future_data_and_keeps_constant_warning(self):
        async with create_client() as client:
            early = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["6690-2", "777-3"],
                    "as_of": "2024-01-15",
                },
            )
            later = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["6690-2", "777-3"],
                    "as_of": "2025-03-10",
                },
            )

        self.assertFalse(early.is_error)
        early_data = early.data
        self.assertEqual(early_data["observations"], [])
        self.assertEqual(
            early_data["warning"],
            later.data["warning"],
        )
        for hidden_key in (
            "excluded_observations",
            "recovery_issues",
            "limitations",
        ):
            self.assertNotIn(hidden_key, early_data)

        early_json = json.dumps(early_data)
        hidden_values = (
            "observation-20240412",
            "observation-20250120",
            "observation-20250217",
            "https://example.org/fhir/Observation/",
            "2024-04-12",
            "2025-01-20",
            "2025-02-17",
            "6690-2",
            "777-3",
            "10*3/uL",
            "3.2",
            "230",
            "4.8",
            "85",
            "5.6",
            "190",
        )
        for value in hidden_values:
            with self.subTest(hidden_value=value):
                self.assertNotIn(value, early_json)

    async def test_existing_tools_and_patient_not_found_vs_no_matches(self):
        async with create_client() as client:
            patient = await client.call_tool(
                "get_patient",
                {"patient_id": "synthetic-001"},
            )
            medications = await client.call_tool(
                "get_medications",
                {"patient_id": "synthetic-001"},
            )
            latest = await client.call_tool(
                "get_lab_results",
                {"patient_id": "synthetic-001"},
            )
            missing_patient = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-no-such-patient",
                    "loinc_codes": ["6690-2"],
                },
            )
            no_matches = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["99999-9"],
                },
            )

        self.assertFalse(patient.is_error)
        self.assertEqual(patient.data["name"], "Clara Ejemplo")
        self.assertFalse(medications.is_error)
        self.assertEqual(medications.data["medications"], [])
        self.assertFalse(latest.is_error)
        self.assertEqual(len(latest.data["lab_results"]), 2)
        self.assertEqual(
            missing_patient.data["error"]["code"],
            "patient_not_found",
        )
        self.assertNotIn("error", no_matches.data)
        self.assertEqual(no_matches.data["observations"], [])

    async def test_invalid_parameters_return_controlled_tool_errors(self):
        async with create_client() as client:
            empty_codes = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": [],
                },
                raise_on_error=False,
            )
            invalid_date = await client.call_tool(
                "get_lab_history",
                {
                    "patient_id": "synthetic-001",
                    "loinc_codes": ["6690-2"],
                    "as_of": "2024-02-30",
                },
                raise_on_error=False,
            )

        self.assertTrue(empty_codes.is_error)
        self.assertTrue(invalid_date.is_error)

    async def test_mcp_response_excludes_observations_of_other_patients(self):
        patient_id = "synthetic-mcp-target"
        other_patient_id = "synthetic-mcp-other"
        patient_reference = f"Patient/{patient_id}"
        other_patient_reference = f"Patient/{other_patient_id}"
        coding = {
            "system": "http://loinc.org",
            "code": "6690-2",
        }
        category = {
            "coding": [
                {
                    "system": (
                        "http://terminology.hl7.org/CodeSystem/"
                        "observation-category"
                    ),
                    "code": "laboratory",
                }
            ]
        }
        bundle = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Patient",
                        "id": patient_id,
                    }
                },
                {
                    "resource": {
                        "resourceType": "Patient",
                        "id": other_patient_id,
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "id": "target-observation",
                        "status": "final",
                        "category": [category],
                        "code": {"coding": [coding]},
                        "subject": {"reference": patient_reference},
                        "effectiveDateTime": "2025-01-01",
                        "issued": "2025-01-01T12:00:00Z",
                        "valueQuantity": {"value": 4.0, "unit": "10*3/uL"},
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "id": "other-patient-secret",
                        "status": "final",
                        "category": [category],
                        "code": {"coding": [coding]},
                        "subject": {"reference": other_patient_reference},
                        "effectiveDateTime": "2025-01-01",
                        "issued": "2025-01-01T12:00:00Z",
                        "valueQuantity": {"value": 999.0, "unit": "10*3/uL"},
                    }
                },
            ],
        }

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "isolation.json").write_text(
                json.dumps(bundle),
                encoding="utf-8",
            )
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                async with Client(mcp_server.mcp) as client:
                    result = await client.call_tool(
                        "get_lab_history",
                        {
                            "patient_id": patient_id,
                            "loinc_codes": ["6690-2"],
                        },
                    )

        self.assertFalse(result.is_error)
        self.assertEqual(len(result.data["observations"]), 1)
        self.assertEqual(
            result.data["observations"][0]["observation_id"],
            "target-observation",
        )
        response_json = json.dumps(result.data)
        self.assertNotIn("other-patient-secret", response_json)
        self.assertNotIn(other_patient_id, response_json)
        self.assertNotIn("999", response_json)


if __name__ == "__main__":
    unittest.main()
