import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import fhir_repository


FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "fhir"
    / "patient-001.json"
)
PATIENT_URL_PREFIX = "https://example.org/fhir/Patient/"
OBSERVATION_URL_PREFIX = "https://example.org/fhir/Observation/"
LOINC_SYSTEM = "http://loinc.org"
UCUM_SYSTEM = "http://unitsofmeasure.org"
LAB_CATEGORY_SYSTEM = (
    "http://terminology.hl7.org/CodeSystem/observation-category"
)
_MISSING = object()


def make_patient(patient_id, full_url=None):
    return {
        "fullUrl": full_url or f"{PATIENT_URL_PREFIX}{patient_id}",
        "resource": {
            "resourceType": "Patient",
            "id": patient_id,
            "name": [{"given": ["Test"], "family": "Patient"}],
            "gender": "female",
            "birthDate": "1990-01-01",
        },
    }


def make_observation(
    observation_id,
    patient_reference,
    *,
    code="6690-2",
    code_system=LOINC_SYSTEM,
    status="final",
    category="laboratory",
    effective_date="2024-04-12",
    issued="2024-04-12T12:00:00Z",
    quantity=None,
):
    if quantity is None:
        quantity = {
            "value": 3.2,
            "unit": "10*3/uL",
            "system": UCUM_SYSTEM,
            "code": "10*3/uL",
        }
    observation = {
        "resourceType": "Observation",
        "id": observation_id,
        "status": status,
        "category": [
            {
                "coding": [
                    {
                        "system": LAB_CATEGORY_SYSTEM,
                        "code": category,
                    }
                ]
            }
        ],
        "code": {
            "coding": [
                {
                    "system": code_system,
                    "code": code,
                    "display": f"Display {code}",
                }
            ]
        },
        "subject": {"reference": patient_reference},
    }
    if effective_date is not _MISSING:
        observation["effectiveDateTime"] = effective_date
    if issued is not _MISSING:
        observation["issued"] = issued
    if quantity is not _MISSING:
        observation["valueQuantity"] = quantity
    return {
        "fullUrl": f"{OBSERVATION_URL_PREFIX}{observation_id}",
        "resource": observation,
    }


def make_medication_request(
    request_id,
    patient_reference,
    medication_name,
):
    return {
        "fullUrl": (
            f"https://example.org/fhir/MedicationRequest/{request_id}"
        ),
        "resource": {
            "resourceType": "MedicationRequest",
            "id": request_id,
            "status": "active",
            "intent": "order",
            "subject": {"reference": patient_reference},
            "medicationCodeableConcept": {
                "text": medication_name,
            },
        },
    }


def make_bundle(patient_id, observation_entries, bundle_type="collection"):
    patient_entry = make_patient(patient_id)
    return {
        "resourceType": "Bundle",
        "type": bundle_type,
        "entry": [patient_entry, *observation_entries],
    }


def write_bundle(directory, filename, bundle):
    path = Path(directory) / filename
    path.write_text(
        json.dumps(bundle),
        encoding="utf-8",
    )
    return path


class TestFHIRRepository(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fixture_bundle = json.loads(
            FIXTURE_PATH.read_text(encoding="utf-8")
        )

    def test_locates_synthetic_patient_by_patient_id(self):
        patient = fhir_repository.get_patient("synthetic-001")

        self.assertEqual(patient["name"], "Clara Ejemplo")
        self.assertEqual(patient["birth_date"], "1993-02-15")

    def test_reads_synthea_transaction_bundle_without_external_installation(self):
        patient_id = "11111111-1111-4111-8111-111111111111"
        observation_id = "22222222-2222-4222-8222-222222222222"
        patient_url = f"urn:uuid:{patient_id}"
        observation_entry = make_observation(
            observation_id,
            patient_url,
            effective_date="2024-04-12T08:30:00+02:00",
            issued="2024-04-12T08:30:00.500+02:00",
        )
        observation_entry["fullUrl"] = f"urn:uuid:{observation_id}"
        bundle = make_bundle(
            patient_id,
            [observation_entry],
            bundle_type="transaction",
        )
        bundle["entry"][0]["fullUrl"] = patient_url

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "synthea-bundle.json", bundle)
            with patch.object(fhir_repository, "FHIR_DIR", Path(directory)):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                    as_of="2024-04-12",
                )

        self.assertNotIn("error", result)
        self.assertEqual(len(result["observations"]), 1)
        self.assertEqual(
            result["observations"][0]["subject_reference"],
            patient_url,
        )

    def test_recovers_six_requested_fixture_observations(self):
        result = fhir_repository.get_lab_history(
            "synthetic-001",
            ["6690-2", "777-3"],
        )

        self.assertEqual(len(result["observations"]), 6)
        self.assertEqual(result["excluded_observations"], [])
        self.assertEqual(result["recovery_issues"], [])
        self.assertEqual(
            [item["effective_date"] for item in result["observations"]],
            [
                "2024-04-12",
                "2024-04-12",
                "2025-01-20",
                "2025-01-20",
                "2025-02-17",
                "2025-02-17",
            ],
        )

    def test_recovers_three_observations_for_each_individual_code(self):
        leukocytes = fhir_repository.get_lab_history(
            "synthetic-001",
            ["6690-2"],
        )
        platelets = fhir_repository.get_lab_history(
            "synthetic-001",
            ["777-3"],
        )

        self.assertEqual(len(leukocytes["observations"]), 3)
        self.assertEqual(
            {item["code"] for item in leukocytes["observations"]},
            {"6690-2"},
        )
        self.assertEqual(len(platelets["observations"]), 3)
        self.assertEqual(
            {item["code"] for item in platelets["observations"]},
            {"777-3"},
        )

    def test_preserves_original_values_codes_units_and_observation_ids(self):
        result = fhir_repository.get_lab_history(
            "synthetic-001",
            ["6690-2", "777-3"],
        )
        fixture_observations = {
            entry["resource"]["id"]: entry
            for entry in self.fixture_bundle["entry"]
            if entry["resource"].get("resourceType") == "Observation"
        }
        actual = {
            item["observation_id"]: (
                item["code"],
                item["code_system"],
                item["display"],
                item["value"],
                item["unit"],
                item["unit_code"],
                item["unit_system"],
            )
            for item in result["observations"]
        }
        expected = {
            "observation-20240412-leukocytes": (
                "6690-2",
                LOINC_SYSTEM,
                "Leukocytes [#/volume] in Blood by Automated count",
                3.2,
                "10*3/uL",
                "10*3/uL",
                UCUM_SYSTEM,
            ),
            "observation-20240412-platelets": (
                "777-3",
                LOINC_SYSTEM,
                "Platelets [#/volume] in Blood by Automated count",
                230,
                "10*3/uL",
                "10*3/uL",
                UCUM_SYSTEM,
            ),
            "observation-20250120-leukocytes": (
                "6690-2",
                LOINC_SYSTEM,
                "Leukocytes [#/volume] in Blood by Automated count",
                4.8,
                "10*3/uL",
                "10*3/uL",
                UCUM_SYSTEM,
            ),
            "observation-20250120-platelets": (
                "777-3",
                LOINC_SYSTEM,
                "Platelets [#/volume] in Blood by Automated count",
                85,
                "10*3/uL",
                "10*3/uL",
                UCUM_SYSTEM,
            ),
            "observation-20250217-leukocytes": (
                "6690-2",
                LOINC_SYSTEM,
                "Leukocytes [#/volume] in Blood by Automated count",
                5.6,
                "10*3/uL",
                "10*3/uL",
                UCUM_SYSTEM,
            ),
            "observation-20250217-platelets": (
                "777-3",
                LOINC_SYSTEM,
                "Platelets [#/volume] in Blood by Automated count",
                190,
                "10*3/uL",
                "10*3/uL",
                UCUM_SYSTEM,
            ),
        }

        self.assertEqual(actual, expected)
        for item in result["observations"]:
            source_entry = fixture_observations[item["observation_id"]]
            source = source_entry["resource"]
            self.assertEqual(item["full_url"], source_entry["fullUrl"])
            self.assertEqual(
                item["effective_date"],
                source["effectiveDateTime"],
            )
            self.assertEqual(item["issued"], source["issued"])
            self.assertEqual(item["status"], source["status"])
            self.assertEqual(
                item["subject_reference"],
                source["subject"]["reference"],
            )
            self.assertEqual(
                item["encounter_reference"],
                source["encounter"]["reference"],
            )

    def test_history_does_not_invent_reference_ranges(self):
        with patch.dict(
            fhir_repository.TEST_REFERENCE_RANGES,
            {
                "Leukocytes [#/volume] in Blood by Automated count":
                    "invented range"
            },
            clear=True,
        ):
            result = fhir_repository.get_lab_history(
                "synthetic-001",
                ["6690-2", "777-3"],
            )

        self.assertTrue(
            all(
                item["reference_range"] is None
                for item in result["observations"]
            )
        )

    def test_excludes_observations_whose_subject_is_another_patient(self):
        primary_id = "synthetic-subject-test"
        other_id = "synthetic-other-patient"
        other_url = f"{PATIENT_URL_PREFIX}{other_id}"
        observation = make_observation(
            "observation-other-subject",
            other_url,
        )
        bundle = make_bundle(primary_id, [observation])
        bundle["entry"].append(make_patient(other_id, other_url))

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "subject-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    primary_id,
                    ["6690-2"],
                )

        self.assertEqual(result["observations"], [])
        self.assertEqual(
            result["excluded_observations"][0]["reason"],
            "subject_patient_mismatch",
        )

    def test_excludes_statuses_outside_the_admitted_set(self):
        patient_id = "synthetic-status-test"
        observation = make_observation(
            "observation-preliminary",
            f"{PATIENT_URL_PREFIX}{patient_id}",
            status="preliminary",
        )
        bundle = make_bundle(patient_id, [observation])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "status-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(result["observations"], [])
        self.assertEqual(
            result["excluded_observations"][0]["reason"],
            "unsupported_status",
        )

    def test_accepts_final_amended_and_corrected_statuses(self):
        patient_id = "synthetic-admitted-statuses"
        patient_reference = f"{PATIENT_URL_PREFIX}{patient_id}"
        observations = [
            make_observation(
                f"observation-{status}",
                patient_reference,
                status=status,
            )
            for status in ("final", "amended", "corrected")
        ]
        bundle = make_bundle(patient_id, observations)

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "admitted-statuses.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(
            {item["status"] for item in result["observations"]},
            {"final", "amended", "corrected"},
        )

    def test_excludes_matching_codes_outside_laboratory_category(self):
        patient_id = "synthetic-category-test"
        observation = make_observation(
            "observation-vital-sign",
            f"{PATIENT_URL_PREFIX}{patient_id}",
            category="vital-signs",
        )
        bundle = make_bundle(patient_id, [observation])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "category-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(result["observations"], [])

    def test_requires_exact_loinc_system_and_code(self):
        patient_id = "synthetic-loinc-test"
        patient_reference = f"{PATIENT_URL_PREFIX}{patient_id}"
        observations = [
            make_observation(
                "observation-exact",
                patient_reference,
                code="6690-2",
                code_system=LOINC_SYSTEM,
            ),
            make_observation(
                "observation-wrong-system",
                patient_reference,
                code="6690-2",
                code_system="http://snomed.info/sct",
            ),
            make_observation(
                "observation-wrong-code",
                patient_reference,
                code="6690-3",
                code_system=LOINC_SYSTEM,
            ),
        ]
        bundle = make_bundle(patient_id, observations)

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "loinc-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(
            [item["observation_id"] for item in result["observations"]],
            ["observation-exact"],
        )

    def test_resolves_absolute_relative_and_urn_uuid_patient_references(self):
        patient_id = "33333333-3333-4333-8333-333333333333"
        patient_url = f"{PATIENT_URL_PREFIX}{patient_id}"
        patient_entry = make_patient(patient_id, patient_url)
        subjects = (
            patient_url,
            f"Patient/{patient_id}",
            f"urn:uuid:{patient_id}",
        )
        observations = [
            make_observation(
                f"observation-reference-{index}",
                subject,
            )
            for index, subject in enumerate(subjects)
        ]
        bundle = {
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [patient_entry, *observations],
        }

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "reference-test.json", bundle)
            with patch.object(fhir_repository, "FHIR_DIR", Path(directory)):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(len(result["observations"]), 3)
        self.assertEqual(result["recovery_issues"], [])
        self.assertEqual(
            {
                item["subject_reference"]
                for item in result["observations"]
            },
            set(subjects),
        )

    def test_nonmatching_query_returns_empty_history_without_error(self):
        result = fhir_repository.get_lab_history(
            "synthetic-001",
            ["99999-9"],
        )

        self.assertNotIn("error", result)
        self.assertEqual(result["observations"], [])
        self.assertEqual(result["excluded_observations"], [])

    def test_missing_patient_is_distinct_from_empty_history(self):
        result = fhir_repository.get_lab_history(
            "synthetic-does-not-exist",
            ["6690-2"],
        )

        self.assertEqual(result["observations"], [])
        self.assertEqual(result["error"]["code"], "patient_not_found")

    def test_missing_data_source_is_distinct_from_patient_not_found(self):
        patient_id = "synthetic-source-unavailable"

        with tempfile.TemporaryDirectory() as directory:
            missing_directory = Path(directory) / "missing"
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                missing_directory,
            ):
                history = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )
                patient = fhir_repository.get_patient(patient_id)

        self.assertEqual(history["error"]["code"], "source_unavailable")
        self.assertIn("error", patient)
        self.assertNotEqual(
            patient["error"],
            "Paciente no encontrado.",
        )

    def test_available_empty_source_reports_patient_not_found(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    "synthetic-empty-source",
                    ["6690-2"],
                )

        self.assertEqual(result["error"]["code"], "patient_not_found")

    def test_duplicate_patient_ids_in_source_are_reported_as_ambiguous(self):
        patient_id = "synthetic-ambiguous"
        first = make_bundle(patient_id, [])
        second = make_bundle(patient_id, [])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "first.json", first)
            write_bundle(directory, "second.json", second)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                history = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )
                patient = fhir_repository.get_patient(patient_id)

        self.assertEqual(history["error"]["code"], "ambiguous_patient_id")
        self.assertIn("más de una vez", history["error"]["message"])
        self.assertIn("error", patient)

    def test_synthetic_prefix_keeps_fixture_and_synthea_sources_separate(self):
        synthetic_id = "synthetic-source-test"
        fixture_bundle = make_bundle(synthetic_id, [])
        synthea_bundle = make_bundle(synthetic_id, [])

        with tempfile.TemporaryDirectory() as fixture_directory:
            with tempfile.TemporaryDirectory() as synthea_directory:
                write_bundle(fixture_directory, "fixture.json", fixture_bundle)
                write_bundle(synthea_directory, "synthea.json", synthea_bundle)
                with patch.object(
                    fhir_repository,
                    "FIXTURE_FHIR_DIR",
                    Path(fixture_directory),
                ), patch.object(
                    fhir_repository,
                    "FHIR_DIR",
                    Path(synthea_directory),
                ):
                    result = fhir_repository.get_lab_history(
                        synthetic_id,
                        ["6690-2"],
                    )

        self.assertNotIn("error", result)
        self.assertEqual(result["observations"], [])

    def test_does_not_combine_bundles_for_different_patients(self):
        target_id = "synthetic-bundle-target"
        other_id = "synthetic-bundle-other"
        target_obs = make_observation(
            "observation-target",
            f"{PATIENT_URL_PREFIX}{target_id}",
        )
        other_obs = make_observation(
            "observation-other",
            f"{PATIENT_URL_PREFIX}{other_id}",
        )

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(
                directory,
                "target.json",
                make_bundle(target_id, [target_obs]),
            )
            write_bundle(
                directory,
                "other.json",
                make_bundle(other_id, [other_obs]),
            )
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    target_id,
                    ["6690-2"],
                )

        self.assertEqual(
            [item["observation_id"] for item in result["observations"]],
            ["observation-target"],
        )

    def test_rejects_invalid_loinc_code_inputs(self):
        invalid_values = (
            None,
            (),
            [],
            [""],
            [" "],
            [6690],
        )
        for codes in invalid_values:
            with self.subTest(codes=codes):
                with self.assertRaises(ValueError):
                    fhir_repository.get_lab_history(
                        "synthetic-001",
                        codes,
                    )

    def test_rejects_invalid_as_of_dates(self):
        invalid_dates = (
            "2024-02-30",
            "2025-1-2",
            "",
            20250310,
            "0000-01-01",
        )
        for as_of in invalid_dates:
            with self.subTest(as_of=as_of):
                with self.assertRaises(ValueError):
                    fhir_repository.get_lab_history(
                        "synthetic-001",
                        ["6690-2"],
                        as_of=as_of,
                    )

    def test_as_of_counts_are_inclusive_for_requested_fixture_dates(self):
        expected_counts = {
            "2024-01-15": 0,
            "2024-09-18": 2,
            "2025-01-20": 4,
            "2025-03-10": 6,
        }

        for as_of, expected_count in expected_counts.items():
            with self.subTest(as_of=as_of):
                result = fhir_repository.get_lab_history(
                    "synthetic-001",
                    ["6690-2", "777-3"],
                    as_of=as_of,
                )
                self.assertEqual(
                    len(result["observations"]),
                    expected_count,
                )

    def test_excludes_results_issued_after_as_of(self):
        patient_id = "synthetic-issued-test"
        observation = make_observation(
            "observation-issued-next-day",
            f"{PATIENT_URL_PREFIX}{patient_id}",
            effective_date="2024-04-12",
            issued="2024-04-13T00:00:00Z",
        )
        bundle = make_bundle(patient_id, [observation])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "issued-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                    as_of="2024-04-12",
                )

        self.assertEqual(result["observations"], [])
        self.assertEqual(
            result["excluded_observations"][0]["reason"],
            "after_as_of",
        )
        self.assertEqual(
            result["excluded_observations"][0]["details"],
            ["issued"],
        )

    def test_as_of_uses_utc_end_of_day_and_offsets(self):
        patient_id = "synthetic-timezone-test"
        patient_reference = f"{PATIENT_URL_PREFIX}{patient_id}"
        observations = [
            make_observation(
                "observation-before-utc-cutoff",
                patient_reference,
                effective_date="2025-03-10T23:59:59Z",
                issued="2025-03-10T23:59:59Z",
            ),
            make_observation(
                "observation-offset-before-cutoff",
                patient_reference,
                effective_date="2025-03-11T00:30:00+01:00",
                issued="2025-03-11T00:30:00+01:00",
            ),
            make_observation(
                "observation-issued-after-utc-cutoff",
                patient_reference,
                issued="2025-03-11T01:00:00+01:00",
            ),
            make_observation(
                "observation-effective-after-utc-cutoff",
                patient_reference,
                effective_date="2025-03-10T23:30:00-01:00",
                issued="2025-03-10T23:00:00Z",
            ),
        ]
        bundle = make_bundle(patient_id, observations)

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "timezone-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                    as_of="2025-03-10",
                )

        self.assertEqual(
            [item["observation_id"] for item in result["observations"]],
            [
                "observation-offset-before-cutoff",
                "observation-before-utc-cutoff",
            ],
        )
        excluded_reasons = {
            item["observation_id"]: (item["reason"], item.get("details"))
            for item in result["excluded_observations"]
        }
        self.assertEqual(
            excluded_reasons["observation-issued-after-utc-cutoff"],
            ("after_as_of", ["issued"]),
        )
        self.assertEqual(
            excluded_reasons["observation-effective-after-utc-cutoff"],
            ("after_as_of", ["effective[x]"]),
        )

    def test_excludes_observations_with_insufficient_temporal_information(self):
        patient_id = "synthetic-insufficient-time"
        patient_reference = f"{PATIENT_URL_PREFIX}{patient_id}"
        no_effective_date = make_observation(
            "observation-no-effective-date",
            patient_reference,
            effective_date=_MISSING,
        )
        no_issued = make_observation(
            "observation-no-issued",
            patient_reference,
            issued=_MISSING,
        )
        partial_effective_date = make_observation(
            "observation-partial-effective-date",
            patient_reference,
            effective_date="2025-03",
        )
        date_only_issued = make_observation(
            "observation-date-only-issued",
            patient_reference,
            issued="2025-03-10",
        )
        bundle = make_bundle(
            patient_id,
            [
                no_effective_date,
                no_issued,
                partial_effective_date,
                date_only_issued,
            ],
        )

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "insufficient-time.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                    as_of="2025-03-10",
                )

        self.assertEqual(result["observations"], [])
        self.assertEqual(len(result["excluded_observations"]), 4)
        self.assertTrue(
            all(
                item["reason"] == "insufficient_temporal_information"
                for item in result["excluded_observations"]
            )
        )

    def test_invalid_and_out_of_range_temporal_values_are_insufficient(self):
        patient_id = "synthetic-time-bounds"
        patient_reference = f"{PATIENT_URL_PREFIX}{patient_id}"
        invalid_times = (
            ("observation-year-zero", "0000"),
            (
                "observation-underflow",
                "0001-01-01T00:00:00+14:00",
            ),
            (
                "observation-overflow",
                "9999-12-31T23:59:59-14:00",
            ),
        )
        observations = [
            make_observation(
                observation_id,
                patient_reference,
                effective_date=effective_date,
                issued="2024-01-01T12:00:00Z",
            )
            for observation_id, effective_date in invalid_times
        ]
        bundle = make_bundle(patient_id, observations)

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "time-bounds.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                    as_of="2025-01-01",
                )

        self.assertEqual(result["observations"], [])
        self.assertEqual(len(result["excluded_observations"]), 3)
        self.assertTrue(
            all(
                item["reason"] == "insufficient_temporal_information"
                for item in result["excluded_observations"]
            )
        )

    def test_as_of_none_does_not_apply_cutoff_and_reports_missing_time(self):
        patient_id = "synthetic-no-cutoff"
        observation = make_observation(
            "observation-no-dates",
            f"{PATIENT_URL_PREFIX}{patient_id}",
            effective_date=_MISSING,
            issued=_MISSING,
        )
        bundle = make_bundle(patient_id, [observation])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "no-cutoff.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(len(result["observations"]), 1)
        self.assertEqual(
            result["limitations"][0]["reason"],
            "clinical_time_unavailable_or_unsupported",
        )

    def test_preserves_comparator_and_existing_reference_range_without_conversion(self):
        patient_id = "synthetic-comparator-test"
        observation = make_observation(
            "observation-censored",
            f"{PATIENT_URL_PREFIX}{patient_id}",
            quantity={
                "value": 0.5,
                "comparator": ">",
                "unit": "10*3/uL",
                "system": UCUM_SYSTEM,
                "code": "10*3/uL",
            },
        )
        observation["resource"]["referenceRange"] = [
            {"text": "Provided by the source"}
        ]
        bundle = make_bundle(patient_id, [observation])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "comparator-test.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        item = result["observations"][0]
        self.assertEqual(item["value"], 0.5)
        self.assertEqual(item["comparator"], ">")
        self.assertEqual(
            item["reference_range"],
            [{"text": "Provided by the source"}],
        )
        self.assertEqual(item["value_quantity_metadata"]["comparator"], ">")

    def test_non_quantity_values_are_reported_as_excluded(self):
        patient_id = "synthetic-non-quantity"
        observation = make_observation(
            "observation-value-string",
            f"{PATIENT_URL_PREFIX}{patient_id}",
            quantity=_MISSING,
        )
        observation["resource"]["valueString"] = "3.2"
        bundle = make_bundle(patient_id, [observation])

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "non-quantity.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(result["observations"], [])
        self.assertEqual(
            result["excluded_observations"][0]["reason"],
            "unsupported_value_type",
        )

    def test_bundle_read_problem_is_explicit(self):
        patient_id = "synthetic-broken-bundle"

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "broken.json").write_text(
                "{not json",
                encoding="utf-8",
            )
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                result = fhir_repository.get_lab_history(
                    patient_id,
                    ["6690-2"],
                )

        self.assertEqual(result["error"]["code"], "bundle_recovery_error")
        self.assertIn("broken.json", result["error"]["message"])

    def test_get_lab_results_still_returns_only_latest_two_values(self):
        result = fhir_repository.get_lab_results("synthetic-001")

        self.assertEqual(
            set(result["lab_results"]),
            {
                "Leukocytes [#/volume] in Blood by Automated count",
                "Platelets [#/volume] in Blood by Automated count",
            },
        )
        self.assertEqual(
            result["lab_results"][
                "Leukocytes [#/volume] in Blood by Automated count"
            ]["value"],
            5.6,
        )
        self.assertEqual(
            result["lab_results"][
                "Platelets [#/volume] in Blood by Automated count"
            ]["value"],
            190,
        )

    def test_legacy_lab_and_medication_tools_exclude_other_patients(self):
        first_id = "synthetic-isolation-first"
        second_id = "synthetic-isolation-second"
        first_url = f"{PATIENT_URL_PREFIX}{first_id}"
        second_url = f"{PATIENT_URL_PREFIX}{second_id}"
        observations = [
            make_observation(
                "observation-first-patient",
                first_url,
                code="1111-1",
                effective_date="2025-01-01",
            ),
            make_observation(
                "observation-second-patient",
                f"Patient/{second_id}",
                code="2222-2",
                effective_date="2025-01-01",
            ),
            make_observation(
                "observation-unknown-subject",
                "Patient/unknown",
                code="3333-3",
                effective_date="2025-01-01",
            ),
        ]
        bundle = make_bundle(first_id, observations)
        bundle["entry"].append(make_patient(second_id, second_url))
        bundle["entry"].extend(
            [
                make_medication_request(
                    "medication-first-patient",
                    first_url,
                    "Medication for first patient",
                ),
                make_medication_request(
                    "medication-second-patient",
                    f"Patient/{second_id}",
                    "Medication for second patient",
                ),
                make_medication_request(
                    "medication-unknown-subject",
                    "Patient/unknown",
                    "Medication for unknown patient",
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "isolation.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                labs = fhir_repository.get_lab_results(first_id)
                medications = fhir_repository.get_medications(first_id)

        self.assertEqual(
            set(labs["lab_results"]),
            {"Display 1111-1"},
        )
        self.assertEqual(
            medications["medications"],
            ["Medication for first patient"],
        )
        self.assertNotIn(
            "observation-second-patient",
            json.dumps(labs),
        )
        self.assertNotIn(
            "Medication for second patient",
            json.dumps(medications),
        )

    def test_legacy_tools_exclude_ambiguous_subject_references(self):
        first_id = "synthetic-isolation-ambiguous"
        second_id = "synthetic-isolation-other"
        first_url = f"{PATIENT_URL_PREFIX}{first_id}"
        second_url = f"{PATIENT_URL_PREFIX}{second_id}"
        observations = [
            make_observation(
                "observation-ambiguous-subject",
                second_url,
                code="4444-4",
            )
        ]
        bundle = make_bundle(first_id, observations)
        bundle["entry"].append(make_patient(second_id, second_url))
        bundle["entry"].append(
            {
                "fullUrl": second_url,
                "resource": {
                    "resourceType": "Encounter",
                    "id": "encounter-with-colliding-full-url",
                    "status": "finished",
                },
            }
        )
        bundle["entry"].append(
            make_medication_request(
                "medication-ambiguous-subject",
                second_url,
                "Medication for ambiguous subject",
            )
        )

        with tempfile.TemporaryDirectory() as directory:
            write_bundle(directory, "ambiguous-subject.json", bundle)
            with patch.object(
                fhir_repository,
                "FIXTURE_FHIR_DIR",
                Path(directory),
            ):
                labs = fhir_repository.get_lab_results(first_id)
                medications = fhir_repository.get_medications(first_id)

        self.assertEqual(labs["lab_results"], {})
        self.assertEqual(medications["medications"], [])


if __name__ == "__main__":
    unittest.main()
