import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path

from backend.lupus import EULAR_ACR_2019
from backend.lupus.numeric_evaluator import (
    NumericMeasurement,
    evaluate_numeric_requirement,
)
from backend.lupus.requirement_evaluator import (
    EvaluationStatus,
    SimpleRequirementResult,
    evaluate_requirement,
)


SATISFIED = EvaluationStatus.SATISFIED
NOT_SATISFIED = EvaluationStatus.NOT_SATISFIED
UNKNOWN = EvaluationStatus.UNKNOWN
INDETERMINATE = EvaluationStatus.INDETERMINATE
EVIDENCE = ("numeric-test-evidence",)


def find_requirement(requirement_id):
    def visit(node):
        if node.requirement_id == requirement_id:
            return node
        for component in node.components:
            found = visit(component)
            if found is not None:
                return found
        return None

    roots = (
        EULAR_ACR_2019.entry_criterion.evidence_requirement,
        *(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
        ),
    )
    for root in roots:
        found = visit(root)
        if found is not None:
            return found
    raise AssertionError(f"Requisito de prueba inexistente: {requirement_id}")


def measurement(requirement_id, value, unit, evidence_refs=EVIDENCE):
    return NumericMeasurement(
        requirement_id=requirement_id,
        value=value,
        unit=unit,
        evidence_refs=evidence_refs,
    )


class TestNumericEvaluator(unittest.TestCase):

    def test_fever_uses_strict_greater_than_threshold(self):
        requirement = find_requirement("fever_temperature_requirement")
        cases = (
            ("38.2", NOT_SATISFIED),
            ("38.3", NOT_SATISFIED),
            ("38.4", SATISFIED),
        )

        for value, expected in cases:
            with self.subTest(value=value):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, "°C"),
                )
                self.assertEqual(result.status, expected)

    def test_decimal_comparison_and_unit_scaling_do_not_round(self):
        fever = find_requirement("fever_temperature_requirement")
        leukopenia = find_requirement("leukopenia_wbc_count_requirement")
        cases = (
            (
                fever,
                "38.3000000000000000000000000001",
                "°C",
                SATISFIED,
            ),
            (
                leukopenia,
                "3.9999999999999999999999999999",
                "10³/µL",
                SATISFIED,
            ),
        )

        for requirement, value, unit, expected in cases:
            with self.subTest(requirement=requirement.requirement_id):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, unit),
                )
                self.assertEqual(result.status, expected)

    def test_leukopenia_boundaries_and_supported_scales(self):
        requirement = find_requirement("leukopenia_wbc_count_requirement")
        cases = (
            ("3999", "cells/µL", SATISFIED),
            ("4000", "cells/mm³", NOT_SATISFIED),
            ("4001", "cells/mm3", NOT_SATISFIED),
            ("3.2", "10³/µL", SATISFIED),
            ("3.2", "10⁹/L", SATISFIED),
        )

        for value, unit, expected in cases:
            with self.subTest(value=value, unit=unit):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, unit),
                )
                self.assertEqual(result.status, expected)

    def test_count_unit_variants_are_equivalent(self):
        requirement = find_requirement("leukopenia_wbc_count_requirement")
        equivalent_measurements = (
            ("4000", "cells/µL"),
            ("4000", "cells/uL"),
            ("4000", "cells/μL"),
            ("4000", "células/µL"),
            ("4000", "cells/mm³"),
            ("4000", "cells/mm^3"),
            ("4000", "cells/mm3"),
            ("4000", "células/mm³"),
            ("4", "10³/µL"),
            ("4", "10^3/µL"),
            ("4", "10^3/uL"),
            ("4", "10⁹/L"),
            ("4", "10^9/L"),
        )

        for value, unit in equivalent_measurements:
            with self.subTest(value=value, unit=unit):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, unit),
                )
                self.assertEqual(result.status, NOT_SATISFIED)

    def test_thrombocytopenia_boundaries_and_scaled_count(self):
        requirement = find_requirement(
            "thrombocytopenia_platelet_count_requirement"
        )
        cases = (
            ("99999", "cells/mm³", SATISFIED),
            ("100000", "cells/µL", NOT_SATISFIED),
            ("100001", "cells/mm3", NOT_SATISFIED),
            ("85", "10⁹/L", SATISFIED),
        )

        for value, unit, expected in cases:
            with self.subTest(value=value, unit=unit):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, unit),
                )
                self.assertEqual(result.status, expected)

    def test_proteinuria_boundaries_and_mass_unit_conversion(self):
        requirement = find_requirement("proteinuria_24_hour_measurement")
        cases = (
            ("0.49", "g/24 h", NOT_SATISFIED),
            ("0.5", "g/24 h", NOT_SATISFIED),
            ("0.51", "g/24 h", SATISFIED),
            ("500", "mg/24 h", NOT_SATISFIED),
            ("800", "mg/24 h", SATISFIED),
        )

        for value, unit, expected in cases:
            with self.subTest(value=value, unit=unit):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, unit),
                )
                self.assertEqual(result.status, expected)

    def test_missing_measurement_and_missing_value_are_unknown(self):
        requirement = find_requirement("fever_temperature_requirement")

        no_measurement = evaluate_numeric_requirement(requirement, None)
        no_value = evaluate_numeric_requirement(
            requirement,
            measurement(requirement.requirement_id, None, "°C"),
        )

        self.assertEqual(no_measurement.status, UNKNOWN)
        self.assertEqual(no_measurement.evidence_refs, ())
        self.assertEqual(no_value.status, UNKNOWN)

    def test_unknown_and_incompatible_units_are_indeterminate(self):
        fever = find_requirement("fever_temperature_requirement")
        proteinuria = find_requirement("proteinuria_24_hour_measurement")

        unknown = evaluate_numeric_requirement(
            fever,
            measurement(fever.requirement_id, "38.4", "degrees"),
        )
        incompatible_concentration = evaluate_numeric_requirement(
            proteinuria,
            measurement(proteinuria.requirement_id, "80", "mg/dL"),
        )
        incompatible_analyte = evaluate_numeric_requirement(
            fever,
            measurement(fever.requirement_id, "38.4", "g/24 h"),
        )

        self.assertEqual(unknown.status, INDETERMINATE)
        self.assertIn("no está reconocida", unknown.reason)
        self.assertEqual(incompatible_concentration.status, INDETERMINATE)
        self.assertIn("no cantidad excretada", incompatible_concentration.reason)
        self.assertEqual(incompatible_analyte.status, INDETERMINATE)
        self.assertIn("incompatible", incompatible_analyte.reason)

    def test_invalid_numeric_formats_are_indeterminate(self):
        requirement = find_requirement("fever_temperature_requirement")
        values = ("not numeric", object())

        for value in values:
            with self.subTest(value=repr(value)):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, "°C"),
                )
                self.assertEqual(result.status, INDETERMINATE)

    def test_nan_and_infinite_values_are_indeterminate(self):
        requirement = find_requirement("fever_temperature_requirement")
        values = (
            Decimal("NaN"),
            Decimal("Infinity"),
            float("nan"),
            float("inf"),
        )

        for value in values:
            with self.subTest(value=repr(value)):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(requirement.requirement_id, value, "°C"),
                )
                self.assertEqual(result.status, INDETERMINATE)

    def test_boolean_and_negative_values_are_indeterminate(self):
        requirements = (
            ("fever_temperature_requirement", "°C"),
            ("leukopenia_wbc_count_requirement", "cells/µL"),
            ("thrombocytopenia_platelet_count_requirement", "cells/µL"),
            ("proteinuria_24_hour_measurement", "g/24 h"),
        )
        for requirement_id, unit in requirements:
            requirement = find_requirement(requirement_id)
            for value in (True, False, "-0.01"):
                with self.subTest(requirement_id=requirement_id, value=value):
                    result = evaluate_numeric_requirement(
                        requirement,
                        measurement(requirement_id, value, unit),
                    )
                    self.assertEqual(result.status, INDETERMINATE)

    def test_mismatched_measurement_id_is_rejected(self):
        requirement = find_requirement("fever_temperature_requirement")

        with self.assertRaises(ValueError):
            evaluate_numeric_requirement(
                requirement,
                measurement("leukopenia_wbc_count_requirement", "38.4", "°C"),
            )

    def test_composite_and_unsupported_requirements_are_rejected(self):
        composite = find_requirement("proteinuria_measurement_path")
        unsupported = find_requirement("anti_dsdna_assay_specificity_at_least_ninety_percent")

        with self.assertRaises(ValueError):
            evaluate_numeric_requirement(composite, None)
        with self.assertRaises(NotImplementedError):
            evaluate_numeric_requirement(unsupported, None)

    def test_no_valid_evidence_reference_prevents_numeric_conclusion(self):
        requirement = find_requirement("fever_temperature_requirement")
        cases = (("38.4", ()), ("38.2", (" ",)))

        for value, references in cases:
            with self.subTest(value=value, references=references):
                result = evaluate_numeric_requirement(
                    requirement,
                    measurement(
                        requirement.requirement_id,
                        value,
                        "°C",
                        references,
                    ),
                )
                self.assertEqual(result.status, INDETERMINATE)
                self.assertEqual(result.evidence_refs, references)

    def test_valid_evidence_references_are_preserved_exactly(self):
        requirement = find_requirement("fever_temperature_requirement")
        references = ("ref-1", "ref-2", "ref-1")

        result = evaluate_numeric_requirement(
            requirement,
            measurement(
                requirement.requirement_id,
                "38.4",
                "°C",
                references,
            ),
        )

        self.assertEqual(result.status, SATISFIED)
        self.assertEqual(result.evidence_refs, references)

    def test_numeric_result_is_compatible_with_logical_evaluator(self):
        proteinuria_root = find_requirement("proteinuria_measurement_path")
        timed_measurement_requirement = find_requirement(
            "proteinuria_24_hour_measurement"
        )
        numeric_result = evaluate_numeric_requirement(
            timed_measurement_requirement,
            measurement(
                timed_measurement_requirement.requirement_id,
                "0.8",
                "g/24 h",
                ("urine-24h-result",),
            ),
        )

        self.assertIsInstance(numeric_result, SimpleRequirementResult)
        combined = evaluate_requirement(
            proteinuria_root,
            {numeric_result.requirement_id: numeric_result},
        )

        self.assertEqual(combined.status, SATISFIED)
        self.assertEqual(combined.evidence_refs, ("urine-24h-result",))

    def test_import_does_not_load_groq_mcp_langgraph_or_fhir(self):
        repository_root = Path(__file__).resolve().parents[1]
        import_check = (
            "import sys\n"
            "blocked = {'groq', 'mcp', 'langgraph', 'fhir'}\n"
            "before = set(sys.modules)\n"
            "import backend.lupus.numeric_evaluator\n"
            "new_modules = set(sys.modules) - before\n"
            "blocked_modules = {\n"
            "    name for name in new_modules\n"
            "    if name.split('.', 1)[0] in blocked\n"
            "    or name.startswith('backend.fhir_repository')\n"
            "}\n"
            "assert not blocked_modules, blocked_modules\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", import_check],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
