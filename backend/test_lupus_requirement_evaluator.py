import subprocess
import sys
import unittest
from pathlib import Path

from backend.lupus import EULAR_ACR_2019, EvidenceRequirement, LogicalOperator
from backend.lupus.requirement_evaluator import (
    EvaluationStatus,
    RequirementEvaluationResult,
    SimpleRequirementResult,
    evaluate_requirement,
)


SATISFIED = EvaluationStatus.SATISFIED
NOT_SATISFIED = EvaluationStatus.NOT_SATISFIED
UNKNOWN = EvaluationStatus.UNKNOWN
INDETERMINATE = EvaluationStatus.INDETERMINATE


def leaf(requirement_id):
    return EvidenceRequirement(
        requirement_id=requirement_id,
        description="Descripción que no debe interpretarse.",
    )


def composite(requirement_id, operator, components, required_count=None):
    return EvidenceRequirement(
        requirement_id=requirement_id,
        description="Nodo lógico.",
        operator=operator,
        components=tuple(components),
        required_count=required_count,
    )


def simple_result(requirement_id, status, *evidence_refs, reason=""):
    return SimpleRequirementResult(
        requirement_id=requirement_id,
        status=status,
        evidence_refs=tuple(evidence_refs),
        reason=reason,
    )


class TestRequirementEvaluator(unittest.TestCase):

    def test_simple_requirements_preserve_each_evaluated_state(self):
        cases = (
            (SATISFIED, SATISFIED),
            (NOT_SATISFIED, NOT_SATISFIED),
            (UNKNOWN, UNKNOWN),
            (INDETERMINATE, INDETERMINATE),
        )

        for index, (input_status, expected_status) in enumerate(cases):
            requirement = leaf(f"simple_{index}")
            supplied = simple_result(
                requirement.requirement_id,
                input_status,
                f"evidence-{index}",
                reason=f"reason-{index}",
            )
            result = evaluate_requirement(
                requirement,
                {requirement.requirement_id: supplied},
            )

            with self.subTest(status=input_status):
                self.assertEqual(result.status, expected_status)
                self.assertEqual(result.evidence_refs, (f"evidence-{index}",))
                self.assertEqual(result.reason, f"reason-{index}")
                self.assertEqual(result.components, ())

    def test_missing_simple_result_is_unknown_without_references(self):
        result = evaluate_requirement(leaf("missing_leaf"), {})

        self.assertEqual(result.status, UNKNOWN)
        self.assertEqual(result.evidence_refs, ())
        self.assertIn("No hay un resultado", result.reason)

    def test_all_of_truth_table_for_all_four_statuses(self):
        cases = (
            (SATISFIED, SATISFIED, SATISFIED),
            (SATISFIED, NOT_SATISFIED, NOT_SATISFIED),
            (SATISFIED, UNKNOWN, UNKNOWN),
            (SATISFIED, INDETERMINATE, INDETERMINATE),
            (NOT_SATISFIED, SATISFIED, NOT_SATISFIED),
            (NOT_SATISFIED, NOT_SATISFIED, NOT_SATISFIED),
            (NOT_SATISFIED, UNKNOWN, NOT_SATISFIED),
            (NOT_SATISFIED, INDETERMINATE, NOT_SATISFIED),
            (UNKNOWN, SATISFIED, UNKNOWN),
            (UNKNOWN, NOT_SATISFIED, NOT_SATISFIED),
            (UNKNOWN, UNKNOWN, UNKNOWN),
            (UNKNOWN, INDETERMINATE, INDETERMINATE),
            (INDETERMINATE, SATISFIED, INDETERMINATE),
            (INDETERMINATE, NOT_SATISFIED, NOT_SATISFIED),
            (INDETERMINATE, UNKNOWN, INDETERMINATE),
            (INDETERMINATE, INDETERMINATE, INDETERMINATE),
        )

        for left, right, expected in cases:
            requirement = composite(
                "all_root",
                LogicalOperator.ALL_OF,
                (leaf("all_left"), leaf("all_right")),
            )
            results = {
                "all_left": simple_result("all_left", left),
                "all_right": simple_result("all_right", right),
            }

            with self.subTest(left=left, right=right):
                self.assertEqual(
                    evaluate_requirement(requirement, results).status,
                    expected,
                )

    def test_any_of_truth_table_for_all_four_statuses(self):
        cases = (
            (SATISFIED, SATISFIED, SATISFIED),
            (SATISFIED, NOT_SATISFIED, SATISFIED),
            (SATISFIED, UNKNOWN, SATISFIED),
            (SATISFIED, INDETERMINATE, SATISFIED),
            (NOT_SATISFIED, SATISFIED, SATISFIED),
            (NOT_SATISFIED, NOT_SATISFIED, NOT_SATISFIED),
            (NOT_SATISFIED, UNKNOWN, UNKNOWN),
            (NOT_SATISFIED, INDETERMINATE, INDETERMINATE),
            (UNKNOWN, SATISFIED, SATISFIED),
            (UNKNOWN, NOT_SATISFIED, UNKNOWN),
            (UNKNOWN, UNKNOWN, UNKNOWN),
            (UNKNOWN, INDETERMINATE, INDETERMINATE),
            (INDETERMINATE, SATISFIED, SATISFIED),
            (INDETERMINATE, NOT_SATISFIED, INDETERMINATE),
            (INDETERMINATE, UNKNOWN, INDETERMINATE),
            (INDETERMINATE, INDETERMINATE, INDETERMINATE),
        )

        for left, right, expected in cases:
            requirement = composite(
                "any_root",
                LogicalOperator.ANY_OF,
                (leaf("any_left"), leaf("any_right")),
            )
            results = {
                "any_left": simple_result("any_left", left),
                "any_right": simple_result("any_right", right),
            }

            with self.subTest(left=left, right=right):
                self.assertEqual(
                    evaluate_requirement(requirement, results).status,
                    expected,
                )

    def test_at_least_is_satisfied_when_minimum_is_reached(self):
        requirement = composite(
            "at_least_root",
            LogicalOperator.AT_LEAST,
            (leaf("at_least_a"), leaf("at_least_b"), leaf("at_least_c")),
            required_count=2,
        )
        results = {
            "at_least_a": simple_result("at_least_a", SATISFIED),
            "at_least_b": simple_result("at_least_b", SATISFIED),
            "at_least_c": simple_result("at_least_c", UNKNOWN),
        }

        self.assertEqual(evaluate_requirement(requirement, results).status, SATISFIED)

    def test_at_least_is_not_satisfied_when_minimum_is_impossible(self):
        requirement = composite(
            "at_least_root",
            LogicalOperator.AT_LEAST,
            (leaf("at_least_a"), leaf("at_least_b"), leaf("at_least_c")),
            required_count=2,
        )
        results = {
            "at_least_a": simple_result("at_least_a", SATISFIED),
            "at_least_b": simple_result("at_least_b", NOT_SATISFIED),
            "at_least_c": simple_result("at_least_c", NOT_SATISFIED),
        }

        self.assertEqual(
            evaluate_requirement(requirement, results).status,
            NOT_SATISFIED,
        )

    def test_at_least_remains_unknown_when_missing_results_could_meet_minimum(self):
        requirement = composite(
            "at_least_root",
            LogicalOperator.AT_LEAST,
            (leaf("at_least_a"), leaf("at_least_b"), leaf("at_least_c")),
            required_count=2,
        )
        results = {
            "at_least_a": simple_result("at_least_a", SATISFIED),
            "at_least_b": simple_result("at_least_b", NOT_SATISFIED),
        }

        self.assertEqual(
            evaluate_requirement(requirement, results).status,
            UNKNOWN,
        )

    def test_at_least_is_indeterminate_when_an_ambiguous_result_could_meet_minimum(self):
        requirement = composite(
            "at_least_root",
            LogicalOperator.AT_LEAST,
            (leaf("at_least_a"), leaf("at_least_b"), leaf("at_least_c")),
            required_count=2,
        )
        results = {
            "at_least_a": simple_result("at_least_a", SATISFIED),
            "at_least_b": simple_result("at_least_b", NOT_SATISFIED),
            "at_least_c": simple_result("at_least_c", INDETERMINATE),
        }

        self.assertEqual(
            evaluate_requirement(requirement, results).status,
            INDETERMINATE,
        )

    def test_nested_tree_preserves_component_evaluations(self):
        requirement = composite(
            "nested_root",
            LogicalOperator.ALL_OF,
            (
                composite(
                    "nested_any",
                    LogicalOperator.ANY_OF,
                    (leaf("nested_a"), leaf("nested_b")),
                ),
                leaf("nested_c"),
            ),
        )
        results = {
            "nested_a": simple_result("nested_a", NOT_SATISFIED),
            "nested_b": simple_result("nested_b", SATISFIED),
            "nested_c": simple_result("nested_c", SATISFIED),
        }

        result = evaluate_requirement(requirement, results)

        self.assertEqual(result.status, SATISFIED)
        self.assertEqual(len(result.components), 2)
        self.assertEqual(result.components[0].status, SATISFIED)
        self.assertEqual(
            tuple(component.status for component in result.components[0].components),
            (NOT_SATISFIED, SATISFIED),
        )

    def test_evidence_references_are_deduplicated_and_keep_component_statuses(self):
        requirement = composite(
            "evidence_root",
            LogicalOperator.ALL_OF,
            (leaf("evidence_positive"), leaf("evidence_negative")),
        )
        results = {
            "evidence_positive": simple_result(
                "evidence_positive",
                SATISFIED,
                "ref-positive",
                "ref-shared",
                "ref-positive",
            ),
            "evidence_negative": simple_result(
                "evidence_negative",
                NOT_SATISFIED,
                "ref-negative",
                "ref-shared",
            ),
        }

        result = evaluate_requirement(requirement, results)

        self.assertEqual(
            result.evidence_refs,
            ("ref-positive", "ref-shared", "ref-negative"),
        )
        self.assertEqual(
            tuple(component.status for component in result.components),
            (SATISFIED, NOT_SATISFIED),
        )
        self.assertIn("resultados individuales", result.reason)

    def test_no_evidence_references_are_invented_for_missing_results(self):
        requirement = composite(
            "missing_reference_root",
            LogicalOperator.ANY_OF,
            (leaf("known_leaf"), leaf("missing_leaf")),
        )
        results = {
            "known_leaf": simple_result(
                "known_leaf",
                NOT_SATISFIED,
                "input-reference",
            )
        }

        result = evaluate_requirement(requirement, results)

        self.assertEqual(result.evidence_refs, ("input-reference",))
        self.assertEqual(result.components[1].evidence_refs, ())
        self.assertEqual(result.components[1].status, UNKNOWN)

    def test_invalid_empty_composite_is_rejected(self):
        requirement = composite("empty_root", LogicalOperator.ALL_OF, ())

        with self.assertRaises(ValueError):
            evaluate_requirement(requirement, {})

    def test_invalid_at_least_cardinalities_are_rejected(self):
        invalid_counts = (None, 0, 3, True)
        for count in invalid_counts:
            requirement = composite(
                "invalid_at_least",
                LogicalOperator.AT_LEAST,
                (leaf("invalid_a"), leaf("invalid_b")),
                required_count=count,
            )

            with self.subTest(required_count=count):
                with self.assertRaises(ValueError):
                    evaluate_requirement(requirement, {})

    def test_invalid_operator_shapes_and_duplicate_ids_are_rejected(self):
        invalid_roots = (
            EvidenceRequirement(
                requirement_id="simple_with_children",
                description="Invalid simple node.",
                components=(leaf("child"),),
            ),
            composite(
                "all_with_count",
                LogicalOperator.ALL_OF,
                (leaf("all_child"),),
                required_count=1,
            ),
            composite(
                "duplicate_root",
                LogicalOperator.ANY_OF,
                (leaf("duplicate_child"), leaf("duplicate_child")),
            ),
        )

        for requirement in invalid_roots:
            with self.subTest(requirement_id=requirement.requirement_id):
                with self.assertRaises(ValueError):
                    evaluate_requirement(requirement, {})

    def test_result_key_and_requirement_ids_must_match(self):
        requirement = leaf("expected_leaf")
        mismatched_result = simple_result("different_leaf", SATISFIED)

        with self.assertRaises(ValueError):
            evaluate_requirement(
                requirement,
                {"expected_leaf": mismatched_result},
            )

    def test_direct_result_for_composite_node_is_rejected(self):
        requirement = composite(
            "composite_root",
            LogicalOperator.ALL_OF,
            (leaf("composite_child"),),
        )

        with self.assertRaises(ValueError):
            evaluate_requirement(
                requirement,
                {
                    "composite_root": simple_result("composite_root", SATISFIED),
                    "composite_child": simple_result(
                        "composite_child",
                        NOT_SATISFIED,
                    ),
                },
            )

    def test_real_hemolysis_tree_uses_both_simple_results(self):
        criterion = next(
            criterion
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "autoimmune_hemolysis"
        )
        results = {
            "autoimmune_hemolysis_evidence": simple_result(
                "autoimmune_hemolysis_evidence",
                SATISFIED,
                "hemolysis-evidence",
            ),
            "autoimmune_hemolysis_direct_coombs": simple_result(
                "autoimmune_hemolysis_direct_coombs",
                NOT_SATISFIED,
                "coombs-result",
            ),
        }

        result = evaluate_requirement(criterion.evidence_requirement, results)

        self.assertEqual(result.status, NOT_SATISFIED)
        self.assertEqual(
            tuple(component.status for component in result.components),
            (SATISFIED, NOT_SATISFIED),
        )

    def test_real_joint_tree_keeps_both_pathways_and_all_children(self):
        criterion = next(
            criterion
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "joint_involvement"
        )
        results = {
            "joint_synovitis_present": simple_result(
                "joint_synovitis_present",
                SATISFIED,
            ),
            "joint_synovitis_at_least_two_joints": simple_result(
                "joint_synovitis_at_least_two_joints",
                SATISFIED,
            ),
            "joint_swelling_or_effusion_present": simple_result(
                "joint_swelling_or_effusion_present",
                SATISFIED,
            ),
        }

        result = evaluate_requirement(criterion.evidence_requirement, results)

        self.assertEqual(result.status, SATISFIED)
        self.assertEqual(len(result.components), 2)
        self.assertEqual(len(result.components[0].components), 3)
        self.assertEqual(
            result.components[1].status,
            UNKNOWN,
        )

    def test_real_pericarditis_tree_reaches_two_of_four(self):
        criterion = next(
            criterion
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "acute_pericarditis"
        )
        results = {
            "acute_pericarditis_pericardial_pain": simple_result(
                "acute_pericarditis_pericardial_pain",
                SATISFIED,
            ),
            "acute_pericarditis_pericardial_rub": simple_result(
                "acute_pericarditis_pericardial_rub",
                SATISFIED,
            ),
            "acute_pericarditis_ecg_changes": simple_result(
                "acute_pericarditis_ecg_changes",
                NOT_SATISFIED,
            ),
            "acute_pericarditis_new_or_worsened_effusion": simple_result(
                "acute_pericarditis_new_or_worsened_effusion",
                NOT_SATISFIED,
            ),
        }

        result = evaluate_requirement(criterion.evidence_requirement, results)

        self.assertEqual(result.status, SATISFIED)
        self.assertEqual(len(result.components), 4)

    def test_real_complement_trees_distinguish_or_from_and(self):
        low_either = next(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "low_c3_or_c4"
        )
        low_both = next(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "low_c3_and_c4"
        )
        results = {
            "low_c3_or_c4_c3_below_reference": simple_result(
                "low_c3_or_c4_c3_below_reference",
                SATISFIED,
                "c3-result",
            ),
            "low_c3_or_c4_c4_below_reference": simple_result(
                "low_c3_or_c4_c4_below_reference",
                UNKNOWN,
            ),
            "low_c3_and_c4_c3_below_reference": simple_result(
                "low_c3_and_c4_c3_below_reference",
                SATISFIED,
                "c3-result",
            ),
            "low_c3_and_c4_c4_below_reference": simple_result(
                "low_c3_and_c4_c4_below_reference",
                UNKNOWN,
            ),
        }

        either_result = evaluate_requirement(low_either, results)
        both_result = evaluate_requirement(low_both, results)

        self.assertEqual(either_result.status, SATISFIED)
        self.assertEqual(both_result.status, UNKNOWN)

    def test_result_objects_are_frozen(self):
        result = RequirementEvaluationResult(
            requirement_id="frozen_result",
            status=UNKNOWN,
            evidence_refs=(),
            reason="missing",
        )

        with self.assertRaises(AttributeError):
            result.status = SATISFIED

    def test_import_does_not_load_groq_mcp_or_langgraph(self):
        repository_root = Path(__file__).resolve().parents[1]
        import_check = (
            "import sys\n"
            "blocked = {'groq', 'mcp', 'langgraph'}\n"
            "before = {name.split('.', 1)[0] for name in sys.modules}\n"
            "import backend.lupus.requirement_evaluator\n"
            "after = {name.split('.', 1)[0] for name in sys.modules}\n"
            "assert not (blocked & (after - before)), blocked & (after - before)\n"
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
