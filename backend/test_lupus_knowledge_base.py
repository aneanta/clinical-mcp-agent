import subprocess
import sys
import unittest
from pathlib import Path
from types import MappingProxyType

from backend.lupus import (
    CLINICAL_DOMAINS,
    DOMAIN_NAMES_ES,
    EULAR_ACR_2019,
    IMMUNOLOGIC_DOMAINS,
    ComparisonOperator,
    CriterionDomain,
    LogicalOperator,
)


def iter_requirements(requirement):
    yield requirement
    for component in requirement.components:
        yield from iter_requirements(component)


def find_requirement(root, requirement_id):
    return next(
        node
        for node in iter_requirements(root)
        if node.requirement_id == requirement_id
    )


class TestLupusKnowledgeBase(unittest.TestCase):

    def test_contains_exactly_22_weighted_criteria(self):
        self.assertEqual(len(EULAR_ACR_2019.weighted_criteria), 22)

    def test_defines_seven_clinical_and_three_immunologic_domains(self):
        self.assertEqual(len(EULAR_ACR_2019.domains), 10)
        self.assertEqual(len(CLINICAL_DOMAINS), 7)
        self.assertEqual(len(IMMUNOLOGIC_DOMAINS), 3)
        self.assertEqual(
            CLINICAL_DOMAINS | IMMUNOLOGIC_DOMAINS,
            frozenset(CriterionDomain),
        )

    def test_clinical_and_immunologic_domains_do_not_overlap(self):
        self.assertTrue(CLINICAL_DOMAINS.isdisjoint(IMMUNOLOGIC_DOMAINS))

    def test_criterion_ids_are_nonempty_and_unique(self):
        criterion_ids = [
            criterion.criterion_id
            for criterion in EULAR_ACR_2019.weighted_criteria
        ]
        self.assertTrue(all(identifier.strip() for identifier in criterion_ids))
        self.assertEqual(len(criterion_ids), len(set(criterion_ids)))

    def test_all_requirement_nodes_have_nonempty_unique_ids(self):
        roots = [
            EULAR_ACR_2019.entry_criterion.evidence_requirement,
            *(
                criterion.evidence_requirement
                for criterion in EULAR_ACR_2019.weighted_criteria
            ),
        ]
        nodes = [
            node
            for root in roots
            for node in iter_requirements(root)
        ]
        requirement_ids = [node.requirement_id for node in nodes]

        self.assertTrue(all(identifier.strip() for identifier in requirement_ids))
        self.assertEqual(len(requirement_ids), len(set(requirement_ids)))

    def test_official_simplified_scores(self):
        expected_scores = {
            "fever": 2,
            "leukopenia": 3,
            "thrombocytopenia": 4,
            "autoimmune_hemolysis": 4,
            "delirium": 2,
            "psychosis": 3,
            "seizure": 5,
            "non_scarring_alopecia": 2,
            "oral_ulcers": 2,
            "subacute_cutaneous_or_discoid_lupus": 4,
            "acute_cutaneous_lupus": 6,
            "pleural_or_pericardial_effusion": 5,
            "acute_pericarditis": 6,
            "joint_involvement": 6,
            "proteinuria": 4,
            "class_ii_or_v_lupus_nephritis": 8,
            "class_iii_or_iv_lupus_nephritis": 10,
            "antiphospholipid_antibodies": 2,
            "low_c3_or_c4": 3,
            "low_c3_and_c4": 4,
            "anti_dsdna_antibodies": 6,
            "anti_smith_antibodies": 6,
        }
        actual_scores = {
            criterion.criterion_id: criterion.score
            for criterion in EULAR_ACR_2019.weighted_criteria
        }

        self.assertEqual(actual_scores, expected_scores)

    def test_theoretical_maximum_is_51_points(self):
        maximum_by_domain = (
            max(
                criterion.score
                for criterion in EULAR_ACR_2019.weighted_criteria
                if criterion.domain == domain
            )
            for domain in CLINICAL_DOMAINS | IMMUNOLOGIC_DOMAINS
        )
        self.assertEqual(sum(maximum_by_domain), 51)

    def test_ana_entry_and_classification_principles(self):
        principles = EULAR_ACR_2019.principles
        ana_requirement = find_requirement(
            EULAR_ACR_2019.entry_criterion.evidence_requirement,
            "ana_hep2_titer_requirement",
        )

        self.assertTrue(principles.entry_criterion_required)
        self.assertEqual(
            principles.entry_criterion_id,
            EULAR_ACR_2019.entry_criterion.criterion_id,
        )
        self.assertEqual(principles.minimum_score, 10)
        self.assertIs(
            principles.score_operator,
            ComparisonOperator.GREATER_THAN_OR_EQUAL,
        )
        self.assertTrue(principles.at_least_one_clinical_criterion)
        self.assertEqual(ana_requirement.threshold.value, "1:80")
        self.assertIs(
            ana_requirement.threshold.operator,
            ComparisonOperator.GREATER_THAN_OR_EQUAL,
        )

    def test_measurement_thresholds(self):
        thresholds = {
            "fever": (
                ComparisonOperator.GREATER_THAN,
                "38.3",
                "°C",
            ),
            "leukopenia": (
                ComparisonOperator.LESS_THAN,
                "4000",
                "leucocitos/mm³",
            ),
            "thrombocytopenia": (
                ComparisonOperator.LESS_THAN,
                "100000",
                "plaquetas/mm³",
            ),
        }
        criteria = {
            criterion.criterion_id: criterion
            for criterion in EULAR_ACR_2019.weighted_criteria
        }

        for criterion_id, expected in thresholds.items():
            threshold = criteria[criterion_id].evidence_requirement.threshold
            self.assertIsNotNone(threshold)
            self.assertEqual(
                (threshold.operator, threshold.value, threshold.unit),
                expected,
            )

        proteinuria = criteria["proteinuria"].evidence_requirement
        self.assertIs(proteinuria.operator, LogicalOperator.ANY_OF)
        self.assertEqual(len(proteinuria.components), 2)
        timed_urine_threshold = proteinuria.components[0].threshold
        self.assertEqual(
            (
                timed_urine_threshold.operator,
                timed_urine_threshold.value,
                timed_urine_threshold.unit,
            ),
            (ComparisonOperator.GREATER_THAN, "0.5", "g/24 h"),
        )
        self.assertIsNone(proteinuria.components[1].threshold)

    def test_autoimmune_hemolysis_requires_both_evidence_components(self):
        requirement = next(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "autoimmune_hemolysis"
        )

        self.assertIs(requirement.operator, LogicalOperator.ALL_OF)
        self.assertEqual(len(requirement.components), 2)
        self.assertEqual(
            requirement.components[1].requirement_id,
            "autoimmune_hemolysis_direct_coombs",
        )

    def test_joint_involvement_preserves_two_alternatives(self):
        requirement = next(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "joint_involvement"
        )

        self.assertIs(requirement.operator, LogicalOperator.ANY_OF)
        self.assertEqual(len(requirement.components), 2)
        self.assertTrue(
            all(
                component.operator is LogicalOperator.ALL_OF
                for component in requirement.components
            )
        )

    def test_acute_pericarditis_requires_two_of_four_findings(self):
        requirement = next(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "acute_pericarditis"
        )

        self.assertIs(requirement.operator, LogicalOperator.AT_LEAST)
        self.assertEqual(requirement.required_count, 2)
        self.assertEqual(len(requirement.components), 4)

    def test_complement_or_and_criteria_remain_distinct(self):
        criteria = {
            criterion.criterion_id: criterion
            for criterion in EULAR_ACR_2019.weighted_criteria
        }
        low_either = criteria["low_c3_or_c4"].evidence_requirement
        low_both = criteria["low_c3_and_c4"].evidence_requirement

        self.assertIs(low_either.operator, LogicalOperator.ANY_OF)
        self.assertEqual(len(low_either.components), 2)
        self.assertIs(low_both.operator, LogicalOperator.ALL_OF)
        self.assertEqual(len(low_both.components), 2)
        self.assertNotEqual(
            criteria["low_c3_or_c4"].criterion_id,
            criteria["low_c3_and_c4"].criterion_id,
        )

    def test_anti_dsdna_requires_assay_specificity(self):
        requirement = next(
            criterion.evidence_requirement
            for criterion in EULAR_ACR_2019.weighted_criteria
            if criterion.criterion_id == "anti_dsdna_antibodies"
        )
        assay_requirement = requirement.components[1]

        self.assertIs(requirement.operator, LogicalOperator.ALL_OF)
        self.assertEqual(len(requirement.components), 2)
        self.assertEqual(
            assay_requirement.requirement_id,
            "anti_dsdna_assay_specificity_at_least_ninety_percent",
        )
        self.assertEqual(
            (
                assay_requirement.threshold.operator,
                assay_requirement.threshold.value,
                assay_requirement.threshold.unit,
            ),
            (
                ComparisonOperator.GREATER_THAN_OR_EQUAL,
                "90",
                "% de especificidad",
            ),
        )

    def test_all_requirement_trees_are_well_formed(self):
        roots = [
            EULAR_ACR_2019.entry_criterion.evidence_requirement,
            *(
                criterion.evidence_requirement
                for criterion in EULAR_ACR_2019.weighted_criteria
            ),
        ]

        for root in roots:
            for node in iter_requirements(root):
                with self.subTest(requirement_id=node.requirement_id):
                    if node.operator is None:
                        self.assertEqual(node.components, ())
                        self.assertIsNone(node.required_count)
                    else:
                        self.assertTrue(node.components)

                    if node.operator is LogicalOperator.AT_LEAST:
                        self.assertIsNotNone(node.required_count)
                        self.assertGreaterEqual(node.required_count, 1)
                        self.assertLessEqual(
                            node.required_count,
                            len(node.components),
                        )
                    else:
                        self.assertIsNone(node.required_count)

    def test_domain_name_mapping_is_immutable(self):
        self.assertIsInstance(DOMAIN_NAMES_ES, MappingProxyType)
        with self.assertRaises(TypeError):
            DOMAIN_NAMES_ES[CriterionDomain.RENAL] = "Changed"

    def test_package_import_does_not_load_groq_mcp_or_langgraph(self):
        repository_root = Path(__file__).resolve().parents[1]
        import_check = (
            "import sys\n"
            "import backend.lupus\n"
            "blocked = {'groq', 'mcp', 'langgraph'}\n"
            "loaded = {name.split('.', 1)[0] for name in sys.modules}\n"
            "assert not (blocked & loaded), blocked & loaded\n"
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
