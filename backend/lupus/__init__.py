"""Conocimiento clínico estático sobre LES, independiente del sistema multiagente."""

from .knowledge_base import (
    BIBLIOGRAPHIC_REFERENCE,
    CLINICAL_DOMAINS,
    DOMAIN_NAMES_ES,
    EULAR_ACR_2019,
    ComparisonOperator,
    CriterionDomain,
    EvidenceRequirement,
    EvidenceType,
    EntryCriterion,
    IMMUNOLOGIC_DOMAINS,
    LogicalOperator,
    ProtocolPrinciples,
    ThresholdRequirement,
    WeightedCriterion,
)

__all__ = [
    "BIBLIOGRAPHIC_REFERENCE",
    "CLINICAL_DOMAINS",
    "DOMAIN_NAMES_ES",
    "EULAR_ACR_2019",
    "ComparisonOperator",
    "CriterionDomain",
    "EvidenceRequirement",
    "EvidenceType",
    "EntryCriterion",
    "IMMUNOLOGIC_DOMAINS",
    "LogicalOperator",
    "ProtocolPrinciples",
    "ThresholdRequirement",
    "WeightedCriterion",
]
