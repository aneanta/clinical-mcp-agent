"""Adaptación de observaciones MCP a evaluaciones numéricas individuales."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypedDict

from .knowledge_base import EULAR_ACR_2019, EvidenceRequirement
from .numeric_evaluator import (
    NumericMeasurement,
    evaluate_numeric_requirement,
)
from .requirement_evaluator import (
    EvaluationStatus,
    SimpleRequirementResult,
)


LOINC_SYSTEM: Final = "http://loinc.org"
UCUM_SYSTEM: Final = "http://unitsofmeasure.org"
UCUM_COUNT_CODE: Final = "10*3/uL"
NUMERIC_EVALUATOR_COUNT_UNIT: Final = "10^3/uL"

LOINC_REQUIREMENT_MAP: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        (LOINC_SYSTEM, "6690-2"): "leukopenia_wbc_count_requirement",
        (LOINC_SYSTEM, "777-3"): "thrombocytopenia_platelet_count_requirement",
    }
)


class LocalEvidenceItem(TypedDict):
    source_type: Literal["mcp_fact"]
    source_name: str
    text: str
    value: object
    metadata: dict[str, object]


@dataclass(frozen=True)
class AdaptedObservation:
    patient_id: str
    observation_id: object
    full_url: object
    code: object
    code_system: object
    value: object
    unit: object
    unit_code: object
    unit_system: object
    effective_date: object
    issued: object
    status: object
    subject_reference: object
    encounter_reference: object
    comparator: object
    requirement_id: str | None
    evidence_id: str | None
    evaluator_unit: str | None
    measurement: NumericMeasurement | None
    evaluation: SimpleRequirementResult | None
    outcome: Literal["evaluated", "unsupported", "indeterminate"]
    reason: str | None
    value_quantity_metadata: dict[str, object]


def _requirement_for_code(
    code_system: object,
    code: object,
) -> EvidenceRequirement | None:
    if not isinstance(code_system, str) or not isinstance(code, str):
        return None

    requirement_id = LOINC_REQUIREMENT_MAP.get((code_system, code))
    if requirement_id is None:
        return None

    matches = [
        criterion.evidence_requirement
        for criterion in EULAR_ACR_2019.weighted_criteria
        if criterion.evidence_requirement.requirement_id == requirement_id
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Se esperaba un requisito único en la base de conocimiento: "
            f"{requirement_id!r}."
        )
    return matches[0]


def _evidence_id(patient_id: str, observation_id: object) -> str | None:
    if (
        not isinstance(observation_id, str)
        or not observation_id.strip()
    ):
        return None
    return f"mcp:get_lab_history:{patient_id}:{observation_id}"


def _get_comparator(observation: Mapping[str, object]) -> object:
    comparator = observation.get("comparator")
    if comparator is not None:
        return comparator

    quantity_metadata = observation.get("value_quantity_metadata")
    if isinstance(quantity_metadata, dict):
        return quantity_metadata.get("comparator")
    return None


def _make_evidence_item(
    patient_id: str,
    observation: Mapping[str, object],
    requirement_id: str | None,
    evaluator_unit: str | None,
    comparator: object,
) -> LocalEvidenceItem:
    observation_id = observation.get("observation_id")
    code = observation.get("code")
    code_system = observation.get("code_system")
    value = observation.get("value")
    unit = observation.get("unit")
    effective_date = observation.get("effective_date")
    value_text = (
        f"{comparator} {value}"
        if comparator is not None
        else str(value)
    )
    text_parts = [
        f"Observation {observation_id}",
        f"code {code_system}|{code}",
        f"value {value_text}",
    ]
    if unit is not None:
        text_parts.append(f"unit {unit}")
    if effective_date is not None:
        text_parts.append(f"effective {effective_date}")

    metadata: dict[str, object] = {
        "patient_id": patient_id,
        "observation_id": observation_id,
        "full_url": observation.get("full_url"),
        "code": code,
        "code_system": code_system,
        "value": value,
        "unit": unit,
        "unit_code": observation.get("unit_code"),
        "unit_system": observation.get("unit_system"),
        "evaluator_unit": evaluator_unit,
        "effective_date": effective_date,
        "issued": observation.get("issued"),
        "status": observation.get("status"),
        "subject_reference": observation.get("subject_reference"),
        "encounter_reference": observation.get("encounter_reference"),
        "comparator": comparator,
        "requirement_id": requirement_id,
    }
    quantity_metadata = observation.get("value_quantity_metadata")
    if isinstance(quantity_metadata, dict):
        metadata["value_quantity_metadata"] = dict(quantity_metadata)

    return {
        "source_type": "mcp_fact",
        "source_name": "get_lab_history",
        "text": "; ".join(text_parts),
        "value": value,
        "metadata": metadata,
    }


def evaluate_lab_observation(
    patient_id: str,
    observation: Mapping[str, object],
) -> tuple[AdaptedObservation, LocalEvidenceItem | None]:
    """Adapta y evalúa una observación sin agruparla con otras mediciones."""

    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError("patient_id debe ser una cadena no vacía.")
    if not isinstance(observation, Mapping):
        raise TypeError("observation debe ser un mapping.")

    observation_id = observation.get("observation_id")
    code = observation.get("code")
    code_system = observation.get("code_system")
    requirement = _requirement_for_code(code_system, code)
    requirement_id = (
        requirement.requirement_id
        if requirement is not None
        else None
    )
    evidence_id = _evidence_id(patient_id, observation_id)
    evidence_refs = (evidence_id,) if evidence_id is not None else ()
    comparator = _get_comparator(observation)
    unit_code = observation.get("unit_code")
    unit_system = observation.get("unit_system")
    unit_is_supported = (
        unit_system == UCUM_SYSTEM
        and unit_code == UCUM_COUNT_CODE
    )
    evaluator_unit = (
        NUMERIC_EVALUATOR_COUNT_UNIT
        if unit_is_supported
        else None
    )
    quantity_metadata = observation.get("value_quantity_metadata")
    preserved_quantity_metadata = (
        dict(quantity_metadata)
        if isinstance(quantity_metadata, dict)
        else {}
    )

    evaluation: SimpleRequirementResult | None = None
    measurement: NumericMeasurement | None = None
    outcome: Literal["evaluated", "unsupported", "indeterminate"]
    reason: str | None = None

    if requirement is None:
        outcome = "unsupported"
        if isinstance(code_system, str) and code_system != LOINC_SYSTEM:
            reason = "El sistema de codificación no está admitido."
        else:
            reason = "La combinación exacta de sistema y código no está admitida."
    else:
        if comparator is not None:
            evaluation = SimpleRequirementResult(
                requirement_id=requirement.requirement_id,
                status=EvaluationStatus.INDETERMINATE,
                evidence_refs=evidence_refs,
                reason=(
                    "La cantidad incluye comparator y no representa una "
                    "medición exacta."
                ),
            )
        elif not unit_is_supported:
            evaluation = SimpleRequirementResult(
                requirement_id=requirement.requirement_id,
                status=EvaluationStatus.INDETERMINATE,
                evidence_refs=evidence_refs,
                reason=(
                    "El sistema y el código de unidad deben coincidir "
                    "exactamente con la unidad UCUM admitida."
                ),
            )
        else:
            measurement = NumericMeasurement(
                requirement_id=requirement.requirement_id,
                value=observation.get("value"),
                unit=NUMERIC_EVALUATOR_COUNT_UNIT,
                evidence_refs=evidence_refs,
            )
            evaluation = evaluate_numeric_requirement(
                requirement,
                measurement,
            )

        if evaluation.status in {
            EvaluationStatus.INDETERMINATE,
            EvaluationStatus.UNKNOWN,
        }:
            outcome = "indeterminate"
            reason = evaluation.reason
        else:
            outcome = "evaluated"

    evidence_item = (
        _make_evidence_item(
            patient_id,
            observation,
            requirement_id,
            evaluator_unit,
            comparator,
        )
        if evidence_id is not None
        else None
    )
    adapted = AdaptedObservation(
        patient_id=patient_id,
        observation_id=observation_id,
        full_url=observation.get("full_url"),
        code=code,
        code_system=code_system,
        value=observation.get("value"),
        unit=observation.get("unit"),
        unit_code=unit_code,
        unit_system=unit_system,
        effective_date=observation.get("effective_date"),
        issued=observation.get("issued"),
        status=observation.get("status"),
        subject_reference=observation.get("subject_reference"),
        encounter_reference=observation.get("encounter_reference"),
        comparator=comparator,
        requirement_id=requirement_id,
        evidence_id=evidence_id,
        evaluator_unit=evaluator_unit,
        measurement=measurement,
        evaluation=evaluation,
        outcome=outcome,
        reason=reason,
        value_quantity_metadata=preserved_quantity_metadata,
    )
    return adapted, evidence_item


def _validate_response_identity(
    response: Mapping[str, object],
    patient_id: str,
    as_of: str | None,
) -> None:
    if "patient_id" not in response or response.get("patient_id") != patient_id:
        raise ValueError("La respuesta MCP no corresponde al paciente solicitado.")
    if "as_of" not in response or response.get("as_of") != as_of:
        raise ValueError("La respuesta MCP no corresponde al as_of solicitado.")


def _validate_observation_ids(
    observations: list[object],
) -> None:
    seen_ids: set[str] = set()
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise ValueError("Cada observación MCP debe ser un mapping.")
        observation_id = observation.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id.strip():
            continue
        if observation_id in seen_ids:
            raise ValueError(
                "La respuesta MCP contiene identificadores de observación "
                f"duplicados: {observation_id!r}."
            )
        seen_ids.add(observation_id)


def process_lab_history_response(
    response: Mapping[str, object],
    patient_id: str,
    as_of: str | None,
) -> dict[str, object]:
    """Valida la identidad de una respuesta MCP y adapta cada observación."""

    if not isinstance(response, Mapping):
        raise TypeError("response debe ser un mapping.")
    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError("patient_id debe ser una cadena no vacía.")

    _validate_response_identity(response, patient_id, as_of)
    warning = response.get("warning")
    limitations = response.get("limitations", [])
    recovery_issues = response.get("recovery_issues", [])
    safe_limitations = limitations if isinstance(limitations, list) else []
    safe_recovery_issues = (
        recovery_issues
        if isinstance(recovery_issues, list)
        else []
    )

    if "error" in response:
        return {
            "patient_id": patient_id,
            "as_of": as_of,
            "recovery_status": "error",
            "message": "La recuperación MCP no se completó correctamente.",
            "observations": [],
            "unsupported_observations": [],
            "indeterminate_observations": [],
            "evidence_registry": {},
            "warning": warning,
            "limitations": safe_limitations,
            "recovery_issues": safe_recovery_issues,
            "error": response.get("error"),
        }

    observations = response.get("observations")
    if not isinstance(observations, list):
        raise ValueError("La respuesta MCP debe incluir una lista observations.")
    _validate_observation_ids(observations)

    adapted_observations: list[AdaptedObservation] = []
    unsupported_observations: list[AdaptedObservation] = []
    indeterminate_observations: list[AdaptedObservation] = []
    evidence_registry: dict[str, LocalEvidenceItem] = {}

    for observation in observations:
        adapted, evidence_item = evaluate_lab_observation(
            patient_id,
            observation,
        )
        adapted_observations.append(adapted)
        if adapted.outcome == "unsupported":
            unsupported_observations.append(adapted)
        elif adapted.outcome == "indeterminate":
            indeterminate_observations.append(adapted)

        if adapted.evidence_id is not None and evidence_item is not None:
            if adapted.evidence_id in evidence_registry:
                raise ValueError(
                    "La respuesta MCP produciría referencias de evidencia "
                    f"duplicadas: {adapted.evidence_id!r}."
                )
            evidence_registry[adapted.evidence_id] = evidence_item

    return {
        "patient_id": patient_id,
        "as_of": as_of,
        "recovery_status": (
            "success_with_observations"
            if observations
            else "success_without_observations"
        ),
        "message": (
            None
            if observations
            else (
                "La consulta no devolvió observaciones; esto no implica "
                "ausencia de una alteración."
            )
        ),
        "observations": adapted_observations,
        "unsupported_observations": unsupported_observations,
        "indeterminate_observations": indeterminate_observations,
        "evidence_registry": evidence_registry,
        "warning": warning,
        "limitations": safe_limitations,
        "recovery_issues": safe_recovery_issues,
        "error": None,
    }


__all__ = [
    "AdaptedObservation",
    "LOINC_REQUIREMENT_MAP",
    "LocalEvidenceItem",
    "evaluate_lab_observation",
    "process_lab_history_response",
]
