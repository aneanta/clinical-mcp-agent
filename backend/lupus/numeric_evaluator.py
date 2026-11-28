"""Evaluación numérica determinista de un subconjunto de requisitos.

Este módulo evalúa una medición individual, no colecciones históricas,
pacientes ni episodios clínicos. No determina atribución al LES, no evalúa
criterios clínicos completos y no recupera ni valida recursos FHIR. Tampoco
comprueba que las referencias existan en Evidence Registry.

Las unidades se reconocen mediante coincidencia exacta con las variantes
enumeradas en los mapas de conversión. Las referencias aportadas se conservan
sin verificar su existencia.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Final

from .knowledge_base import (
    ComparisonOperator,
    EvidenceRequirement,
    ThresholdRequirement,
)
from .requirement_evaluator import EvaluationStatus, SimpleRequirementResult


@dataclass(frozen=True)
class NumericMeasurement:
    """Una medición numérica individual asociada explícitamente a un requisito."""

    requirement_id: str
    value: Decimal | int | float | str | None
    unit: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.requirement_id, str) or not self.requirement_id.strip():
            raise ValueError("requirement_id debe ser una cadena no vacía.")
        if not isinstance(self.evidence_refs, tuple):
            raise TypeError("evidence_refs debe ser una tupla inmutable.")
        if not all(isinstance(reference, str) for reference in self.evidence_refs):
            raise TypeError("Cada evidence_ref debe ser una cadena.")


# Los exponentes indican la potencia de diez que se aplica exactamente a Decimal.
_COUNT_UNIT_EXPONENTS: Final = MappingProxyType(
    {
        "cells/µL": 0,
        "cells/uL": 0,
        "cells/μL": 0,
        "células/µL": 0,
        "cells/mm³": 0,
        "cells/mm^3": 0,
        "cells/mm3": 0,
        "células/mm³": 0,
        "10³/µL": 3,
        "10^3/µL": 3,
        "10^3/uL": 3,
        "10⁹/L": 3,
        "10^9/L": 3,
    }
)

_TEMPERATURE_UNIT_EXPONENTS: Final = MappingProxyType({"°C": 0})

_PROTEINURIA_UNIT_EXPONENTS: Final = MappingProxyType(
    {
        "g/24 h": 0,
        "mg/24 h": -3,
    }
)

_SUPPORTED_REQUIREMENTS: Final = MappingProxyType(
    {
        "fever_temperature_requirement": _TEMPERATURE_UNIT_EXPONENTS,
        "leukopenia_wbc_count_requirement": _COUNT_UNIT_EXPONENTS,
        "thrombocytopenia_platelet_count_requirement": _COUNT_UNIT_EXPONENTS,
        "proteinuria_24_hour_measurement": _PROTEINURIA_UNIT_EXPONENTS,
    }
)

# mg/dL se reconoce solo para explicar que expresa concentración y no una
# cantidad excretada durante 24 horas; no se convierte ni se acepta.
_KNOWN_UNITS: Final = frozenset(
    unit
    for unit_map in _SUPPORTED_REQUIREMENTS.values()
    for unit in unit_map
) | {"mg/dL"}


def _result(
    requirement_id: str,
    status: EvaluationStatus,
    evidence_refs: tuple[str, ...] = (),
    reason: str = "",
) -> SimpleRequirementResult:
    return SimpleRequirementResult(
        requirement_id=requirement_id,
        status=status,
        evidence_refs=evidence_refs,
        reason=reason,
    )


def _as_nonnegative_decimal(value: object) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        parsed = value
    elif isinstance(value, (int, float, str)):
        try:
            parsed = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None
    else:
        return None

    if not parsed.is_finite() or parsed < 0:
        return None
    return parsed


def _scale_by_power_of_ten(value: Decimal, exponent: int) -> Decimal:
    """Ajusta el exponente de Decimal sin redondear el coeficiente."""

    sign, digits, current_exponent = value.as_tuple()
    return Decimal((sign, digits, current_exponent + exponent))


def _compare(
    value: Decimal,
    threshold: Decimal,
    operator: ComparisonOperator,
) -> bool:
    if operator is ComparisonOperator.GREATER_THAN:
        return value > threshold
    if operator is ComparisonOperator.LESS_THAN:
        return value < threshold
    raise NotImplementedError(
        f"El operador numérico {operator.value!r} no está soportado."
    )


def _validate_requirement(
    requirement: EvidenceRequirement,
) -> tuple[ThresholdRequirement, MappingProxyType]:
    if not isinstance(requirement, EvidenceRequirement):
        raise TypeError("requirement debe ser EvidenceRequirement.")
    if requirement.operator is not None or requirement.components:
        raise ValueError("Este evaluador solo acepta requisitos simples.")
    if requirement.required_count is not None:
        raise ValueError("Un requisito simple no puede tener required_count.")

    unit_exponents = _SUPPORTED_REQUIREMENTS.get(requirement.requirement_id)
    if unit_exponents is None:
        raise NotImplementedError(
            f"El requisito {requirement.requirement_id!r} no está soportado."
        )
    if not isinstance(requirement.threshold, ThresholdRequirement):
        raise ValueError(
            f"El requisito {requirement.requirement_id!r} no tiene un umbral válido."
        )
    return requirement.threshold, unit_exponents


def evaluate_numeric_requirement(
    requirement: EvidenceRequirement,
    measurement: NumericMeasurement | None,
) -> SimpleRequirementResult:
    """Evalúa una medición individual usando el umbral guardado en la base.

    La asociación medición-requisito es explícita mediante ``requirement_id``.
    No se interpretan descripciones ni se infieren tipos de evidencia.
    """

    threshold, unit_exponents = _validate_requirement(requirement)
    if measurement is not None and not isinstance(measurement, NumericMeasurement):
        raise TypeError("measurement debe ser NumericMeasurement o None.")
    if measurement is None:
        return _result(
            requirement.requirement_id,
            EvaluationStatus.UNKNOWN,
            reason="No se proporcionó una medición.",
        )
    if measurement.requirement_id != requirement.requirement_id:
        raise ValueError(
            f"La medición corresponde a {measurement.requirement_id!r}, "
            f"no a {requirement.requirement_id!r}."
        )
    if measurement.value is None:
        return _result(
            requirement.requirement_id,
            EvaluationStatus.UNKNOWN,
            measurement.evidence_refs,
            "La medición no contiene un valor.",
        )

    value = _as_nonnegative_decimal(measurement.value)
    if value is None:
        return _result(
            requirement.requirement_id,
            EvaluationStatus.INDETERMINATE,
            measurement.evidence_refs,
            "El valor no es un número finito, no negativo y válido.",
        )

    unit = measurement.unit
    if not isinstance(unit, str) or unit not in unit_exponents:
        if isinstance(unit, str) and unit in _KNOWN_UNITS:
            if unit == "mg/dL":
                reason = (
                    "mg/dL expresa concentración y no cantidad excretada en "
                    "24 horas; no es una unidad compatible."
                )
            else:
                reason = "La unidad es conocida, pero incompatible con el requisito."
        else:
            reason = "La unidad no está reconocida por la lista admitida."
        return _result(
            requirement.requirement_id,
            EvaluationStatus.INDETERMINATE,
            measurement.evidence_refs,
            reason,
        )

    if not any(reference.strip() for reference in measurement.evidence_refs):
        return _result(
            requirement.requirement_id,
            EvaluationStatus.INDETERMINATE,
            measurement.evidence_refs,
            "La medición no tiene una referencia de evidencia válida.",
        )

    normalized_value = _scale_by_power_of_ten(
        value,
        unit_exponents[unit],
    )
    try:
        threshold_value = Decimal(threshold.value)
    except (InvalidOperation, ValueError) as error:
        raise ValueError(
            f"El umbral del requisito {requirement.requirement_id!r} no es numérico."
        ) from error
    if not threshold_value.is_finite():
        raise ValueError(
            f"El umbral del requisito {requirement.requirement_id!r} no es finito."
        )

    is_satisfied = _compare(
        normalized_value,
        threshold_value,
        threshold.operator,
    )
    status = (
        EvaluationStatus.SATISFIED
        if is_satisfied
        else EvaluationStatus.NOT_SATISFIED
    )
    return _result(
        requirement.requirement_id,
        status,
        measurement.evidence_refs,
        (
            f"Medición normalizada y comparada con el umbral de la base de "
            f"conocimiento usando el operador {threshold.operator.value}."
        ),
    )


__all__ = [
    "NumericMeasurement",
    "evaluate_numeric_requirement",
]
