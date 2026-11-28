"""Evaluación lógica determinista de árboles de requisitos de evidencia.

El evaluador opera solo sobre estados previamente asignados a requisitos simples.
No interpreta descripciones, umbrales, unidades ni requisitos clínicos adicionales.

Limitaciones para futuras integraciones:
- El llamador debe proporcionar resultados de un único paciente y un contexto clínico coherente.
- Los criterios pueden cumplirse en momentos distintos, pero este módulo no decide si
  las evidencias pertenecen al mismo episodio ni combina episodios clínicos.
- Un resultado SATISFIED solo representa la combinación lógica de este árbol. No
  demuestra que se cumpla un criterio EULAR/ACR completo: no evalúa requisitos
  adicionales, temporalidad ni atribución clínica.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from .knowledge_base import EvidenceRequirement, LogicalOperator


class EvaluationStatus(str, Enum):
    """Estado de evaluación de un requisito simple o compuesto."""

    SATISFIED = "SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    UNKNOWN = "UNKNOWN"
    INDETERMINATE = "INDETERMINATE"


@dataclass(frozen=True)
class SimpleRequirementResult:
    """Resultado previamente evaluado de una hoja del árbol."""

    requirement_id: str
    status: EvaluationStatus
    evidence_refs: tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.requirement_id, str) or not self.requirement_id.strip():
            raise ValueError("requirement_id debe ser una cadena no vacía.")
        if not isinstance(self.status, EvaluationStatus):
            raise TypeError("status debe ser un valor de EvaluationStatus.")
        if not isinstance(self.evidence_refs, tuple):
            raise TypeError("evidence_refs debe ser una tupla inmutable.")
        if not all(isinstance(reference, str) for reference in self.evidence_refs):
            raise TypeError("Cada evidence_ref debe ser una cadena.")
        if not isinstance(self.reason, str):
            raise TypeError("reason debe ser una cadena.")


@dataclass(frozen=True)
class RequirementEvaluationResult:
    """Resultado de un nodo con sus componentes evaluados, si los tiene."""

    requirement_id: str
    status: EvaluationStatus
    evidence_refs: tuple[str, ...]
    reason: str
    components: tuple[RequirementEvaluationResult, ...] = ()


def _validate_requirement_tree(
    root: EvidenceRequirement,
) -> tuple[EvidenceRequirement, ...]:
    """Valida la forma del árbol y devuelve sus nodos en orden de recorrido."""

    nodes: list[EvidenceRequirement] = []
    seen_ids: set[str] = set()

    def visit(node: EvidenceRequirement) -> None:
        if not isinstance(node, EvidenceRequirement):
            raise TypeError("Todos los componentes deben ser EvidenceRequirement.")
        if not isinstance(node.requirement_id, str) or not node.requirement_id.strip():
            raise ValueError("Cada requisito debe tener un requirement_id no vacío.")
        if node.requirement_id in seen_ids:
            raise ValueError(
                f"requirement_id duplicado en el árbol: {node.requirement_id!r}."
            )
        seen_ids.add(node.requirement_id)
        nodes.append(node)

        if not isinstance(node.components, tuple):
            raise TypeError("components debe ser una tupla inmutable.")

        if node.operator is None:
            if node.components:
                raise ValueError(
                    f"El requisito simple {node.requirement_id!r} no puede tener componentes."
                )
            if node.required_count is not None:
                raise ValueError(
                    f"El requisito simple {node.requirement_id!r} no puede tener required_count."
                )
            return

        if not isinstance(node.operator, LogicalOperator):
            raise ValueError(
                f"Operador lógico inválido en {node.requirement_id!r}."
            )
        if not node.components:
            raise ValueError(
                f"El requisito compuesto {node.requirement_id!r} no puede estar vacío."
            )

        if node.operator is LogicalOperator.AT_LEAST:
            if (
                not isinstance(node.required_count, int)
                or isinstance(node.required_count, bool)
                or not 1 <= node.required_count <= len(node.components)
            ):
                raise ValueError(
                    f"required_count inválido en {node.requirement_id!r}; "
                    "debe estar entre 1 y el número de componentes."
                )
        elif node.required_count is not None:
            raise ValueError(
                f"required_count solo se permite con AT_LEAST ({node.requirement_id!r})."
            )

        for component in node.components:
            visit(component)

    if not isinstance(root, EvidenceRequirement):
        raise TypeError("requirement debe ser EvidenceRequirement.")
    visit(root)
    return tuple(nodes)


def _validate_simple_results(
    simple_results: Mapping[str, SimpleRequirementResult],
) -> dict[str, SimpleRequirementResult]:
    if not isinstance(simple_results, Mapping):
        raise TypeError("simple_results debe ser un mapping.")

    validated: dict[str, SimpleRequirementResult] = {}
    for key, result in simple_results.items():
        if not isinstance(key, str):
            raise TypeError("Las claves de simple_results deben ser cadenas.")
        if not isinstance(result, SimpleRequirementResult):
            raise TypeError(
                "simple_results solo puede contener SimpleRequirementResult."
            )
        if key != result.requirement_id:
            raise ValueError(
                f"La clave {key!r} no coincide con requirement_id "
                f"{result.requirement_id!r}."
            )
        validated[key] = result
    return validated


def _combine_statuses(
    operator: LogicalOperator,
    statuses: tuple[EvaluationStatus, ...],
    required_count: int | None,
) -> EvaluationStatus:
    if operator is LogicalOperator.ALL_OF:
        if all(status is EvaluationStatus.SATISFIED for status in statuses):
            return EvaluationStatus.SATISFIED
        if EvaluationStatus.NOT_SATISFIED in statuses:
            return EvaluationStatus.NOT_SATISFIED
        if EvaluationStatus.INDETERMINATE in statuses:
            return EvaluationStatus.INDETERMINATE
        return EvaluationStatus.UNKNOWN

    if operator is LogicalOperator.ANY_OF:
        if EvaluationStatus.SATISFIED in statuses:
            return EvaluationStatus.SATISFIED
        if all(status is EvaluationStatus.NOT_SATISFIED for status in statuses):
            return EvaluationStatus.NOT_SATISFIED
        if EvaluationStatus.INDETERMINATE in statuses:
            return EvaluationStatus.INDETERMINATE
        return EvaluationStatus.UNKNOWN

    satisfied_count = sum(
        status is EvaluationStatus.SATISFIED
        for status in statuses
    )
    still_possible_count = sum(
        status is not EvaluationStatus.NOT_SATISFIED
        for status in statuses
    )

    if required_count is None:
        raise ValueError("AT_LEAST requiere required_count.")
    if satisfied_count >= required_count:
        return EvaluationStatus.SATISFIED
    if still_possible_count < required_count:
        return EvaluationStatus.NOT_SATISFIED
    if EvaluationStatus.INDETERMINATE in statuses:
        return EvaluationStatus.INDETERMINATE
    return EvaluationStatus.UNKNOWN


def _unique_evidence_refs(
    references: tuple[str, ...],
) -> tuple[str, ...]:
    """Elimina duplicados manteniendo el orden de las referencias de entrada."""

    return tuple(dict.fromkeys(references))


def evaluate_requirement(
    requirement: EvidenceRequirement,
    simple_results: Mapping[str, SimpleRequirementResult],
) -> RequirementEvaluationResult:
    """Evalúa un árbol usando únicamente resultados previos de sus hojas simples.

    Los resultados proporcionados para IDs de nodos compuestos se rechazan: el
    estado de esos nodos siempre se deriva recursivamente de sus componentes.
    """

    nodes = _validate_requirement_tree(requirement)
    results = _validate_simple_results(simple_results)
    composite_ids = {
        node.requirement_id
        for node in nodes
        if node.operator is not None
    }
    supplied_composite_ids = composite_ids.intersection(results)
    if supplied_composite_ids:
        composite_id = sorted(supplied_composite_ids)[0]
        raise ValueError(
            f"No se admite un resultado directo para el nodo compuesto "
            f"{composite_id!r}."
        )

    def evaluate_node(node: EvidenceRequirement) -> RequirementEvaluationResult:
        if node.operator is None:
            simple_result = results.get(node.requirement_id)
            if simple_result is None:
                return RequirementEvaluationResult(
                    requirement_id=node.requirement_id,
                    status=EvaluationStatus.UNKNOWN,
                    evidence_refs=(),
                    reason="No hay un resultado de entrada para este requisito.",
                )
            return RequirementEvaluationResult(
                requirement_id=node.requirement_id,
                status=simple_result.status,
                evidence_refs=_unique_evidence_refs(simple_result.evidence_refs),
                reason=simple_result.reason,
            )

        component_results = tuple(
            evaluate_node(component)
            for component in node.components
        )
        status = _combine_statuses(
            node.operator,
            tuple(component.status for component in component_results),
            node.required_count,
        )
        evidence_refs = _unique_evidence_refs(
            tuple(
                reference
                for component in component_results
                for reference in component.evidence_refs
            )
        )
        reason = (
            f"Estado {status.value} derivado mediante {node.operator.value}; "
            "consulte los resultados individuales de los componentes para "
            "distinguir evidencias satisfechas, no satisfechas o pendientes."
        )
        return RequirementEvaluationResult(
            requirement_id=node.requirement_id,
            status=status,
            evidence_refs=evidence_refs,
            reason=reason,
            components=component_results,
        )

    return evaluate_node(requirement)


__all__ = [
    "EvaluationStatus",
    "RequirementEvaluationResult",
    "SimpleRequirementResult",
    "evaluate_requirement",
]
