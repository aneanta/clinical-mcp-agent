from fastmcp import FastMCP

if __package__:
    from .fhir_repository import (
        get_lab_history as fhir_get_lab_history,
        get_lab_results as fhir_get_lab_results,
        get_medications as fhir_get_medications,
        get_patient as fhir_get_patient,
    )
else:
    from fhir_repository import (
        get_lab_history as fhir_get_lab_history,
        get_lab_results as fhir_get_lab_results,
        get_medications as fhir_get_medications,
        get_patient as fhir_get_patient,
    )


mcp = FastMCP("Servidor de pacientes")

_HISTORY_WARNING = (
    "La recuperación histórica no interpreta clínicamente los resultados: "
    "la ausencia de observaciones no implica ausencia de enfermedad; un "
    "comparator representa un valor censurado, no una medición exacta. "
    "La consulta no reconstruye versiones históricas de recursos corregidos "
    "posteriormente. Si se proporciona as_of, se filtran las fechas clínicas "
    "y de disponibilidad hasta ese límite UTC."
)

_HISTORY_ERROR_MESSAGES = {
    "patient_not_found": "No se encontró el paciente solicitado.",
    "patient_missing_in_bundle": (
        "No se pudo identificar al paciente solicitado dentro del Bundle."
    ),
    "source_unavailable": (
        "La fuente de datos FHIR seleccionada no está disponible."
    ),
    "ambiguous_patient_id": (
        "El identificador del paciente es ambiguo en la fuente consultada."
    ),
    "bundle_recovery_error": (
        "No se pudo leer o recuperar el Bundle solicitado."
    ),
}

_SUBJECT_RECOVERY_MESSAGES = {
    "subject_reference_unresolved": (
        "Se omitieron recursos cuyo sujeto no pudo resolverse."
    ),
    "subject_reference_ambiguous": (
        "Se omitieron recursos cuyo sujeto tenía una referencia ambigua."
    ),
}


def _safe_history_response(result):
    response = {
        "patient_id": result.get("patient_id"),
        "as_of": result.get("as_of"),
        "observations": result.get("observations", []),
        "warning": _HISTORY_WARNING,
    }

    error = result.get("error")
    if error:
        if isinstance(error, dict):
            code = error.get("code", "recovery_error")
        else:
            code = "recovery_error"
        response["observations"] = []
        response["error"] = {
            "code": code,
            "message": _HISTORY_ERROR_MESSAGES.get(
                code,
                "No se pudo completar la recuperación FHIR.",
            ),
        }
        return response

    if result.get("as_of") is not None:
        return response

    safe_exclusions = []
    for exclusion in result.get("excluded_observations", []):
        if not isinstance(exclusion, dict):
            continue
        reason = exclusion.get("reason")
        if reason not in {"unsupported_status", "unsupported_value_type"}:
            continue
        safe_exclusions.append(
            {
                "observation_id": exclusion.get("observation_id"),
                "reason": reason,
            }
        )

    safe_recovery_issues = []
    for issue in result.get("recovery_issues", []):
        if not isinstance(issue, dict):
            continue
        reason = issue.get("reason")
        message = _SUBJECT_RECOVERY_MESSAGES.get(reason)
        if message:
            safe_recovery_issues.append(
                {
                    "reason": reason,
                    "message": message,
                }
            )

    response["excluded_observations"] = safe_exclusions
    response["recovery_issues"] = safe_recovery_issues
    response["limitations"] = [
        {
            "observation_id": limitation.get("observation_id"),
            "reason": limitation.get("reason"),
        }
        for limitation in result.get("limitations", [])
        if isinstance(limitation, dict)
    ]
    return response


@mcp.tool
def get_patient(patient_id: str) -> dict:
    """Obtiene los datos generales de un paciente."""

    result = fhir_get_patient(patient_id)

    if "error" in result:
        return result

    # Mantenemos exactamente la interfaz
    # que ya esperaba el sistema.
    return {
        "name": result["name"],
        "age": result["age"]
    }


@mcp.tool
def get_medications(patient_id: str) -> dict:
    """Obtiene la medicación actual de un paciente."""

    return fhir_get_medications(patient_id)


@mcp.tool
def get_lab_results(patient_id: str) -> dict:
    """Obtiene los últimos resultados de laboratorio de un paciente."""

    return fhir_get_lab_results(patient_id)


@mcp.tool
def get_lab_history(
    patient_id: str,
    loinc_codes: list[str],
    as_of: str | None = None,
) -> dict:
    """Recupera observaciones analíticas longitudinales mediante códigos LOINC.

    ``loinc_codes`` selecciona los códigos exactos; ``as_of`` limita la
    recuperación por fecha clínica y disponibilidad. La herramienta no
    interpreta clínicamente los resultados, y la ausencia de observaciones
    no implica ausencia de enfermedad. Si una cantidad incluye ``comparator``,
    su valor es censurado y no debe tratarse como una medición exacta. La
    recuperación no reconstruye versiones históricas de recursos corregidos.
    """

    result = fhir_get_lab_history(
        patient_id,
        loinc_codes,
        as_of,
    )
    return _safe_history_response(result)


if __name__ == "__main__":
    mcp.run()