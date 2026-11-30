"""Deterministic hematology evidence graph with a separate clinical LLM layer."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from typing import Any, Callable, TypedDict

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from langgraph.graph import END, START, StateGraph

from .fhir_evidence_adapter import process_lab_history_response
from .knowledge_base import CriterionDomain, EULAR_ACR_2019


HEMATOLOGY_LOINC_CODES = ("6690-2", "777-3")
ALLOWED_HEMATOLOGY_TOOLS = frozenset({"get_lab_history"})
MAX_MCP_CALLS = 3
MAX_MODEL_DECISIONS = 4
MAX_REPORT_REPAIRS = 1

INTERPRETATION_KEYS = (
    "evolution_interpretation",
    "possible_alternative_explanations",
    "additional_information_needed",
    "recommend_other_agents",
    "limitations",
)


class HematologyAgentState(TypedDict, total=False):
    patient_id: str
    as_of: str | None
    question: str
    clinical_objective: str
    messages: list[Any]
    tools_discovered: list[str]
    authorized_tools: list[str]
    restricted_tool_schema: list[dict[str, Any]]
    tools_requested: list[dict[str, Any]]
    tools_executed: list[dict[str, Any]]
    loinc_codes_consulted: list[str]
    observations: list[Any]
    evidence_registry: dict[str, dict[str, Any]]
    evidence_conflicts: list[dict[str, Any]]
    recovery_records: list[dict[str, Any]]
    errors: list[str]
    limitations: list[str]
    iterations: int
    model_decisions: int
    mcp_calls: int
    report_repairs: int
    interpretation_calls: int
    interpretation_repairs: int
    report: dict[str, Any]
    validation: dict[str, Any]
    execution_status: str
    max_mcp_calls: int
    max_model_decisions: int


def groq_completion_with_retry(**kwargs):
    from backend.multiagent_mcp import groq_completion_with_retry as completion

    return completion(**kwargs)


def _normalize_as_of(as_of: str | None) -> str | None:
    if as_of is None:
        return None
    if not isinstance(as_of, str):
        raise ValueError("as_of debe ser una fecha YYYY-MM-DD válida o None.")
    try:
        parsed = date.fromisoformat(as_of)
    except (TypeError, ValueError) as error:
        raise ValueError("as_of debe ser una fecha YYYY-MM-DD válida o None.") from error
    if parsed.isoformat() != as_of:
        raise ValueError("as_of debe tener formato normalizado YYYY-MM-DD.")
    return parsed.isoformat()


def validate_inputs(patient_id: str, as_of: str | None) -> dict[str, str | None]:
    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError("patient_id debe ser una cadena no vacía.")
    return {
        "patient_id": patient_id.strip(),
        "as_of": _normalize_as_of(as_of),
    }


def validate_tool_request(
    tool_name: object,
    arguments: object,
    patient_id: str,
    as_of: str | None,
    tools_discovered: Sequence[str] | None = None,
) -> dict[str, Any]:
    if tool_name != "get_lab_history":
        raise ValueError(f"Herramienta no autorizada para el agente hematológico: {tool_name!r}.")
    if tools_discovered is not None and tool_name not in tools_discovered:
        raise ValueError("get_lab_history no está disponible en el servidor MCP.")
    if not isinstance(arguments, Mapping):
        raise ValueError("Los argumentos de la herramienta deben ser un objeto.")
    extra = set(arguments) - {"loinc_codes"}
    if extra:
        raise ValueError(
            "El modelo no puede modificar patient_id/as_of ni agregar argumentos: "
            f"{sorted(extra)}."
        )
    codes = arguments.get("loinc_codes")
    if not isinstance(codes, list) or not codes:
        raise ValueError("loinc_codes debe ser una lista no vacía.")
    if any(not isinstance(code, str) for code in codes):
        raise ValueError("Todos los códigos LOINC deben ser cadenas.")
    unknown = [code for code in codes if code not in HEMATOLOGY_LOINC_CODES]
    if unknown:
        raise ValueError(f"Códigos LOINC no admitidos: {unknown}.")
    canonical = sorted(set(codes), key=HEMATOLOGY_LOINC_CODES.index)
    ids = validate_inputs(patient_id, as_of)
    return {"patient_id": ids["patient_id"], "loinc_codes": canonical, "as_of": ids["as_of"]}


def _response_message(response: Any) -> Any:
    if hasattr(response, "choices") and response.choices:
        return response.choices[0].message
    if isinstance(response, Mapping):
        choices = response.get("choices") or []
        if choices:
            choice = choices[0]
            return choice.get("message") if isinstance(choice, Mapping) else choice
    return response


def _get_tool_calls(response: Any) -> list[Any]:
    message = _response_message(response)
    calls = getattr(message, "tool_calls", None)
    if calls is None and isinstance(message, Mapping):
        calls = message.get("tool_calls")
    return list(calls or [])


def _get_message_content(response: Any) -> str:
    message = _response_message(response)
    content = getattr(message, "content", None)
    if content is None and isinstance(message, Mapping):
        content = message.get("content")
    return content if isinstance(content, str) else ""


def _tool_call_id(tool_call: Any, fallback: str) -> str:
    call_id = getattr(tool_call, "id", None)
    if call_id is None and isinstance(tool_call, Mapping):
        call_id = tool_call.get("id")
    return str(call_id).strip() if call_id else fallback


def _tool_call_parts(tool_call: Any) -> tuple[str, dict[str, Any]]:
    function = getattr(tool_call, "function", None)
    name = getattr(function, "name", None)
    arguments = getattr(function, "arguments", None)
    if isinstance(tool_call, Mapping):
        function = tool_call.get("function") or {}
        if isinstance(function, Mapping):
            name = function.get("name")
            arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise ValueError("Los argumentos tool_call no son JSON válido.") from error
    if not isinstance(arguments, dict):
        raise ValueError("Los argumentos tool_call deben ser un objeto.")
    return name, arguments


def _evidence_context(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"evidence_ref": ref, "text": item.get("text"), "metadata": item.get("metadata")}
        for ref, item in state.get("evidence_registry", {}).items()
    ]


def _model_context(state: Mapping[str, Any]) -> str:
    payload = {
        "patient_id": state["patient_id"],
        "as_of": state.get("as_of"),
        "clinical_objective": state.get("clinical_objective"),
        "codes_consulted": state.get("loinc_codes_consulted", []),
        "retrievals": state.get("recovery_records", []),
        "evidence": _evidence_context(state),
        "errors": state.get("errors", []),
        "mcp_calls_remaining": max(
            0, int(state.get("max_mcp_calls", MAX_MCP_CALLS)) - int(state.get("mcp_calls", 0))
        ),
    }
    return json.dumps(payload, ensure_ascii=False, default=str)


def _completion_message(response: Any) -> Mapping[str, Any]:
    message = _response_message(response)
    if isinstance(message, Mapping):
        return dict(message)
    tool_calls = [
        {
            "id": _tool_call_id(call, f"call-{index + 1}"),
            "type": "function",
            "function": {
                "name": getattr(getattr(call, "function", None), "name", None),
                "arguments": getattr(getattr(call, "function", None), "arguments", None),
            },
        }
        for index, call in enumerate(getattr(message, "tool_calls", None) or [])
    ]
    content = getattr(message, "content", None)
    result: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def _tool_output_message(call_id: str, content: Mapping[str, Any] | str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(content, ensure_ascii=False, default=str)
        if isinstance(content, Mapping) else content,
    }


def _decision_node(completion: Callable[..., Any], model: str):
    def decide(state: HematologyAgentState) -> HematologyAgentState:
        max_decisions = int(state.get("max_model_decisions", MAX_MODEL_DECISIONS))
        if state["model_decisions"] >= max_decisions:
            return {**state, "execution_status": "partial_limit",
                    "errors": state["errors"] + ["Se alcanzó el límite de decisiones del modelo."]}
        messages = list(state["messages"])
        if not messages:
            messages = [
                {"role": "system", "content":
                 "Agente hematológico aislado. Solicita get_lab_history usando solo "
                 "loinc_codes (6690-2 leucocitos, 777-3 plaquetas). No modifiques "
                 "identidad, corte temporal ni otros argumentos. No diagnostiques LES ni clasifiques."},
                {"role": "user", "content":
                 f"Objetivo: {state['clinical_objective']}\nConsulta: {state['question']}\n"
                 f"Contexto: {_model_context(state)}"},
            ]
        else:
            messages.append({"role": "user", "content": "Resultados recuperados:\n" + _model_context(state)})
        response = completion(
            _agent="hematology_agent",
            _context_parts=["system_instructions", "patient_context", "retrieved_evidence", "tool_schema"],
            model=model,
            messages=messages,
            tools=state["restricted_tool_schema"],
            tool_choice="auto",
            max_completion_tokens=700,
        )
        message = _completion_message(response)
        messages.append(message)
        return {**state, "messages": messages,
                "model_decisions": state["model_decisions"] + 1,
                "iterations": state["iterations"] + 1}
    return decide


def _decision_router(state: HematologyAgentState) -> str:
    if state.get("execution_status") == "partial_limit":
        return "report"
    message = state["messages"][-1] if state["messages"] else None
    calls = getattr(message, "tool_calls", None)
    if calls is None and isinstance(message, Mapping):
        calls = message.get("tool_calls")
    return "tools" if calls else "report"


def _effective_arguments_key(effective: Mapping[str, Any]) -> str:
    # Canonical code-set comparison is independent of caller order.
    canonical = dict(effective)
    canonical["loinc_codes"] = sorted(set(canonical["loinc_codes"]))
    return json.dumps(canonical, sort_keys=True, ensure_ascii=False)


def _execute_tools_node(client: Client):
    async def execute(state: HematologyAgentState) -> HematologyAgentState:
        message = state["messages"][-1]
        calls = getattr(message, "tool_calls", None)
        if calls is None and isinstance(message, Mapping):
            calls = message.get("tool_calls")
        calls = list(calls or [])

        messages = list(state["messages"])
        requested, executed = list(state["tools_requested"]), list(state["tools_executed"])
        registry = dict(state["evidence_registry"])
        observations, conflicts = list(state["observations"]), list(state["evidence_conflicts"])
        records, errors = list(state["recovery_records"]), list(state["errors"])
        limitations, consulted = list(state["limitations"]), list(state["loinc_codes_consulted"])
        mcp_calls = state["mcp_calls"]
        max_calls = int(state.get("max_mcp_calls", MAX_MCP_CALLS))
        seen = {_effective_arguments_key(call["effective_arguments"])
               for call in executed if "effective_arguments" in call}

        for index, call in enumerate(calls):
            call_id = _tool_call_id(call, f"call-{index + 1}")
            if mcp_calls >= max_calls:
                content = {"status": "rejected", "code": "mcp_call_limit",
                           "message": "Se alcanzó el límite configurado de llamadas MCP."}
                errors.append(content["message"])
                requested.append({"name": "get_lab_history", "tool_call_id": call_id,
                                  "proposed_arguments": {},
                                  "effective_arguments": None,
                                  "status": "rejected",
                                  "rejection_code": "mcp_call_limit"})
                messages.append(_tool_output_message(call_id, content))
                continue
            try:
                name, proposed = _tool_call_parts(call)
                effective = validate_tool_request(name, proposed, state["patient_id"],
                                                  state["as_of"], state["tools_discovered"])
            except (TypeError, ValueError) as error:
                content = {"status": "rejected", "code": "invalid_tool_request", "message": str(error)}
                errors.append(str(error))
                try:
                    _, proposed = _tool_call_parts(call)
                except (TypeError, ValueError):
                    proposed = {}
                requested.append({"name": "get_lab_history", "tool_call_id": call_id,
                                  "proposed_arguments": proposed,
                                  "effective_arguments": None,
                                  "status": "rejected",
                                  "rejection_code": "invalid_tool_request"})
                messages.append(_tool_output_message(call_id, content))
                continue
            key = _effective_arguments_key(effective)
            requested.append({"name": "get_lab_history", "tool_call_id": call_id,
                              "proposed_arguments": proposed,
                              "effective_arguments": effective,
                              "effective_arguments_key": key,
                              "status": "accepted"})
            if key in seen:
                content = {"status": "duplicate", "code": "duplicate_request",
                           "message": "Se omitió una consulta idéntica ya completada."}
                limitations.append(content["message"])
                messages.append(_tool_output_message(call_id, content))
                continue
            try:
                result = await client.call_tool("get_lab_history", effective)
                is_error = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
                result_data = getattr(result, "data", result)
                if hasattr(result_data, "model_dump"):
                    result_data = result_data.model_dump()
                if is_error:
                    result_data = {"patient_id": state["patient_id"], "as_of": state["as_of"],
                                   "observations": [],
                                   "error": {"code": "mcp_tool_error",
                                             "message": "La herramienta MCP informó is_error."}}
                    transport_code = "mcp_tool_error"
                else:
                    transport_code = None
            except Exception as error:
                result_data = {"patient_id": state["patient_id"], "as_of": state["as_of"],
                               "observations": [],
                               "error": {"code": "mcp_transport_error",
                                         "message": type(error).__name__}}
                transport_code = "mcp_transport_error"
                errors.append(f"Error de transporte MCP: {type(error).__name__}.")
            mcp_calls += 1
            executed.append({"name": "get_lab_history", "tool_call_id": call_id,
                             "effective_arguments": effective,
                             "effective_arguments_key": key,
                             "is_error": bool(result_data.get("error")),
                             "status": "executed"})
            seen.add(key)
            for code in effective["loinc_codes"]:
                if code not in consulted:
                    consulted.append(code)
            try:
                processed = process_lab_history_response(result_data, state["patient_id"], state["as_of"])
            except (TypeError, ValueError) as error:
                processed = {"recovery_status": "error", "observations": [],
                             "evidence_registry": {},
                             "error": {"code": "invalid_mcp_response", "message": str(error)}}
                errors.append(f"Respuesta MCP inválida: {error}")
            records.append({"tool_call_id": call_id,
                            "recovery_status": processed.get("recovery_status"),
                            "observation_count": len(processed.get("observations", [])),
                            "error": processed.get("error"),
                            "message": processed.get("message"),
                            "loinc_codes": effective["loinc_codes"]})
            for observation in processed.get("observations", []):
                observation_id = getattr(observation, "observation_id", None)
                if observation_id is not None and any(
                    getattr(existing, "observation_id", None) == observation_id
                    for existing in observations
                ):
                    continue
                observations.append(observation)
            for ref, evidence in processed.get("evidence_registry", {}).items():
                if ref not in registry:
                    registry[ref] = dict(evidence)
                elif registry[ref] != evidence:
                    conflicts.append({"evidence_ref": ref,
                                      "message": "Datos contradictorios; no se sobrescribió la evidencia."})
            error = processed.get("error")
            if error:
                code = error.get("code", transport_code or "recovery_error")
                message_text = f"Error de recuperación MCP ({code}): {error.get('message', '')}"
                errors.append(message_text)
                tool_content = {"status": "error", "code": code, "message": message_text}
            elif processed.get("recovery_status") == "success_without_observations":
                limitations.append("La consulta no devolvió observaciones; no implica normalidad.")
                tool_content = {"status": "success", "code": "success_without_observations",
                                "observation_count": 0}
            else:
                tool_content = {"status": "success",
                                "code": "success_with_observations",
                                "observation_count": len(processed.get("observations", []))}
            messages.append(_tool_output_message(call_id, tool_content))
        return {**state, "messages": messages, "tools_requested": requested,
                "tools_executed": executed, "loinc_codes_consulted": consulted,
                "evidence_registry": registry, "evidence_conflicts": conflicts,
                "observations": observations, "recovery_records": records,
                "errors": errors, "limitations": limitations, "mcp_calls": mcp_calls}
    return execute


def _status_for_observations(observations: Sequence[Any], requirement_id: str) -> str:
    statuses = []
    for item in observations:
        if getattr(item, "requirement_id", None) == requirement_id:
            evaluation = getattr(item, "evaluation", None)
            if evaluation is not None:
                statuses.append(evaluation.status.value)
    if "SATISFIED" in statuses:
        return "SATISFIED"
    if "INDETERMINATE" in statuses:
        return "INDETERMINATE"
    if "UNKNOWN" in statuses:
        return "UNKNOWN"
    if statuses and all(status == "NOT_SATISFIED" for status in statuses):
        return "NOT_SATISFIED"
    return "UNKNOWN"


def _finding_details(observations: Sequence[Any], requirement_id: str):
    refs, structured, reasons = [], [], []
    for item in observations:
        if getattr(item, "requirement_id", None) != requirement_id:
            continue
        evaluation = getattr(item, "evaluation", None)
        if evaluation is None:
            continue
        refs.extend(evaluation.evidence_refs)
        reasons.append(evaluation.reason)
        structured.append({
            "observation_id": getattr(item, "observation_id", None),
            "effective_date": getattr(item, "effective_date", None),
            "issued": getattr(item, "issued", None),
            "code": getattr(item, "code", None),
            "value": getattr(item, "value", None),
            "unit": getattr(item, "unit", None),
            "comparator": getattr(item, "comparator", None),
            "status": evaluation.status.value,
            "reason": evaluation.reason,
            "evidence_refs": list(evaluation.evidence_refs),
        })
    return list(dict.fromkeys(refs)), structured, list(dict.fromkeys(reasons))


def _parse_temporal(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        if len(text) == 10:
            parsed = datetime.combine(date.fromisoformat(text), datetime.min.time())
        else:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _sort_observations(observations: Sequence[Any]) -> list[Any]:
    dated = []
    uncertain = []
    for item in observations:
        parsed = _parse_temporal(getattr(item, "effective_date", None))
        if parsed is None:
            uncertain.append(item)
        else:
            dated.append((parsed, item))
    dated.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in dated] + uncertain


def _build_report(state: HematologyAgentState) -> dict[str, Any]:
    observations = state["observations"]
    registry = state["evidence_registry"]
    criteria = {
        c.evidence_requirement.requirement_id: c for c in EULAR_ACR_2019.weighted_criteria
        if c.domain is CriterionDomain.HEMATOLOGIC
    }
    findings, objective_findings = [], []
    for requirement_id in (
        "leukopenia_wbc_count_requirement",
        "thrombocytopenia_platelet_count_requirement",
    ):
        criterion = criteria[requirement_id]
        refs, structured, reasons = _finding_details(observations, requirement_id)
        status = _status_for_observations(observations, requirement_id)
        findings.append({
            "requirement_id": requirement_id,
            "criterion_id": criterion.criterion_id,
            "name": criterion.name,
            "numeric_status": status,
            "status": status,
            "evidence_refs": refs,
            "results": structured,
            "interpretation": "Resultado numérico determinista; no atribuido al LES.",
            "deterministic_reasons": reasons,
        })
        for result in structured:
            if result["status"] == "SATISFIED":
                objective_findings.append({
                    "requirement_id": requirement_id,
                    "observation_id": result["observation_id"],
                    "effective_date": result["effective_date"],
                    "numeric_status": "SATISFIED",
                    "evidence_refs": result["evidence_refs"],
                })

    latest = {}
    for code, label in (("6690-2", "leukocytes"), ("777-3", "platelets")):
        candidates = _sort_observations([
            item for item in observations if getattr(item, "code", None) == code
        ])
        if candidates:
            item = candidates[0]
            evaluation = getattr(item, "evaluation", None)
            latest[label] = {
                "observation_id": getattr(item, "observation_id", None),
                "effective_date": getattr(item, "effective_date", None),
                "value": getattr(item, "value", None),
                "unit": getattr(item, "unit", None),
                "numeric_status": evaluation.status.value if evaluation is not None else None,
                "evidence_refs": list(getattr(evaluation, "evidence_refs", ())),
            }

    max_calls = int(state.get("max_mcp_calls", MAX_MCP_CALLS))
    max_decisions = int(state.get("max_model_decisions", MAX_MODEL_DECISIONS))
    if state["mcp_calls"] >= max_calls or state["model_decisions"] >= max_decisions:
        execution_status = "partial_limit"
    elif state["errors"]:
        execution_status = "partial_errors"
    elif not observations:
        execution_status = "completed_no_observations"
    else:
        execution_status = "completed"

    report = {
        "patient_id": state["patient_id"],
        "as_of": state["as_of"],
        "objective": state["clinical_objective"],
        "query": state["question"],
        "agent": "isolated_hematology",
        "scope": "hematologic",
        "execution_status": execution_status,
        "codes_consulted": state["loinc_codes_consulted"],
        "tools_discovered": state["tools_discovered"],
        "authorized_tools": state["authorized_tools"],
        "tools_requested": state["tools_requested"],
        "tools_executed": state["tools_executed"],
        "historical_objective_findings": objective_findings,
        "historical_findings": findings,
        "findings": findings,
        "latest_results": latest,
        "evolution_interpretation": "",
        "possible_alternative_explanations": [],
        "additional_information_needed": "",
        "recommend_other_agents": [],
        "limitations": list(state["limitations"]) + [
            "Las mediciones no se atribuyen al LES.",
            "No se calcula puntuación EULAR/ACR ni se confirma lupus.",
        ] + list(state["errors"]),
        "errors": state["errors"],
        "evidence_conflicts": state["evidence_conflicts"],
        "evidence_registry": registry,
        "recovery_records": state["recovery_records"],
        "medical_review_required": True,
        "disclaimer": "Informe aislado: no realiza diagnóstico ni clasificación LES.",
        "iterations": state["iterations"],
        "model_decisions": state["model_decisions"],
        "mcp_calls": state["mcp_calls"],
        "report_repairs": state["report_repairs"],
        "interpretation_calls": int(state.get("interpretation_calls", 0)),
        "interpretation_repairs": int(state.get("interpretation_repairs", 0)),
        "deterministic_evaluations": [
            {
                "observation_id": getattr(item, "observation_id", None),
                "numeric_status": getattr(getattr(item, "evaluation", None), "status", None).value
                if getattr(item, "evaluation", None) is not None else None,
                "requirement_id": getattr(item, "requirement_id", None),
                "evidence_refs": list(getattr(getattr(item, "evaluation", None), "evidence_refs", ())),
            }
            for item in _sort_observations(observations)
        ],
        "interpretation": {
            "evolution_interpretation": "",
            "possible_alternative_explanations": [],
            "additional_information_needed": "",
            "recommend_other_agents": [],
            "limitations": [],
        },
    }
    return report


def _interpretation_contract() -> dict[str, Any]:
    return {
        "type": "object",
        "required": list(INTERPRETATION_KEYS),
        "additionalProperties": False,
        "properties": {
            "evolution_interpretation": {"type": "string"},
            "possible_alternative_explanations": {"type": "array", "items": {"type": "string"}},
            "additional_information_needed": {"type": "string"},
            "recommend_other_agents": {"type": "array", "items": {"type": "string"}},
            "limitations": {"type": "array", "items": {"type": "string"}},
        },
    }


def _parse_interpretation(content: str) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("La interpretación LLM no es JSON válido.") from error
    if not isinstance(value, Mapping):
        raise ValueError("La interpretación LLM debe ser un objeto JSON.")
    if set(value) != set(INTERPRETATION_KEYS):
        raise ValueError("La interpretación no cumple el contrato JSON completo.")
    if not isinstance(value["evolution_interpretation"], str):
        raise ValueError("evolution_interpretation debe ser una cadena.")
    if not isinstance(value["additional_information_needed"], str):
        raise ValueError("additional_information_needed debe ser una cadena.")
    for key in ("possible_alternative_explanations", "recommend_other_agents", "limitations"):
        if not isinstance(value[key], list) or any(not isinstance(item, str) for item in value[key]):
            raise ValueError(f"{key} debe ser una lista de cadenas.")
    return dict(value)


def _interpretation_node(completion: Callable[..., Any], model: str):
    def interpret(state: HematologyAgentState) -> HematologyAgentState:
        report = _build_report(state)
        safe_context = {
            key: report[key] for key in (
                "patient_id", "as_of", "objective", "codes_consulted",
                "historical_objective_findings", "historical_findings",
                "latest_results", "deterministic_evaluations",
                "limitations", "errors", "execution_status",
            )
        }
        try:
            response = completion(
                _agent="hematology_interpretation",
                model=model,
                messages=[
                    {"role": "system", "content":
                     "Produce solo JSON del contrato. Solo interpreta; no inventes hechos ni "
                     "modifiques estados numéricos, valores, fechas, unidades, identidad ni objetivo."
                     " Las limitaciones son clínicas; no atribuyas hechos no recuperados."},
                    {"role": "user", "content": json.dumps({
                        "contract": _interpretation_contract(),
                        "deterministic_report": safe_context,
                    }, ensure_ascii=False, default=str)},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=700,
            )
            content = _get_message_content(response)
        except Exception as error:
            content = ""
            interpretation_calls = int(state.get("interpretation_calls", 0)) + 1
            interpretation = {
                "evolution_interpretation": "",
                "possible_alternative_explanations": [],
                "additional_information_needed": "",
                "recommend_other_agents": [],
                "limitations": [
                    f"Interpretación no disponible por error del modelo: {type(error).__name__}"
                ],
            }
        interpretation_calls = int(state.get("interpretation_calls", 0)) + 1
        try:
            interpretation = _parse_interpretation(content)
        except ValueError as error:
            repair_used = int(state.get("interpretation_repairs", 0))
            if repair_used < 1:
                try:
                    repair_response = completion(
                        _agent="hematology_interpretation_repair",
                        model=model,
                        messages=[
                            {"role": "system", "content":
                             "Repara la interpretación exclusivamente como JSON válido "
                             "del contrato; no cambies hechos ni inventes datos."},
                            {"role": "user", "content": json.dumps({
                                "contract": _interpretation_contract(),
                                "deterministic_report": safe_context,
                                "validation_error": str(error),
                            }, ensure_ascii=False, default=str)},
                        ],
                        response_format={"type": "json_object"},
                        max_completion_tokens=700,
                    )
                    repair_content = _get_message_content(repair_response)
                    interpretation = _parse_interpretation(repair_content)
                    repair_used += 1
                    state["messages"] = list(state["messages"]) + [
                        {"role": "assistant", "content": repair_content},
                    ]
                except Exception as repair_error:
                    interpretation = {
                        "evolution_interpretation": "",
                        "possible_alternative_explanations": [],
                        "additional_information_needed": "",
                        "recommend_other_agents": [],
                        "limitations": [
                            f"Interpretación no disponible: {error}",
                            f"Reparación fallida: {repair_error}",
                        ],
                    }
                    repair_used += 1
            else:
                interpretation = {
                    "evolution_interpretation": "",
                    "possible_alternative_explanations": [],
                    "additional_information_needed": "",
                    "recommend_other_agents": [],
                    "limitations": [f"Interpretación no disponible: {error}"],
                }
            interpretation_calls += int(repair_used > int(state.get("interpretation_repairs", 0)))
            state["interpretation_repairs"] = repair_used
        report["interpretation"] = interpretation
        report["evolution_interpretation"] = interpretation["evolution_interpretation"]
        report["possible_alternative_explanations"] = interpretation["possible_alternative_explanations"]
        report["additional_information_needed"] = interpretation["additional_information_needed"]
        report["recommend_other_agents"] = interpretation["recommend_other_agents"]
        report["limitations"] = report["limitations"] + interpretation["limitations"]
        report["interpretation_calls"] = interpretation_calls
        report["interpretation_repairs"] = int(state.get("interpretation_repairs", 0))
        state["messages"] = list(state["messages"]) + [
            {"role": "assistant", "content": content},
        ]
        return {**state, "report": report,
                "interpretation_calls": interpretation_calls,
                "interpretation_repairs": int(state.get("interpretation_repairs", 0)),
                "model_decisions": state["model_decisions"],
                "iterations": state["iterations"] + 1,
                "report_repairs": state["report_repairs"]}
    return interpret


def validate_hematology_report(
    report: Mapping[str, Any],
    original_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required = [
        "patient_id", "as_of", "objective", "execution_status",
        "codes_consulted", "historical_findings", "latest_results",
        "evolution_interpretation", "possible_alternative_explanations",
        "additional_information_needed", "recommend_other_agents",
        "limitations", "evidence_registry", "medical_review_required",
        "deterministic_evaluations", "findings", "interpretation",
    ]
    missing = [field for field in required if field not in report]
    if missing:
        return {"ok": False, "errors":
                [f"Falta el campo requerido: {field}." for field in missing],
                "finding_count": 0}
    errors = []
    if not isinstance(report["interpretation"], Mapping):
        errors.append("interpretation debe ser un objeto.")
    else:
        try:
            _parse_interpretation(json.dumps(report["interpretation"], ensure_ascii=False))
        except (ValueError, TypeError) as error:
            errors.append(str(error))

    registry = report["evidence_registry"]
    if not isinstance(registry, Mapping):
        errors.append("evidence_registry debe ser un mapping.")
    else:
        for finding in report.get("findings", []):
            if not isinstance(finding, Mapping):
                errors.append("Cada finding debe ser un mapping.")
                continue
            for ref in finding.get("evidence_refs", []):
                if ref not in registry:
                    errors.append(f"Referencia inexistente: {ref}.")
            for result in finding.get("results", []):
                if not isinstance(result, Mapping):
                    continue
                result_refs = result.get("evidence_refs", [])
                for ref in result_refs:
                    if ref not in registry:
                        errors.append(f"Referencia anidada inexistente: {ref}.")
                    else:
                        evidence = registry[ref]
                        metadata = evidence.get("metadata", {}) if isinstance(evidence, Mapping) else {}
                        if result.get("observation_id") is not None:
                            if metadata.get("observation_id") != result.get("observation_id"):
                                errors.append("Referencia anidada no corresponde a la observación.")

    valid = {"SATISFIED", "NOT_SATISFIED", "UNKNOWN", "INDETERMINATE"}
    deterministic = {item.get("observation_id"): item
                     for item in report.get("deterministic_evaluations", [])
                     if isinstance(item, Mapping)}
    for finding in report.get("findings", []):
        if not isinstance(finding, Mapping):
            continue
        if finding.get("numeric_status") not in valid:
            errors.append("Estado numérico escrito por el informe no es determinista.")
        for result in finding.get("results", []):
            item = deterministic.get(result.get("observation_id"))
            if item is not None and result.get("status") != item.get("numeric_status"):
                errors.append("El informe modifica el estado numérico determinista.")
            if isinstance(result.get("value"), (dict, list)):
                errors.append("Valor objetivo no debe transformarse en estructura.")

    if original_state is not None:
        if report.get("patient_id") != original_state.get("patient_id"):
            errors.append("El informe modifica patient_id.")
        if report.get("as_of") != original_state.get("as_of"):
            errors.append("El informe modifica as_of.")
        if report.get("objective") != original_state.get("clinical_objective"):
            errors.append("El informe modifica el objetivo clínico.")
        expected_codes = sorted(set(original_state.get("loinc_codes_consulted", [])))
        actual_codes = sorted(set(report.get("codes_consulted", [])))
        if actual_codes != expected_codes:
            errors.append("El informe modifica los códigos consultados.")
        observation_map = {}
        for item in original_state.get("observations", []):
            observation_map[getattr(item, "observation_id", None)] = item
        for finding in report.get("findings", []):
            for result in finding.get("results", []):
                original = observation_map.get(result.get("observation_id"))
                if original is None:
                    if result.get("observation_id") is not None:
                        errors.append("El informe contiene una observación no recuperada.")
                    continue
                exact = {
                    "effective_date": getattr(original, "effective_date", None),
                    "issued": getattr(original, "issued", None),
                    "code": getattr(original, "code", None),
                    "value": getattr(original, "value", None),
                    "unit": getattr(original, "unit", None),
                    "comparator": getattr(original, "comparator", None),
                }
                for key, value in exact.items():
                    if key in result and result[key] != value:
                        errors.append(f"El informe modifica el hecho objetivo {key}.")

    return {"ok": not errors, "errors": errors,
            "finding_count": len(report.get("findings", []))}


def _validate_node(completion: Callable[..., Any] | None = None, model: str = "openai/gpt-oss-20b"):
    def validate(state: HematologyAgentState) -> HematologyAgentState:
        validation = validate_hematology_report(state["report"], state)
        if validation["ok"]:
            return {**state, "validation": validation,
                    "execution_status": state["report"]["execution_status"]}
        if state["report_repairs"] >= MAX_REPORT_REPAIRS:
            return {**state, "validation": validation, "execution_status": "failed_validation"}
        repaired = _build_report({**state, "report_repairs": state["report_repairs"] + 1})
        current_interpretation = state["report"].get("interpretation")
        if isinstance(current_interpretation, Mapping):
            repaired["interpretation"] = dict(current_interpretation)
            repaired["evolution_interpretation"] = repaired["interpretation"].get("evolution_interpretation", "")
            repaired["possible_alternative_explanations"] = repaired["interpretation"].get("possible_alternative_explanations", [])
            repaired["additional_information_needed"] = repaired["interpretation"].get("additional_information_needed", "")
            repaired["recommend_other_agents"] = repaired["interpretation"].get("recommend_other_agents", [])
            repaired["limitations"] = repaired["limitations"] + repaired["interpretation"].get("limitations", [])
        repaired_validation = validate_hematology_report(repaired, state)
        return {**state, "report": repaired, "validation": repaired_validation,
                "report_repairs": state["report_repairs"] + 1,
                "execution_status": repaired["execution_status"]
                if repaired_validation["ok"] else "failed_validation"}
    return validate


def _validate_router(state: HematologyAgentState) -> str:
    return END


async def create_hematology_agent_app(
    client: Client,
    *,
    completion: Callable[..., Any] | None = None,
    model: str = "openai/gpt-oss-20b",
    max_mcp_calls: int = MAX_MCP_CALLS,
    max_model_decisions: int = MAX_MODEL_DECISIONS,
):
    if max_mcp_calls < 1:
        raise ValueError("max_mcp_calls debe ser al menos 1.")
    if max_model_decisions < 1:
        raise ValueError("max_model_decisions debe ser al menos 1.")
    tools = await client.list_tools()
    discovered = [tool.name for tool in tools]
    if "get_lab_history" not in discovered:
        raise RuntimeError("El servidor MCP no publica get_lab_history.")
    restricted_schema = [{
        "type": "function",
        "function": {
            "name": "get_lab_history",
            "description": "Recupera histórico longitudinal de leucocitos y/o plaquetas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "loinc_codes": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(HEMATOLOGY_LOINC_CODES)},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                },
                "required": ["loinc_codes"],
                "additionalProperties": False,
            },
        },
    }]
    if completion is None:
        completion = groq_completion_with_retry

    graph = StateGraph(HematologyAgentState)
    graph.add_node("decide", _decision_node(completion, model))
    graph.add_node("execute_tools", _execute_tools_node(client))
    graph.add_node("interpret", _interpretation_node(completion, model))
    graph.add_node("validate", _validate_node(completion, model))

    graph.add_edge(START, "decide")
    graph.add_conditional_edges("decide", _decision_router,
                                {"tools": "execute_tools", "report": "interpret"})
    graph.add_edge("execute_tools", "decide")
    graph.add_edge("interpret", "validate")
    graph.add_edge("validate", END)
    app = graph.compile()

    async def invoke(patient_id: str, as_of: str | None = None, *,
                     question: str = "", clinical_objective: str = "") -> dict[str, Any]:
        ids = validate_inputs(patient_id, as_of)
        initial = {
            **ids,
            "question": question,
            "clinical_objective": clinical_objective or "Interpretar resultados hematológicos históricos.",
            "messages": [],
            "tools_discovered": discovered,
            "authorized_tools": ["get_lab_history"],
            "restricted_tool_schema": restricted_schema,
            "tools_requested": [],
            "tools_executed": [],
            "loinc_codes_consulted": [],
            "observations": [],
            "evidence_registry": {},
            "evidence_conflicts": [],
            "recovery_records": [],
            "errors": [],
            "limitations": [],
            "iterations": 0,
            "model_decisions": 0,
            "mcp_calls": 0,
            "report_repairs": 0,
            "interpretation_calls": 0,
            "interpretation_repairs": 0,
            "execution_status": "running",
            "max_mcp_calls": max_mcp_calls,
            "max_model_decisions": max_model_decisions,
        }
        return await app.ainvoke(initial)

    invoke.app = app
    invoke.available_tools = discovered
    invoke.authorized_tools = ["get_lab_history"]
    invoke.restricted_tool_schema = restricted_schema
    invoke.max_mcp_calls = max_mcp_calls
    invoke.max_model_decisions = max_model_decisions
    return invoke


async def run_hematology_agent(
    patient_id: str,
    as_of: str | None = None,
    *,
    question: str = "",
    clinical_objective: str = "",
    mcp_server_path: str | None = None,
    completion: Callable[..., Any] | None = None,
    model: str = "openai/gpt-oss-20b",
) -> dict[str, Any]:
    ids = validate_inputs(patient_id, as_of)
    from pathlib import Path
    backend_dir = Path(__file__).resolve().parent.parent
    server_path = mcp_server_path or str(backend_dir / "mcp_server.py")
    transport = StdioTransport(command=os.sys.executable, args=[server_path],
                               cwd=str(backend_dir), log_file=backend_dir / "mcp_server_log.txt")
    async with Client(transport, timeout=20) as client:
        invoke = await create_hematology_agent_app(client, completion=completion, model=model)
        return await invoke(ids["patient_id"], ids["as_of"],
                            question=question, clinical_objective=clinical_objective)


__all__ = [
    "HematologyAgentState",
    "HEMATOLOGY_LOINC_CODES",
    "MAX_MCP_CALLS",
    "MAX_MODEL_DECISIONS",
    "groq_completion_with_retry",
    "validate_inputs",
    "validate_tool_request",
    "create_hematology_agent_app",
    "run_hematology_agent",
    "validate_hematology_report",
]
