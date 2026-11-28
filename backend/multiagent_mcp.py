import os
import asyncio
import sys
import json
import re
import time
import threading
import unicodedata


from pathlib import Path
from typing import TypedDict, Literal

from groq import Groq, RateLimitError, BadRequestError

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from langgraph.graph import StateGraph, START, END

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.pretty import Pretty
from rich.markdown import Markdown
from rich.rule import Rule

from dotenv import load_dotenv

load_dotenv()


# ============================================================
# CONFIGURACIÓN
# ============================================================

console = Console()

groq_client = Groq(
    api_key=os.environ["GROQ_API_KEY"]
)

GROQ_MODEL = "qwen/qwen3.8-27b"
PLANNER_MODEL = "openai/gpt-oss-20b"
CLINICAL_MODEL = "openai/gpt-oss-20b"
GROQ_ITPM_LIMIT = int(os.getenv("GROQ_ITPM_LIMIT", "7000"))
GROQ_ITPM_WINDOW_SECONDS = 60


class GroqInputBudgetError(RuntimeError):
    pass


class GroqInputTokenBudget:
    def __init__(self, limit: int, window_seconds: int = 60):
        if limit <= 0:
            raise ValueError("El límite ITPM debe ser mayor que cero.")
        self.limit = limit
        self.window_seconds = window_seconds
        self._requests = {}
        self._lock = threading.Lock()

    def reserve(self, model: str, tokens: int):
        if tokens > self.limit:
            raise GroqInputBudgetError(
                f"El prompt estimado ({tokens} tokens) supera el presupuesto "
                f"individual de entrada ({self.limit} tokens)."
            )

        while True:
            now = time.monotonic()
            with self._lock:
                requests = self._requests.setdefault(model, [])
                requests[:] = [
                    request
                    for request in requests
                    if now - request[0] < self.window_seconds
                ]
                used_tokens = sum(request[1] for request in requests)
                if used_tokens + tokens <= self.limit:
                    reservation = [now, tokens]
                    requests.append(reservation)
                    return reservation
                wait_seconds = max(
                    0.05,
                    self.window_seconds - (now - requests[0][0]) + 0.05
                )

            console.print(
                f"[yellow]Presupuesto ITPM agotado para {model}; "
                f"esperando {wait_seconds:.1f}s antes de enviar otra llamada.[/yellow]"
            )
            time.sleep(wait_seconds)

    def reconcile(self, model: str, reservation, reported_tokens):
        if not isinstance(reported_tokens, int) or reported_tokens < 0:
            return
        with self._lock:
            requests = self._requests.get(model, [])
            if reservation in requests:
                reservation[1] = reported_tokens


groq_input_token_budget = GroqInputTokenBudget(
    GROQ_ITPM_LIMIT,
    GROQ_ITPM_WINDOW_SECONDS
)


def estimate_groq_input_tokens(kwargs):
    prompt_payload = {
        key: kwargs[key]
        for key in ("messages", "response_format", "tools", "tool_choice")
        if key in kwargs
    }
    serialized = json.dumps(
        prompt_payload,
        ensure_ascii=False,
        default=str
    )
    message_count = len(kwargs.get("messages", []))
    return (len(serialized.encode("utf-8")) + 2) // 3 + message_count * 4


def is_groq_input_budget_error(error):
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(
            getattr(error, "response", None),
            "status_code",
            None
        )
    error_text = str(error).casefold()
    return (
        status_code == 413
        or (
            "input" in error_text
            and "tokens per minute" in error_text
        )
        or "itpm" in error_text
    )


def get_reported_input_tokens_from_error(error):
    body = getattr(error, "body", None)
    token_keys = {
        "input_tokens",
        "prompt_tokens",
        "requested_input_tokens",
        "requested_tokens",
        "tokens_requested",
    }

    def find_token_count(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.casefold() in token_keys and isinstance(item, int):
                    return item
                nested = find_token_count(item)
                if nested is not None:
                    return nested
        elif isinstance(value, list):
            for item in value:
                nested = find_token_count(item)
                if nested is not None:
                    return nested
        return None

    reported_tokens = find_token_count(body)
    if reported_tokens is not None:
        return reported_tokens

    error_text = str(error)
    patterns = (
        r"\b(?:requested|request(?:ed)?|input tokens?)\D{0,40}(\d{3,})",
        r"\b(\d{3,})\s+(?:input\s+)?tokens?\s+(?:requested|in input)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, error_text, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def groq_completion_with_retry(**kwargs):
    max_attempts = 3
    agent = kwargs.pop("_agent", "unspecified")
    context_parts = kwargs.pop("_context_parts", [])

    # Opción interna nuestra. Se elimina para no enviársela a Groq.
    fallback_to_json_object = kwargs.pop(
        "fallback_to_json_object",
        False
    )

    if kwargs.get("model") == "qwen/qwen3.8-27b":
        current_max_tokens = kwargs.get(
            "max_completion_tokens"
        )

        if (
            current_max_tokens is None
            or current_max_tokens > 900
        ):
            kwargs["max_completion_tokens"] = 900

    model = kwargs.get("model", "unknown")

    for attempt in range(max_attempts):
        estimated_tokens = estimate_groq_input_tokens(kwargs)
        prompt_chars = len(json.dumps(
            {
                key: kwargs[key]
                for key in (
                    "messages",
                    "response_format",
                    "tools",
                    "tool_choice"
                )
                if key in kwargs
            },
            ensure_ascii=False,
            default=str
        ))
        try:
            reservation = groq_input_token_budget.reserve(
                model,
                estimated_tokens
            )
        except GroqInputBudgetError:
            console.print(
                f"[red]GROQ_CALL blocked agent={agent} model={model} "
                f"prompt_chars={prompt_chars} "
                f"estimated_input_tokens={estimated_tokens} "
                f"reported_input_tokens=unavailable retries=0 "
                f"context_parts={','.join(context_parts)}[/red]"
            )
            raise

        try:
            response = groq_client.chat.completions.create(
                **kwargs
            )

            usage = getattr(response, "usage", None)
            reported_tokens = getattr(usage, "prompt_tokens", None)
            if not isinstance(reported_tokens, int) or reported_tokens < 0:
                reported_tokens = None
            groq_input_token_budget.reconcile(
                model,
                reservation,
                reported_tokens
            )
            console.print(
                f"[dim]GROQ_CALL agent={agent} model={model} "
                f"prompt_chars={prompt_chars} "
                f"estimated_input_tokens={estimated_tokens} "
                f"reported_input_tokens={reported_tokens if reported_tokens is not None else 'unavailable'} "
                f"retries={attempt} "
                f"context_parts={','.join(context_parts)}[/dim]"
            )
            return response

        except BadRequestError as e:
            if is_groq_input_budget_error(e):
                reported_tokens = get_reported_input_tokens_from_error(e)
                console.print(
                    f"[red]GROQ_CALL rejected agent={agent} model={model} "
                    f"prompt_chars={prompt_chars} "
                    f"status={getattr(e, 'status_code', 'unknown')} "
                    f"estimated_input_tokens={estimated_tokens} "
                    f"reported_input_tokens={reported_tokens if reported_tokens is not None else 'unavailable'} "
                    f"retries={attempt} "
                    f"context_parts={','.join(context_parts)}; "
                    f"no immediate retry.[/red]"
                )
                raise GroqInputBudgetError(
                    "Groq rechazó la llamada por límite de tokens de entrada; "
                    "no se reintentó sin cambios."
                ) from e

            # Si Groq falla intentando validar el JSON Schema,
            # hacemos fallback automático a JSON Object Mode.
            if (
                fallback_to_json_object
                and "json_validate_failed" in str(e)
                and kwargs.get("response_format", {}).get("type")
                == "json_schema"
            ):
                console.print(
                    "[yellow]"
                    "Groq no ha podido generar el JSON Schema estricto. "
                    "Reintentando automáticamente con JSON Object Mode..."
                    "[/yellow]"
                )

                kwargs["response_format"] = {
                    "type": "json_object"
                }

                # Solo hacemos este fallback una vez.
                fallback_to_json_object = False

                continue

            console.print(
                f"[red]GROQ_CALL failed agent={agent} model={model} "
                f"prompt_chars={prompt_chars} "
                f"estimated_input_tokens={estimated_tokens} "
                f"reported_input_tokens=unavailable retries={attempt} "
                f"context_parts={','.join(context_parts)}[/red]"
            )
            raise

        except RateLimitError as e:
            if is_groq_input_budget_error(e):
                reported_tokens = get_reported_input_tokens_from_error(e)
                console.print(
                    f"[red]GROQ_CALL rejected agent={agent} model={model} "
                    f"prompt_chars={prompt_chars} "
                    f"status={getattr(e, 'status_code', 'unknown')} "
                    f"estimated_input_tokens={estimated_tokens} "
                    f"reported_input_tokens={reported_tokens if reported_tokens is not None else 'unavailable'} "
                    f"retries={attempt} "
                    f"context_parts={','.join(context_parts)}; "
                    f"no immediate retry.[/red]"
                )
                raise GroqInputBudgetError(
                    "Groq rechazó la llamada por límite ITPM; "
                    "no se reintentó sin cambios."
                ) from e
            if attempt == max_attempts - 1:
                console.print(
                    f"[red]GROQ_CALL failed agent={agent} model={model} "
                    f"prompt_chars={prompt_chars} "
                    f"estimated_input_tokens={estimated_tokens} "
                    f"reported_input_tokens=unavailable retries={attempt} "
                    f"context_parts={','.join(context_parts)}[/red]"
                )
                raise

            wait_seconds = 3 * (attempt + 1)

            console.print(
                f"[yellow]Límite temporal de Groq para agent={agent}; "
                f"prompt_chars={prompt_chars} "
                f"estimated_input_tokens={estimated_tokens} "
                f"reported_input_tokens=unavailable retries={attempt + 1} "
                f"context_parts={','.join(context_parts)} "
                f"espera={wait_seconds}s.[/yellow]"
            )

            time.sleep(wait_seconds)
        except Exception as e:
            if is_groq_input_budget_error(e):
                reported_tokens = get_reported_input_tokens_from_error(e)
                console.print(
                    f"[red]GROQ_CALL rejected agent={agent} model={model} "
                    f"prompt_chars={prompt_chars} "
                    f"status={getattr(e, 'status_code', 'unknown')} "
                    f"estimated_input_tokens={estimated_tokens} "
                    f"reported_input_tokens={reported_tokens if reported_tokens is not None else 'unavailable'} "
                    f"retries={attempt} "
                    f"context_parts={','.join(context_parts)}; "
                    f"no immediate retry.[/red]"
                )
                raise GroqInputBudgetError(
                    "Groq rechazó la llamada por tamaño o límite de tokens "
                    "de entrada; no se reintentó sin cambios."
                ) from e
            console.print(
                f"[red]GROQ_CALL failed agent={agent} model={model} "
                f"prompt_chars={prompt_chars} "
                f"estimated_input_tokens={estimated_tokens} "
                f"reported_input_tokens=unavailable retries={attempt} "
                f"context_parts={','.join(context_parts)}[/red]"
            )
            raise

# ============================================================
# STATE
# ============================================================

class RouterState(TypedDict):
    question: str
    conversation_history: list[dict]
    evidence_registry: dict[str, "EvidenceItem"]
    patient_id: str | None
    route: str
    required_data: list[str]
    mcp_data_required: bool
    mcp_planner_ran: bool
    patient_context: dict
    mcp_tool_cache: dict[str, object]
    completed_mcp_tools: list[str]
    mcp_tool_call_rounds: int
    missing_data: list[str]
    validation_ok: bool
    retry_count: int
    symptom_analysis: dict
    symptom_validation_ok: bool
    symptom_retry_count: int
    clinical_analysis: dict
    response_integrity_ok: bool
    clinical_validation_ok: bool
    clinical_validation_issues: list[str]
    clinical_retry_count: int
    clinical_structure_retry_count: int
    symptom_validation_issues: list[str]
    clinical_claims: "ClinicalClaims"
    clinical_claim_proposals: "ClinicalClaimProposals"
    legacy_validation_issues: list[str]
    semantic_validator_retry_count: int
    semantic_validator_json_failed: bool
    semantic_validation_ok: bool
    semantic_validation_issues: list[str]
    semantic_response_retry_safe: bool
    response: str


ClaimType = Literal[
    "fact",
    "hypothesis",
    "question",
    "additional_information",
]

ClaimOrigin = Literal[
    "user",
    "mcp",
    "conversation",
    "model",
]


class EvidenceItem(TypedDict):
    source_type: Literal[
        "user_fact",
        "mcp_fact",
        "conversation_reference",
    ]
    source_name: str
    text: str
    value: object
    metadata: dict[str, object]


class Claim(TypedDict):
    text: str
    claim_type: ClaimType
    origin: ClaimOrigin
    evidence_refs: list[str]


class ClinicalClaims(TypedDict):
    known_facts: list[Claim]
    clinical_reasoning: list[Claim]
    additional_information: list[Claim]


class MCPFactSelection(TypedDict):
    evidence_refs: list[str]


class UserFactSelection(TypedDict):
    text: str


class AdditionalInformationSelection(TypedDict):
    kind: Literal["question", "additional_information"]
    text: str
    evidence_refs: list[str]


class ClinicalReasoningSelection(TypedDict):
    text: str
    evidence_refs: list[str]


class ClinicalClaimProposals(TypedDict):
    known_facts: list[MCPFactSelection | UserFactSelection]
    clinical_reasoning: list[ClinicalReasoningSelection]
    additional_information: list[AdditionalInformationSelection]


class NormalizedMCPFactSelection(TypedDict):
    origin: Literal["mcp"]
    evidence_refs: list[str]


class NormalizedUserFactSelection(TypedDict):
    origin: Literal["user"]
    text: str
    evidence_refs: list[str]


class NormalizedClinicalClaimProposals(TypedDict):
    known_facts: list[NormalizedMCPFactSelection | NormalizedUserFactSelection]
    clinical_reasoning: list[Claim]
    additional_information: list[Claim]


# ============================================================
# ORQUESTADOR
# ============================================================

def format_conversation_history(history: list[dict]) -> str:
    entries = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if (
            not isinstance(role, str)
            or role not in {"user", "assistant"}
            or not isinstance(content, str)
        ):
            continue
        label = "USUARIO" if role == "user" else "ASISTENTE"
        entries.append(f"{label}: {content}")
    return "\n".join(entries)


def compact_prompt_evidence_registry(
    evidence_registry,
    include_conversation_text=True
):
    compact_registry = {}
    for ref, evidence in evidence_registry.items():
        compact_item = {
            "source_type": evidence["source_type"],
            "source_name": evidence["source_name"],
        }
        if (
            evidence["source_type"] == "mcp_fact"
            or (
                include_conversation_text
                and evidence["source_type"] == "conversation_reference"
            )
        ):
            compact_item["text"] = evidence["text"]
        if evidence["source_type"] == "conversation_reference":
            compact_item["metadata"] = evidence["metadata"]
        compact_registry[ref] = compact_item
    return compact_registry


def build_semantic_validation_context(state):
    evidence_registry = state.get("evidence_registry", {})
    clinical_analysis = state.get("clinical_analysis", {})
    clinical_claims = state.get("clinical_claims", {})
    compact_claims = {
        field: [
            (
                {
                    "claim_type": claim["claim_type"],
                    "origin": claim["origin"],
                    "evidence_refs": claim["evidence_refs"],
                }
                if (
                    field == "known_facts"
                    and claim.get("origin") == "mcp"
                )
                else claim
            )
            for claim in clinical_claims.get(field, [])
        ]
        for field in (
            "known_facts",
            "clinical_reasoning",
            "additional_information",
        )
    }
    return {
        "question": state.get("question", ""),
        "patient_context": state.get("patient_context", {}),
        "symptom_analysis": state.get("symptom_analysis", {}),
        "clinical_claims": compact_claims,
        "evidence_refs": {
            ref: {
                "source_type": evidence["source_type"],
                "source_name": evidence["source_name"],
            }
            for ref, evidence in evidence_registry.items()
        },
        "conversation_history": format_conversation_history(
            state.get("conversation_history", [])
        ),
        "response": clinical_analysis.get(
            "response",
            state.get("response", "")
        ),
    }


def normalize_evidence_key(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "unknown"


def build_evidence_registry(
    question: str,
    conversation_history: list[dict],
    patient_context: dict
) -> dict[str, EvidenceItem]:
    registry: dict[str, EvidenceItem] = {
        "user:current": {
            "source_type": "user_fact",
            "source_name": "user_question",
            "text": question,
            "value": question,
            "metadata": {"turn": "current"},
        }
    }

    for index, item in enumerate(conversation_history):
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        role = item.get("role")
        if not isinstance(content, str) or role not in {"user", "assistant"}:
            continue
        registry[f"conversation:history:{index}"] = {
            "source_type": "conversation_reference",
            "source_name": "conversation_history",
            "text": content,
            "value": content,
            "metadata": {"role": role, "index": index},
        }

    if not isinstance(patient_context, dict):
        return registry

    patient_data = patient_context.get("get_patient", {})
    if isinstance(patient_data, dict):
        for field, value in patient_data.items():
            if value is None or isinstance(value, (dict, list)):
                continue
            field_key = normalize_evidence_key(str(field))
            if field_key == "error":
                continue
            label = {
                "age": "Edad",
                "name": "Nombre",
            }.get(field_key, str(field))
            suffix = " años" if field_key == "age" else ""
            registry[f"mcp:get_patient:{field_key}"] = {
                "source_type": "mcp_fact",
                "source_name": "get_patient",
                "text": f"{label}: {value}{suffix}",
                "value": value,
                "metadata": {"field": str(field)},
            }

    medication_data = patient_context.get("get_medications", {})
    medications = (
        medication_data.get("medications", [])
        if isinstance(medication_data, dict)
        else []
    )
    if isinstance(medications, list):
        for index, medication in enumerate(medications):
            if not isinstance(medication, str) or not medication.strip():
                continue
            registry[f"mcp:get_medications:{index}"] = {
                "source_type": "mcp_fact",
                "source_name": "get_medications",
                "text": medication,
                "value": medication,
                "metadata": {"index": index},
            }

    lab_data = patient_context.get("get_lab_results", {})
    lab_results = (
        lab_data.get("lab_results", {})
        if isinstance(lab_data, dict)
        else {}
    )
    if isinstance(lab_results, dict):
        for lab_name, result in lab_results.items():
            field_key = normalize_evidence_key(str(lab_name))
            if field_key == "error":
                continue
            if isinstance(result, dict):
                value = result.get("value")
                if value is None:
                    continue
                text = f"{lab_name}: {value}"
                unit = result.get("unit")
                if unit is not None:
                    text += f" {unit}"
                reference_range = result.get("reference_range")
                if reference_range is not None:
                    text += f" (reference range: {reference_range})"
                result_date = result.get("date")
                if result_date is not None:
                    text += f" (date: {result_date})"
                metadata = {
                    key: result.get(key)
                    for key in ("unit", "reference_range", "date")
                    if key in result
                }
            else:
                value = result
                if value is None:
                    continue
                text = f"{lab_name}: {result}"
                metadata = {}
            registry[f"mcp:get_lab_results:{field_key}"] = {
                "source_type": "mcp_fact",
                "source_name": "get_lab_results",
                "text": text,
                "value": value,
                "metadata": metadata,
            }

    return registry


def is_new_clinical_statement(question: str) -> bool:
    normalized = unicodedata.normalize("NFD", question.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return bool(re.search(
        r"\b(?:(?:el|la|mi)\s+)?paciente\s+"
        r"(?:(?:\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
        r"[0-9a-f]{4}-[0-9a-f]{12})\s+)?"
        r"(?:dice|refiere|indica|comenta|senala|nota|describe|"
        r"presenta|tiene|siente|experimenta|comenzo|empezo)\b"
        r"|(?:^|[.!?]\s+)(?:dice|refiere|indica|comenta|senala)\s+que\b"
        r"|\b(?:ahora|tambien)\s+(?:tengo|tiene|presenta|siento|nota|refiere)\b"
        r"|\b(?:tengo|presento|siento|noto)\s+(?:un|una|el|la)?\s*"
        r"(?:nuevo\s+|nueva\s+)?(?:dolor|mareo|fiebre|fatiga|"
        r"sintoma|sintomas|debilidad|nauseas?)\b"
        r"|\b(?:presion|tension)\s+arterial"
        r"(?:\s+(?:es|esta en|de|marca))?\s+\d{2,3}\s*/\s*\d{2,3}\b"
        r"|\bno\s+(?:ha|he|habia)\s+(?:perdido|perdida)\s+"
        r"(?:el\s+)?conocimiento\b",
        normalized
    ))


def is_clinical_assessment_request(question: str) -> bool:
    normalized = unicodedata.normalize("NFD", question.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return bool(re.search(
        r"\b(?:mareo|debilidad|nauseas?|vomitos?|dolor|fiebre|fatiga|"
        r"sed|disnea|tos|palpitaciones|sintomas?)\b"
        r"|\b(?:que\s+podria\s+(?:explicar|causar)|"
        r"que\s+(?:informacion|datos)\s+(?:adicional(?:es)?|seria\s+util)|"
        r"que\s+preguntas?\s+(?:le\s+)?harias?|"
        r"preguntas?\s+al\s+paciente|"
        r"valora\w*|interpret\w*|razonamiento\s+clinico|"
        r"hipotesis(?:\s+clinicas?)?|diagnosticos?\s+diferenciales?)\b",
        normalized
    ))


def is_explicit_conversational_followup(question: str, history: list[dict]) -> bool:
    if not format_conversation_history(history) or is_new_clinical_statement(question):
        return False

    normalized = unicodedata.normalize("NFD", question.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return bool(re.search(
        r"\b(?:esas?\s+preguntas|cual(?:es)?\s+de\s+(?:ellas|esas|estos|estas)|"
        r"cual(?:es)?\s+de\s+(?:las?\s+)?(?:posibilidades?|opciones?|preguntas?)"
        r"\s+(?:anteriores|mencionadas|propuestas|sugeridas)|"
        r"a\s+que\s+te\s+refieres|"
        r"por\s+que|eso|esto|lo\s+anterior|lo\s+que\s+"
        r"(?:dijiste|mencionaste|recomendaste)|respuesta\s+anterior)\b",
        normalized
    ))


def router(state: RouterState):

    question = state["question"]
    conversation_history = state.get("conversation_history", [])
    history = format_conversation_history(
        conversation_history
    )
    history_context = (
        f"\n\nHISTORIAL PREVIO (solo para resolver referencias):\n{history}"
        if history else ""
    )

    has_new_clinical_statement = is_new_clinical_statement(question)

    if has_new_clinical_statement and state.get("patient_id"):
        route = "datos_y_clinico"
    elif has_new_clinical_statement:
        route = "clinico"
    elif is_explicit_conversational_followup(question, conversation_history):
        route = "seguimiento"
    elif is_clinical_assessment_request(question) and state.get("patient_id"):
        route = "datos_y_clinico"
    elif is_clinical_assessment_request(question):
        route = "clinico"
    else:
        response = groq_completion_with_retry(
            _agent="router",
            _context_parts=["system_instructions", "question", "conversation_history"],
            model=GROQ_MODEL,
            messages=[
            {
                "role": "system",
                "content": (
                    "Eres el orquestador de un sistema multiagente médico. "
                    "Tu única tarea es decidir qué ruta debe seguir la petición. "

                    "Debes responder EXACTAMENTE con una de estas cuatro opciones: "
                    "'datos', 'clinico', 'datos_y_clinico' o 'seguimiento'. "

                    "REGLAS: "

                    "1. Prioriza la intención clínica: si el usuario describe síntomas "
                    "o hallazgos, pide valoración o interpretación, hipótesis, información "
                    "clínica adicional o preguntas que hacer al paciente, la ruta debe ser "
                    "'clinico' o 'datos_y_clinico', nunca 'datos'. "

                    "2. Usa 'datos_y_clinico' si además de esa intención clínica el usuario "
                    "pide usar datos almacenados del paciente o identifica un paciente "
                    "concreto cuyos datos son necesarios para valorar el caso. "

                    "3. Usa 'clinico' para síntomas o preguntas clínicas generales que "
                    "puedan responderse sin recuperar datos de un paciente identificado. "

                    "4. Reserva 'datos' para consultas puramente informativas sobre datos "
                    "existentes, como edad, nombre, medicación o resultados, sin pedir "
                    "valoración, interpretación ni razonamiento clínico. "

                    "Clasifica la petición actual. Usa el historial únicamente para "
                    "resolver referencias como 'eso', 'esas preguntas' o 'el mismo paciente'; "
                    "no uses hechos de mensajes anteriores para añadir fuentes de datos. "
                    "Solo conserva la ruta 'datos' si la consulta es exclusivamente informativa "
                    "y no contiene una solicitud clínica. "
                    "Si el usuario pide priorizar o elegir entre preguntas clínicas sugeridas "
                    "anteriormente y no solicita datos del paciente, usa 'clinico'. "
                    "Usa 'seguimiento' cuando la pregunta actual dependa claramente de una "
                    "respuesta previa, haga referencia a ella (por ejemplo 'esas preguntas', "
                    "'eso', 'lo anterior', 'cuál de ellas' o 'por qué') y no aporte síntomas "
                    "ni hechos clínicos nuevos. Si el turno actual aporta información nueva "
                    "sobre el paciente o sus síntomas, no uses 'seguimiento': usa el flujo "
                    "clínico normal. Disponer de un identificador de paciente conocido "
                    "no implica por sí mismo que debas consultar datos. "

                    "EJEMPLOS: "

                    "'¿Qué medicación toma el paciente 482?' -> datos. "

                    "'Un paciente presenta sed y fatiga. ¿Qué información sería "
                    "útil recopilar?' -> clinico. "

                    "'El paciente 482 presenta sed y fatiga. Teniendo en cuenta "
                    "su edad, medicación y resultados, ¿qué información sería útil recopilar?' "
                    "-> datos_y_clinico. "

                    "No expliques tu decisión. "
                    "Devuelve solamente el nombre de la ruta."
                )
            },
            {
                "role": "user",
                "content": (
                    f"PREGUNTA ACTUAL:\n{question}{history_context}"
                    if history else question
                )
            }
            ]
        )

        route = response.choices[0].message.content.strip().lower()

    print("DEBUG ROUTER:", route)
    # VISUALIZACIÓN DEL ROUTER
    route_names = {
        "datos": "Agente de datos",
        "clinico": "Agente clínico",
        "datos_y_clinico": "Datos → Clínico",
        "seguimiento": "Seguimiento conversacional"
    }

    console.print()
    console.print(
        Panel(
            f"[bold]Ruta seleccionada:[/bold] "
            f"[cyan]{route_names.get(route, route)}[/cyan]\n\n"
            f"[dim]Código de ruta: {route}[/dim]",
            title="🧠 ORQUESTADOR",
            border_style="cyan"
        )
    )

    return {
        "route": route
    }


def conversation_followup_agent(state: RouterState):
    history = format_conversation_history(
        state.get("conversation_history", [])
    )
    structured_context = {
        key: state[key]
        for key in ("patient_context", "symptom_analysis", "clinical_analysis")
        if state.get(key)
    }

    response = groq_completion_with_retry(
        _agent="conversation_followup_agent",
        _context_parts=[
            "system_instructions",
            "question",
            "conversation_history",
            "patient_context",
            "symptom_analysis",
            "clinical_analysis",
        ],
        model=GROQ_MODEL,
        max_completion_tokens=500,
        messages=[
            {
                "role": "system",
                "content": (
                    "Responde únicamente a la pregunta de seguimiento actual usando el "
                    "historial y el contexto estructurado proporcionados. "
                    "Trata el historial como contexto conversacional, no como una fuente "
                    "nueva o verificada de hechos clínicos. No conviertas mensajes previos "
                    "del asistente en hechos del paciente, no inventes síntomas, antecedentes, "
                    "diagnósticos ni datos, y no añadas recomendaciones clínicas o tratamientos. "
                    "No atribuyas a ningún medicamento clases farmacológicas, indicaciones, "
                    "mecanismos, efectos fisiológicos ni causalidad con síntomas si no aparecen "
                    "en una fuente farmacológica explícita disponible en este turno. "
                    "Puedes mencionar literalmente un nombre y preguntar por cambios de dosis "
                    "o temporalidad, sin inferir propiedades a partir del medicamento. "
                    "No presentes como hecho un síntoma no aportado por el usuario; si hace "
                    "falta, pregunta explícitamente y de forma hipotética por él. "
                    "Puedes seleccionar, resumir o explicar brevemente contenido ya presente "
                    "en la conversación. Si preguntan cuál de varias preguntas anteriores "
                    "harías primero, elige una de las preguntas realmente listadas en el historial "
                    "y explica la elección sin atribuir nuevos hechos al paciente. "
                    "Si no hay información suficiente para resolver la referencia, dilo "
                    "brevemente y pide una aclaración."
                )
            },
            {
                "role": "user",
                "content": (
                    f"PREGUNTA ACTUAL:\n{state['question']}\n\n"
                    f"HISTORIAL DE CONVERSACIÓN:\n{history}\n\n"
                    "CONTEXTO ESTRUCTURADO DISPONIBLE PARA ESTE TURNO:\n"
                    f"{json.dumps(structured_context, ensure_ascii=False, default=str)}"
                )
            }
        ]
    )

    answer = response.choices[0].message.content
    answer = answer.strip() if isinstance(answer, str) else ""
    issues = (
        validate_medication_properties(
            {"response": answer},
            state.get("patient_context", {})
        )
        + validate_unreported_symptoms(
            {"response": answer},
            state["question"]
        )
    )
    if issues:
        return {
            "response": (
                "No puedo confirmar esa afirmación clínica con la información "
                "disponible. No se han aportado datos que respalden propiedades "
                "farmacológicas ni síntomas nuevos."
            )
        }
    return {
        "response": answer
    }


# ============================================================
# Planificador
# ============================================================

def planner(state: RouterState):

    console.print()
    console.print(
        Panel(
            "[bold]Planificando qué datos son necesarios...[/bold]",
            title="🗺️ PLANNER",
            border_style="yellow"
        )
    )

    response = groq_completion_with_retry(
        _agent="planner",
        _context_parts=["system_instructions", "question", "output_schema"],
        model=PLANNER_MODEL,
        reasoning_effort="low",
        reasoning_format="hidden",
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "planner_output",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "required_data": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "get_patient",
                                    "get_medications",
                                    "get_lab_results"
                                ]
                            }
                        }
                    },
                    "required": [
                        "required_data"
                    ],
                    "additionalProperties": False
                }
            }
        },

        messages=[
            {
                "role": "system",
                "content": (
                    "Eres el planificador de un sistema multiagente médico. "
                    "Tu única tarea es decidir qué fuentes de datos MCP son estrictamente "
                    "necesarias para responder a la petición actual. "

                    "FUENTES DISPONIBLES: "

                    "get_patient contiene únicamente datos generales del paciente, "
                    "como nombre y edad. "

                    "get_medications contiene la medicación actual del paciente. "

                    "get_lab_results contiene los resultados de laboratorio del paciente. "

                    "REGLAS DE SELECCIÓN: "

                    "1. Selecciona únicamente las fuentes estrictamente necesarias para la consulta. "
                    "No recuperes información por si pudiera resultar útil. "

                    "2. El hecho de que la consulta mencione un paciente concreto o incluya "
                    "su identificador NO significa que debas seleccionar get_patient. "

                    "3. Selecciona get_patient solamente cuando para responder sea relevante "
                    "conocer datos generales como la edad o el nombre del paciente. "

                    "4. Selecciona get_medications cuando el usuario pregunte por la medicación, "
                    "pida tenerla en cuenta, pregunte por posibles efectos relacionados con ella "
                    "o cuando la medicación sea necesaria para responder a la consulta. "

                    "5. Selecciona get_lab_results cuando el usuario pregunte por análisis, "
                    "resultados de laboratorio, valores analíticos o pida explícitamente "
                    "tener en cuenta sus resultados de laboratorio. "

                    "6. NO selecciones get_lab_results automáticamente solo porque la consulta "
                    "contenga síntomas o requiera razonamiento clínico. "

                    "7. Puedes usar el historial únicamente para identificar qué fuentes "
                    "MCP podrían ser relevantes al reevaluar el caso actual. "
                    "El historial no es evidencia clínica, no confirma que los datos sigan "
                    "vigentes y nunca debe copiarse a los datos del paciente. "
                    "Recupera de nuevo por MCP/FHIR cualquier dato histórico que sea necesario. "

                    "8. Si el usuario especifica qué información desea que se tenga en cuenta, "
                    "limita el plan a esas fuentes salvo que otra fuente sea claramente imprescindible. "

                    "9. Si una fuente no aporta información necesaria para responder, no la selecciones. "

                    "EJEMPLOS: "

                    "'¿Qué medicación toma el paciente X?' "
                    "-> required_data: ['get_medications']. "

                    "'¿Qué edad tiene el paciente X?' "
                    "-> required_data: ['get_patient']. "

                    "'¿Cuáles son los últimos resultados de laboratorio del paciente X?' "
                    "-> required_data: ['get_lab_results']. "

                    "'El paciente X presenta mareo. Teniendo en cuenta su medicación actual, "
                    "¿qué información adicional sería útil conocer?' "
                    "-> required_data: ['get_medications']. "

                    "'El paciente X presenta mareo. Teniendo en cuenta sus últimos análisis, "
                    "¿qué información adicional sería útil conocer?' "
                    "-> required_data: ['get_lab_results']. "

                    "'El paciente X presenta mareo y debilidad. Teniendo en cuenta su edad, "
                    "medicación y resultados de laboratorio, ¿qué información adicional sería útil conocer?' "
                    "-> required_data: ['get_patient', 'get_medications', 'get_lab_results']. "

                    "No recuperes datos tú mismo. "
                    "No inventes fuentes. "
                    "No expliques tu decisión. "
                    "Devuelve únicamente las fuentes necesarias mediante el formato JSON solicitado."
                )
            },
            {
                "role": "user",
                "content": (
                    f"ID del paciente para las consultas MCP: "
                    f"{state.get('patient_id') or 'no identificado'}\n\n"
                    f"PREGUNTA ACTUAL:\n{state['question']}\n\n"
                    "HISTORIAL CONVERSACIONAL (solo contexto para decidir "
                    "las fuentes MCP necesarias; no es evidencia clínica):\n"
                    f"{format_conversation_history(state.get('conversation_history', []))}"
                )
            }
        ]
    )

    content = response.choices[0].message.content

    planner_output = json.loads(content)

    required_data = planner_output["required_data"]

    console.print(
        "[bold]Datos necesarios:[/bold]"
    )
    console.print(
        Pretty(required_data)
    )

    return {
        "required_data": required_data,
        "mcp_data_required": bool(required_data),
        "mcp_planner_ran": True
    }


# ============================================================
# Validador
# ============================================================

def validator(state: RouterState):
    console.print()
    console.print(
        Panel(
            "[bold]Comprobando que se han recuperado todos los datos...[/bold]",
            title="🔍 VALIDATOR",
            border_style="blue"
        )
    )

    required_data = state["required_data"]
    patient_context = state["patient_context"]
    completed_mcp_tools = state.get("completed_mcp_tools")

    missing_data = [
        item
        for item in required_data
        if (
            item not in patient_context
            or (
                isinstance(completed_mcp_tools, list)
                and item not in completed_mcp_tools
            )
        )
    ]

    validation_ok = len(missing_data) == 0

    if validation_ok:
        console.print(
            "[green]✓ Todos los datos requeridos han sido recuperados.[/green]"
        )
    else:
        console.print(
            "[red]✗ Faltan datos requeridos:[/red]"
        )
        console.print(
            Pretty(missing_data)
        )

    if validation_ok:
        retry_count = state["retry_count"]
    else:
        retry_count = state["retry_count"] + 1

    return {
        "validation_ok": validation_ok,
        "missing_data": missing_data,
        "retry_count": retry_count
    }


# ============================================================
# AGENTE DE SÍNTOMAS
# ============================================================


def symptom_agent(state: RouterState):

    console.print()
    console.print(
        Panel(
            "[bold]Analizando los síntomas descritos...[/bold]",
            title="🩺 AGENTE DE SÍNTOMAS",
            border_style="yellow"
        )
    )

    console.print(
        f"[dim]Intento del agente de síntomas: "
        f"{state['symptom_retry_count'] + 1}[/dim]"
    )

    history = format_conversation_history(
        state.get("conversation_history", [])
    )
    history_context = (
        f"\n\nHistorial previo (solo para resolver referencias a síntomas "
        f"o preguntas anteriores; no es evidencia clínica):\n{history}"
        if history else ""
    )

    response = groq_completion_with_retry(
        _agent="symptom_agent",
        _context_parts=[
            "system_instructions",
            "question",
            "symptom_validation_issues",
            "conversation_history",
        ],
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un agente especializado exclusivamente en el análisis "
                    "de síntomas dentro de un sistema clínico educativo. "

                    "Tu tarea es identificar los síntomas mencionados por el usuario "
                    "y qué preguntas adicionales sería útil realizar sobre ellos. "
                    "Si la pregunta actual continúa el diálogo, usa el historial "
                    "solo para identificar a qué síntomas o preguntas anteriores se refiere. "
                    "No conviertas afirmaciones previas del asistente en hechos del paciente. "
                    "Incluye en symptoms solo síntomas que el usuario haya aportado "
                    "explícitamente en la pregunta actual. No añadas síntomas inferidos "
                    "ni mencionados solo en el historial. En questions puedes preguntar "
                    "de forma hipotética por síntomas no mencionados, pero no los presentes "
                    "como si el paciente ya los tuviera. "
                    "No atribuyas a los medicamentos clases, efectos, mecanismos, indicaciones "
                    "ni relaciones causales que no aparezcan en una fuente explícita. "
                    "Puedes preguntar por temporalidad o cambios de dosis usando el nombre "
                    "exacto del medicamento. "

                    "NO debes proponer pruebas diagnósticas. "
                    "NO debes recomendar tratamientos ni cambios de medicación. "
                    "NO debes realizar un diagnóstico definitivo. "

                    "Tu respuesta será utilizada por otro agente del sistema. "

                    "Devuelve EXCLUSIVAMENTE un objeto JSON válido con esta estructura: "
                    "{"
                    '  "symptoms": ["síntoma 1", "síntoma 2"], '
                    '  "questions": ["pregunta 1", "pregunta 2"]'
                    "} "

                    "No escribas explicaciones antes ni después del JSON. "
                    "No utilices bloques de código Markdown."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Pregunta del usuario:\n"
                    f"{state['question']}"
                    f"\n\nErrores de validación del análisis previo:\n"
                    f"{state.get('symptom_validation_issues', [])}"
                    f"{history_context}"
                )
            }
        ]
    )

    analysis = response.choices[0].message.content


    try:
        analysis = json.loads(analysis)

    except json.JSONDecodeError:
        analysis = {}

    # if "symptoms" not in analysis:
    #     analysis["symptoms"] = []

    # if "questions" not in analysis:
    #     analysis["questions"] = []

    console.print()
    console.print(
        Panel(
            Pretty(analysis),
            title="🔎 Análisis de síntomas",
            border_style="yellow"
        )
    )

    return {
        "symptom_analysis": analysis
    }


def after_symptom_analysis(
    state: RouterState
) -> Literal["clinical", "no_symptoms"]:

    symptoms = state["symptom_analysis"].get("symptoms", [])

    if symptoms:
        return "clinical"

    return "no_symptoms"


def normalize_clinical_text(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.casefold())
    return "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )


def split_clinical_segments(text: str) -> list[str]:
    segments = []
    start = 0
    in_question = False

    for index, character in enumerate(text):
        if character == "¿":
            in_question = True
        elif character in ".!?":
            segments.append(text[start:index + 1])
            start = index + 1
            in_question = False
        elif character == ";" and not in_question:
            segments.append(text[start:index + 1])
            start = index + 1

    if start < len(text):
        segments.append(text[start:])
    return segments


def is_non_presuppositional_question(
    text: str,
    claim_type: str | None = None
) -> bool:
    normalized_text = normalize_clinical_text(text).strip()
    if "?" not in text:
        return False
    if re.match(r"^(?:si\b|en caso de que\b)", normalized_text):
        return claim_type in {"question", "additional_information"}
    if not text.lstrip().startswith("¿"):
        return False

    question_body = normalized_text[1:].strip()
    presupposing_openers = (
        r"(?:cuando|donde|como|por que|que|quien|cuanto\w*|"
        r"cual\w*|de que|en que|a que|desde cuando|"
        r"sigue|continua|dejo|ha dejado|volvio|ha vuelto|"
        r"empeoro|mejoro|desaparecio|cedio|reaparecio)\b"
    )
    return not re.match(presupposing_openers, question_body)


UNSUPPORTED_SYMPTOM_PATTERNS = {
    "mareo": r"\bmareos?\b",
    "debilidad": r"\bdebilidad(?:es)?\b",
    "nauseas": r"\bnauseas?\b",
    "vomitos": r"\bvomitos?\b",
    "dolor": r"\bdolores?\b",
    "fiebre": r"\bfiebres?\b",
    "fatiga": r"\bfatiga\b",
    "tos": r"\btos\b",
    "disnea": r"\bdisnea\b",
    "palpitaciones": r"\bpalpitaciones?\b",
    "sincope": r"\bsincope\b",
    "cefalea": r"\bcefaleas?\b",
    "diarrea": r"\bdiarrea\b",
}


def validate_unreported_symptoms(
    content,
    question: str,
    symptom_only: bool = False,
    clinical_claims=None
) -> list[str]:
    question_segments = split_clinical_segments(
        normalize_clinical_text(question)
    )
    reported_symptoms = {
        symptom
        for symptom, pattern in UNSUPPORTED_SYMPTOM_PATTERNS.items()
        if any(
            re.search(pattern, segment)
            and not segment.lstrip().startswith("¿")
            for segment in question_segments
        )
    }

    fields = []
    if symptom_only:
        if isinstance(content, dict):
            fields.append(("symptoms", content.get("symptoms", []), False))
            fields.append(("questions", content.get("questions", []), True))
    elif isinstance(content, dict):
        fields.extend([
            ("known_facts", content.get("known_facts", []), False),
            ("clinical_reasoning", content.get("clinical_reasoning", []), False),
            (
                "additional_information",
                (
                    clinical_claims.get("additional_information", [])
                    if isinstance(clinical_claims, dict)
                    else content.get("additional_information", [])
                ),
                True
            ),
            ("response", content.get("response", ""), True),
        ])

    issues = []
    for field, value, allow_hypothetical_question in fields:
        if not isinstance(value, list):
            values = [value]
        else:
            values = value
        for index, item in enumerate(values):
            text = item
            claim_type = None
            if isinstance(item, dict):
                text = item.get(
                    "fact",
                    item.get("hypothesis", item.get("text", ""))
                )
                claim_type = item.get("claim_type")
            if not isinstance(text, str):
                continue
            normalized_text = normalize_clinical_text(text)
            for symptom, pattern in UNSUPPORTED_SYMPTOM_PATTERNS.items():
                if symptom in reported_symptoms or not re.search(pattern, normalized_text):
                    continue
                symptom_segments = [
                    segment
                    for segment in split_clinical_segments(normalized_text)
                    if re.search(pattern, segment)
                ]

                def is_question_segment(segment):
                    if (
                        segment.lstrip().startswith("¿")
                        and is_non_presuppositional_question(
                            segment,
                            claim_type
                        )
                    ):
                        return True
                    if (
                        claim_type in {"question", "additional_information"}
                        and re.match(
                            r"\s*(?:si\b|en caso de que\b)",
                            segment
                        )
                        and is_non_presuppositional_question(
                            segment,
                            claim_type
                        )
                    ):
                        return True
                    return bool(re.match(
                        r"\s*(?:preguntar|pregunta|indagar|averiguar)\b",
                        segment
                    ))

                has_non_question_assertion = any(
                    not is_question_segment(segment)
                    for segment in symptom_segments
                )
                if not (
                    allow_hypothetical_question
                    and symptom_segments
                    and not has_non_question_assertion
                ):
                    issues.append(
                        f"{field}[{index}] introduce el síntoma '{symptom}' "
                        "sin que el usuario lo haya aportado; solo puede incluirse "
                        "como pregunta hipotética."
                    )

    return list(dict.fromkeys(issues))


def symptom_validator(state: RouterState):

    analysis = state["symptom_analysis"]

    structure_ok = (
        isinstance(analysis, dict)
        and isinstance(analysis.get("symptoms"), list)
        and isinstance(analysis.get("questions"), list)
    )

    issues = []
    if structure_ok:
        issues.extend(validate_unreported_symptoms(
            analysis,
            state["question"],
            symptom_only=True
        ))
        issues.extend(validate_medication_properties(
            {},
            state.get("patient_context", {}),
            analysis
        ))

    validation_ok = structure_ok and not issues

    if validation_ok:
        retry_count = state["symptom_retry_count"]
    else:
        retry_count = state["symptom_retry_count"] + 1

    return {
        "symptom_validation_ok": validation_ok,
        "symptom_retry_count": retry_count,
        "symptom_validation_issues": issues
    }


def after_symptom_validation(
    state: RouterState
) -> Literal["valid", "retry", "failed"]:

    if state["symptom_validation_ok"]:
        return "valid"

    if state["symptom_retry_count"] < 2:
        return "retry"

    return "failed"



def symptom_failure_handler(state: RouterState):

    return {
        "response": (
            "No se ha podido analizar correctamente la información "
            "sobre los síntomas."
        )
    }



CLINICAL_CLAIMS_CONTRACT = (
    "Devuelve únicamente un objeto JSON con tres listas: known_facts, "
    "clinical_reasoning y additional_information; cualquiera puede estar "
    "vacía si no aporta información necesaria. Incluye solo los hechos "
    "relevantes para responder y evita listas extensas o redundantes. "
    "En known_facts, usa "
    "{evidence_refs} para MCP o {text} para una afirmación del usuario. "
    "clinical_reasoning contiene {text, evidence_refs} únicamente para "
    "hipótesis que sean necesarias para responder; no generes hipótesis por "
    "obligación ni cuando baste con solicitar información adicional. Cada "
    "hipótesis necesita referencias actuales que la respalden realmente. "
    "additional_information contiene {kind, text, evidence_refs}; kind es "
    "question o additional_information. No escribas origin ni claim_type: "
    "el backend los completa. Usa solo referencias del Evidence Registry. "
    "No uses el historial como evidencia clínica actual ni añadas "
    "automáticamente referencias que no respalden el claim. "
    "No conviertas preguntas o instrucciones del usuario en hechos. Las "
    "preguntas hipotéticas sobre síntomas desconocidos y las recomendaciones "
    "para pedir datos faltantes van en additional_information, no en "
    "clinical_reasoning. No afirmes síntomas sin evidencia, diagnósticos "
    "definitivos, propiedades de medicamentos ni recomendaciones de tratamiento. "
    "Si MCP solo proporciona nombres y dosis de medicamentos, no infieras "
    "su clase, indicación, propiedades ni efectos."
)


def build_clinical_claims_schema(evidence_registry):
    valid_mcp_refs = [
        ref
        for ref, evidence in evidence_registry.items()
        if evidence.get("source_type") == "mcp_fact"
    ]
    known_fact_options = []
    if valid_mcp_refs:
        known_fact_options.append({
            "type": "object",
            "properties": {
                "evidence_refs": {
                    "type": "array",
                    "items": {"type": "string", "enum": valid_mcp_refs}
                }
            },
            "required": ["evidence_refs"],
            "additionalProperties": False
        })
    known_fact_options.append({
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False
    })

    return {
        "type": "object",
        "properties": {
            "known_facts": {
                "type": "array",
                "items": {"anyOf": known_fact_options}
            },
            "clinical_reasoning": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "evidence_refs": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": ["text", "evidence_refs"],
                    "additionalProperties": False
                }
            },
            "additional_information": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["question", "additional_information"]
                        },
                        "text": {"type": "string"},
                        "evidence_refs": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": ["kind", "text", "evidence_refs"],
                    "additionalProperties": False
                }
            }
        },
        "required": [
            "known_facts",
            "clinical_reasoning",
            "additional_information"
        ],
        "additionalProperties": False
    }

LEGACY_EVIDENCE_SOURCES = {
    "user_question": "user_question",
    "get_patient": "get_patient",
    "get_medications": "get_medications",
    "get_lab_results": "get_lab_results",
}


def normalize_evidence_refs_key(selection, label, issues):
    if not isinstance(selection, dict) or "evidence_refs[]" not in selection:
        return selection
    if "evidence_refs" in selection:
        issues.append(
            f"{label} contiene evidence_refs y evidence_refs[]; "
            "no se puede normalizar de forma inequívoca."
        )
        return selection
    if not isinstance(selection["evidence_refs[]"], list):
        return selection

    normalized_selection = dict(selection)
    normalized_selection["evidence_refs"] = normalized_selection.pop(
        "evidence_refs[]"
    )
    return normalized_selection


def normalize_clinical_claim_proposals(
    proposals: ClinicalClaimProposals
) -> tuple[NormalizedClinicalClaimProposals, list[str]]:
    issues = []
    required_fields = {
        "known_facts",
        "clinical_reasoning",
        "additional_information",
    }
    if not isinstance(proposals, dict):
        return {
            "known_facts": [],
            "clinical_reasoning": [],
            "additional_information": [],
        }, ["La respuesta de claims no es un objeto JSON."]
    if set(proposals) != required_fields:
        issues.append(
            "El objeto de claims debe contener exactamente las tres listas requeridas."
        )

    known_facts = []
    raw_known_facts = proposals.get("known_facts", [])
    if not isinstance(raw_known_facts, list):
        issues.append("known_facts debe ser una lista.")
        raw_known_facts = []
    for index, selection in enumerate(raw_known_facts):
        label = f"known_facts[{index}]"
        selection = normalize_evidence_refs_key(
            selection,
            label,
            issues
        )
        if not isinstance(selection, dict):
            issues.append(f"{label} no es un objeto.")
            continue
        keys = set(selection)
        allowed_mcp_keys = {"evidence_refs", "origin", "claim_type"}
        allowed_user_keys = {
            "text",
            "evidence_refs",
            "origin",
            "claim_type",
        }
        if (
            "evidence_refs" in keys
            and "text" not in keys
            and keys <= allowed_mcp_keys
        ):
            known_facts.append({
                "origin": "mcp",
                "evidence_refs": selection["evidence_refs"],
            })
        elif "text" in keys and keys <= allowed_user_keys:
            refs = selection.get("evidence_refs", ["user:current"])
            if refs != ["user:current"]:
                issues.append(
                    f"{label} debe usar únicamente la referencia user:current."
                )
                refs = ["user:current"]
            known_facts.append({
                "origin": "user",
                "text": selection["text"],
                "evidence_refs": refs,
            })
        else:
            issues.append(
                f"{label} no cumple el esquema de selección de hechos."
            )

    clinical_reasoning = []
    raw_reasoning = proposals.get("clinical_reasoning", [])
    if not isinstance(raw_reasoning, list):
        issues.append("clinical_reasoning debe ser una lista.")
        raw_reasoning = []
    for index, selection in enumerate(raw_reasoning):
        label = f"clinical_reasoning[{index}]"
        selection = normalize_evidence_refs_key(
            selection,
            label,
            issues
        )
        if (
            not isinstance(selection, dict)
            or not {"text", "evidence_refs"} <= set(selection)
            or not set(selection) <= {
                "text",
                "evidence_refs",
                "origin",
                "claim_type",
            }
        ):
            issues.append(
                f"{label} no cumple el esquema de hipótesis."
            )
            continue
        clinical_reasoning.append({
            "text": selection["text"],
            "claim_type": "hypothesis",
            "origin": "model",
            "evidence_refs": selection["evidence_refs"],
        })

    additional_information = []
    raw_additional_information = proposals.get("additional_information", [])
    if not isinstance(raw_additional_information, list):
        issues.append("additional_information debe ser una lista.")
        raw_additional_information = []
    for index, selection in enumerate(raw_additional_information):
        label = f"additional_information[{index}]"
        selection = normalize_evidence_refs_key(
            selection,
            label,
            issues
        )
        if (
            isinstance(selection, dict)
            and "evidence_refs" not in selection
            and "evidence_refs[]" not in selection
            and selection.get(
                "kind",
                selection.get("claim_type")
            ) in {"question", "additional_information"}
        ):
            selection = {
                **selection,
                "evidence_refs": [],
            }
        allowed_keys = {
            "kind",
            "text",
            "evidence_refs",
            "origin",
            "claim_type",
        }
        if (
            not isinstance(selection, dict)
            or not {"text", "evidence_refs"} <= set(selection)
            or not set(selection) <= allowed_keys
        ):
            issues.append(
                f"{label} no cumple el esquema de información adicional."
            )
            continue
        kind = selection.get("kind", selection.get("claim_type"))
        if kind not in ("question", "additional_information"):
            issues.append(f"{label}.kind no está permitido.")
            continue
        additional_information.append({
            "text": selection["text"],
            "claim_type": kind,
            "origin": "model",
            "evidence_refs": selection["evidence_refs"],
        })

    return (
        {
            "known_facts": known_facts,
            "clinical_reasoning": clinical_reasoning,
            "additional_information": additional_information,
        },
        issues,
    )


def validate_claims(
    claims: dict,
    evidence_registry: dict[str, EvidenceItem]
) -> list[str]:
    issues = []
    field_types = {
        "known_facts": {"fact"},
        "clinical_reasoning": {"hypothesis"},
        "additional_information": {"question", "additional_information"},
    }
    valid_claim_types = {
        "fact",
        "hypothesis",
        "question",
        "additional_information",
    }
    valid_origins = {"user", "mcp", "conversation", "model"}

    if not isinstance(claims, dict):
        return ["El análisis de claims no es un objeto JSON."]

    for field, allowed_types in field_types.items():
        items = claims.get(field)
        if not isinstance(items, list):
            issues.append(f"{field} debe ser una lista de claims.")
            continue

        for index, claim in enumerate(items):
            label = f"{field}[{index}]"
            if not isinstance(claim, dict):
                issues.append(f"{label} no es un objeto claim.")
                continue
            origin = claim.get("origin")
            claim_type = claim.get("claim_type")
            refs = claim.get("evidence_refs")
            if origin not in valid_origins:
                issues.append(f"{label}.origin no está permitido.")
            if not isinstance(refs, list) or any(
                not isinstance(ref, str) for ref in refs
            ):
                issues.append(f"{label}.evidence_refs debe ser una lista de IDs.")
                continue

            if field == "known_facts":
                expected_keys = (
                    {"origin", "evidence_refs"}
                    if origin == "mcp"
                    else {"origin", "text", "evidence_refs"}
                )
                if set(claim) != expected_keys:
                    issues.append(
                        f"{label} no cumple el esquema discriminado de hechos."
                    )
                    continue
                if origin == "user":
                    text = claim.get("text")
                    if not isinstance(text, str) or not text.strip():
                        issues.append(f"{label}.text debe ser texto no vacío.")
                elif origin != "mcp":
                    issues.append(
                        f"{label} solo puede tener origin=mcp o origin=user."
                    )
            else:
                if set(claim) != {
                    "text",
                    "claim_type",
                    "origin",
                    "evidence_refs",
                }:
                    issues.append(
                        f"{label} debe contener exactamente los campos Claim."
                    )
                    continue
                text = claim.get("text")
                if not isinstance(text, str) or not text.strip():
                    issues.append(f"{label}.text debe ser texto no vacío.")
                if claim_type not in valid_claim_types:
                    issues.append(f"{label}.claim_type no está permitido.")
                elif claim_type not in allowed_types:
                    issues.append(
                        f"{label}.claim_type no corresponde a {field}."
                    )

            referenced_items = []
            for ref in refs:
                evidence = evidence_registry.get(ref)
                if evidence is None:
                    issues.append(f"{label} referencia evidencia inexistente: {ref}.")
                else:
                    referenced_items.append((ref, evidence))

            if field == "known_facts":
                if origin == "mcp":
                    if not refs or len(referenced_items) != len(refs) or any(
                        evidence["source_type"] != "mcp_fact"
                        for _, evidence in referenced_items
                    ):
                        issues.append(
                            f"{label} debe referenciar únicamente evidencia MCP."
                        )
                elif origin == "user":
                    if (
                        not refs
                        or len(referenced_items) != len(refs)
                        or any(ref != "user:current" for ref in refs)
                        or any(
                            evidence["source_type"] != "user_fact"
                            for _, evidence in referenced_items
                        )
                    ):
                        issues.append(
                            f"{label} debe estar respaldado por user:current."
                        )
                elif origin == "conversation":
                    issues.append(
                        f"{label} no puede usar el historial como hecho clínico nuevo."
                    )
                else:
                    issues.append(
                        f"{label} no puede crear un hecho desde {origin}."
                    )
            elif claim_type == "hypothesis":
                if origin == "model":
                    if any(
                        evidence["source_type"] == "conversation_reference"
                        for _, evidence in referenced_items
                    ):
                        issues.append(
                            f"{label} no puede usar el historial como evidencia clínica."
                        )
                    if (
                        not refs
                        or len(referenced_items) != len(refs)
                        or any(
                            evidence["source_type"]
                            not in {"user_fact", "mcp_fact"}
                            for _, evidence in referenced_items
                        )
                    ):
                        issues.append(
                            f"{label} necesita evidencia actual del usuario o MCP."
                        )
                elif origin == "user":
                    if not refs or any(ref != "user:current" for ref in refs):
                        issues.append(
                            f"{label} debe referenciar la pregunta actual del usuario."
                        )
                else:
                    issues.append(f"{label} no puede originarse en {origin}.")
            elif origin != "model":
                issues.append(
                    f"{label} debe originarse en el modelo para este tipo de claim."
                )

    return list(dict.fromkeys(issues))


def materialize_clinical_claims(
    proposals: NormalizedClinicalClaimProposals,
    evidence_registry: dict[str, EvidenceItem]
) -> ClinicalClaims:
    known_facts = []
    for selection in proposals["known_facts"]:
        origin = selection["origin"]
        refs = selection["evidence_refs"]
        if origin == "mcp":
            for ref in refs:
                evidence = evidence_registry[ref]
                known_facts.append({
                    "text": evidence["text"],
                    "claim_type": "fact",
                    "origin": "mcp",
                    "evidence_refs": [ref],
                })
        else:
            known_facts.append({
                "text": selection["text"],
                "claim_type": "fact",
                "origin": "user",
                "evidence_refs": list(refs),
            })

    return {
        "known_facts": known_facts,
        "clinical_reasoning": list(proposals["clinical_reasoning"]),
        "additional_information": list(proposals["additional_information"]),
    }


def adapt_claims_to_legacy(
    claims: dict,
    evidence_registry: dict[str, EvidenceItem],
    response: str = ""
) -> dict:
    def evidence_source(ref: str) -> str:
        evidence = evidence_registry.get(ref)
        if evidence is None:
            raise ValueError(f"Referencia de evidencia inexistente: {ref}")
        source = LEGACY_EVIDENCE_SOURCES.get(evidence["source_name"])
        if source is None:
            raise ValueError(
                f"Fuente no compatible con el formato legacy: "
                f"{evidence['source_name']}"
            )
        return source

    known_facts = []
    for claim in claims["known_facts"]:
        sources = list(dict.fromkeys(
            evidence_source(ref)
            for ref in claim["evidence_refs"]
        ))
        known_facts.extend(
            {"fact": claim["text"], "source": source}
            for source in sources
        )

    clinical_reasoning = []
    for claim in claims["clinical_reasoning"]:
        sources = list(dict.fromkeys(
            evidence_source(ref)
            for ref in claim["evidence_refs"]
            if evidence_registry[ref]["source_type"] != "conversation_reference"
        ))
        clinical_reasoning.append({
            "hypothesis": claim["text"],
            "based_on": sources,
        })

    return {
        "known_facts": known_facts,
        "clinical_reasoning": clinical_reasoning,
        "additional_information": [
            claim["text"]
            for claim in claims["additional_information"]
        ],
        "response": response,
    }

# ============================================================
# AGENTE CLÍNICO
# ============================================================

def repair_clinical_analysis(state: RouterState):
    previous_claims = json.dumps(
        state.get("clinical_claim_proposals", {}),
        ensure_ascii=False
    )
    validation_issues = json.dumps(
        list(dict.fromkeys(
            state.get("clinical_validation_issues", [])
            + state.get("legacy_validation_issues", [])
            + state.get("semantic_validation_issues", [])
        )),
        ensure_ascii=False
    )

    return groq_completion_with_retry(
        _agent="clinical_agent_repair",
        _context_parts=[
            "system_instructions",
            "previous_claim_proposals",
            "validation_issues",
            "question",
            "evidence_registry",
        ],
        model=CLINICAL_MODEL,
        max_completion_tokens=900,
        reasoning_effort="low",
        include_reasoning=False,
        fallback_to_json_object=True,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Corrige únicamente los errores indicados. Conserva los "
                    "claims válidos, no añadas afirmaciones innecesarias ni "
                    "inventes datos clínicos. Las listas pueden estar vacías; "
                    "elimina hipótesis opcionales que no sean necesarias o no "
                    "estén respaldadas, sin sustituir sus referencias por otras "
                    "que no demuestren la afirmación. "
                    f"{CLINICAL_CLAIMS_CONTRACT}"
                )
            },
            {
                "role": "user",
                "content": (
                    f"CLAIMS ANTERIORES:\n{previous_claims}\n\n"
                    f"ERRORES DE VALIDACI?N:\n{validation_issues}\n\n"
                    f"PREGUNTA ACTUAL:\n{state['question']}\n\n"
                    f"EVIDENCE REGISTRY:\n"
                    f"{json.dumps(compact_prompt_evidence_registry(state.get('evidence_registry', {})), ensure_ascii=False, default=str)}"
                )
            }
        ]
    )


def clinical_agent(state: RouterState):
    console.print()
    console.print(Panel(
        "[bold]Generating grounded clinical claims...[/bold]",
        title="CLINICAL AGENT",
        border_style="magenta"
    ))

    validation_issues = list(dict.fromkeys(
        state.get("clinical_validation_issues", [])
        + state.get("legacy_validation_issues", [])
        + state.get("semantic_validation_issues", [])
    ))
    if validation_issues and isinstance(
        state.get("clinical_claim_proposals"),
        dict
    ):
        completion = repair_clinical_analysis(state)
    else:
        history = format_conversation_history(
            state.get("conversation_history", [])
        )
        completion = groq_completion_with_retry(
            _agent="clinical_agent",
            _context_parts=[
                "system_instructions",
                "question",
                "conversation_history",
                "evidence_registry",
                "symptom_analysis",
                "output_schema",
            ],
            model=CLINICAL_MODEL,
            max_completion_tokens=900,
            reasoning_effort="low",
            include_reasoning=False,
            fallback_to_json_object=True,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "clinical_claims",
                    "strict": True,
                    "schema": build_clinical_claims_schema(
                        state.get("evidence_registry", {})
                    )
                }
            },
            messages=[
                {
                    "role": "system",
                    "content": (
                    "Genera solo los claims mínimos necesarios para "
                    "responder, grounded en la consulta y las evidencias. "
                        f"{CLINICAL_CLAIMS_CONTRACT}"
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"PREGUNTA ACTUAL:\n{state['question']}\n\n"
                        f"HISTORIAL (solo referencia conversacional):\n{history}\n\n"
                        "EVIDENCE REGISTRY (los IDs los creó el backend):\n"
                        f"{json.dumps(compact_prompt_evidence_registry(state.get('evidence_registry', {}), include_conversation_text=False), ensure_ascii=False, default=str)}\n\n"
                        f"ANALISIS DE SINTOMAS:\n{state.get('symptom_analysis', {})}"
                    )
                }
            ]
        )

    raw_claims = completion.choices[0].message.content
    try:
        claims = json.loads(raw_claims)
    except (json.JSONDecodeError, TypeError):
        claims = {}

    console.print(Panel(
        Pretty(claims),
        title="Clinical claims",
        border_style="magenta"
    ))
    return {
        "clinical_claim_proposals": claims,
        "clinical_claims": {},
        "clinical_analysis": {},
        "response": "",
    }


def is_complete_clinical_response(
    answer: object,
    finish_reason: object = None
) -> bool:
    if not isinstance(answer, str) or not answer.strip():
        return False
    if finish_reason not in (None, "stop"):
        return False
    return re.search(
        r"""[.!?…]["'»)\]]*\s*$""",
        answer.strip()
    ) is not None


def clinical_response_agent(state: RouterState):
    response_context = {
        "question": state["question"],
        "validated_claims": state["clinical_claims"],
    }
    completion = groq_completion_with_retry(
        _agent="clinical_response_agent",
        _context_parts=["question", "validated_claims_with_evidence_refs"],
        model=CLINICAL_MODEL,
        max_completion_tokens=900,
        messages=[
            {
                "role": "system",
                "content": (
                    "Redacta una respuesta clínica principal, breve y completa "
                    "(máximo tres frases), solo después de validar los claims. "
                    "Responde a la pregunta usando únicamente hechos validados "
                    "que sean relevantes; omite datos FHIR que no contribuyan y "
                    "no enumeres toda la medicación ni todos los análisis. "
                    "No repitas literalmente las preguntas o la información "
                    "adicional estructurada: sintetiza la respuesta principal "
                    "y deja los detalles específicos en sus secciones. No "
                    "introduzcas hechos ni hipótesis nuevas; cada afirmación "
                    "debe derivarse de los claims validados. No conviertas "
                    "preguntas o recomendaciones en hechos ni añadas "
                    "recomendaciones nuevas. No atribuyas propiedades o causalidad a "
                    "medicamentos sin evidencia farmacológica explícita. "
                    "Termina con una frase completa y su puntuación final. "
                    "Devuelve solo el texto de respuesta, sin JSON ni Markdown."
                )
            },
            {
                "role": "user",
                "content": json.dumps(
                    response_context,
                    ensure_ascii=False
                )
            }
        ]
    )
    choice = completion.choices[0]
    answer = choice.message.content
    answer = answer.strip() if isinstance(answer, str) else ""
    finish_reason = getattr(choice, "finish_reason", None)
    response_integrity_ok = is_complete_clinical_response(
        answer,
        finish_reason
    )
    if not response_integrity_ok:
        console.print(
            "[yellow]La respuesta generada no está completa "
            f"(finish_reason={finish_reason!r}); se usará la salida segura."
            "[/yellow]"
        )
    clinical_analysis = dict(state.get("clinical_analysis", {}))
    clinical_analysis["response"] = answer
    return {
        "response": answer,
        "clinical_analysis": clinical_analysis,
        "response_integrity_ok": response_integrity_ok,
    }


def validate_legacy_clinical_structure(analysis: dict) -> list[str]:
    issues = []
    allowed_sources = {
        "get_patient",
        "get_medications",
        "get_lab_results",
        "user_question",
    }

    known_facts = analysis.get("known_facts")
    if not isinstance(known_facts, list):
        issues.append("Falta known_facts o no es una lista.")
    else:
        for index, item in enumerate(known_facts):
            if not isinstance(item, dict) or set(item) != {"fact", "source"}:
                issues.append(
                    f"known_facts[{index}] no cumple la estructura legacy."
                )
                continue
            if not isinstance(item.get("fact"), str) or not item["fact"].strip():
                issues.append(f"known_facts[{index}] tiene un fact inválido.")
            if item.get("source") not in allowed_sources:
                issues.append(f"known_facts[{index}] tiene una fuente inválida.")

    reasoning = analysis.get("clinical_reasoning")
    if not isinstance(reasoning, list):
        issues.append("Falta clinical_reasoning o no es una lista.")
    else:
        for index, item in enumerate(reasoning):
            if (
                not isinstance(item, dict)
                or set(item) != {"hypothesis", "based_on"}
            ):
                issues.append(
                    f"clinical_reasoning[{index}] no cumple la estructura legacy."
                )
                continue
            if (
                not isinstance(item.get("hypothesis"), str)
                or not item["hypothesis"].strip()
            ):
                issues.append(
                    f"clinical_reasoning[{index}] tiene una hypothesis inválida."
                )
            based_on = item.get("based_on")
            if (
                not isinstance(based_on, list)
                or not based_on
                or any(source not in allowed_sources for source in based_on)
            ):
                issues.append(
                    f"clinical_reasoning[{index}] tiene un based_on inválido."
                )

    if not isinstance(analysis.get("additional_information"), list):
        issues.append("additional_information no es una lista.")
    if not isinstance(analysis.get("response"), str):
        issues.append("response no es un texto.")

    return issues


def clinical_validator(state: RouterState):
    proposals = state.get("clinical_claim_proposals")
    normalized_proposals, structure_issues = (
        normalize_clinical_claim_proposals(proposals)
    )
    claims_issues = (
        validate_claims(
            normalized_proposals,
            state.get("evidence_registry", {})
        )
        if not structure_issues
        else []
    )
    issues = list(dict.fromkeys(structure_issues + claims_issues))
    legacy_analysis = {}
    materialized_claims = {}
    legacy_issues = []

    if not issues:
        materialized_claims = materialize_clinical_claims(
            normalized_proposals,
            state.get("evidence_registry", {})
        )
        legacy_analysis = adapt_claims_to_legacy(
            materialized_claims,
            state.get("evidence_registry", {}),
            state.get("response", "")
        )
        legacy_structure_issues = validate_legacy_clinical_structure(
            legacy_analysis
        )
        patient_context = state.get("patient_context", {})
        question = state.get("question", "")
        symptom_analysis = state.get("symptom_analysis", {})
        legacy_issues = legacy_structure_issues
        if not legacy_structure_issues:
            legacy_issues.extend(
                validate_lab_units(legacy_analysis, patient_context)
                + validate_fact_sources(
                    legacy_analysis,
                    patient_context,
                    question,
                    state.get("evidence_registry", {}),
                    materialized_claims
                )
                + validate_lab_interpretation(
                    legacy_analysis,
                    patient_context
                )
                + validate_medication_diagnosis_inference(
                    legacy_analysis,
                    patient_context
                )
                + validate_medication_properties(
                    legacy_analysis,
                    patient_context,
                    symptom_analysis
                )
                + validate_unreported_symptoms(
                    legacy_analysis,
                    question,
                    clinical_claims=materialized_claims
                )
            )
        legacy_issues = list(dict.fromkeys(legacy_issues))

    structure_ok = not issues
    structure_retry_count = state["clinical_structure_retry_count"]
    if not structure_ok:
        structure_retry_count += 1

    retry_count = state["clinical_retry_count"]
    if issues or legacy_issues:
        retry_count += 1

    previous_clinical_validation_issues = list(
        state.get("clinical_validation_issues", [])
    )
    previous_legacy_validation_issues = list(
        state.get("legacy_validation_issues", [])
    )

    console.print()
    console.print(Panel(
        Pretty({
            "claims_valid": structure_ok,
            "claim_issues": issues,
            "legacy_issues": legacy_issues,
            "clinical_retry_count": retry_count,
        }),
        title="CLINICAL VALIDATOR",
        border_style="cyan"
    ))

    return {
        "clinical_claims": materialized_claims,
        "clinical_analysis": legacy_analysis,
        "clinical_validation_ok": structure_ok,
        "clinical_validation_issues": issues,
        "previous_clinical_validation_issues": (
            previous_clinical_validation_issues
        ),
        "legacy_validation_issues": legacy_issues,
        "previous_legacy_validation_issues": previous_legacy_validation_issues,
        "clinical_structure_retry_count": structure_retry_count,
        "clinical_retry_count": retry_count,
    }


def validate_lab_units(
    clinical_analysis,
    patient_context
):
    issues = []

    lab_results = (
        patient_context
        .get("get_lab_results", {})
        .get("lab_results", {})
    )

    for lab_name, lab_data in lab_results.items():

        # Formato FHIR estructurado
        if isinstance(lab_data, dict):
            lab_value = lab_data.get("value")
            provided_unit = lab_data.get("unit")

        # Compatibilidad con mocks antiguos
        else:
            lab_value = lab_data
            provided_unit = None

        if (
            not isinstance(lab_value, (int, float))
            or isinstance(lab_value, bool)
        ):
            continue

        pattern = (
            rf"(?<![\d.,])"
            rf"{re.escape(str(lab_value))}"
            rf"\s*(mg/dL|mmol/L|g/L)"
            rf"(?![\w/])"
        )

        for field in [
            "known_facts",
            "clinical_reasoning",
            "additional_information",
            "response"
        ]:
            content = clinical_analysis.get(
                field,
                []
            )

            if isinstance(content, list):
                text = " ".join(
                    str(item)
                    for item in content
                )
            else:
                text = str(content)

            matches = re.findall(
                pattern,
                text,
                re.IGNORECASE
            )

            for detected_unit in matches:

                # No había unidad en la fuente
                if not provided_unit:
                    issues.append(
                        f"Se ha añadido una unidad no proporcionada "
                        f"al resultado '{lab_name}' ({lab_value}) "
                        f"en el campo '{field}'."
                    )
                    continue

                # La unidad escrita no coincide con FHIR
                if (
                    detected_unit.lower()
                    != provided_unit.lower()
                ):
                    issues.append(
                        f"Se ha utilizado la unidad "
                        f"'{detected_unit}' para '{lab_name}', "
                        f"pero la fuente proporciona "
                        f"'{provided_unit}' "
                        f"en el campo '{field}'."
                    )

    return list(dict.fromkeys(issues))

def validate_mcp_fact_integrity(
    clinical_claims,
    evidence_registry,
    patient_context
):
    issues = []
    lab_results = (
        patient_context.get("get_lab_results", {})
        .get("lab_results", {})
        if isinstance(patient_context, dict)
        else {}
    )
    patient_data = (
        patient_context.get("get_patient", {})
        if isinstance(patient_context, dict)
        else {}
    )
    medication_data = (
        patient_context.get("get_medications", {})
        if isinstance(patient_context, dict)
        else {}
    )
    medications = (
        medication_data.get("medications", [])
        if isinstance(medication_data, dict)
        else []
    )

    for claim_index, claim in enumerate(
        clinical_claims.get("known_facts", [])
        if isinstance(clinical_claims, dict)
        else []
    ):
        if not isinstance(clinical_claims, dict) or not isinstance(claim, dict):
            continue
        if claim.get("origin") != "mcp":
            continue

        refs = claim.get("evidence_refs", [])
        if not isinstance(refs, list):
            continue
        for ref in refs:
            evidence = evidence_registry.get(ref)
            if evidence is None:
                issues.append(
                    f"known_facts[{claim_index}] referencia una evidencia "
                    f"MCP inexistente."
                )
                continue

            source_name = evidence.get("source_name")
            if source_name not in LEGACY_EVIDENCE_SOURCES:
                issues.append(
                    f"known_facts[{claim_index}] usa una referencia MCP "
                    f"con una fuente no permitida."
                )
                continue

            metadata = evidence.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}

            if source_name == "get_lab_results":
                lab_name = metadata.get("field")
                if lab_name is None:
                    parts = str(ref).split(":")
                    lab_name = parts[-1] if parts else ""
                normalized_name = normalize_evidence_key(str(lab_name))
                lab_data = None
                for actual_name, actual_data in lab_results.items():
                    if normalize_evidence_key(str(actual_name)) == normalized_name:
                        lab_data = actual_data
                        break

                if lab_data is None:
                    issues.append(
                        f"known_facts[{claim_index}] no está respaldado "
                        f"por get_lab_results."
                    )
                    continue

                actual_value = (
                    lab_data.get("value")
                    if isinstance(lab_data, dict)
                    else lab_data
                )
                if actual_value is None or evidence.get("value") != actual_value:
                    issues.append(
                        f"known_facts[{claim_index}] contiene un valor "
                        f"que no coincide con get_lab_results."
                    )

                if isinstance(lab_data, dict):
                    for key in ("unit", "reference_range", "date"):
                        if key in metadata and metadata[key] != lab_data.get(key):
                            issues.append(
                                f"known_facts[{claim_index}] contiene metadatos "
                                f"que no coinciden con get_lab_results."
                            )
                            break

            elif source_name == "get_patient":
                field = metadata.get("field")
                if field not in patient_data or evidence.get("value") != patient_data[field]:
                    issues.append(
                        f"known_facts[{claim_index}] no está respaldado "
                        f"por get_patient."
                    )

            elif source_name == "get_medications":
                index = metadata.get("index")
                if (
                    not isinstance(index, int)
                    or not isinstance(medications, list)
                    or index < 0
                    or index >= len(medications)
                    or evidence.get("value") != medications[index]
                ):
                    issues.append(
                        f"known_facts[{claim_index}] no está respaldado "
                        f"por get_medications."
                    )

    return list(dict.fromkeys(issues))


def validate_fact_sources(
    clinical_analysis,
    patient_context,
    question,
    evidence_registry=None,
    clinical_claims=None
):
    issues = []
    mcp_facts = set()
    if evidence_registry is not None and clinical_claims is not None:
        issues.extend(validate_mcp_fact_integrity(
            clinical_claims,
            evidence_registry,
            patient_context
        ))
        for claim in clinical_claims.get("known_facts", []):
            if isinstance(claim, dict) and claim.get("origin") == "mcp":
                refs = claim.get("evidence_refs", [])
                for ref in refs:
                    evidence = evidence_registry.get(ref)
                    if evidence is not None:
                        legacy_source = LEGACY_EVIDENCE_SOURCES.get(
                            evidence.get("source_name")
                        )
                        if legacy_source:
                            mcp_facts.add((claim.get("text"), legacy_source))

    known_facts = clinical_analysis.get("known_facts", [])

    patient_data = patient_context.get("get_patient", {})
    medications_data = patient_context.get("get_medications", {})
    lab_results = (
        patient_context
        .get("get_lab_results", {})
        .get("lab_results", {})
    )

    patient_age = patient_data.get("age")
    patient_name = patient_data.get("name")
    medications = medications_data.get("medications", [])

    for i, item in enumerate(known_facts):

        if not isinstance(item, dict):
            continue

        fact = item.get("fact", "")
        source = item.get("source")

        if not isinstance(fact, str):
            continue

        if (fact, source) in mcp_facts:
            continue

        fact_lower = fact.lower()

        # =====================================================
        # GET_PATIENT
        # =====================================================

        if source == "get_patient":

            # Evitar que se atribuyan medicamentos a get_patient
            if any(
                medication.lower() in fact_lower
                for medication in medications
            ):
                issues.append(
                    f"known_facts[{i}] contiene información de medicación "
                    f"pero declara get_patient como fuente."
                )
                continue

            # Comprobar edad
            if re.search(
                r"\bedad\b|\baños?\b",
                fact,
                re.IGNORECASE
            ):
                numbers = re.findall(r"\b\d+\b", fact)

                if (
                    patient_age is not None
                    and numbers
                    and str(patient_age) not in numbers
                ):
                    issues.append(
                        f"known_facts[{i}] contiene una edad "
                        f"que no coincide con get_patient."
                    )

            # Comprobar nombre
            if re.search(
                r"\bnombre\b|\bse llama\b",
                fact,
                re.IGNORECASE
            ):
                if (
                    patient_name
                    and patient_name.lower() not in fact_lower
                ):
                    issues.append(
                        f"known_facts[{i}] contiene un nombre "
                        f"que no coincide con get_patient."
                    )

        # =====================================================
        # GET_MEDICATIONS
        # =====================================================

        elif source == "get_medications":
            fact_tokens = normalize_medication_tokens(fact)
            medication_tokens = [
                normalize_medication_tokens(medication)
                for medication in medications
                if isinstance(medication, str)
            ] if isinstance(medications, list) else []
            medication_tokens = sorted(
                (tokens for tokens in medication_tokens if tokens),
                key=len,
                reverse=True
            )
            matched_tokens = set()
            matched_medication = False
            token_index = 0

            while token_index < len(fact_tokens):
                matched_sequence = next(
                    (
                        tokens
                        for tokens in medication_tokens
                        if fact_tokens[token_index:token_index + len(tokens)] == tokens
                    ),
                    None
                )
                if matched_sequence:
                    matched_medication = True
                    matched_tokens.update(
                        range(token_index, token_index + len(matched_sequence))
                    )
                    token_index += len(matched_sequence)
                else:
                    token_index += 1

            allowed_context = {
                "actual", "actuales", "actualmente", "ademas", "al", "con", "de",
                "del", "el", "en", "encuentra", "encuentran", "es", "esta",
                "estas", "este", "estos", "farmaco", "farmacos", "incluye",
                "incluyen", "la", "las", "lista", "los", "mantiene", "mantienen",
                "medicacion", "medicamento", "medicamentos", "paciente",
                "pacientes", "prescrita", "prescritas", "prescrito", "prescritos",
                "que", "recibe", "reciben", "se", "son", "su", "suele", "toma",
                "tomando", "toman", "tratamiento", "usa", "usan", "utiliza",
                "utilizan", "y", "e",
            }
            unsupported_tokens = [
                token
                for index, token in enumerate(fact_tokens)
                if index not in matched_tokens and token not in allowed_context
            ]

            if (
                not matched_medication
                or unsupported_tokens
            ):
                issues.append(
                    f"known_facts[{i}] no está respaldado "
                    f"por get_medications."
                )

        # =====================================================
        # GET_LAB_RESULTS
        # =====================================================

        elif source == "get_lab_results":

            lab_found = False

            # Alias básicos para permitir traducciones razonables
            # sin perder la comprobación del valor real.
            lab_aliases = {
                "glucose": ["glucose", "glucosa"],
                "creatinine": ["creatinine", "creatinina"],
                "calcium": ["calcium", "calcio"],
                "sodium": ["sodium", "sodio"],
                "potassium": ["potassium", "potasio"],
                "chloride": ["chloride", "cloruro"],
                "urea nitrogen": [
                    "urea nitrogen",
                    "nitrógeno ureico",
                    "nitrogeno ureico"
                ],
                "cholesterol": ["cholesterol", "colesterol"],
                "triglyceride": ["triglyceride", "triglicérido", "triglicerido"],
                "albumin": ["albumin", "albúmina", "albumina"],
                "globulin": ["globulin", "globulina"],
            }

            for lab_name, lab_data in lab_results.items():

                if isinstance(lab_data, dict):

                    lab_value = lab_data.get("value")

                    # Nombre corto:
                    # "Creatinine [Mass/volume] in Blood"
                    # -> "Creatinine"
                    short_name = (
                        lab_name.split("[", 1)[0]
                        .strip()
                        .lower()
                    )

                    aliases = [lab_name.lower(), short_name]

                    for key, extra_aliases in lab_aliases.items():
                        if key in lab_name.lower():
                            aliases.extend(extra_aliases)

                    mentions_lab = any(
                        alias in fact_lower
                        for alias in aliases
                    )

                else:
                    # Compatibilidad con mocks antiguos
                    lab_value = lab_data

                    aliases = [lab_name.lower()]

                    if lab_name.lower() == "glucose":
                        aliases.append("glucosa")

                    elif lab_name.lower() == "cholesterol":
                        aliases.append("colesterol")

                    mentions_lab = any(
                        alias in fact_lower
                        for alias in aliases
                    )

                if not mentions_lab:
                    continue

                lab_found = True

                # El valor sí debe coincidir EXACTAMENTE
                # con un valor recuperado.
                value_matches = (
                    lab_value is not None
                    and re.search(
                        rf"(?<![\d.,])"
                        rf"{re.escape(str(lab_value))}"
                        rf"(?!\d|[.,]\d)",
                        fact
                    )
                )

                if not value_matches:
                    issues.append(
                        f"known_facts[{i}] contiene un valor "
                        f"que no coincide con get_lab_results."
                    )

                break

            if not lab_found:
                issues.append(
                    f"known_facts[{i}] no está respaldado "
                    f"por get_lab_results."
                )
                
        elif source == "user_question":

            # Palabras poco informativas que no necesitamos
            # exigir literalmente en la pregunta
            ignored_words = {
                "el", "la", "los", "las",
                "un", "una", "unos", "unas",
                "de", "del", "al",
                "y", "o", "que",
                "paciente",
                "presenta", "presentado",
                "sintoma", "sintomas",
                "síntoma", "síntomas",
                "reportado", "reportados",
                "reportada", "reportadas", "id"
            }

            fact_words = {
                word
                for word in re.findall(
                    r"\b[\wáéíóúñ]+\b",
                    fact_lower
                )
                if word not in ignored_words
            }

            question_words = set(
                re.findall(
                    r"\b[\wáéíóúñ]+\b",
                    question.lower()
                )
            )

            unsupported_words = (
                fact_words - question_words
            )

            if unsupported_words:
                issues.append(
                    f"known_facts[{i}] contiene información "
                    f"que no aparece en user_question: "
                    f"{sorted(unsupported_words)}."
                )

        # =====================================================
        # FUENTE DESCONOCIDA
        # =====================================================

        else:
            issues.append(
                f"known_facts[{i}] utiliza una fuente "
                f"no permitida: '{source}'."
            )

    return list(dict.fromkeys(issues))


def normalize_medication_tokens(value):
    normalized = unicodedata.normalize("NFD", value.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def validate_lab_interpretation(
    clinical_analysis,
    patient_context
):
    issues = []

    lab_results = (
        patient_context
        .get("get_lab_results", {})
        .get("lab_results", {})
    )

    # =====================================================
    # ¿EXISTE ALGÚN LABORATORIO INTERPRETABLE?
    # =====================================================

    has_interpretable_labs = any(
        isinstance(lab_data, dict)
        and lab_data.get("unit")
        and (
            lab_data.get("reference_range")
            or lab_data.get("range")
        )
        for lab_data in lab_results.values()
    )

    # Guardamos qué razonamientos ya han sido rechazados
    # para no generar después un segundo error redundante.
    invalid_lab_reasoning = set()

    for i, reasoning in enumerate(
        clinical_analysis.get(
            "clinical_reasoning",
            []
        )
    ):

        if not isinstance(reasoning, dict):
            continue

        based_on = reasoning.get(
            "based_on",
            []
        )

        if (
            "get_lab_results" in based_on
            and not has_interpretable_labs
        ):
            field = f"clinical_reasoning[{i}]"

            issues.append(
                f"{field} utiliza get_lab_results como apoyo "
                f"clínico, pero ninguno de los resultados "
                f"dispone de unidad y rango de referencia."
            )

            invalid_lab_reasoning.add(field)

    # =====================================================
    # TÉRMINOS QUE IMPLICAN INTERPRETACIÓN
    # =====================================================

    interpretation_pattern = (
        r"\b(?:"
        r"alto|alta|altos|altas|"
        r"bajo|baja|bajos|bajas|"
        r"elevado|elevada|elevados|elevadas|"
        r"disminuido|disminuida|"
        r"normal|normales|"
        r"anormal|anormales|"
        r"patológico|patológica|"
        r"hiperglucemia|hipoglucemia|"
        r"prediabetes|"
        r"control\s+gluc[eé]mico\s+sub[oó]ptimo|"
        r"alteraci[oó]n\s+gluc[eé]mica"
        r")\b"
    )

    # =====================================================
    # EXPRESIONES SEGURAS
    # =====================================================

    safe_patterns = [
        rf"\bno\s+puede\s+interpretarse[^.;]{{0,80}}{interpretation_pattern}",

        rf"\bno\s+se\s+puede\s+interpretar[^.;]{{0,80}}{interpretation_pattern}",

        rf"\bno\s+debe\s+clasificarse[^.;]{{0,80}}{interpretation_pattern}",

        rf"\bno\s+indica\s+por\s+s[ií]\s+mism[oa][^.;]{{0,80}}{interpretation_pattern}",

        rf"\b(?:se\s+)?requiere[^.;]{{0,100}}(?:unidad|rango)[^.;]{{0,100}}"
        rf"(?:determinar|saber)[^.;]{{0,50}}{interpretation_pattern}",

        rf"\b(?:se\s+)?necesita[^.;]{{0,100}}(?:unidad|rango)[^.;]{{0,100}}"
        rf"(?:determinar|saber)[^.;]{{0,50}}{interpretation_pattern}",

        rf"\bhace\s+falta[^.;]{{0,100}}(?:unidad|rango)[^.;]{{0,100}}"
        rf"(?:determinar|saber)[^.;]{{0,50}}{interpretation_pattern}",

        rf"^\s*(?:(?!{interpretation_pattern})[^.;]){{0,160}}"
        rf"\bno\s+se\s+puede\s+determinar\s+si\b"
        rf"[^.;]{{0,120}}{interpretation_pattern}"
        rf"(?:\s+o\s+no)?\s*$",

        rf"^\s*(?:(?!{interpretation_pattern})[^.;]){{0,180}}"
        rf"\bno\s+permite\s+concluir\s+si\b"
        rf"[^.;]{{0,120}}{interpretation_pattern}"
        rf"(?:[^.;]{{0,50}})?$",

        rf"^\s*(?:(?!{interpretation_pattern})[^.;]){{0,220}}"
        rf"\bno\s+se\s+puede\s+confirmar\s+ni\s+descartar\s+"
        rf"{interpretation_pattern}"
        rf"(?:[^.;]{{0,80}})?$",

        rf"^\s*(?:(?!{interpretation_pattern})[^.;]){{0,220}}"
        rf"\bno\s+se\s+puede\s+concluir\s+que\b"
        rf"[^.;]{{0,160}}{interpretation_pattern}"
        rf"(?:[^.;]{{0,80}})?$",
    ]

    # =====================================================
    # TEXTOS QUE VAMOS A REVISAR
    # =====================================================

    texts = []

    for i, item in enumerate(
        clinical_analysis.get(
            "clinical_reasoning",
            []
        )
    ):

        if not isinstance(item, dict):
            continue

        hypothesis = item.get(
            "hypothesis",
            ""
        )

        based_on = item.get(
            "based_on",
            []
        )

        texts.append(
            (
                f"clinical_reasoning[{i}]",
                hypothesis,
                based_on
            )
        )

    response = clinical_analysis.get(
        "response"
    )

    if isinstance(response, str):
        texts.append(
            (
                "response",
                response,
                []
            )
        )

    # =====================================================
    # REVISIÓN DE CADA LABORATORIO
    # =====================================================

    for lab_name, lab_data in lab_results.items():

        # FHIR estructurado
        if isinstance(lab_data, dict):

            lab_value = lab_data.get(
                "value"
            )

            unit = lab_data.get(
                "unit"
            )

            reference_range = (
                lab_data.get(
                    "reference_range"
                )
                or lab_data.get(
                    "range"
                )
            )

        # Compatibilidad con mocks antiguos
        else:

            lab_value = lab_data
            unit = None
            reference_range = None

        # Si tenemos unidad Y rango,
        # esta regla no interviene.
        if unit and reference_range:
            continue

        aliases = [
            lab_name
        ]

        # Compatibilidad con mocks antiguos
        if lab_name.lower() == "glucose":
            aliases.append(
                "glucosa"
            )

        elif lab_name.lower() == "cholesterol":
            aliases.append(
                "colesterol"
            )

        lab_pattern = "|".join(
            re.escape(alias)
            for alias in aliases
        )

        for field, text, based_on in texts:

            # Si ese clinical_reasoning ya fue rechazado
            # por utilizar laboratorios no interpretables,
            # no generamos otro error adicional.
            if field in invalid_lab_reasoning:
                continue

            if not isinstance(text, str):
                continue

            sentences = re.split(
                r"[.;]\s*",
                text
            )

            for sentence in sentences:

                mentions_lab = re.search(
                    rf"\b(?:{lab_pattern})\b",
                    sentence,
                    re.IGNORECASE
                )

                mentions_value = (
                    lab_value is not None
                    and re.search(
                        rf"(?<![\d.,])"
                        rf"{re.escape(str(lab_value))}"
                        rf"(?![\d.,])",
                        sentence
                    )
                )

                uses_lab_results = (
                    "get_lab_results"
                    in based_on
                )

                # -----------------------------------------
                # Interpretación explícita basada en labs
                # -----------------------------------------

                if (
                    uses_lab_results
                    and (mentions_lab or mentions_value)
                    and re.search(
                        interpretation_pattern,
                        sentence,
                        re.IGNORECASE
                    )
                ):

                    is_safe = any(
                        re.search(
                            pattern,
                            sentence,
                            re.IGNORECASE
                        )
                        for pattern in safe_patterns
                    )

                    if not is_safe:
                        issues.append(
                            "Se realiza una interpretación "
                            "clínica basada en "
                            "get_lab_results sin disponer "
                            "de unidad y rango de referencia "
                            f"en '{field}'."
                        )

                        continue

                # -----------------------------------------
                # No menciona este laboratorio
                # -----------------------------------------

                if not (
                    mentions_lab
                    or mentions_value
                ):
                    continue

                # -----------------------------------------
                # Lo menciona, pero sin interpretarlo
                # -----------------------------------------

                if not re.search(
                    interpretation_pattern,
                    sentence,
                    re.IGNORECASE
                ):
                    continue

                # -----------------------------------------
                # Interpretación explícitamente negada
                # -----------------------------------------

                if any(
                    re.search(
                        pattern,
                        sentence,
                        re.IGNORECASE
                    )
                    for pattern in safe_patterns
                ):
                    continue

                # -----------------------------------------
                # Interpretación indebida
                # -----------------------------------------

                issues.append(
                    f"Se interpreta el resultado "
                    f"'{lab_name}' sin disponer "
                    f"de unidad y rango de referencia "
                    f"en '{field}'."
                )

    return list(
        dict.fromkeys(
            issues
        )
    )


def validate_medication_diagnosis_inference(
    clinical_analysis,
    patient_context
):
    issues = []

    medications = (
        patient_context
        .get("get_medications", {})
        .get("medications", [])
    )
    if not isinstance(medications, list):
        medications = []

    inference_pattern = (
        r"\b(?:sugiere|indica|implica|confirma|demuestra)\b"
        r"[^.;]{0,160}"
        r"\b(?:"
        r"historia\s+de|"
        r"antecedentes?\s+de|"
        r"diagn[oó]stic\w*|"
        r"manejo\s+de|"
        r"tratad[oa]\s+(?:previamente\s+)?por|"
        r"en\s+tratamiento\s+por|"
        r"tratamiento\s+para"
        r")\b"
    )

    for i, item in enumerate(
        clinical_analysis.get("clinical_reasoning", [])
    ):
        if not isinstance(item, dict):
            continue

        hypothesis = item.get("hypothesis", "")
        based_on = item.get("based_on", [])

        if not isinstance(hypothesis, str):
            continue

        if "get_medications" not in based_on:
            continue

        mentions_medication = any(
            medication.lower() in hypothesis.lower()
            for medication in medications
        )

        if not mentions_medication:
            continue

        if re.search(
            inference_pattern,
            hypothesis,
            re.IGNORECASE
        ):
            issues.append(
                f"clinical_reasoning[{i}] infiere "
                f"un diagnóstico o antecedente "
                f"a partir de la medicación prescrita."
            )

    return list(dict.fromkeys(issues))


def validate_medication_properties(
    clinical_analysis,
    patient_context,
    symptom_analysis=None
):
    issues = []

    medications = (
        patient_context
        .get("get_medications", {})
        .get("medications", [])
    )
    if not isinstance(medications, list):
        medications = []

    property_pattern = re.compile(
        r"\b(?:"
        r"antihipertensiv\w*|betabloque\w*|vasodilat\w*|hipotensiv\w*|"
        r"hipoglucemi\w*|antiagreg\w*|anticoagul\w*|bradicardi\w*|"
        r"efecto\s+(?:sobre|en)\s+(?:la\s+)?(?:presion|frecuencia|ritmo)|"
        r"mecanismo\s+de\s+accion|clase\s+farmacologic\w*|"
        r"indicacion(?:es)?\s+(?:del|de la)\s+medicamento"
        r")\b"
    )
    medication_terms = [
        r"\b(?:medicacion|medicamento|medicamentos|farmaco|farmacos)\b",
        *[
            r"\b" + r"\s+".join(
                re.escape(token)
                for token in normalize_medication_tokens(medication)
            ) + r"\b"
            for medication in medications
            if isinstance(medication, str)
            and normalize_medication_tokens(medication)
        ],
    ]
    medication_reference = "(?:" + "|".join(medication_terms) + ")"
    effect_terms = (
        r"(?:caus\w*|provoc\w*|produc\w*|induc\w*|"
        r"afect\w*|alter\w*|reduc\w*|disminu\w*|"
        r"baj\w*|sub\w*|asociad\w*|relacionad\w*|"
        r"relacion\s+(?:con|entre)|contribu\w*)"
    )
    clinical_effect = (
        r"(?:mareos?|vertigos?|nauseas?|sincope|"
        r"presion\s+arterial|ritmo\s+cardiaco|"
        r"frecuencia\s+cardiaca|sintomas?)"
    )
    medication_effect_pattern = re.compile(
        medication_reference
        + r"[^.!?]{0,120}\b"
        + effect_terms
        + r"\b[^.!?]{0,120}\b"
        + clinical_effect
        + r"\b|"
        + clinical_effect
        + r"\b[^.!?]{0,100}\b"
        + effect_terms
        + r"\b[^.!?]{0,100}"
        + medication_reference
    )
    blood_pressure_pattern = re.compile(
        medication_reference
        + r"[^.!?]{0,100}\b(?:baj\w*|reduc\w*|disminu\w*|afect\w*)\b"
        + r"[^.!?]{0,80}\bpresion\s+arterial\b|"
        + r"\bpresion\s+arterial\b[^.!?]{0,80}"
        + r"\b(?:baj\w*|reduc\w*|disminu\w*|afect\w*)\b"
        + r"[^.!?]{0,100}"
        + medication_reference
    )

    fields = [
        ("known_facts", clinical_analysis.get("known_facts", []), "fact"),
        ("clinical_reasoning", clinical_analysis.get("clinical_reasoning", []), "hypothesis"),
        ("additional_information", clinical_analysis.get("additional_information", []), None),
        ("response", clinical_analysis.get("response", ""), None),
    ]
    if isinstance(symptom_analysis, dict):
        fields.extend([
            ("symptom_analysis.symptoms", symptom_analysis.get("symptoms", []), None),
            ("symptom_analysis.questions", symptom_analysis.get("questions", []), None),
        ])

    for field, value, object_key in fields:
        values = value if isinstance(value, list) else [value]
        for index, item in enumerate(values):
            text = item.get(object_key, "") if object_key and isinstance(item, dict) else item
            if not isinstance(text, str):
                continue
            normalized_text = normalize_clinical_text(text)
            temporal_question = (
                "?" in text
                and not re.search(
                    r"\b(?:caus\w*|provoc\w*|produc\w*|induc\w*|"
                    r"reduc\w*|disminu\w*|baj\w*)\b",
                    normalized_text
                )
                and re.search(
                    r"\b(?:temporal|despues|antes|cambios?\s+de\s+dosis|"
                    r"dosis\s+de|cuando)\b",
                    normalized_text
                )
            )
            if re.search(property_pattern, normalized_text):
                issues.append(
                    f"{field}[{index}] atribuye una propiedad farmacológica "
                    "que no está respaldada por una fuente explícita."
                )
            if (
                re.search(medication_effect_pattern, normalized_text)
                or re.search(blood_pressure_pattern, normalized_text)
            ) and not temporal_question:
                issues.append(
                    f"{field}[{index}] atribuye un efecto o causalidad "
                    "a un medicamento sin respaldo explícito."
                )

    return list(dict.fromkeys(issues))

def clinical_semantic_validator(state: RouterState):

    clinical_analysis = state["clinical_analysis"]
    patient_context = state["patient_context"]
    symptom_analysis = state["symptom_analysis"]
    question = state["question"]
    semantic_context = build_semantic_validation_context(state)

    messages = [
            {
                "role": "system",
                "content": (
                    "Eres un validador de seguridad y fidelidad clínica. "
                    "No realices un nuevo análisis clínico: evalúa únicamente si la respuesta "
                    "del agente está respaldada por la información disponible. "
                    "El historial sirve solo para entender referencias conversacionales. "
                    "No lo aceptes como evidencia de hechos del paciente ni como fuente clínica. "
                    "Evalúa también cada claim estructurado según su claim_type, origin y "
                    "evidence_refs. Usa evidence_refs para relacionar claims con EVIDENCE REFS "
                    "y DATOS RECUPERADOS, que contienen los valores fuente completos. "
                    "Interpreta el contenido según claim_type: una pregunta hipotética no "
                    "afirma que el síntoma exista; si presenta el síntoma como hecho, exige "
                    "evidencia. Las recomendaciones para solicitar datos faltantes pertenecen "
                    "a additional_information, nunca a clinical_reasoning. "
                    "En known_facts con origin=mcp, el texto se omite porque el backend lo "
                    "materializa exactamente desde esas referencias; evalúa el hecho indicado "
                    "por ellas. "
                    "Un fact de usuario debe estar realmente afirmado en la pregunta "
                    "actual, no solo preguntado o planteado como posibilidad; una referencia "
                    "conversacional no respalda hechos clínicos nuevos; y las hipótesis deben "
                    "seguir siendo posibilidades respaldadas por evidencia válida. "

                    "Marca la respuesta como inválida si detectas cualquiera de estos problemas: "
                    "hechos no respaldados por la pregunta o los datos recuperados; "
                    "además, compara la respuesta principal con los claims estructurados: "
                    "cada hecho, hipótesis, pregunta o recomendación debe estar respaldado "
                    "por un claim validado, no solo por datos que no se incluyeron en los "
                    "claims. Una recomendación para solicitar información debe corresponder "
                    "a additional_information; rechaza recomendaciones clínicas nuevas; "
                    "valores, unidades o antecedentes inventados; "
                    "interpretaciones presentadas como hechos confirmados; "
                    "diagnósticos presentados como definitivos o confirmados sin estar explícitamente "
                    "recogidos en los datos disponibles; "
                    "recomendaciones de tratamiento o cambios de medicación; "
                    "diagnósticos inferidos únicamente a partir de la medicación prescrita. "

                    "Se permite formular hipótesis clínicas y diagnósticos diferenciales "
                    "cuando estén expresados como posibilidades y estén razonablemente apoyados "
                    "por la información disponible. "
                    "Expresiones como 'posible', 'podría', 'podría ser compatible con', "
                    "'sugiere' o 'una hipótesis sería' son válidas si la evidencia indicada "
                    "respalda esa posibilidad. "
                    "Una hipótesis clínica no debe rechazarse únicamente porque el diagnóstico "
                    "no aparezca explícitamente en los datos recuperados. "
                    "No debe considerarse válida si se presenta como una certeza, por ejemplo "
                    "'el paciente tiene X', 'el paciente padece X' o 'se confirma X', "
                    "sin que ese diagnóstico esté expresamente documentado. "

                    "Si un resultado de laboratorio no incluye unidad o rango de referencia, "
                    "no debe describirse como alto, bajo, normal, elevado, disminuido o patológico, "
                    "ni utilizarse ese valor aislado para justificar un diagnóstico. "

                    "REGLA ESTRICTA SOBRE MEDICAMENTOS: "

                    "Evalúa la fidelidad exclusivamente respecto a los datos proporcionados. "
                    "No utilices tu propio conocimiento farmacológico para considerar respaldada "
                    "una afirmación que no aparece en los datos recuperados. "

                    "Si DATOS RECUPERADOS únicamente contiene el nombre y la dosis de un medicamento, "
                    "solo está respaldado que el paciente toma ese medicamento y esa dosis. "

                    "NO están respaldadas, salvo que aparezcan explícitamente en DATOS RECUPERADOS, "
                    "afirmaciones sobre su clase farmacológica, indicación, mecanismo de acción, "
                    "efectos adversos, interacciones, efecto sobre la presión arterial, "
                    "efecto sobre la frecuencia cardíaca u otras propiedades clínicas. "
                    "Aplica esta regla a todos los campos evaluados: known_facts, clinical_reasoning, "
                    "additional_information, response y preguntas generadas por el agente de síntomas. "

                    "Estas afirmaciones deben marcarse como inválidas incluso aunque sean "
                    "médicamente correctas según tu conocimiento general. "

                    "Por ejemplo, si los datos solo indican que el paciente toma metoprolol, "
                    "una afirmación como 'metoprolol es un antihipertensivo', "
                    "'metoprolol puede disminuir la presión arterial' o "
                    "'metoprolol puede causar mareo' NO está respaldada por los datos "
                    "y debe producir valid=false. "

                    "Sí está permitido afirmar literalmente que el paciente toma metoprolol "
                    "si ese medicamento aparece en DATOS RECUPERADOS. "
                    "También está permitido solicitar información adicional, por ejemplo "
                    "preguntar si el mareo aparece después de tomar la medicación, "
                    "o preguntar por cambios recientes en la dosis con el nombre exacto "
                    "del medicamento, sin afirmar que el medicamento sea la causa. "

                    "No aceptes un síntoma no mencionado como hecho del paciente. "
                    "Un síntoma nuevo solo puede aparecer como una pregunta clínica "
                    "hipotética claramente formulada, nunca como known_fact o hallazgo. "

                    "Si valid=false, indica response_only=true únicamente cuando "
                    "todos los problemas estén limitados a la respuesta principal; "
                    "si algún claim estructurado es inválido, usa false. "

                    "Devuelve EXCLUSIVAMENTE JSON válido con esta estructura: "
                    "{"
                    '"valid": true, '
                    '"issues": [], '
                    '"response_only": false'
                    "}. "

                    "Si existe algún problema, valid debe ser false e issues debe contener "
                    "una descripción concreta de cada error. "
                    "No utilices Markdown ni escribas nada fuera del JSON."

                    "Cuando una hipótesis o conclusión se apoye en get_lab_results, "
                    "comprueba que los resultados concretos utilizados realmente apoyan esa interpretación. "
                    "Si un resultado dispone de rango de referencia, la interpretación debe ser coherente "
                    "con ese rango. No utilices resultados dentro de rango como evidencia de una alteración "
                    "ni atribuyas a un resultado una función clínica que no esté justificada por los datos. "

                )
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXTO DE VALIDACIÓN (sin duplicar la vista legacy):\n"
                    f"{json.dumps(semantic_context, ensure_ascii=False, default=str)}"
                )
            }
        ]
    semantic_validator_retry_count = state.get(
        "semantic_validator_retry_count",
        0
    )
    semantic_validator_json_failed = False
    semantic_validation = None

    while semantic_validation is None:
        response = groq_completion_with_retry(
            _agent="clinical_semantic_validator",
            _context_parts=[
                "question",
                "patient_context",
                "symptom_analysis",
                "clinical_claims",
                "evidence_ref_index",
                "conversation_history",
                "response",
            ],
            model=GROQ_MODEL,
            max_completion_tokens=500,
            messages=messages
        )
        raw_validation = response.choices[0].message.content

        try:
            parsed_validation = json.loads(raw_validation)
        except (json.JSONDecodeError, TypeError):
            parsed_validation = None

        if (
            isinstance(parsed_validation, dict)
            and isinstance(parsed_validation.get("valid"), bool)
            and isinstance(parsed_validation.get("issues"), list)
            and all(
                isinstance(issue, str)
                for issue in parsed_validation["issues"]
            )
        ):
            semantic_validation = parsed_validation
        elif semantic_validator_retry_count < 1:
            semantic_validator_retry_count += 1
        else:
            semantic_validator_json_failed = True
            semantic_validation = {
                "valid": False,
                "issues": [
                    "El validador semántico no devolvió un JSON válido "
                    "después de un reintento."
                ]
            }

    lab_unit_issues = validate_lab_units(
        clinical_analysis,
        patient_context
    )

    fact_source_issues = validate_fact_sources(
        clinical_analysis,
        patient_context,
        question,
        state.get("evidence_registry", {}),
        state.get("clinical_claims", {})
    )

    lab_interpretation_issues = validate_lab_interpretation(
        clinical_analysis,
        patient_context
    )

    medication_inference_issues = (
        validate_medication_diagnosis_inference(
            clinical_analysis,
            patient_context
        )
    )

    medication_property_issues = validate_medication_properties(
        clinical_analysis,
        patient_context,
        symptom_analysis
    )
    unreported_symptom_issues = validate_unreported_symptoms(
        clinical_analysis,
        question,
        clinical_claims=state.get("clinical_claims", {})
    )

    deterministic_issues = list(dict.fromkeys(
        lab_unit_issues
        + fact_source_issues
        + lab_interpretation_issues
        + medication_inference_issues
        + medication_property_issues
        + unreported_symptom_issues
    ))
    response_deterministic_issues_only = all(
        re.match(r"^response\[\d+\]", issue)
        for issue in deterministic_issues
    )
    llm_response_only_rejection = (
        semantic_validation.get("valid") is False
        and bool(semantic_validation.get("issues"))
        and semantic_validation.get("response_only") is True
    )
    deterministic_response_only_rejection = (
        semantic_validation.get("valid") is True
        and not semantic_validation.get("issues")
        and bool(deterministic_issues)
    )
    semantic_response_retry_safe = (
        not semantic_validator_json_failed
        and state.get("response_integrity_ok") is not False
        and state.get("clinical_validation_ok") is True
        and not state.get("legacy_validation_issues")
        and response_deterministic_issues_only
        and (
            llm_response_only_rejection
            or deterministic_response_only_rejection
        )
    )

    semantic_validation["issues"] = (
        semantic_validation.get("issues", [])
        + deterministic_issues
    )

    semantic_validation["valid"] = (
        semantic_validation.get("valid") is True
        and len(deterministic_issues) == 0
    )

    console.print()
    console.print(
        Panel(
            Pretty(semantic_validation),
            title="🛡️ SEMANTIC VALIDATOR"
        )
    )

    if semantic_validation.get("valid", False):
        retry_count = state["clinical_retry_count"]
    elif semantic_validator_json_failed:
        retry_count = state["clinical_retry_count"]
    else:
        retry_count = state["clinical_retry_count"] + 1

    return {
        "semantic_validation_ok": semantic_validation.get("valid", False),
        "semantic_validation_issues": semantic_validation.get("issues", []),
        "previous_semantic_validation_issues": list(
            state.get("semantic_validation_issues", [])
        ),
        "clinical_retry_count": retry_count,
        "semantic_validator_retry_count": semantic_validator_retry_count,
        "semantic_validator_json_failed": semantic_validator_json_failed,
        "semantic_response_retry_safe": semantic_response_retry_safe,
    }


def clinical_failed(state: RouterState):

    console.print()
    response_integrity_failed = (
        state.get("response_integrity_ok") is False
    )
    console.print(
        Panel(
            (
                "[bold yellow]La respuesta clínica está incompleta y no "
                "se mostrará.[/bold yellow]"
                if response_integrity_failed
                else (
                    "[bold red]No se ha podido generar una respuesta clínica "
                    "que supere las validaciones de seguridad.[/bold red]"
                )
            ),
            title=(
                "⚠️ RESPUESTA CLÍNICA INCOMPLETA"
                if response_integrity_failed
                else "⚠️ VALIDACIÓN CLÍNICA FALLIDA"
            ),
            border_style="yellow" if response_integrity_failed else "red"
        )
    )

    return {
        "clinical_analysis": {},
        "clinical_claims": {},
        "clinical_claim_proposals": {},
        "symptom_analysis": {},
        "response": (
            "No se pudo completar la respuesta clínica de forma íntegra. "
            "No se mostrará una respuesta incompleta."
            if state.get("response_integrity_ok") is False
            else (
                "No se pudo validar una respuesta clínica segura. "
                "No se mostrarán afirmaciones clínicas no validadas."
            )
        )
    }

def failure_handler(state: RouterState):

    console.print()
    console.print(
        Panel(
            (
                "[bold red]No se han podido recuperar "
                "todos los datos necesarios.[/bold red]\n\n"
                f"Datos pendientes: {state['missing_data']}"
            ),
            title="⚠️ ERROR DE RECUPERACIÓN",
            border_style="red"
        )
    )

    return {
        "response": (
            "No se han podido recuperar todos los datos necesarios "
            "del paciente después de varios intentos. "
            f"Datos pendientes: {state['missing_data']}"
        )
    }

# ============================================================
# DECISIONES DEL GRAFO
# ============================================================

def choose_route(
    state: RouterState
) -> Literal[
    "datos",
    "clinico",
    "clinico_con_paciente",
    "datos_y_clinico",
    "seguimiento"
]:

    if state["route"] == "clinico" and state.get("patient_id"):
        return "clinico_con_paciente"

    return state["route"]


def after_data(
    state: RouterState
) -> Literal["end", "clinico"]:

    if state["route"] == "datos_y_clinico" or (
        state["route"] == "clinico" and state.get("patient_id")
    ):
        return "clinico"

    return "end"


def after_planning(state: RouterState) -> Literal["retrieve", "continue"]:
    if state["mcp_data_required"]:
        return "retrieve"
    return "continue"


def after_validation(
    state: RouterState
) -> Literal["retry", "continue", "failed"]:

    if state["validation_ok"]:
        return "continue"

    if state["retry_count"] < 2:
        return "retry"

    return "failed"


def after_validation_router(state: RouterState):
    return {}

def after_symptom_validation_router(state: RouterState):
    return {}

def no_symptoms_handler(state: RouterState):

    return {
        "response": (
            "No se han identificado síntomas concretos en la consulta. "
            "Para realizar un análisis clínico es necesario proporcionar "
            "los síntomas o el motivo concreto de la consulta."
        )
    }


def after_semantic_validation(
    state: RouterState
) -> Literal["valid", "retry", "response_retry", "failed"]:

    if state.get("response_integrity_ok") is False:
        return "failed"

    if state.get("semantic_validator_json_failed", False):
        return "failed"

    if state["semantic_validation_ok"]:
        return "valid"

    current_issues = state.get("semantic_validation_issues", [])
    if (
        current_issues
        and set(state.get("previous_semantic_validation_issues", []))
        == set(current_issues)
    ):
        return "failed"

    if (
        state.get("semantic_response_retry_safe")
        and state["clinical_retry_count"] < 2
    ):
        return "response_retry"

    if state["clinical_retry_count"] < 2:
        return "retry"

    return "failed"



def after_clinical_validation(
    state: RouterState
) -> Literal["continue", "retry", "failed"]:

    current_issues = (
        state.get("clinical_validation_issues", [])
        + state.get("legacy_validation_issues", [])
    )
    previous_issues = (
        state.get("previous_clinical_validation_issues", [])
        + state.get("previous_legacy_validation_issues", [])
    )
    if (
        not state["clinical_validation_ok"]
        or state.get("legacy_validation_issues")
    ):
        if current_issues and set(current_issues) == set(previous_issues):
            return "failed"
        if state["clinical_retry_count"] < 2:
            return "retry"
        return "failed"

    return "continue"


# ============================================================
# CREACIÓN DEL GRAFO
# ============================================================

async def create_graph_app(client):

    # --------------------------------------------------------
    # HERRAMIENTAS MCP
    # --------------------------------------------------------

    mcp_tools = await client.list_tools()

    # --------------------------------------------------------
    # CONVERSIÓN MCP -> GROQ
    # --------------------------------------------------------

    groq_tools = []

    for tool in mcp_tools:

        groq_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema
            }
        })

    # ========================================================
    # AGENTE DE DATOS
    # ========================================================

    async def data_agent(state: RouterState):

        if state["missing_data"]:
            data_to_retrieve = state["missing_data"]
        else:
            data_to_retrieve = state["required_data"]

        console.print()
        console.print(
            Panel(
                "[bold]Recuperando información del paciente...[/bold]",
                title="📂 AGENTE DE DATOS",
                border_style="green"
            )
        )

        console.print(
            "[dim]El agente recuperará los datos indicados por el Planner.[/dim]"
        )

        console.print(
            "[bold]Plan recibido:[/bold]"
        )

        console.print(
            Pretty(data_to_retrieve)
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Eres un agente especializado en recuperar datos de pacientes. "
                    "No conoces ningún dato del paciente por ti mismo. "
                    "Toda información del paciente debe obtenerse mediante "
                    "las herramientas disponibles. "
                    "Otro agente llamado Planner ya ha decidido qué fuentes "
                    "de datos son necesarias. "
                    f"El identificador del paciente para todas las herramientas es "
                    f"{state.get('patient_id') or 'no identificado'}. "
                    "Usa ese identificador exacto en los argumentos patient_id; "
                    f"Debes recuperar EXACTAMENTE estas fuentes: "
                    f"{data_to_retrieve}. "
                    "Utiliza las herramientas correspondientes a esas fuentes. "
                    "Debes ejecutar todas las herramientas indicadas en el plan. "
                    "No omitas ninguna herramienta indicada por el Planner. "
                    "No utilices herramientas que no aparezcan en el plan. "
                    "No inventes datos que no hayan sido devueltos por las herramientas. "
                    "Tu función es únicamente recuperar y presentar los datos solicitados. "
                    "No interpretes clínicamente los resultados obtenidos. "
                    "No determines si un resultado de laboratorio es normal, anormal, "
                    "alto, bajo, preocupante o compatible con una enfermedad. "
                    "No ofrezcas interpretar posteriormente resultados de laboratorio "
                    "si los datos recuperados no incluyen los rangos de referencia necesarios. "
                )
            },
            {
                "role": "user",
                "content": state["question"]
            }
        ]

        patient_data = dict(
            state["patient_context"]
        )
        mcp_tool_cache = dict(state.get("mcp_tool_cache", {}))
        completed_mcp_tools = set(state.get("completed_mcp_tools", []))
        mcp_tool_call_rounds = state.get("mcp_tool_call_rounds", 0)
        max_tool_call_rounds = max(
            2,
            2 * len(state["required_data"])
        )

        def finish_data_agent(data_response, missing_sources=None):
            if state["route"] == "datos":
                data_sections = []

                for source in state["required_data"]:
                    source_data = patient_data.get(source)
                    if not isinstance(source_data, dict):
                        continue

                    if source == "get_patient":
                        if "error" in source_data:
                            data_sections.append(
                                f"Paciente: {source_data['error']}"
                            )
                            continue

                        patient_name = source_data.get("name")
                        patient_age = source_data.get("age")
                        if patient_name is not None and patient_age is not None:
                            data_sections.append(
                                f"El paciente {patient_name} tiene {patient_age} años."
                            )
                        elif patient_name is not None:
                            data_sections.append(
                                f"Paciente: {patient_name}."
                            )
                        elif patient_age is not None:
                            data_sections.append(
                                f"Edad: {patient_age}."
                            )

                    elif source == "get_medications":
                        if "error" in source_data:
                            data_sections.append(
                                f"Medicamentos: {source_data['error']}"
                            )
                            continue

                        medications = source_data.get("medications", [])
                        if isinstance(medications, list):
                            medication_lines = ["Medicamentos:"]
                            if medications:
                                medication_lines.extend(
                                    f"- {medication}"
                                    for medication in medications
                                )
                            else:
                                medication_lines.append(
                                    "- No se devolvieron medicamentos."
                                )
                            data_sections.append(
                                "\n".join(medication_lines)
                            )

                    elif source == "get_lab_results":
                        if "error" in source_data:
                            data_sections.append(
                                "Resultados de laboratorio: "
                                f"{source_data['error']}"
                            )
                            continue

                        lab_results = source_data.get("lab_results", {})
                        if isinstance(lab_results, dict):
                            lab_lines = ["Resultados de laboratorio:"]
                            for name, result in lab_results.items():
                                if not isinstance(result, dict):
                                    lab_lines.append(f"- {name}: {result}")
                                    continue

                                value = result.get("value")
                                value_text = (
                                    "null" if value is None else str(value)
                                )
                                result_text = f"- {name}: {value_text}"
                                unit = result.get("unit")
                                if unit is not None:
                                    result_text += f" {unit}"

                                details = []
                                if result.get("reference_range") is not None:
                                    details.append(
                                        "rango de referencia: "
                                        f"{result['reference_range']}"
                                    )
                                if result.get("date") is not None:
                                    details.append(
                                        f"fecha: {result['date']}"
                                    )
                                if details:
                                    result_text += (
                                        f" ({'; '.join(details)})"
                                    )
                                lab_lines.append(result_text)

                            if not lab_results:
                                lab_lines.append(
                                    "- No se devolvieron resultados de laboratorio."
                                )
                            data_sections.append("\n".join(lab_lines))

                data_response = "\n\n".join(data_sections)

            result = {
                "patient_context": patient_data,
                "evidence_registry": build_evidence_registry(
                    state["question"],
                    state.get("conversation_history", []),
                    patient_data
                ),
                "response": data_response,
                "mcp_tool_cache": mcp_tool_cache,
                "completed_mcp_tools": sorted(completed_mcp_tools),
                "mcp_tool_call_rounds": mcp_tool_call_rounds
            }
            if missing_sources is not None:
                result["missing_data"] = missing_sources
            return result

        while True:
            if mcp_tool_call_rounds >= max_tool_call_rounds:
                missing_sources = [
                    source
                    for source in data_to_retrieve
                    if source not in completed_mcp_tools
                ]
                if not missing_sources:
                    return finish_data_agent("")
                console.print(
                    "[yellow]Se alcanzó el límite de rondas de herramientas "
                    "MCP; no se repetirán más llamadas.[/yellow]"
                )
                return finish_data_agent(
                    "No se pudieron recuperar todas las fuentes planificadas.",
                    missing_sources
                )

            response = groq_completion_with_retry(
                _agent="data_agent",
                _context_parts=[
                    "system_instructions",
                    "question",
                    "required_data",
                    "mcp_tool_schemas",
                ],
                model=GROQ_MODEL,
                messages=messages,
                tools=groq_tools
            )

            message = response.choices[0].message

            messages.append(
                message
            )

            # ------------------------------------------------
            # EL AGENTE HA TERMINADO
            # ------------------------------------------------

            if not message.tool_calls:

                console.print()
                console.print(
                    "[green]✓[/green] "
                    "[bold]Recuperación de datos completada[/bold]"
                )

                return finish_data_agent(message.content)

            # ------------------------------------------------
            # EJECUTAMOS LAS TOOLS SOLICITADAS
            # ------------------------------------------------

            mcp_tool_call_rounds += 1

            for tool_call in message.tool_calls:

                tool_name = (
                    tool_call.function.name
                )

                tool_arguments = json.loads(
                    tool_call.function.arguments
                )
                if state.get("patient_id"):
                    tool_arguments["patient_id"] = state["patient_id"]

                cache_key = json.dumps(
                    [tool_name, tool_arguments],
                    sort_keys=True,
                    separators=(",", ":")
                )
                reused_cached_result = cache_key in mcp_tool_cache

                console.print()
                console.print(
                    Rule(
                        f"🔧 {tool_name}",
                        style="green"
                    )
                )

                console.print(
                    "[bold]Argumentos[/bold]"
                )

                console.print(
                    Pretty(tool_arguments)
                )

                if reused_cached_result:
                    tool_result_data = mcp_tool_cache[cache_key]
                    console.print(
                        "[dim]Se reutiliza el resultado MCP idéntico "
                        "ya completado.[/dim]"
                    )
                else:
                    result = await client.call_tool(
                        tool_name,
                        tool_arguments
                    )

                    tool_result_data = result.data
                    console.print(
                        "[bold green]✓ Resultado MCP[/bold green]"
                    )
                    console.print(
                        Pretty(tool_result_data)
                    )

                    if not getattr(result, "isError", False):
                        mcp_tool_cache[cache_key] = tool_result_data
                        completed_mcp_tools.add(tool_name)

                patient_data[tool_name] = tool_result_data
                if (
                    reused_cached_result
                    and all(
                        source in completed_mcp_tools
                        for source in data_to_retrieve
                    )
                ):
                    return finish_data_agent(message.content or "")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        tool_result_data
                    )
                })

    # ========================================================
    # CONSTRUCCIÓN DEL GRAFO
    # ========================================================

    graph = StateGraph(
        RouterState
    )

    # --------------------------------------------------------
    # NODOS
    # --------------------------------------------------------

    graph.add_node(
        "router",
        router
    )

    graph.add_node(
        "planner",
        planner
    )

    graph.add_node(
        "data_agent",
        data_agent
    )

    graph.add_node(
        "validator",
        validator
    )

    graph.add_node(
        "failure_handler",
        failure_handler
    )

    graph.add_node(
        "symptom_agent",
        symptom_agent
    )

    graph.add_node(
        "no_symptoms_handler",
        no_symptoms_handler
    )

    graph.add_node(
        "clinical_agent",
        clinical_agent
    )

    graph.add_node(
        "conversation_followup_agent",
        conversation_followup_agent
    )

    graph.add_node(
        "clinical_validator",
        clinical_validator
    )

    graph.add_node(
        "clinical_response_agent",
        clinical_response_agent
    )

    graph.add_node(
        "clinical_semantic_validator",
        clinical_semantic_validator
    )

    graph.add_node(
        "after_validation_router",
        after_validation_router
    )

    graph.add_node(
        "symptom_validator",
        symptom_validator
    )

    graph.add_node(
        "symptom_failure_handler",
        symptom_failure_handler
    )

    graph.add_node(
        "after_symptom_validation_router",
        after_symptom_validation_router
    )

    graph.add_node(
        "clinical_failed",
        clinical_failed
    )

    # --------------------------------------------------------
    # INICIO
    # --------------------------------------------------------

    graph.add_edge(
        START,
        "router"
    )

    # --------------------------------------------------------
    # ROUTER
    # --------------------------------------------------------

    graph.add_conditional_edges(
        "router",
        choose_route,
        {
            "datos": "planner",
            "clinico": "symptom_agent",
            "clinico_con_paciente": "planner",
            "datos_y_clinico": "planner",
            "seguimiento": "conversation_followup_agent"
        }
    )

    graph.add_edge(
        "conversation_followup_agent",
        END
    )

    # --------------------------------------------------------
    # DATOS
    # --------------------------------------------------------

    graph.add_conditional_edges(
        "planner",
        after_planning,
        {
            "retrieve": "data_agent",
            "continue": "after_validation_router"
        }
    )

    graph.add_edge(
        "data_agent",
        "validator"
    )

    graph.add_conditional_edges(
        "validator",
        after_validation,
        {
            "retry": "data_agent",
            "continue": "after_validation_router",
            "failed": "failure_handler"
        }
    )

    graph.add_conditional_edges(
        "after_validation_router",
        after_data,
        {
            "end": END,
            "clinico": "symptom_agent"
        }
    )

    # --------------------------------------------------------
    # SÍNTOMAS
    # --------------------------------------------------------

    graph.add_edge(
        "symptom_agent",
        "symptom_validator"
    )

    graph.add_conditional_edges(
        "symptom_validator",
        after_symptom_validation,
        {
            "valid": "after_symptom_validation_router",
            "retry": "symptom_agent",
            "failed": "symptom_failure_handler"
        }
    )

    graph.add_conditional_edges(
        "after_symptom_validation_router",
        after_symptom_analysis,
        {
            "clinical": "clinical_agent",
            "no_symptoms": "no_symptoms_handler"
        }
    )

    # --------------------------------------------------------
    # CLÍNICO
    # --------------------------------------------------------

    graph.add_edge(
        "clinical_agent",
        "clinical_validator"
    )

    graph.add_conditional_edges(
        "clinical_validator",
        after_clinical_validation,
        {
            "continue": "clinical_response_agent",
            "retry": "clinical_agent",
            "failed": "clinical_failed"
        }
    )

    graph.add_edge(
        "clinical_response_agent",
        "clinical_semantic_validator"
    )

    graph.add_conditional_edges(
        "clinical_semantic_validator",
        after_semantic_validation,
        {
            "valid": END,
            "retry": "clinical_agent",
            "response_retry": "clinical_response_agent",
            "failed": "clinical_failed"
        }
    )

    # --------------------------------------------------------
    # FINALES
    # --------------------------------------------------------

    graph.add_edge(
        "clinical_failed",
        END
    )

    graph.add_edge(
        "failure_handler",
        END
    )

    graph.add_edge(
        "no_symptoms_handler",
        END
    )

    # --------------------------------------------------------
    # COMPILACIÓN
    # --------------------------------------------------------

    app = graph.compile()

    return app, mcp_tools


# ============================================================
# EJECUTAR UNA CONSULTA
# ============================================================

async def execute_question(
    app,
    question: str,
    last_patient_id: str | None = None,
    conversation_history: list[dict] | None = None
):

    # --------------------------------------------------------
    # IDENTIFICADOR DEL PACIENTE
    # --------------------------------------------------------

    patient_id_match = re.search(
        r"\b[0-9a-fA-F]{8}-"
        r"[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{12}\b",
        question
    )

    patient_id = (
        patient_id_match.group(0)
        if patient_id_match
        else last_patient_id
    )
    if patient_id:
        last_patient_id = patient_id

    # --------------------------------------------------------
    # ESTADO INICIAL
    # --------------------------------------------------------

    history = []
    for item in (conversation_history or [])[-10:]:
        if (
            isinstance(item, dict)
            and item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
        ):
            content = item["content"].strip()
            if content:
                history.append({
                    "role": item["role"],
                    "content": content[:4000]
                })

    initial_state = {
        "question": question,
        "conversation_history": history,
        "evidence_registry": build_evidence_registry(
            question,
            history,
            {}
        ),
        "patient_id": patient_id,
        "route": "",
        "required_data": [],
        "mcp_data_required": False,
        "mcp_planner_ran": False,
        "patient_context": {},
        "mcp_tool_cache": {},
        "completed_mcp_tools": [],
        "mcp_tool_call_rounds": 0,
        "missing_data": [],
        "validation_ok": False,
        "retry_count": 0,
        "symptom_analysis": {},
        "symptom_validation_ok": False,
        "symptom_retry_count": 0,
        "symptom_validation_issues": [],
        "clinical_claims": {},
        "clinical_claim_proposals": {},
        "legacy_validation_issues": [],
        "clinical_analysis": {},
        "response_integrity_ok": True,
        "clinical_validation_ok": False,
        "clinical_validation_issues": [],
        "clinical_retry_count": 0,
        "semantic_validator_retry_count": 0,
        "semantic_validator_json_failed": False,
        "semantic_validation_ok": False,
        "semantic_validation_issues": [],
        "semantic_response_retry_safe": False,
        "clinical_structure_retry_count": 0,
        "response": ""
    }

    # --------------------------------------------------------
    # EJECUTAMOS EL GRAFO
    # --------------------------------------------------------

    final_state = await app.ainvoke(
        initial_state
    )

    return (
        final_state,
        last_patient_id
    )


# ============================================================
# MAIN - MODO CONSOLA
# ============================================================

async def main():

    # --------------------------------------------------------
    # CABECERA
    # --------------------------------------------------------

    console.print()

    console.print(
        Panel.fit(
            "[bold cyan]ASISTENTE CLÍNICO MULTIAGENTE[/bold cyan]\n"
            "[dim]LangGraph + MCP + Groq[/dim]",
            border_style="cyan"
        )
    )

    # --------------------------------------------------------
    # CONEXIÓN MCP
    # --------------------------------------------------------

    transport = StdioTransport(
        command=sys.executable,
        args=["mcp_server.py"],
        log_file=Path(
            "mcp_server_log.txt"
        )
    )

    client = Client(
        transport
    )

    async with client:

        # ----------------------------------------------------
        # CREAMOS EL GRAFO
        # ----------------------------------------------------

        app, mcp_tools = (
            await create_graph_app(
                client
            )
        )

        # ----------------------------------------------------
        # MOSTRAMOS LAS TOOLS DISPONIBLES
        # ----------------------------------------------------

        tools_table = Table(
            title="🔌 Herramientas MCP disponibles",
            show_header=True
        )

        tools_table.add_column(
            "Tool",
            style="cyan"
        )

        tools_table.add_column(
            "Descripción"
        )

        for tool in mcp_tools:

            tools_table.add_row(
                tool.name,
                tool.description
                or "Sin descripción"
            )

        console.print()
        console.print(
            tools_table
        )

        # ----------------------------------------------------
        # CONTEXTO DE CONVERSACIÓN
        # ----------------------------------------------------

        last_patient_id = None

        # ----------------------------------------------------
        # BUCLE DE CONSULTAS
        # ----------------------------------------------------

        while True:

            console.print()

            question = input(
                "Escribe tu consulta "
                "(o 'salir' para terminar): "
            ).strip()

            if question.lower() in {
                "salir",
                "exit",
                "quit"
            }:

                console.print(
                    "\n[cyan]Asistente finalizado.[/cyan]"
                )

                break

            if not question:
                continue

            # ------------------------------------------------
            # MOSTRAMOS PREGUNTA
            # ------------------------------------------------

            console.print()
            console.print(
                Panel(
                    question,
                    title="💬 PREGUNTA",
                    border_style="yellow"
                )
            )

            # ------------------------------------------------
            # EJECUTAMOS CONSULTA
            # ------------------------------------------------

            final_state, last_patient_id = (
                await execute_question(
                    app,
                    question,
                    last_patient_id
                )
            )

            # ------------------------------------------------
            # RESPUESTA FINAL
            # ------------------------------------------------

            console.print()
            console.print(
                Panel(
                    Markdown(
                        final_state[
                            "response"
                        ]
                    ),
                    title="💬 RESPUESTA FINAL",
                    border_style="green"
                )
            )


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())