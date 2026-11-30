"""Independent demo for the hematology MCP subgraph."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# Load project .env before checking Groq configuration.
load_dotenv(REPOSITORY_ROOT / ".env")
load_dotenv(REPOSITORY_ROOT / "backend" / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ejecuta el agente hematológico aislado")
    parser.add_argument("patient_id")
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--question", default="")
    parser.add_argument("--objective", default="")
    parser.add_argument("--model", default=os.getenv("HEMATOLOGY_MODEL", "openai/gpt-oss-20b"))
    parser.add_argument("--no-groq", action="store_true",
                        help="Usa un modelo local simulado; no llama a Groq")
    return parser.parse_args()


class SimulatedCompletion:
    """State-local stand-in with real per-call tool IDs."""

    def __init__(self):
        self.decision = 0

    def __call__(self, **kwargs):
        if self.decision == 0:
            self.decision = 1
            return type("Response", (), {
                "choices": [type("Choice", (), {
                    "message": type("Message", (), {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [type("ToolCall", (), {
                            "id": "demo-call-1",
                            "type": "function",
                            "function": type("Function", (), {
                                "name": "get_lab_history",
                                "arguments": json.dumps({
                                    "loinc_codes": ["6690-2", "777-3"]
                                }),
                            })(),
                        })()],
                    })()
                })()]
            })()
        return type("Response", (), {
            "choices": [type("Choice", (), {
                "message": type("Message", (), {
                    "role": "assistant",
                    "content": json.dumps({
                        "evolution_interpretation":
                            "Interpretación local limitada a las mediciones recuperadas.",
                        "possible_alternative_explanations": [],
                        "additional_information_needed": "",
                        "recommend_other_agents": [],
                        "limitations": [],
                    }),
                    "tool_calls": None,
                })()
            })()]
        })()


async def main_async(args: argparse.Namespace) -> int:
    if not args.no_groq and not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY no está configurada. Use --no-groq.",
              file=sys.stderr)
        return 2

    from backend.lupus.hematology_agent import run_hematology_agent

    if args.no_groq:
        completion = SimulatedCompletion()
    else:
        from backend.lupus.hematology_agent import groq_completion_with_retry
        completion = groq_completion_with_retry

    try:
        state = await run_hematology_agent(
            args.patient_id,
            args.as_of,
            question=args.question,
            clinical_objective=args.objective,
            completion=completion,
            model=args.model,
        )
    except Exception as error:
        print(f"Error ejecutando el agente: {type(error).__name__}: {error}",
              file=sys.stderr)
        return 1

    print(json.dumps({
        "tools_discovered": state["tools_discovered"],
        "authorized_tools": state["authorized_tools"],
        "codes_consulted": state["loinc_codes_consulted"],
        "tools_requested": state["tools_requested"],
        "tools_executed": state["tools_executed"],
        "observation_count": len(state["observations"]),
        "deterministic_evaluations": state["report"]["deterministic_evaluations"],
        "evidence_count": len(state["evidence_registry"]),
        "report": state["report"],
        "validation": state["validation"],
        "iterations": state["iterations"],
        "model_decisions": state["model_decisions"],
        "mcp_calls": state["mcp_calls"],
    }, ensure_ascii=False, indent=2, default=str))

    validation = state.get("validation", {})
    status = state.get("execution_status", "")
    if not validation.get("ok") or status in {
        "failed_validation", "partial_limit", "partial_errors"
    }:
        print("La ejecución no está completa ni validada.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    return asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
