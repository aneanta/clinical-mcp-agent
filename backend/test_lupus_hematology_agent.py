import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from backend.lupus.hematology_agent import (
    HEMATOLOGY_LOINC_CODES,
    create_hematology_agent_app,
    validate_hematology_report,
    validate_inputs,
    validate_tool_request,
)
from backend.lupus.fhir_evidence_adapter import process_lab_history_response


BACKEND_DIR = Path(__file__).resolve().parent
PATIENT_ID = "synthetic-001"
AS_OF = "2025-03-10"


class FakeToolCall:
    def __init__(self, name, arguments, call_id=None):
        self.id = call_id or "call-default"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments))


class FakeResponse:
    def __init__(self, tool_calls=None, content=None, call_id=None):
        calls = [
            call if isinstance(call, FakeToolCall) else FakeToolCall(*call, call_id)
            for call in (tool_calls or [])
        ]
        self.choices = [SimpleNamespace(message=SimpleNamespace(
            role="assistant", tool_calls=calls or None, content=content
        ))]


class FakeMCPClient:
    def __init__(self, observations=None, error=False):
        self.observations = observations
        self.error = error
        self.calls = []

    async def list_tools(self):
        return [
            SimpleNamespace(name="get_lab_history"),
            SimpleNamespace(name="get_patient"),
        ]

    async def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if self.error:
            return SimpleNamespace(is_error=True)
        data = {
            "patient_id": arguments["patient_id"],
            "as_of": arguments["as_of"],
            "observations": self.observations or [],
        }
        return SimpleNamespace(is_error=False, data=data)


def interpretation_response():
    return FakeResponse(content=json.dumps({
        "evolution_interpretation": "Interpretación limitada a las mediciones recuperadas.",
        "possible_alternative_explanations": [],
        "additional_information_needed": "",
        "recommend_other_agents": [],
        "limitations": [],
    }))


class TestHematologyValidation(unittest.TestCase):
    def test_normalized_as_of_and_code_sets(self):
        self.assertEqual(validate_inputs(PATIENT_ID, "2025-03-10")["as_of"], "2025-03-10")
        for bad in ("2025-3-10", "2025-02-30", "not-a-date"):
            with self.assertRaises(ValueError):
                validate_inputs(PATIENT_ID, bad)
        effective = validate_tool_request(
            "get_lab_history",
            {"loinc_codes": ["777-3", "6690-2", "777-3"]},
            PATIENT_ID,
            AS_OF,
            ("get_lab_history",),
        )
        self.assertEqual(effective["loinc_codes"], ["6690-2", "777-3"])

    def test_identity_and_nested_refs_validation(self):
        report = {
            "patient_id": PATIENT_ID,
            "as_of": AS_OF,
            "objective": "objetivo",
            "execution_status": "completed",
            "codes_consulted": ["6690-2"],
            "historical_findings": [],
            "latest_results": {},
            "evolution_interpretation": "",
            "possible_alternative_explanations": [],
            "additional_information_needed": "",
            "recommend_other_agents": [],
            "limitations": [],
            "evidence_registry": {},
            "medical_review_required": True,
            "deterministic_evaluations": [],
            "findings": [{"numeric_status": "SATISFIED", "evidence_refs": ["missing"],
                          "results": []}],
            "interpretation": {
                "evolution_interpretation": "",
                "possible_alternative_explanations": [],
                "additional_information_needed": "",
                "recommend_other_agents": [],
                "limitations": [],
            },
        }
        self.assertFalse(validate_hematology_report(report)["ok"])
        state = {"patient_id": "other", "as_of": AS_OF,
                 "clinical_objective": "otro", "loinc_codes_consulted": [],
                 "observations": []}
        self.assertFalse(validate_hematology_report(report, state)["ok"])


class TestHematologyAgentDecisions(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, decisions, *, max_calls=3, max_decisions=4, observations=None,
                     error=False):
        client = FakeMCPClient(observations=observations, error=error)
        sequence = iter(decisions)

        def completion(**kwargs):
            try:
                return next(sequence)
            except StopIteration:
                return interpretation_response()

        invoke = await create_hematology_agent_app(
            client,
            completion=completion,
            max_mcp_calls=max_calls,
            max_model_decisions=max_decisions,
        )
        state = await invoke(
            PATIENT_ID,
            AS_OF,
            question="Evaluar alteraciones",
            clinical_objective="Interpretar leucocitos y plaquetas",
        )
        return state, client

    async def test_real_tool_message_and_per_call_ids(self):
        state, client = await self.invoke([
            FakeResponse([
                FakeToolCall("get_lab_history", {"loinc_codes": ["777-3", "6690-2"]}, "call-a"),
                FakeResponse if False else FakeToolCall("get_patient", {}, "call-b"),
            ]),
            interpretation_response(),
        ])
        self.assertEqual(len(client.calls), 1)
        tool_messages = [message for message in state["messages"] if message["role"] == "tool"]
        self.assertTrue(all("tool_call_id" in message for message in tool_messages))
        ids = {message["tool_call_id"] for message in tool_messages}
        self.assertIn("call-a", ids)
        self.assertIn("call-b", ids)
        for call in state["tools_requested"]:
            self.assertIn(call["tool_call_id"], {"call-a", "call-b"})

    async def test_duplicate_equivalence_ignores_order(self):
        state, client = await self.invoke([
            FakeResponse([FakeToolCall("get_lab_history",
                                       {"loinc_codes": ["6690-2", "777-3"]}, "one")]),
            FakeResponse([FakeToolCall("get_lab_history",
                                       {"loinc_codes": ["777-3", "6690-2"]}, "two")]),
            interpretation_response(),
        ])
        self.assertEqual(len(client.calls), 1)
        self.assertTrue(any("idéntica" in text for text in state["limitations"]))

    async def test_rejected_limit_and_error_have_tool_ids(self):
        state, client = await self.invoke([
            FakeResponse([FakeToolCall("get_lab_history",
                                       {"loinc_codes": ["6690-2"]}, "accepted")]),
            FakeResponse([FakeToolCall("get_lab_history",
                                       {"loinc_codes": ["777-3"]}, "limit")]),
            interpretation_response(),
        ], max_calls=1)
        tool_messages = [m for m in state["messages"] if m["role"] == "tool"]
        self.assertIn("accepted", {m["tool_call_id"] for m in tool_messages})
        self.assertIn("limit", {m["tool_call_id"] for m in tool_messages})
        self.assertEqual(len(client.calls), 1)

        errored, _ = await self.invoke([
            FakeResponse([FakeToolCall("get_lab_history",
                                       {"loinc_codes": ["6690-2"]}, "error")]),
            interpretation_response(),
        ], error=True)
        self.assertTrue(any(m["tool_call_id"] == "error"
                            for m in errored["messages"] if m["role"] == "tool"))
        self.assertTrue(any("mcp_tool_error" in m["content"]
                            for m in errored["messages"] if m["role"] == "tool"))

    async def test_per_instance_limits_do_not_mutate_global(self):
        state1, _ = await self.invoke([
            FakeResponse([FakeToolCall("get_lab_history", {"loinc_codes": ["6690-2"]})]),
            interpretation_response(),
        ], max_calls=1)
        state2, _ = await self.invoke([interpretation_response()], max_calls=3)
        self.assertLessEqual(state1["mcp_calls"], 1)
        self.assertEqual(state2["mcp_calls"], 0)

    async def test_finish_without_tools_is_valid(self):
        state, client = await self.invoke([interpretation_response()])
        self.assertEqual(client.calls, [])
        self.assertIn(state["execution_status"],
                      ("completed_no_observations", "completed"))


class TestHematologyRealMCP(unittest.IsolatedAsyncioTestCase):
    async def test_real_mcp_historical_cut(self):
        transport = StdioTransport(command=sys.executable, args=["mcp_server.py"],
                                   cwd=str(BACKEND_DIR))
        async with Client(transport, timeout=20) as client:
            decision_count = 0

            def real_completion(**kwargs):
                nonlocal decision_count
                decision_count += 1
                if decision_count == 1:
                    return FakeResponse([FakeToolCall(
                        "get_lab_history",
                        {"loinc_codes": list(HEMATOLOGY_LOINC_CODES)},
                        "real",
                    )])
                if decision_count == 2:
                    return FakeResponse(content="finished")
                return interpretation_response()

            invoke = await create_hematology_agent_app(
                client,
                completion=real_completion,
            )
            state = await invoke(PATIENT_ID, AS_OF,
                                 clinical_objective="Evaluar leucocitos y plaquetas")
        self.assertEqual(len(state["observations"]), 6)
        self.assertEqual(len(state["evidence_registry"]), 6)
        self.assertTrue(state["validation"]["ok"])

    async def test_four_real_historical_cuts(self):
        transport = StdioTransport(command=sys.executable, args=["mcp_server.py"],
                                   cwd=str(BACKEND_DIR))
        cuts = ("2023-01-01", "2024-01-15", "2025-03-10", "2026-01-01")
        async with Client(transport, timeout=20) as client:
            for cut in cuts:
                result = await client.call_tool(
                    "get_lab_history",
                    {"patient_id": PATIENT_ID,
                     "loinc_codes": ["6690-2", "777-3"],
                     "as_of": cut},
                )
                self.assertFalse(result.is_error)
                processed = process_lab_history_response(
                    result.data, PATIENT_ID, cut
                )
                for observation in processed["observations"]:
                    effective = getattr(observation, "effective_date", None)
                    if effective:
                        self.assertLessEqual(str(effective), cut)

    async def test_real_adapter_empty_and_error_distinctions(self):
        transport = StdioTransport(command=sys.executable, args=["mcp_server.py"],
                                   cwd=str(BACKEND_DIR))
        async with Client(transport, timeout=20) as client:
            empty = await client.call_tool(
                "get_lab_history",
                {"patient_id": PATIENT_ID, "loinc_codes": ["6690-2"],
                 "as_of": "2024-01-15"},
            )
            missing = await client.call_tool(
                "get_lab_history",
                {"patient_id": "patient-does-not-exist", "loinc_codes": ["6690-2"],
                 "as_of": AS_OF},
            )
        processed_empty = process_lab_history_response(
            empty.data, PATIENT_ID, "2024-01-15"
        )
        processed_missing = process_lab_history_response(
            missing.data, "patient-does-not-exist", AS_OF
        )
        self.assertEqual(processed_empty["recovery_status"], "success_without_observations")
        self.assertEqual(processed_missing["recovery_status"], "error")


if __name__ == "__main__":
    unittest.main()
