// src/lib/api.ts
export interface ChatResponse {
  response: string;
  route: string | null;
  required_data: string[];
  patient_context: Record<string, unknown>;
  symptom_analysis: SymptomAnalysis;
  clinical_analysis: ClinicalAnalysis;
  last_patient_id: string | null;
  documents?: unknown[];
}

export interface SymptomAnalysis {
  symptoms?: string[];
  questions?: string[];
}

export interface ClinicalAnalysis {
  known_facts?: {
    fact: string;
    source: string;
  }[];
  clinical_reasoning?: {
    hypothesis: string;
    based_on: string[];
  }[];
  additional_information?: string[];
  response?: string;
}

export interface ConversationMessage {
  role: "user" | "assistant";
  content: string;
}

export async function sendChatMessage(
  message: string,
  lastPatientId: string | null,
  history: ConversationMessage[]
): Promise<ChatResponse> {
  const response = await fetch("http://127.0.0.1:8000/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      message,
      last_patient_id: lastPatientId,
      history: history.slice(-10),
    }),
  });

  if (!response.ok) {
    throw new Error("Error en la petición al servidor");
  }

  return response.json();
}