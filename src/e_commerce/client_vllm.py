"""Client and FastAPI backend wrapper for querying the vLLM OpenAI-compatible server."""

from __future__ import annotations

import os
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel

from e_commerce.data_prep import SYSTEM_PROMPT

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
VLLM_MODEL = os.getenv("VLLM_MODEL", "outputs/merged_model")

client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
app = FastAPI(title="E-Commerce Support AI API", version="0.1.0")


class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 256
    temperature: float = 0.2


class ChatResponse(BaseModel):
    reply: str


def ask_chatbot(user_message: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
    """Send a customer support query to the vLLM server."""
    response = client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """REST endpoint exposing the vLLM-backed customer support chatbot."""
    reply = ask_chatbot(
        user_message=payload.message,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
    )
    return ChatResponse(reply=reply)


if __name__ == "__main__":
    sample_query = "I want to cancel my order #12345 and get a refund."
    print("Query:", sample_query)
    print("Reply:", ask_chatbot(sample_query))
