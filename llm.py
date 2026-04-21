

import vertexai

PROJECT_ID = "gen-lang-client-0383223408"
LOCATION = "us-central1"

vertexai.init(
    project=PROJECT_ID,
    location=LOCATION
)

PROJECT_ID = "gen-lang-client-0383223408"
LOCATION = "us-central1"

from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel

# OpenAI
from langchain_openai import ChatOpenAI

# Anthropic
from langchain_anthropic import ChatAnthropic

# Google Vertex AI
from langchain_google_vertexai import ChatVertexAI


def get_llm(
    model: str,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    **kwargs
) -> BaseChatModel:
    """
    Factory method to return a chat model based on model name.

    Args:
        model (str): Model identifier (e.g., 'gpt-4o', 'claude-3-sonnet', 'gemini-1.5-pro')
        temperature (float): Sampling temperature
        max_tokens (Optional[int]): Max tokens in response
        **kwargs: Provider-specific overrides

    Returns:
        BaseChatModel
    """

    model = model.lower()

    # ---- OpenAI ----
    if model.startswith("gpt"):
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    # ---- Anthropic ----
    elif "claude" in model:
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    # ---- Google Vertex AI (Gemini) ----
    elif "gemini" in model:
        return ChatVertexAI(
            model=model,
            temperature=temperature,
            max_output_tokens=max_tokens,
            **kwargs
        )

    # ---- Unsupported ----
    else:
        raise ValueError(f"Unsupported model: {model}")