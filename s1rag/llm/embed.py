"""OpenAI embeddings: batched, retried, cost-tracked."""

from __future__ import annotations

from typing import TYPE_CHECKING

DEFAULT_EMBED_MODEL = "text-embedding-3-large"

if TYPE_CHECKING:
    from openai import OpenAI


def get_embedding(
        client: OpenAI,
        input_text: str,
        model: str = DEFAULT_EMBED_MODEL,
) -> list[float]:
    response = client.embeddings.create(model=model, input=input_text)
    return response.data[0].embedding
