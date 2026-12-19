"""Grounded answer generation using Google Gemini structured outputs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Protocol

from google import genai
from google.genai import types

from rag_app.generation.prompt_loader import PromptTemplate, load_prompt
from rag_app.schemas.documents import RetrievedChunk
from rag_app.schemas.generation import GeneratedAnswer
from rag_app.settings import AppSettings, load_settings


class ModelsClientProtocol(Protocol):
    """Subset of ``google.genai`` models client used for answer generation."""

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        """Generate structured content from a prompt and configuration."""
        ...


class GenAIClientProtocol(Protocol):
    """Injectable client interface matching ``google.genai.Client``."""

    @property
    def models(self) -> ModelsClientProtocol:
        """Return the models namespace."""
        ...


def format_retrieved_chunks(retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with identifiers and metadata for prompt context."""
    formatted_blocks: list[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.chunk
        heading = chunk.metadata.section_heading or "N/A"
        lines = [
            f"[Chunk {idx}]",
            f"chunk_id: {chunk.chunk_id}",
            f"source_path: {chunk.metadata.source_path}",
            f"section_heading: {heading}",
        ]
        if chunk.metadata.page_number is not None:
            lines.append(f"page_number: {chunk.metadata.page_number}")
        lines.append("content:")
        lines.append(chunk.text)
        formatted_blocks.append("\n".join(lines))
    return "\n\n".join(formatted_blocks)


def _parse_generated_answer(response: Any) -> GeneratedAnswer:
    """Extract and validate a GeneratedAnswer from a Gemini JSON response."""
    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Gemini returned an empty response when structured JSON was expected.")
    payload = json.loads(raw_text)
    if (
        isinstance(payload, dict)
        and payload.get("is_answerable") is False
        and not str(payload.get("answer") or "").strip()
    ):
        reason = payload.get("abstention_reason")
        payload["answer"] = (
            reason.strip()
            if isinstance(reason, str) and reason.strip()
            else "I cannot answer this question based on the provided context."
        )
    return GeneratedAnswer.model_validate(payload)


class AnswerGenerator:
    """Generates grounded, schema-validated answers from retrieved chunks."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        client: GenAIClientProtocol | None = None,
        prompt_template: PromptTemplate | None = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self._client = client
        self.prompt_template = (
            prompt_template
            if prompt_template is not None
            else load_prompt(self.settings.pipeline.generation.prompt_path)
        )

    def _get_client(self) -> GenAIClientProtocol:
        if self._client is None:
            api_key = self.settings.gemini_api_key
            if not api_key or not api_key.strip():
                raise ValueError(
                    "GEMINI_API_KEY is required to initialize the Gemini client."
                )
            self._client = genai.Client(api_key=api_key)
        return self._client

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        """Generate a GeneratedAnswer for a question given retrieved context chunks."""
        if not question.strip():
            raise ValueError("question must not be empty")

        if not retrieved_chunks:
            return GeneratedAnswer(
                answer=(
                    "I cannot answer this question because no relevant context "
                    "was retrieved."
                ),
                is_answerable=False,
                claims=[],
                abstention_reason="No relevant context chunks were retrieved.",
            )

        context = format_retrieved_chunks(retrieved_chunks)
        user_prompt = self.prompt_template.render_user_prompt(
            question=question,
            context=context,
        )
        gen_cfg = self.settings.pipeline.generation
        config = types.GenerateContentConfig(
            system_instruction=self.prompt_template.system_prompt,
            temperature=gen_cfg.temperature,
            max_output_tokens=gen_cfg.max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=GeneratedAnswer.model_json_schema(),
        )
        response = self._get_client().models.generate_content(
            model=gen_cfg.model_name,
            contents=user_prompt,
            config=config,
        )
        return _parse_generated_answer(response)


def generate_answer(
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    settings: AppSettings | None = None,
    client: GenAIClientProtocol | None = None,
    prompt_template: PromptTemplate | None = None,
) -> GeneratedAnswer:
    """Convenience wrapper to generate a grounded answer using AnswerGenerator."""
    generator = AnswerGenerator(
        settings=settings,
        client=client,
        prompt_template=prompt_template,
    )
    return generator.generate(question=question, retrieved_chunks=retrieved_chunks)
