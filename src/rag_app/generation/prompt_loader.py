"""Versioned YAML prompt template loader and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PromptTemplate(BaseModel):
    """Validated prompt template loaded from a versioned YAML file."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    user_prompt_template: str = Field(min_length=1)

    @field_validator("version", "system_prompt", "user_prompt_template")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        """Ensure required prompt fields are not blank whitespace."""
        if not value.strip():
            raise ValueError("Prompt field must not be empty or whitespace-only")
        return value

    @field_validator("user_prompt_template")
    @classmethod
    def validate_required_placeholders(cls, value: str) -> str:
        """Ensure user_prompt_template includes required formatting placeholders."""
        required = ("{question}", "{context}")
        missing = [placeholder for placeholder in required if placeholder not in value]
        if missing:
            raise ValueError(
                f"user_prompt_template is missing required placeholder(s): {', '.join(missing)}"
            )
        return value

    def render_user_prompt(self, question: str, context: str) -> str:
        """Render the user prompt template with question and retrieved context."""
        return self.user_prompt_template.format(question=question, context=context)


def load_prompt(prompt_path: Path | str) -> PromptTemplate:
    """Load and validate a versioned prompt template from a YAML file."""
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt YAML file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in prompt file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML mapping at root of prompt file {path}, got {type(data).__name__}"
        )

    return PromptTemplate.model_validate(data)
