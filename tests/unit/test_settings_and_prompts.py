"""Unit tests for application settings, pipeline config, and prompt loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_app.generation.prompt_loader import PromptTemplate, load_prompt
from rag_app.settings import PipelineConfig, load_pipeline_config, load_settings


def test_load_pipeline_config_default() -> None:
    """Loading configs/pipeline.yaml returns a valid PipelineConfig."""
    config = load_pipeline_config(Path("configs/pipeline.yaml"))

    assert isinstance(config, PipelineConfig)
    assert config.ingestion.chunk_size_tokens == 650
    assert config.ingestion.min_chunk_tokens == 500
    assert config.ingestion.max_chunk_tokens == 800
    assert config.ingestion.chunk_overlap_tokens == 100
    assert config.embeddings.model_name == "BAAI/bge-small-en-v1.5"
    assert config.embeddings.normalize_embeddings is True
    assert config.vector_store.collection_name == "docs_v1"
    assert config.retrieval.top_k == 5
    assert config.generation.model_name == "gemini-3.5-flash-lite"
    assert config.generation.prompt_path == Path("configs/prompts/rag_v1.yaml")


def test_load_settings_reads_env_file_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AppSettings loads GEMINI_API_KEY from .env and respects environment overrides."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=test-key-from-dotenv\n", encoding="utf-8")

    settings = load_settings(
        config_path=Path("configs/pipeline.yaml"),
        env_file=env_file,
    )
    assert settings.gemini_api_key == "test-key-from-dotenv"
    assert settings.pipeline.retrieval.top_k == 5

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-from-env")
    overridden = load_settings(
        config_path=Path("configs/pipeline.yaml"),
        env_file=env_file,
    )
    assert overridden.gemini_api_key == "test-key-from-env"


def test_load_pipeline_config_missing_file(tmp_path: Path) -> None:
    """Missing pipeline config raises FileNotFoundError."""
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_pipeline_config(missing)


def test_load_pipeline_config_invalid_yaml(tmp_path: Path) -> None:
    """Malformed YAML syntax raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("ingestion:\n  raw_dir: [unclosed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid YAML syntax"):
        load_pipeline_config(bad_yaml)


def test_load_pipeline_config_non_mapping_yaml(tmp_path: Path) -> None:
    """Non-mapping YAML root raises ValueError."""
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a YAML mapping"):
        load_pipeline_config(list_yaml)


def test_load_pipeline_config_forbids_extra_fields(tmp_path: Path) -> None:
    """Extra unknown keys in pipeline.yaml are rejected by extra='forbid'."""
    config_text = Path("configs/pipeline.yaml").read_text(encoding="utf-8")
    extra_yaml = tmp_path / "extra.yaml"
    extra_yaml.write_text(config_text + "\nunknown_section:\n  foo: bar\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_pipeline_config(extra_yaml)


def test_load_pipeline_config_rejects_invalid_chunk_bounds(tmp_path: Path) -> None:
    """Invalid chunk size/overlap relationships fail validation."""
    config_text = Path("configs/pipeline.yaml").read_text(encoding="utf-8")
    invalid_text = config_text.replace("chunk_size_tokens: 650", "chunk_size_tokens: 900")
    invalid_yaml = tmp_path / "invalid_bounds.yaml"
    invalid_yaml.write_text(invalid_text, encoding="utf-8")

    with pytest.raises(ValidationError, match="chunk_size_tokens"):
        load_pipeline_config(invalid_yaml)


def test_load_prompt_v1_and_render() -> None:
    """Loading configs/prompts/rag_v1.yaml succeeds and renders question/context."""
    prompt = load_prompt(Path("configs/prompts/rag_v1.yaml"))

    assert isinstance(prompt, PromptTemplate)
    assert prompt.version == "v1"
    assert "ONLY the provided context chunks" in prompt.system_prompt

    rendered = prompt.render_user_prompt(
        question="What is the chunk overlap?",
        context="[chunk_1] Overlap is 100 tokens.",
    )
    assert "What is the chunk overlap?" in rendered
    assert "[chunk_1] Overlap is 100 tokens." in rendered


def test_load_prompt_missing_file(tmp_path: Path) -> None:
    """Missing prompt file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_prompt(tmp_path / "missing_prompt.yaml")


def test_load_prompt_invalid_yaml(tmp_path: Path) -> None:
    """Malformed prompt YAML raises ValueError."""
    bad_prompt = tmp_path / "bad_prompt.yaml"
    bad_prompt.write_text("version: [unclosed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid YAML syntax"):
        load_prompt(bad_prompt)


def test_load_prompt_forbids_extra_fields(tmp_path: Path) -> None:
    """Extra keys in prompt YAML are rejected by extra='forbid'."""
    prompt_yaml = tmp_path / "extra_prompt.yaml"
    prompt_yaml.write_text(
        'version: "v1"\n'
        'system_prompt: "You are helpful."\n'
        'user_prompt_template: "Q: {question}\\nC: {context}"\n'
        'unexpected_key: "nope"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_prompt(prompt_yaml)


def test_load_prompt_requires_placeholders(tmp_path: Path) -> None:
    """Prompt template missing {question} or {context} fails validation."""
    prompt_yaml = tmp_path / "missing_placeholder.yaml"
    prompt_yaml.write_text(
        'version: "v1"\n'
        'system_prompt: "You are helpful."\n'
        'user_prompt_template: "Q: {question}"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="missing required placeholder"):
        load_prompt(prompt_yaml)
