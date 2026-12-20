"""Application settings and pipeline configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestionConfig(BaseModel):
    """Configuration for document ingestion and chunking."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path
    processed_dir: Path
    chunk_size_tokens: int = Field(gt=0)
    min_chunk_tokens: int = Field(gt=0)
    max_chunk_tokens: int = Field(gt=0)
    chunk_overlap_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_chunk_bounds(self) -> IngestionConfig:
        """Ensure chunk size and overlap bounds are consistent."""
        if not (self.min_chunk_tokens <= self.chunk_size_tokens <= self.max_chunk_tokens):
            raise ValueError(
                "chunk_size_tokens must satisfy "
                "min_chunk_tokens <= chunk_size_tokens <= max_chunk_tokens"
            )
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        return self


class EmbeddingsConfig(BaseModel):
    """Configuration for embedding generation."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    normalize_embeddings: bool


class VectorStoreConfig(BaseModel):
    """Configuration for vector store persistence."""

    model_config = ConfigDict(extra="forbid")

    persist_directory: Path
    collection_name: str = Field(min_length=1)


class RetrievalConfig(BaseModel):
    """Configuration for document retrieval."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(ge=1)
    score_threshold: float
    bm25_top_k: int = Field(default=25, ge=1)
    dense_top_k: int = Field(default=25, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    final_top_k: int = Field(default=5, ge=1)
    chunks_jsonl_path: Path = Path("data/processed/chunks.jsonl")


class RerankerConfig(BaseModel):
    """Configuration for cross-encoder reranking."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="BAAI/bge-reranker-base", min_length=1)
    candidate_top_k: int = Field(default=25, ge=1)
    top_k: int = Field(default=5, ge=1)
    min_score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    batch_size: int = Field(default=16, ge=1)


class GenerationConfig(BaseModel):
    """Configuration for LLM response generation."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    max_output_tokens: int = Field(ge=1)
    prompt_path: Path


class PipelineConfig(BaseModel):
    """Top-level typed pipeline configuration loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    ingestion: IngestionConfig
    embeddings: EmbeddingsConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    generation: GenerationConfig


class AppSettings(BaseSettings):
    """Application settings combining environment secrets and pipeline config."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str | None = None
    pipeline: PipelineConfig


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file and return its top-level mapping."""
    if not path.exists():
        raise FileNotFoundError(f"YAML configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at root of {path}, got {type(data).__name__}")
    return data


def load_pipeline_config(
    config_path: Path | str = Path("configs/pipeline.yaml"),
) -> PipelineConfig:
    """Load and validate pipeline configuration from a YAML file."""
    path = Path(config_path)
    data = _load_yaml_mapping(path)
    return PipelineConfig.model_validate(data)


def load_settings(
    config_path: Path | str = Path("configs/pipeline.yaml"),
    env_file: Path | str | None = ".env",
) -> AppSettings:
    """Load environment secrets and typed pipeline configuration."""
    pipeline_config = load_pipeline_config(config_path)
    return AppSettings(_env_file=env_file, pipeline=pipeline_config)
