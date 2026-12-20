"""Unit tests validating Dockerfile and docker-compose.yml configuration."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_exposes_port_and_healthcheck() -> None:
    """Dockerfile exists and defines EXPOSE 8000 and HEALTHCHECK."""
    dockerfile_path = REPO_ROOT / "Dockerfile"
    assert dockerfile_path.is_file()

    content = dockerfile_path.read_text(encoding="utf-8")
    assert "ghcr.io/astral-sh/uv:python3.12-bookworm-slim" in content
    assert "EXPOSE 8000" in content
    assert "HEALTHCHECK" in content
    assert "http://127.0.0.1:8000/health" in content


def test_docker_compose_service_ports_and_volumes() -> None:
    """docker-compose.yml exposes port 8000 and mounts ./data and hf_cache."""
    compose_path = REPO_ROOT / "docker-compose.yml"
    assert compose_path.is_file()

    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    services = data.get("services")
    assert isinstance(services, dict)
    assert len(services) >= 1

    service = next(iter(services.values()))
    ports = [str(port) for port in service.get("ports", [])]
    assert any("8000:8000" in port for port in ports)

    volumes = [str(volume) for volume in service.get("volumes", [])]
    assert any(vol.startswith("./data:") for vol in volumes)
    assert any(vol.startswith("hf_cache:") for vol in volumes)

    top_level_volumes = data.get("volumes", {})
    assert "hf_cache" in top_level_volumes
