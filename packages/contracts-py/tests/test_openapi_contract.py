"""The OpenAPI spec is valid and the Python types match it."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from blindfold_contracts import SCHEMA_ENUMS, SCHEMA_MODELS, limits, model_spec
from blindfold_contracts.errors import HTTP_STATUS, ErrorCode
from openapi_spec_validator import validate

SPEC_PATH = Path(__file__).parents[3] / "contracts" / "openapi.yaml"
SPEC: dict[str, Any] = yaml.safe_load(SPEC_PATH.read_text())
SCHEMAS: dict[str, Any] = SPEC["components"]["schemas"]


def _ref_name(node: Any) -> str | None:
    if isinstance(node, dict) and "$ref" in node:
        return str(node["$ref"].rsplit("/", 1)[-1])
    return None


def test_spec_is_valid_openapi() -> None:
    validate(SPEC)


def test_limits_match() -> None:
    assert SPEC["info"]["x-blindfold-limits"] == limits.ALL_LIMITS
    assert SCHEMAS["ScoreRequest"]["properties"]["ciphertext"]["maxLength"] == (
        limits.MAX_CIPHERTEXT_BASE64_CHARS
    )
    assert SCHEMAS["ReportRequest"]["properties"]["message"]["maxLength"] == (
        limits.MAX_REPORT_MESSAGE_CHARS
    )


def test_model_spec_matches() -> None:
    spec = SPEC["info"]["x-blindfold-model"]
    assert spec["embedder"] == model_spec.EMBEDDER_NAME
    assert spec["embedder_revision"] == model_spec.EMBEDDER_REVISION
    assert spec["embedding_dim"] == model_spec.EMBEDDING_DIM
    assert spec["hidden_dim"] == model_spec.HIDDEN_DIM
    assert spec["head"] == model_spec.HEAD_ARCHITECTURE
    assert spec["output"] == model_spec.HEAD_OUTPUT


def test_every_schema_has_a_python_type() -> None:
    object_schemas = {n for n, s in SCHEMAS.items() if s.get("type") == "object"}
    enum_schemas = {n for n, s in SCHEMAS.items() if "enum" in s}
    assert object_schemas == set(SCHEMA_MODELS)
    assert enum_schemas == set(SCHEMA_ENUMS)


@pytest.mark.parametrize("name", sorted(SCHEMA_ENUMS))
def test_enum_values_match(name: str) -> None:
    assert [e.value for e in SCHEMA_ENUMS[name]] == SCHEMAS[name]["enum"]


@pytest.mark.parametrize("name", sorted(SCHEMA_MODELS))
def test_model_fields_match(name: str) -> None:
    schema = SCHEMAS[name]
    model = SCHEMA_MODELS[name]
    assert set(model.model_fields) == set(schema["properties"]), name
    required = {f for f, info in model.model_fields.items() if info.is_required()}
    assert required == set(schema.get("required", [])), name
    assert model.model_config.get("extra") == "forbid"
    assert schema.get("additionalProperties") is False


def test_every_error_code_has_a_status() -> None:
    assert set(HTTP_STATUS) == set(ErrorCode)


def _examples() -> list[tuple[str, str, Any]]:
    found = []
    for path, item in SPEC["paths"].items():
        for method, op in item.items():
            bodies = [("request", op.get("requestBody", {}))]
            bodies += [(code, r) for code, r in op.get("responses", {}).items()]
            for label, body in bodies:
                if "$ref" in body:
                    body = SPEC["components"]["responses"][body["$ref"].rsplit("/", 1)[-1]]
                media = body.get("content", {}).get("application/json", {})
                name = _ref_name(media.get("schema", {}))
                if "example" in media and name:
                    found.append((f"{method.upper()} {path} {label}", name, media["example"]))
    return found


def test_examples_found() -> None:
    assert len(_examples()) >= 15


@pytest.mark.parametrize(("where", "name", "example"), _examples())
def test_examples_validate(where: str, name: str, example: Any) -> None:
    SCHEMA_MODELS[name].model_validate(example)
