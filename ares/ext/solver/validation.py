"""Synchronous pre-flight conformance validation for ARES L2 specs, tools, and verifiers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ares.ext.solver.models import ProblemSpec, ValidationIssue, ValidationReport
from ares.ext.solver.verifier import Verifier
from ares.ext.tools.base import Tool

_KNOWN_DATA_SOURCE_KINDS = {"file", "dir", "uri", "artifact", "custom"}


def _validate_tool_schema(schema: Any, path: str) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not isinstance(schema, dict):
        issues.append(
            ValidationIssue(
                code="invalid_tool_schema",
                path=path,
                message="parameters_schema must be a JSON Schema dict.",
            )
        )
        return issues

    schema_type = schema.get("type")
    if schema_type is not None and schema_type != "object":
        issues.append(
            ValidationIssue(
                code="invalid_tool_schema",
                path=f"{path}.type",
                message=f"Tool parameters_schema type must be 'object', got {schema_type!r}.",
            )
        )

    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict) or any(
            not isinstance(k, str) or not isinstance(v, dict) for k, v in properties.items()
        ):
            issues.append(
                ValidationIssue(
                    code="invalid_tool_schema",
                    path=f"{path}.properties",
                    message="Tool parameters_schema.properties must map property names to schema dicts.",
                )
            )

    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
            issues.append(
                ValidationIssue(
                    code="invalid_tool_schema",
                    path=f"{path}.required",
                    message="Tool parameters_schema.required must be a list of strings.",
                )
            )

    return issues


def validate(
    spec: ProblemSpec | dict[str, Any],
    verifier: Verifier,
    tools: Sequence[Tool] = (),
) -> ValidationReport:
    """Validate ProblemSpec, data sources, tools, and Verifier readiness with zero LLM calls."""
    issues: list[ValidationIssue] = []

    parsed_spec: ProblemSpec | None = None
    if isinstance(spec, ProblemSpec):
        try:
            parsed_spec = ProblemSpec.model_validate(spec.model_dump())
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ())) or "spec"
                issues.append(
                    ValidationIssue(
                        code="invalid_schema",
                        path=loc,
                        message=str(err.get("msg", "Invalid ProblemSpec field")),
                    )
                )
    else:
        try:
            parsed_spec = ProblemSpec.model_validate(spec)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ())) or "spec"
                issues.append(
                    ValidationIssue(
                        code="invalid_schema",
                        path=loc,
                        message=str(err.get("msg", "Invalid ProblemSpec field")),
                    )
                )

    if parsed_spec is not None:
        if not parsed_spec.goal.strip():
            issues.append(
                ValidationIssue(
                    code="empty_goal",
                    path="goal",
                    message="ProblemSpec.goal must be non-empty.",
                )
            )

        seen_ds: set[str] = set()
        for idx, ds in enumerate(parsed_spec.data_sources):
            if not ds.name.strip():
                issues.append(
                    ValidationIssue(
                        code="invalid_data_source_name",
                        path=f"data_sources[{idx}].name",
                        message="DataSource.name must be non-empty.",
                    )
                )
            elif ds.name in seen_ds:
                issues.append(
                    ValidationIssue(
                        code="duplicate_data_source",
                        path=f"data_sources[{idx}].name",
                        message=f"Duplicate DataSource name: {ds.name!r}",
                    )
                )
            else:
                seen_ds.add(ds.name)

            if ds.kind not in _KNOWN_DATA_SOURCE_KINDS:
                issues.append(
                    ValidationIssue(
                        code="invalid_data_source_kind",
                        path=f"data_sources[{idx}].kind",
                        message=(
                            f"Unsupported DataSource.kind {ds.kind!r}; "
                            f"expected one of {sorted(_KNOWN_DATA_SOURCE_KINDS)}."
                        ),
                    )
                )
                continue

            if not ds.uri.strip():
                issues.append(
                    ValidationIssue(
                        code="missing_data_source",
                        path=f"data_sources[{idx}].uri",
                        message=f"DataSource {ds.name!r} has an empty uri.",
                    )
                )
                continue

            if ds.kind == "file":
                target = Path(ds.uri)
                if not target.exists() or not target.is_file():
                    issues.append(
                        ValidationIssue(
                            code="missing_data_source",
                            path=f"data_sources[{idx}].uri",
                            message=f"DataSource file does not exist: {ds.uri}",
                        )
                    )
                elif not os.access(target, os.R_OK):
                    issues.append(
                        ValidationIssue(
                            code="unreadable_data_source",
                            path=f"data_sources[{idx}].uri",
                            message=f"DataSource file is not readable: {ds.uri}",
                        )
                    )
            elif ds.kind == "dir":
                target = Path(ds.uri)
                if not target.exists() or not target.is_dir():
                    issues.append(
                        ValidationIssue(
                            code="missing_data_source",
                            path=f"data_sources[{idx}].uri",
                            message=f"DataSource directory does not exist: {ds.uri}",
                        )
                    )
                elif not os.access(target, os.R_OK):
                    issues.append(
                        ValidationIssue(
                            code="unreadable_data_source",
                            path=f"data_sources[{idx}].uri",
                            message=f"DataSource directory is not readable: {ds.uri}",
                        )
                    )

    seen_tools: set[str] = set()
    for idx, tool in enumerate(tools):
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or not name.strip():
            issues.append(
                ValidationIssue(
                    code="invalid_tool_name",
                    path=f"tools[{idx}].name",
                    message="Tool.name must be a non-empty string.",
                )
            )
        elif name in seen_tools:
            issues.append(
                ValidationIssue(
                    code="duplicate_tool_name",
                    path=f"tools[{idx}].name",
                    message=f"Duplicate Tool name: {name!r}",
                )
            )
        else:
            seen_tools.add(name)

        schema = getattr(tool, "parameters_schema", None)
        issues.extend(_validate_tool_schema(schema, f"tools[{idx}].parameters_schema"))

    if verifier is None:
        issues.append(
            ValidationIssue(
                code="missing_verifier",
                path="verifier",
                message="A Verifier instance is required.",
            )
        )
    else:
        try:
            issues.extend(verifier.check_ready())
        except Exception as exc:  # noqa: BLE001
            issues.append(
                ValidationIssue(
                    code="verifier_check_failed",
                    path="verifier",
                    message=f"Verifier.check_ready() raised {type(exc).__name__}: {exc}",
                )
            )

    ok = not any(issue.severity == "error" for issue in issues)
    return ValidationReport(ok=ok, issues=issues)
