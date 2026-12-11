"""Minimal Tool protocol and opt-in built-in tools for ARES L2."""

from ares.ext.tools.base import Tool, ToolContext, ToolResult
from ares.ext.tools.proc_shell import ProcShellTool
from ares.ext.tools.synthesized import (
    RegisterToolMetaTool,
    SmokeTestCase,
    SubprocessScriptTool,
    SynthesizedToolSpec,
    ToolRegistry,
)
from ares.ext.tools.builtins import (
    FunctionTool,
    ListDirTool,
    PythonExecTool,
    ReadArtifactTool,
    ReadFileTool,
    SearchNotesTool,
    SearchTextTool,
)

__all__ = [
    "FunctionTool",
    "ListDirTool",
    "ProcShellTool",
    "PythonExecTool",
    "ReadArtifactTool",
    "ReadFileTool",
    "RegisterToolMetaTool",
    "SearchNotesTool",
    "SearchTextTool",
    "SmokeTestCase",
    "SubprocessScriptTool",
    "SynthesizedToolSpec",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
]
