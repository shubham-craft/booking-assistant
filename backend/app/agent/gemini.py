"""Gemini-specific pieces. The only agent file that imports the Gemini SDK.

tools.py describes tools in plain JSON Schema. This module converts them to
Gemini's types when we call the model. A Claude or MCP version would be a
sibling file doing the same conversion its own way.
"""

from google.genai import types

from app.agent.tools import ToolSpec


def to_gemini_tools(specs: list[ToolSpec]) -> list[types.Tool]:
    declarations = [
        types.FunctionDeclaration(
            name=spec.name,
            description=spec.description,
            parameters_json_schema=spec.parameters,  # None = no arguments
        )
        for spec in specs
    ]
    return [types.Tool(function_declarations=declarations)]
