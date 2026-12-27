"""Gemini-specific pieces. The only agent file that imports the Gemini SDK.

tools.py describes tools in plain JSON Schema and loop.py stores messages in
our own format. This module translates both ways: our tools and history into
Gemini's types for the request, and Gemini's response into a ModelTurn.
A Claude or MCP version would be a sibling file doing the same translation.
"""

from typing import Any

from google import genai
from google.genai import types

from app.agent.loop import ModelTurn, ToolCall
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


def to_gemini_contents(history: list[dict[str, Any]]) -> list[types.Content]:
    """Our stored messages -> Gemini's list of turns."""
    contents = []
    for message in history:
        role, content = message["role"], message["content"]
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=content["text"])]))
        elif role == "model":
            if content.get("raw"):
                # Gemini's own copy, unchanged: it carries the thought signatures
                # that Gemini 3 requires back with every function call.
                contents.append(types.Content.model_validate(content["raw"]))
            else:
                # A fallback reply we wrote ourselves.
                contents.append(types.Content(role="model",
                                              parts=[types.Part(text=content["text"] or "")]))
        elif role == "tool":
            # Tool results go back as a "user" turn of function responses,
            # each tagged with the id of the call it answers. An id we generated
            # matches nothing Gemini sent, so it goes back without one, just as
            # the call came.
            parts = [
                types.Part.from_function_response(
                    name=r["name"], response={"result": r["result"]},
                    id=None if r.get("generated") else r["id"],
                )
                for r in content["results"]
            ]
            contents.append(types.Content(role="user", parts=parts))
        else:
            raise ValueError(f"unknown message role {role!r}")
    return contents


class GeminiClient:
    """The real ModelClient. The key comes from settings (the API) or from the
    GEMINI_API_KEY environment variable (the demo script)."""

    TIMEOUT_MS = 30_000  # a hung call gives up after 30 s; the loop then replies "unavailable"

    def __init__(self, model: str, client: genai.Client | None = None,
                 api_key: str | None = None):
        self.model = model
        self.client = client or genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=self.TIMEOUT_MS))

    def generate(self, system: str, tools: list[ToolSpec],
                 history: list[dict[str, Any]]) -> ModelTurn:
        response = self.client.models.generate_content(
            model=self.model,
            contents=to_gemini_contents(history),
            config=types.GenerateContentConfig(
                system_instruction=system,
                # (A list of Tool is valid; the SDK's type is a wider union that
                # list invariance won't match, hence the ignore.)
                tools=to_gemini_tools(tools),  # pyright: ignore[reportArgumentType]
                # We run tools ourselves, through run_tool. Never let the SDK do it.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        return from_gemini_response(response)


def from_gemini_response(response: types.GenerateContentResponse) -> ModelTurn:
    """Gemini's response -> our ModelTurn."""
    content = response.candidates[0].content if response.candidates else None
    if content is None:
        # Blocked or empty: the loop treats an empty turn as "stuck".
        return ModelTurn(text=None)

    parts = content.parts or []
    text = "".join(p.text for p in parts if p.text and not p.thought) or None
    calls = [
        ToolCall(id=p.function_call.id, name=p.function_call.name or "",
                 args=dict(p.function_call.args or {}))
        for p in parts if p.function_call
    ]
    raw = content.model_dump(mode="json", exclude_none=True)
    return ModelTurn(text=text, tool_calls=calls, raw=raw)
