"""Translating to and from Gemini's types. No API call is made."""

import json

from google.genai import types

from app.agent.gemini import from_gemini_response, to_gemini_contents, to_gemini_tools
from app.agent.tools import TOOLS, ToolSpec


def test_gemini_declarations_match_the_registry():
    declarations = to_gemini_tools(list(TOOLS.values()))[0].function_declarations or []
    assert {d.name for d in declarations} == set(TOOLS)


def test_gemini_declaration_carries_description_and_schema():
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    fake = ToolSpec(name="fake", description="A fake tool.", parameters=schema,
                    handler=lambda args, ctx: {})
    declaration = (to_gemini_tools([fake])[0].function_declarations or [])[0]
    assert declaration.name == "fake"
    assert declaration.description == "A fake tool."
    assert declaration.parameters_json_schema == schema


def _response(*parts: types.Part) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def test_text_answer():
    turn = from_gemini_response(_response(types.Part(text="Hello!")))
    assert (turn.text, turn.tool_calls) == ("Hello!", [])


def test_function_calls_with_and_without_ids():
    turn = from_gemini_response(_response(
        types.Part(function_call=types.FunctionCall(id="c1", name="list_services", args={})),
        types.Part(function_call=types.FunctionCall(name="list_services", args=None)),
    ))
    assert turn.text is None
    assert [(c.id, c.name, c.args) for c in turn.tool_calls] == [
        ("c1", "list_services", {}), (None, "list_services", {})]


def test_thinking_text_is_not_the_reply():
    turn = from_gemini_response(_response(types.Part(text="let me think", thought=True),
                                          types.Part(text="Hi!")))
    assert turn.text == "Hi!"


def test_no_candidates_is_an_empty_turn():
    turn = from_gemini_response(types.GenerateContentResponse(candidates=[]))
    assert turn.text is None and turn.tool_calls == []


def test_content_with_no_parts_is_an_empty_turn():
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model"))])
    turn = from_gemini_response(response)
    assert turn.text is None and turn.tool_calls == []   # the loop saves only a fallback


def test_thought_signature_survives_saving_and_sending_back():
    signed = types.Part(function_call=types.FunctionCall(id="c1", name="list_services", args={}),
                        thought_signature=b"\xff\x00secret")
    turn = from_gemini_response(_response(signed))
    # turn.raw goes into the messages table as JSONB; this is the same trip in Python.
    stored = json.loads(json.dumps(turn.raw))
    contents = to_gemini_contents([{"role": "model", "content": {"raw": stored}}])
    assert contents[0].parts and contents[0].parts[0].thought_signature == b"\xff\x00secret"


def test_history_becomes_gemini_turns():
    history = [
        {"role": "user", "content": {"text": "services?"}},
        {"role": "model", "content": {"text": "Sorry, I got stuck on that.", "raw": None,
                                      "tool_calls": [], "fallback": True}},
        {"role": "tool", "content": {"results": [
            {"id": "c1", "name": "list_services", "result": {"services": []}}]}},
    ]
    user, model, tool = to_gemini_contents(history)
    assert user.role == "user" and user.parts and user.parts[0].text == "services?"
    assert model.role == "model"
    assert tool.role == "user"   # Gemini takes tool results as a user turn
    response = tool.parts[0].function_response if tool.parts else None
    assert response is not None
    assert (response.id, response.name, response.response) == (
        "c1", "list_services", {"result": {"services": []}})


def test_a_generated_id_goes_back_without_an_id():
    history = [{"role": "tool", "content": {"results": [
        {"id": "gen_abc", "name": "list_services", "result": {}, "generated": True},
        {"id": "gen_from_gemini", "name": "list_services", "result": {}, "generated": False}]}}]
    parts = to_gemini_contents(history)[0].parts or []
    ids = [p.function_response.id for p in parts if p.function_response]
    # Decided by the flag, not by the "gen_" prefix: a model id that happens to
    # start with "gen_" still goes back.
    assert ids == [None, "gen_from_gemini"]
