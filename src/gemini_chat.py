"""Gemini backend: four simple functions."""

import base64
import re
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from model_instructions import SYSTEM_INSTRUCTIONS
from timestamp_repair import repair_timestamps

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
CODE_TOOL = types.Tool(code_execution=types.ToolCodeExecution())


def repair_tool(methods):
    return types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="repair_timestamps",
            description="Repair the uploaded insurance claims log using median and IQR or Random Forest.",
            parameters_json_schema={
                "type": "object",
                "properties": {"method": {"type": "string", "enum": methods}},
                "required": ["method"],
            },
        ),
    ])


REPAIR_TOOL = repair_tool(["statistical", "ml"])
REPAIR_INSTRUCTIONS = (
    " For requests to find or repair timestamp errors using the statistical or ML method, "
    "call repair_timestamps with that method. Ask which method to use for repair if unspecified. "
    "For detection requests, distinguish the errors found from suggested replacements. Explain what the tool did, "
    "how many timestamps changed, and any cases left unresolved. Include a before-and-after example "
    "when available. Describe replacements as estimates and report tool errors accurately."
)


def create_chat():
    """Start a new conversation. Keep the client alive with its chat."""
    client = genai.Client()
    chat = client.chats.create(model=MODEL)
    return {"client": client, "chat": chat, "dataset": None, "repairs": {}}


def chat_config(tools, required_method=None):
    instruction = "".join(SYSTEM_INSTRUCTIONS)
    if REPAIR_TOOL in tools:
        instruction += REPAIR_INSTRUCTIONS
    tool_config = None
    if CODE_TOOL in tools and REPAIR_TOOL in tools:
        tool_config = types.ToolConfig(include_server_side_tool_invocations=True)
    if required_method:
        tools = [repair_tool([required_method])]
        tool_config = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY"))
    return types.GenerateContentConfig(
        system_instruction=instruction, tools=tools, tool_config=tool_config,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def requested_repair_method(question):
    question = question.lower()
    repair_request = (
        re.search(r"\b(repair|fix|correct(?:ed)?|find|detect|identify)\b", question)
        and re.search(r"\b(timestamps?|errors?|csv|log)\b", question)
    )
    method_reply = re.fullmatch(
        r"(?:use (?:the )?)?(?:statistical|ml|machine[- ]learning|random forest)"
        r"(?: method)?(?: please)?[.!]?", question.strip(),
    )
    if not (repair_request or method_reply):
        return None

    statistical = re.search(r"\b(statistical|median|iqr)\b", question)
    machine_learning = re.search(r"\b(ml|machine[- ]learning|random forest)\b", question)
    if bool(statistical) == bool(machine_learning):
        return None
    return "statistical" if statistical else "ml"


def send_message(chat_data, question, df=None):
    """Send a question, optionally including a newly uploaded CSV."""
    chat_data["repairs"].clear()
    required_method = requested_repair_method(question)
    repair_request = re.search(
        r"\b(repair|correct|fix)\b.*\btimestamps?\b|\b(statistical method|ml method|"
        r"machine learning|random forest|use (?:the )?(?:statistical|ml))\b", question, re.IGNORECASE,
    )
    if df is not None:
        chat_data["dataset"] = df
        question = "CSV dataset:\n" + df.to_csv(index=False) + "\nQuestion: " + question
    chat = chat_data["chat"]
    if required_method:
        # A successful local tool call supplies the corrected CSV to the chat.
        config = chat_config([REPAIR_TOOL], required_method=required_method)
        response = chat.send_message(question, config=config)
        if not response.function_calls:
            raise RuntimeError("Gemini did not run the timestamp repair tool. Please retry the request.")
        explanation_config = chat_config([REPAIR_TOOL])
        explanation_config.tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="NONE"),
        )
        result = chat.send_message(
            [run_tool(call, chat_data) for call in response.function_calls],
            config=explanation_config,
        )
        return [response, result]

    separate_tools = chat_data.get("separate_tools") or chat_data["client"].vertexai
    if not separate_tools:
        config = chat_config([CODE_TOOL, REPAIR_TOOL])
        try:
            responses = [chat.send_message(question, config=config)]
        except errors.ClientError as error:
            if error.code != 400 or "tool use with function calling is unsupported" not in str(error).lower():
                raise
            chat_data["separate_tools"] = True
            separate_tools = True
    if separate_tools:
        # Some GenerateContent endpoints require one type of tool per request.
        config = chat_config([REPAIR_TOOL] if repair_request else [CODE_TOOL])
        responses = [chat.send_message(question, config=config)]
    for _ in range(3):
        calls = responses[-1].function_calls
        if not calls:
            return responses
        responses.append(chat.send_message([run_tool(call, chat_data) for call in calls], config=config))
    if responses[-1].function_calls:
        raise RuntimeError("Gemini reached the timestamp repair tool-call limit.")
    return responses


def run_tool(call, chat_data):
    method = (call.args or {}).get("method")
    try:
        if call.name != "repair_timestamps" or method not in ("statistical", "ml"):
            raise ValueError("Choose statistical or ml for timestamp repair.")
        if chat_data["dataset"] is None:
            raise ValueError("Upload the insurance claims CSV before asking for repairs.")
        if method not in chat_data["repairs"]:
            chat_data["repairs"][method] = repair_timestamps(chat_data["dataset"], method)
        _, result = chat_data["repairs"][method]
    except ValueError as error:
        result = {"error": str(error)}
    return types.Part(function_response=types.FunctionResponse(
        name=call.name, id=call.id, response=result,
    ))


def get_response(responses, chat_data):
    """Extract text, generated Python code, output, and graph images."""
    result = {"text": "", "code": [], "outputs": [], "images": []}
    result["repairs"] = {
        method: corrected.to_csv(index=False)
        for method, (corrected, _) in chat_data["repairs"].items()
    }

    for response, part in response_parts(responses):
        if response is responses[-1] and part.text and not getattr(part, "thought", False):
            result["text"] += part.text
        if part.executable_code:
            result["code"].append(part.executable_code.code)
        if part.code_execution_result:
            result["outputs"].append(part.code_execution_result.output or "")
        if part.inline_data and (part.inline_data.mime_type or "").startswith("image/"):
            data = part.inline_data.data
            if isinstance(data, str):
                data = base64.b64decode(data)
            if data not in result["images"]:
                result["images"].append(data)

    return result


def response_parts(responses):
    for response in responses:
        candidates = response.candidates or []
        if not candidates or not candidates[0].content:
            continue
        for part in candidates[0].content.parts or []:
            yield response, part


def get_metrics(responses, elapsed):
    """Return usage across the initial request and any local tool follow-ups."""
    usage = [response.usage_metadata for response in responses if response.usage_metadata is not None]
    calls = sum(
        1 for _, part in response_parts(responses) if part.executable_code or part.function_call
    )
    return {
        "input": sum(item.prompt_token_count or 0 for item in usage),
        "output": sum(item.candidates_token_count or 0 for item in usage),
        "thinking": sum(item.thoughts_token_count or 0 for item in usage) if usage else None,
        "tool": sum(item.tool_use_prompt_token_count or 0 for item in usage) if usage else None,
        "total": sum(item.total_token_count or 0 for item in usage),
        "tool_calls": calls,
        "time": elapsed,
    }
