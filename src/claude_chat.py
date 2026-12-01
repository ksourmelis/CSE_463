"""Claude backend: the same four functions as Gemini."""

import json
from typing import Literal
from dotenv import load_dotenv
import anthropic
from model_instructions import SYSTEM_INSTRUCTIONS
from timestamp_repair import repair_timestamps as run_repair

load_dotenv()

MODEL = "claude-haiku-5-5"


def create_chat():
    """Start a new Message Thread with code execution enabled."""
    chat_data = {"dataset": None, "repairs": {}}

    @anthropic.beta_tool
    def repair_timestamps(method: Literal["statistical", "ml"]) -> str:
        """Repair the uploaded insurance claims timestamps using median and IQR or Random Forest."""
        if chat_data["dataset"] is None:
            raise ValueError("Upload the insurance claims CSV before asking for repairs.")
        if method not in chat_data["repairs"]:
            chat_data["repairs"][method] = run_repair(chat_data["dataset"], method)
        _, summary = chat_data["repairs"][method]
        return json.dumps(summary)

    client = anthropic.Anthropic()
    thread = client.beta.messages.thread(
        model=MODEL,
        max_tokens=32768,
        system="".join(SYSTEM_INSTRUCTIONS) + (
            " For explicit timestamp repair requests, call repair_timestamps with the requested "
            "method (statistical or ml). Ask which method to use if unspecified. Use the tool output "
            "to explain the method, how many timestamps changed, and any flagged cases left unresolved. "
            "Include a before-and-after example when the tool returns one. "
            "Describe the replacements as estimates and report tool errors accurately. "
            "Use the tool's corrected copy for the repair and leave the uploaded dataset intact."
        ),
        tools=[{"type": "code_execution_20250825", "name": "code_execution"}, repair_timestamps],
    )
    chat_data.update(client=client, thread=thread)
    return chat_data


def send_message(chat_data, question, df=None):
    """Send a question, optionally including a newly uploaded CSV."""
    chat_data["repairs"].clear()
    if df is not None:
        chat_data["dataset"] = df
        question = "CSV dataset:\n" + df.to_csv(index=False) + "\nQuestion: " + question

    # Streaming avoids the SDK's long-request restriction.
    runner = chat_data["thread"].tool_runner(max_iterations=4, stream=True)
    runner.append_messages({"role": "user", "content": question})
    try:
        return [stream.get_final_message() for stream in runner]
    finally:
        runner.close()


def get_response(responses, chat_data):
    """Extract text, executed commands/results, and downloadable graph images."""
    result = {"text": "", "code": [], "outputs": [], "images": []}
    result["repairs"] = {
        method: corrected.to_csv(index=False)
        for method, (corrected, _) in chat_data["repairs"].items()
    }
    client = chat_data["client"]
    final = responses[-1]

    for block in (block for response in responses for block in response.content):
        if block.type == "server_tool_use":
            command = block.input.get("command") or block.input.get("file_text")
            if command:
                result["code"].append(command)

        elif block.type == "bash_code_execution_tool_result":
            execution = block.content
            if execution.type != "bash_code_execution_result":
                continue
            if execution.stdout:
                result["outputs"].append(execution.stdout)
            if execution.stderr:
                result["outputs"].append("Error: " + execution.stderr)

            # Images created by Claude are files, not inline image data.
            for file in getattr(execution, "content", None) or []:
                file_id = getattr(file, "file_id", None)
                if not file_id:
                    continue
                try:
                    metadata = client.files.retrieve_metadata(file_id)
                    mime = metadata.mime_type or ""
                    name = (metadata.filename or "").lower()
                    if mime.startswith("image/") or name.endswith((".png", ".jpg", ".jpeg", ".webp")):
                        image = client.files.download(file_id).read()

                        if image not in result["images"]:
                            result["images"].append(image)
                except Exception as error:
                    result["outputs"].append(f"Could not download graph: {error}")

    result["text"] = "".join(block.text for block in final.content if block.type == "text")
    return result


def get_metrics(responses, elapsed):
    """Return Claude's reported token usage and response time."""
    measurements = [message_metrics(response) for response in responses]
    thinking = [entry["thinking"] for entry in measurements if entry["thinking"] is not None]
    return {
        **{key: sum(entry[key] for entry in measurements) for key in ("input", "output", "total", "tool_calls")},
        "thinking": sum(thinking) if thinking else None,
        "tool": None,
        "time": elapsed,
    }


def message_metrics(response):
    usage = response.usage
    input_tokens = (usage.input_tokens or 0)
    input_tokens += (usage.cache_creation_input_tokens or 0)
    input_tokens += (usage.cache_read_input_tokens or 0)
    output_tokens = usage.output_tokens or 0

    details = getattr(usage, "output_tokens_details", None)
    thinking = getattr(details, "thinking_tokens", None)
    server_usage = getattr(usage, "server_tool_use", None)
    calls = getattr(server_usage, "code_execution_requests", None)
    if calls is None:
        calls = sum(1 for block in response.content if block.type == "server_tool_use")
    calls += sum(1 for block in response.content if block.type == "tool_use")

    return {
        "input": input_tokens,
        "output": output_tokens,
        "thinking": thinking,
        "total": input_tokens + output_tokens,
        "tool_calls": calls,
    }
