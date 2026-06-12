"""
LLM layer — wraps OpenAI chat completions with tool-call support.

Returns either:
  ("text",    reply_str)          — normal reply, speak it
  ("tool",    [tool_call, ...])   — one or more tool calls to dispatch
"""

import json
from openai import AsyncOpenAI
from config import OPENAI_API_KEY, LLM_MODEL, LLM_TEMP, SYSTEM_PROMPT
from tools import TOOLS

_client = AsyncOpenAI(api_key=OPENAI_API_KEY)


async def chat(conversation: list[dict]) -> tuple[str, str | list]:
    """
    Send conversation to OpenAI. Handles tool calls automatically.

    Returns ("text", reply) or ("tool", tool_calls_list).
    The caller is responsible for dispatching tools and looping back.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation

    response = await _client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=LLM_TEMP,
        tools=TOOLS,
        tool_choice="auto",
    )

    choice  = response.choices[0]
    message = choice.message

    if choice.finish_reason == "tool_calls" and message.tool_calls:
        return ("tool", message.tool_calls)

    return ("text", (message.content or "").strip())


async def chat_with_tool_result(
    conversation: list[dict],
    tool_call_id: str,
    tool_name: str,
    tool_result: str,
) -> tuple[str, str | list]:
    """
    Re-enter the LLM after a tool result has been resolved.
    Appends the tool result message and calls chat() again.
    """
    conversation.append({
        "role":         "tool",
        "tool_call_id": tool_call_id,
        "name":         tool_name,
        "content":      tool_result,
    })
    return await chat(conversation)


def tool_call_to_message(tool_calls: list) -> dict:
    """Convert an OpenAI tool_calls list into a conversation message dict."""
    return {
        "role":       "assistant",
        "content":    None,
        "tool_calls": [
            {
                "id":       tc.id,
                "type":     "function",
                "function": {
                    "name":      tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ],
    }
