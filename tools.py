"""
Tool definitions and handlers.

To add a new tool:
  1. Add its JSON schema to TOOLS list.
  2. Add a matching async handler to HANDLERS dict keyed by function name.
     Handler signature: async def handler(args: dict) -> str
     Return value is the string sent back to the LLM as the tool result.
"""

import asyncio
import datetime


# ── tool schemas (sent to OpenAI) ────────────────────────────────────────────

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": "Set a simple timed reminder. Reads back aloud when the timer fires.",
            "parameters": {
                "type": "object",
                "required": ["message", "seconds"],
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "What to remind the user about.",
                    },
                    "seconds": {
                        "type": "integer",
                        "description": "How many seconds from now to fire the reminder.",
                        "minimum": 1,
                    },
                },
            },
        },
    },
]


# ── handlers ──────────────────────────────────────────────────────────────────

async def _handle_get_current_time(args: dict) -> str:
    now = datetime.datetime.now().strftime("%A, %B %d %Y at %I:%M %p")
    return now


async def _handle_set_reminder(args: dict) -> str:
    message = args.get("message", "reminder")
    seconds = int(args.get("seconds", 60))

    async def _fire():
        await asyncio.sleep(seconds)
        # The reminder fires by returning text — agent.py watches _pending_reminders
        # and speaks whatever comes back.
        return message

    # Store the task so agent.py can await it and speak the result.
    # We tag it so the agent loop can identify reminder completions.
    task = asyncio.create_task(_fire())
    task.__karn_reminder__ = True  # type: ignore[attr-defined]
    _pending_reminders.append(task)

    return f"Reminder set for {seconds} seconds from now."


# Registry — maps function name → handler
HANDLERS: dict[str, any] = {
    "get_current_time": _handle_get_current_time,
    "set_reminder":     _handle_set_reminder,
}

# Reminder tasks that the agent loop should watch
_pending_reminders: list[asyncio.Task] = []


async def dispatch(name: str, args: dict) -> str:
    """Call the handler for a tool by name. Returns the result string."""
    handler = HANDLERS.get(name)
    if handler is None:
        return f"Unknown tool: {name}"
    return await handler(args)


def pending_reminders() -> list[asyncio.Task]:
    """Return active reminder tasks so agent.py can monitor them."""
    done = [t for t in _pending_reminders if t.done()]
    for t in done:
        _pending_reminders.remove(t)
    return done
