"""
Session loop — wires STT, LLM, TTS, and tools together.
This is the only file that knows about all four modules.
"""

import asyncio
import json
import pyaudio

import stt
import tts
import llm
import tools as tool_registry
from config import (
    DEEPGRAM_API_KEY, CHUNK_SIZE, FORMAT, SAMPLE_RATE, CHANNELS,
    RESET, BOLD, GREEN, YELLOW, DIM, RED, CYAN,
    require_keys, require_native_audio,
)


def _default_input_device(pa: pyaudio.PyAudio) -> int:
    try:
        return int(pa.get_default_input_device_info()["index"])
    except OSError as e:
        raise SystemExit("No microphone found. Run from PowerShell, not WSL. " + str(e)) from e


async def run() -> None:
    require_keys()
    require_native_audio()

    audio        = pyaudio.PyAudio()
    input_device = _default_input_device(audio)

    conversation:  list[dict]       = []
    agent_speaking                  = False
    speak_task: asyncio.Task | None = None

    print(f"{CYAN}Connecting to Deepgram Flux…{RESET}\n")

    async with stt.connect() as ws:
        mic = audio.open(
            format=FORMAT, channels=CHANNELS, rate=SAMPLE_RATE,
            input=True, input_device_index=input_device,
            frames_per_buffer=CHUNK_SIZE,
        )

        # ── Task A: mic → Flux ────────────────────────────────────────────────
        async def send_audio():
            try:
                while True:
                    chunk = await asyncio.to_thread(mic.read, CHUNK_SIZE, False)
                    if not agent_speaking:
                        await ws.send(chunk)
            except (asyncio.CancelledError, Exception):
                pass

        # ── tool dispatch helper ──────────────────────────────────────────────
        async def handle_tool_calls(tool_calls) -> str:
            """Dispatch all tool calls in parallel, loop back to LLM, return final reply."""
            # Record the assistant message that contains the tool_calls
            conversation.append(llm.tool_call_to_message(tool_calls))

            # Dispatch all tools in parallel
            async def _run_one(tc):
                args   = json.loads(tc.function.arguments or "{}")
                result = await tool_registry.dispatch(tc.function.name, args)
                print(f"  {DIM}[tool:{tc.function.name}] {result}{RESET}")
                return tc.id, tc.function.name, result

            results = await asyncio.gather(*[_run_one(tc) for tc in tool_calls])

            # Feed all results back and get the next LLM response
            # For multiple tools, append each result then do one final chat call
            for tool_call_id, tool_name, tool_result in results:
                conversation.append({
                    "role":         "tool",
                    "tool_call_id": tool_call_id,
                    "name":         tool_name,
                    "content":      tool_result,
                })

            kind, payload = await llm.chat(conversation)

            # Handle chained tool calls (LLM calls another tool after seeing results)
            if kind == "tool":
                return await handle_tool_calls(payload)

            reply = payload
            conversation.append({"role": "assistant", "content": reply})
            return reply

        # ── speak helper ──────────────────────────────────────────────────────
        async def say(text: str) -> None:
            nonlocal agent_speaking, speak_task
            print(f"{GREEN}{BOLD}Karn:{RESET} {text}\n")
            agent_speaking = True
            speak_task     = asyncio.create_task(tts.speak(text, audio))

            def _done(t: asyncio.Task) -> None:
                nonlocal agent_speaking
                if not t.cancelled():
                    agent_speaking = False

            speak_task.add_done_callback(_done)
            await speak_task

        # ── Task B: Flux events → conversation ───────────────────────────────
        async def handle_messages():
            nonlocal agent_speaking, speak_task

            try:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue

                    event      = json.loads(raw)
                    event_type = event.get("type", "")

                    # connected
                    if event_type in ("ListenV2Connected", "Connected"):
                        print(f"{DIM}[Flux connected] session={event.get('request_id', '')}{RESET}")

                    # turn events
                    elif event_type in ("ListenV2TurnInfo", "TurnInfo"):
                        turn_event = event.get("event", "")
                        transcript = event.get("transcript", "").strip()
                        confidence = event.get("end_of_turn_confidence", 0)

                        if turn_event == "StartOfTurn":
                            if agent_speaking and speak_task and not speak_task.done():
                                speak_task.cancel()
                                agent_speaking = False
                                print(f"{YELLOW}[barge-in — agent stopped]{RESET}")

                        elif turn_event == "Update" and transcript:
                            print(f"  {DIM}[interim] {transcript}{RESET}")

                        elif turn_event == "EagerEndOfTurn" and transcript:
                            print(f"  {DIM}[eager eot | conf={confidence:.2f}] {transcript}{RESET}")

                        elif turn_event == "EndOfTurn" and transcript:
                            print(f"\n{BOLD}You:{RESET} {transcript}")
                            conversation.append({"role": "user", "content": transcript})

                            kind, payload = await llm.chat(conversation)

                            if kind == "tool":
                                print(f"  {DIM}[calling tools…]{RESET}")
                                reply = await handle_tool_calls(payload)
                            else:
                                reply = payload
                                conversation.append({"role": "assistant", "content": reply})

                            await say(reply)

                    # fired reminders
                    for done_task in tool_registry.pending_reminders():
                        try:
                            reminder_text = done_task.result()
                            print(f"\n{YELLOW}[reminder fired]{RESET}")
                            await say(f"Reminder: {reminder_text}")
                        except Exception:
                            pass

                    # fatal
                    if event_type in ("ListenV2FatalError", "FatalError"):
                        print(f"{RED}[FATAL]{RESET} {event}")
                        break

            except asyncio.CancelledError:
                pass

        # ── start ─────────────────────────────────────────────────────────────
        send_task = asyncio.create_task(send_audio())
        recv_task = asyncio.create_task(handle_messages())

        try:
            greeting = "Hey, I'm Karn. What's on your mind?"
            conversation.append({"role": "assistant", "content": greeting})
            await say(greeting)
            print(f"{DIM}[mic live] Speak — Ctrl+C to quit{RESET}\n")
            await asyncio.gather(send_task, recv_task)
        except KeyboardInterrupt:
            pass
        finally:
            send_task.cancel()
            recv_task.cancel()
            await asyncio.gather(send_task, recv_task, return_exceptions=True)
            mic.stop_stream()
            mic.close()
            audio.terminate()
            print(f"\n{DIM}Session ended.{RESET}")
