import os
import pyaudio
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

DEEPGRAM_API_KEY = (os.getenv("DEEPGRAM_API_KEY") or "").strip()
OPENAI_API_KEY   = (os.getenv("OPENAI_API_KEY")   or "").strip()

# audio
SAMPLE_RATE = 16000
CHANNELS    = 1
CHUNK_SIZE  = 1280      # 80ms at 16kHz — required by Flux
FORMAT      = pyaudio.paInt16

# model
LLM_MODEL   = "gpt-4o-mini"
LLM_TEMP    = 0.7
TTS_MODEL   = "aura-2-thalia-en"

SYSTEM_PROMPT = """\
You are Karn, a helpful and concise voice assistant.
Keep replies short — this is a spoken conversation, not a chat window.
When you call a tool, briefly tell the user what you're doing before the result comes back.
"""

# ANSI
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
DIM    = "\033[2m"
RED    = "\033[91m"
CYAN   = "\033[96m"


def require_keys() -> None:
    if not DEEPGRAM_API_KEY or DEEPGRAM_API_KEY == "your_deepgram_key_here":
        raise SystemExit(
            "Missing DEEPGRAM_API_KEY. Add it to .env — get one at https://console.deepgram.com"
        )
    if len(DEEPGRAM_API_KEY) < 32:
        raise SystemExit(
            f"DEEPGRAM_API_KEY looks wrong (length {len(DEEPGRAM_API_KEY)}). "
            "Use the full secret, not the Project ID."
        )
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_key_here":
        raise SystemExit("Missing OPENAI_API_KEY. Add it to .env.")


def require_native_audio() -> None:
    if os.environ.get("WSL_DISTRO_NAME"):
        _wsl_exit()
    try:
        with open("/proc/version", encoding="utf-8") as f:
            if "microsoft" in f.read().lower():
                _wsl_exit()
    except OSError:
        pass


def _wsl_exit() -> None:
    raise SystemExit(
        "\nWSL cannot use your Windows microphone/speakers.\n"
        "Run from PowerShell instead:\n\n"
        '  cd "C:\\Users\\skyle\\Karn"\n'
        "  py -3 main.py\n"
    )
