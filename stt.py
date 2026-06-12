import urllib.parse
import websockets
from config import DEEPGRAM_API_KEY, SAMPLE_RATE


def build_flux_url(keyterms: list[str] | None = None) -> str:
    params = {
        "model":               "flux-general-en",
        "encoding":            "linear16",
        "sample_rate":         str(SAMPLE_RATE),
        "eot_threshold":       "0.7",
        "eot_timeout_ms":      "4000",
        "eager_eot_threshold": "0.7",
    }
    url = f"wss://api.deepgram.com/v2/listen?{urllib.parse.urlencode(params)}"
    if keyterms:
        url += "&" + "&".join(f"keyterm={urllib.parse.quote(k)}" for k in keyterms)
    return url


def flux_headers() -> dict:
    return {"Authorization": f"Token {DEEPGRAM_API_KEY}"}


def configure_keyterms(keyterms: list[str]) -> dict:
    """Build a mid-stream Configure message to hot-swap keyterms."""
    return {"type": "Configure", "keyterms": keyterms}


async def connect(keyterms: list[str] | None = None):
    """Return an open Flux WebSocket. Use as async context manager."""
    return websockets.connect(build_flux_url(keyterms), additional_headers=flux_headers())
