import asyncio
import aiohttp
import pyaudio
from config import DEEPGRAM_API_KEY, SAMPLE_RATE, CHANNELS, CHUNK_SIZE, FORMAT, TTS_MODEL


async def speak(text: str, audio_out: pyaudio.PyAudio) -> None:
    """
    Stream Deepgram Aura TTS audio to speakers.
    Cancellable — cancel the wrapping Task to implement barge-in.
    """
    url     = f"https://api.deepgram.com/v1/speak?model={TTS_MODEL}&encoding=linear16&sample_rate={SAMPLE_RATE}"
    headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}", "Content-Type": "application/json"}

    stream = audio_out.open(format=FORMAT, channels=CHANNELS, rate=SAMPLE_RATE, output=True)
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json={"text": text}) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"TTS failed (HTTP {resp.status}): {body[:300]}")
                async for chunk in resp.content.iter_chunked(CHUNK_SIZE):
                    if chunk:
                        try:
                            await asyncio.to_thread(stream.write, chunk)
                        except OSError:
                            break
    except asyncio.CancelledError:
        pass
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except OSError:
            pass
