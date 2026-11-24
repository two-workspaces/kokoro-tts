"""An OpenAI-compatible speech API for the Kokoro-82M model, on ONNX Runtime.

POST /v1/audio/speech   same body as OpenAI's endpoint: {input, voice, response_format, speed}
GET  /v1/audio/voices   the voices in the model
GET  /v1/models         model names OpenAI clients may ask for
GET  /healthcheck       200 once the model is loaded
GET  /                  a page to try voices in the browser

Nothing here exits on a bad variable: each setting logs and falls back, and a model that
fails to load leaves the server up, answering 503 with the reason.
"""
import asyncio
import hmac
import io
import math
import os
import secrets
import threading
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
from kokoro_onnx import Kokoro
from kokoro_onnx.chunker import split_phonemes
from kokoro_onnx.config import MAX_PHONEME_LENGTH
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

MODELS = {"int8": "/app/models/kokoro-v1.0.int8.onnx", "fp32": "/app/models/kokoro-v1.0.onnx"}
VOICES_FILE = "/app/models/voices-v1.0.bin"
# The full-precision model needs about 1 GB while it speaks. Below this limit the 8-bit
# model is used, which fits a 0.5 GB service.
FP32_MIN_BYTES = 2 * 1024**3
# espeak-ng language for each voice prefix (a = American, b = British, ...).
LANG_BY_PREFIX = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it",
                  "j": "ja", "p": "pt-br", "z": "cmn"}
# name -> (soundfile format, subtype, content type)
FORMATS = {
    "mp3": ("MP3", None, "audio/mpeg"),
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "flac": ("FLAC", "PCM_16", "audio/flac"),
    "opus": ("OGG", "OPUS", "audio/ogg"),
}


def log(msg):
    print(f"kokoro: {msg}", flush=True)


def read_int(path):
    try:
        value = open(path).read().split()[0]
        return int(value) if value.isdigit() else None
    except (OSError, IndexError):
        return None


def memory_limit():
    return read_int("/sys/fs/cgroup/memory.max") or read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")


def cpu_limit():
    """CPUs this container may use, from the cgroup quota; None when there is no quota."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return None


def env_int(name, default, low, high):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        log(f"{name}='{raw}' is not a number, using {default}")
        return default
    if not low <= value <= high:
        log(f"{name}={value} is outside {low}-{high}, using {default}")
        return default
    return value


def pick_precision():
    asked = os.environ.get("MODEL_PRECISION", "").strip().lower() or "auto"
    if asked in MODELS:
        limit = memory_limit()
        if asked == "fp32" and limit is not None and limit < 1024**3:
            log(f"MODEL_PRECISION=fp32 needs about 1 GB; this service has {limit // 1024**2} MB and may be killed")
        return asked
    if asked != "auto":
        log(f"MODEL_PRECISION='{asked}' is not auto, int8 or fp32, using auto")
    limit = memory_limit()
    return "fp32" if limit is None or limit >= FP32_MIN_BYTES else "int8"


# ONNX Runtime sizes its thread pool from the host's cores, not the container's share, so
# on a shared host it would start dozens of threads for one or two CPUs.
THREADS = env_int("THREADS", min(cpu_limit() or 2, 4), 1, 32)
MAX_INPUT_CHARS = env_int("MAX_INPUT_CHARS", 4096, 1, 100_000)
API_KEY = os.environ.get("API_KEY", "").strip()
if not API_KEY:
    API_KEY = secrets.token_urlsafe(24)
    log(f"API_KEY is empty. A temporary key for this boot only: {API_KEY}")
    log("set the API_KEY variable to keep one that survives restarts")

state = {"kokoro": None, "precision": None, "voices": [], "error": "model is still loading"}
# One synthesis at a time: a second one in parallel doubles the memory in use. Requests
# queue on speak_lock; work_lock holds even if a queued request is cancelled while its
# worker thread is still running.
speak_lock = asyncio.Lock()
work_lock = threading.Lock()


class ShrinkingSession:
    """The ONNX session, with every run told to hand its working memory back.

    ONNX Runtime's arena keeps the largest buffers a run ever needed. Kokoro's vocoder
    needs about 45 MB per second of audio, so without this an idle service sits at its
    peak for good, and on Railway memory is what the bill counts.
    """

    def __init__(self, session):
        self._session = session
        self._options = ort.RunOptions()
        self._options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")

    def run(self, output_names, input_feed, run_options=None):
        return self._session.run(output_names, input_feed, run_options or self._options)

    def __getattr__(self, name):
        return getattr(self._session, name)


def load_model(precision):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    # Arena on: with it off, ONNX Runtime stops reusing buffers inside a run and one
    # sentence peaks at 780 MB instead of 300 (measured). It grows by exactly what a run
    # asks for, not by doubling.
    session = ort.InferenceSession(MODELS[precision], sess_options=opts,
                                   providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})])
    return Kokoro.from_session(ShrinkingSession(session), VOICES_FILE)


# Memory the process holds with a model loaded and no speech in progress, and what one
# batch adds per second of audio it produces (measured on kokoro-onnx 0.6.1, x86-64).
BASE_MB = {"int8": 180, "fp32": 450}
MB_PER_AUDIO_SECOND = 50
PHONEMES_PER_SECOND = 16  # at speed 1.0
HEADROOM_MB = 70


def batch_phonemes(speed):
    """Longest batch, in phonemes, whose working memory fits this service's limit.

    The model takes up to 510 phonemes at once, about 30 seconds of audio and 1.5 GB of
    working memory. A small service gets shorter batches, split at punctuation first.
    """
    limit = memory_limit()
    if limit is None:
        return MAX_PHONEME_LENGTH
    budget_mb = limit / 1024**2 - BASE_MB[state["precision"]] - HEADROOM_MB
    seconds = budget_mb / MB_PER_AUDIO_SECOND
    # Slower speech is longer audio for the same phonemes.
    return max(30, min(MAX_PHONEME_LENGTH, int(seconds * PHONEMES_PER_SECOND * speed)))


def startup():
    precision = pick_precision()
    limit = memory_limit()
    log(f"memory limit {'none' if limit is None else str(limit // 1024**2) + ' MB'}, "
        f"{THREADS} thread(s), model precision {precision}")
    for choice in dict.fromkeys([precision, "int8"]):
        try:
            started = time.time()
            kokoro = load_model(choice)
            state.update(kokoro=kokoro, precision=choice, voices=sorted(kokoro.get_voices()), error=None)
            log(f"{choice} model loaded in {time.time() - started:.1f}s, {len(state['voices'])} voices, "
                f"batches of up to {batch_phonemes(1.0)} phonemes")
            return
        except Exception as exc:  # keep serving: /healthcheck and the API report the reason
            state["error"] = f"the {choice} model did not load: {exc}"
            log(f"error: {state['error']}")


def default_voice():
    asked = os.environ.get("DEFAULT_VOICE", "").strip()
    if asked in state["voices"]:
        return asked
    if asked:
        log(f"DEFAULT_VOICE='{asked}' is not a voice in the model, using af_heart")
    return "af_heart" if "af_heart" in state["voices"] else state["voices"][0]


def resolve_voice(name):
    """A Kokoro voice name, an OpenAI voice name (alloy -> af_alloy) or a blend 'a+b'."""
    voices = state["voices"]
    name = (name or "").strip()
    if not name:
        return default_voice(), None
    if name in voices:
        return name, None
    if "+" in name:
        parts = [p.strip() for p in name.split("+") if p.strip()]
        missing = [p for p in parts if p not in voices]
        if missing or len(parts) < 2:
            return None, f"Unknown voice '{missing[0] if missing else name}'. See GET /v1/audio/voices."
        return parts, None
    for prefix in ("af_", "am_", "bf_", "bm_"):
        if prefix + name.lower() in voices:
            return prefix + name.lower(), None
    # Other OpenAI voice names have no namesake in Kokoro: use the default voice rather
    # than fail a client that can't choose.
    if name.lower() in {"ash", "ballad", "coral", "sage", "shimmer", "verse", "marin", "cedar"}:
        return default_voice(), None
    return None, f"Unknown voice '{name}'. See GET /v1/audio/voices."


def synthesize(text, voice, speed, lang):
    kokoro = state["kokoro"]
    # Runs under speak_lock, so setting the batch size on the shared object is safe.
    limit = batch_phonemes(speed)
    kokoro._split_phonemes = lambda phonemes: split_phonemes(phonemes, limit)
    if isinstance(voice, list):
        style = np.mean([kokoro.get_voice_style(v) for v in voice], axis=0)
        lang = lang or LANG_BY_PREFIX.get(voice[0][0], "en-us")
        return kokoro.create(text, voice=style, speed=speed, lang=lang)
    lang = lang or LANG_BY_PREFIX.get(voice[0], "en-us")
    return kokoro.create(text, voice=voice, speed=speed, lang=lang)


try:
    import ctypes

    _libc = ctypes.CDLL("libc.so.6")
    _libc.malloc_trim.argtypes = [ctypes.c_size_t]
except (OSError, AttributeError):
    _libc = None


def release_memory():
    """Hand freed heap pages back to the system (glibc keeps them otherwise)."""
    if _libc is not None:
        _libc.malloc_trim(0)


def encode(samples, rate, fmt):
    if fmt == "pcm":
        return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes(), "audio/pcm"
    container, subtype, content_type = FORMATS[fmt]
    out = io.BytesIO()
    sf.write(out, samples, rate, format=container, subtype=subtype)
    return out.getvalue(), content_type


def speak(text, voice, speed, lang, fmt):
    with work_lock:
        samples, rate = synthesize(text, voice, speed, lang)
        audio, content_type = encode(samples, rate, fmt)
        return samples, rate, audio, content_type


def error(status, message, code=None):
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse({"error": {"message": message, "type": kind, "code": code}}, status_code=status)


def authorized(request):
    header = request.headers.get("authorization", "")
    given = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    return hmac.compare_digest(given.encode(), API_KEY.encode())


async def speech(request):
    if not authorized(request):
        return error(401, "Missing or wrong API key. Send it as 'Authorization: Bearer <API_KEY>'.", "invalid_api_key")
    if state["kokoro"] is None:
        return error(503, f"Not ready: {state['error']}.")
    try:
        body = await request.json()
    except Exception:
        return error(400, "The request body must be JSON.")
    if not isinstance(body, dict):
        return error(400, "The request body must be a JSON object.")
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        return error(400, "'input' must be a non-empty string.")
    if len(text) > MAX_INPUT_CHARS:
        return error(400, f"'input' is {len(text)} characters; the limit is {MAX_INPUT_CHARS} (MAX_INPUT_CHARS).",
                     "string_above_max_length")
    fmt = str(body.get("response_format") or "mp3").lower()
    if fmt not in FORMATS and fmt != "pcm":
        return error(400, f"response_format '{fmt}' is not supported. Use mp3, wav, flac, opus or pcm.")
    try:
        speed = float(body.get("speed", 1.0))
    except (TypeError, ValueError):
        return error(400, "'speed' must be a number.")
    if not 0.5 <= speed <= 2.0:
        return error(400, "'speed' must be between 0.5 and 2.0.")
    voice, problem = resolve_voice(body.get("voice") if isinstance(body.get("voice"), str) else "")
    if problem:
        return error(400, problem, "voice_not_found")
    lang = body.get("lang") if isinstance(body.get("lang"), str) and body.get("lang").strip() else None

    started = time.time()
    try:
        async with speak_lock:
            samples, rate, audio, content_type = await asyncio.to_thread(speak, text, voice, speed, lang, fmt)
    except Exception as exc:
        log(f"error: synthesis failed: {exc}")
        return error(500, f"Synthesis failed: {exc}")
    finally:
        release_memory()
    seconds = len(samples) / rate
    log(f"spoke {len(text)} chars as {seconds:.1f}s of {fmt} in {time.time() - started:.1f}s "
        f"(voice {'+'.join(voice) if isinstance(voice, list) else voice})")
    return Response(audio, media_type=content_type, headers={"x-audio-seconds": f"{seconds:.2f}"})


async def voices(request):
    if not authorized(request):
        return error(401, "Missing or wrong API key. Send it as 'Authorization: Bearer <API_KEY>'.", "invalid_api_key")
    if state["kokoro"] is None:
        return error(503, f"Not ready: {state['error']}.")
    return JSONResponse({"voices": state["voices"], "default": default_voice()})


async def models(request):
    if not authorized(request):
        return error(401, "Missing or wrong API key. Send it as 'Authorization: Bearer <API_KEY>'.", "invalid_api_key")
    names = ["kokoro", "tts-1", "tts-1-hd", "gpt-4o-mini-tts"]
    return JSONResponse({"object": "list", "data": [{"id": n, "object": "model", "owned_by": "kokoro"} for n in names]})


async def healthcheck(request):
    if state["kokoro"] is None:
        return PlainTextResponse(state["error"], status_code=503)
    return PlainTextResponse("ok")


PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), encoding="utf-8").read()


async def index(request):
    return HTMLResponse(PAGE)


startup()
app = Starlette(routes=[
    Route("/", index),
    Route("/healthcheck", healthcheck),
    Route("/v1/audio/speech", speech, methods=["POST"]),
    Route("/v1/audio/voices", voices),
    Route("/v1/models", models),
])

if __name__ == "__main__":
    import uvicorn

    import socket

    port = env_int("PORT", 8080, 1, 65535)
    # One socket for IPv4 and IPv6: Railway's public proxy and healthcheck come over
    # IPv4, its private network over IPv6. asyncio would make an IPv6 socket IPv6-only,
    # so the socket is made here. A container without IPv6 gets a plain IPv4 one.
    try:
        listener = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("::", port))
    except OSError:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("0.0.0.0", port))
    log(f"listening on port {port}")
    config = uvicorn.Config(app, log_level="warning", proxy_headers=True, forwarded_allow_ips="*")
    asyncio.run(uvicorn.Server(config).serve(sockets=[listener]))
