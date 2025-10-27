
# from fastapi import FastAPI, UploadFile, File
# from .asr import ASREngine
# from .tts import TTSEngine
# from .translate import Translator

# app = FastAPI(title="Voice Stack Demo - Python 3.11")

# asr_engine = ASREngine()
# tts_engine = TTSEngine()
# translator = Translator()

# @app.post("/transcribe")
# async def transcribe_audio(file: UploadFile = File(...)):
#     text = await asr_engine.transcribe(file)
#     translated = translator.translate_text(text, target_lang="en")
#     tts_engine.speak(translated)
#     return {"original_text": text, "translated_text": translated}


from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import Optional
import base64
import os
import uuid
import ssl
import certifi
import aiohttp

import edge_tts
from fastapi.middleware.cors import CORSMiddleware

# --- Import your logic modules ---
from .asr import ASREngine
from .translate import Translator
from .tts import TTSEngine

# --- Initialize FastAPI app ---
app = FastAPI(title="Voice Stack Demo", version="0.2.1")

# --- ✅ Fix CORS: Allow frontend to call backend ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",  # Live Server default
        "http://localhost:5500",
        "http://127.0.0.1",
        "http://localhost"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Initialize AI engines ---
asr_engine = ASREngine()
translator = Translator()
tts_engine = TTSEngine()

# --- Request models ---
class TranslateRequest(BaseModel):
    text: str
    target_lang: str  # e.g. fr, hi, ar

class TTSRequest(BaseModel):
    text: str
    lang: str  # en, fr, ar

async def safe_edge_tts(text, voice, filepath):
    # Disable SSL verification only for local test
    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=False))
    tts = edge_tts.Communicate(text, voice=voice)
    await tts.save(filepath)
    await session.close()
# --- Health check ---
@app.get("/health")
def health():
    return {"status": "ok"}


# --- Serve the index page (for direct access if in /public) ---
@app.get("/", response_class=HTMLResponse)
def index():
    try:
        with open("public/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h2>Frontend not found. Place index.html in /public.</h2>")


# --- 🎙 ASR: Speech to Text ---
@app.post("/asr")
async def asr(file: UploadFile = File(...), lang: Optional[str] = Form("en")):
    text = await asr_engine.transcribe_upload(file, lang=lang)
    return {"text": text}


# --- 🌐 Translate Text ---
@app.post("/translate")
async def translate(req: TranslateRequest):
    out = translator.translate_text(req.text, target_lang=req.target_lang)
    return {"translated_text": out}


# --- 🗣 Basic Offline TTS (pyttsx3) ---
@app.post("/tts")
async def tts(req: TTSRequest):
    wav_bytes = tts_engine.synthesize(req.text, lang=req.lang)
    b64 = base64.b64encode(wav_bytes).decode("utf-8")
    return {"wav_base64": b64}


# --- 🔊 Realistic AI Voice Feedback (Edge-TTS) ---
# @app.post("/speak")
# async def speak_text(
#     text: str = Form(...),
#     voice: Optional[str] = Form("en-US-JennyNeural")
# ):
#     """
#     Convert text into a realistic AI voice using Microsoft Edge-TTS.
#     """
#     os.makedirs("temp", exist_ok=True)
#     filename = f"tts_{uuid.uuid4().hex}.mp3"
#     filepath = os.path.join("temp", filename)

#     tts = edge_tts.Communicate(text, voice=voice)
#     await tts.save(filepath)

#     return FileResponse(filepath, media_type="audio/mpeg", filename=filename)
@app.post("/speak")
async def speak_text(
    text: str = Form(...),
    voice: Optional[str] = Form("en-US-JennyNeural")
):
    """
    Convert text into a realistic AI voice using Microsoft Edge-TTS.
    """
    try:
        if not text.strip():
            return JSONResponse(
                {"error": "Text cannot be empty."},
                status_code=400
            )

        os.makedirs("temp", exist_ok=True)
        filename = f"tts_{uuid.uuid4().hex}.mp3"
        filepath = os.path.join("temp", filename)

        ssl_context = ssl.create_default_context(cafile=certifi.where())
        edge_tts.Communicate.ssl_context = ssl_context
        # ✅ Use Edge-TTS to generate speech
        # communicate = edge_tts.Communicate(text, voice=voice)
        # await communicate.save(filepath)
        await safe_edge_tts(text, voice, filepath)

        if not os.path.exists(filepath):
            return JSONResponse(
                {"error": "TTS generation failed — file not created."},
                status_code=500
            )

        return FileResponse(filepath, media_type="audio/mpeg", filename=filename)

    except Exception as e:
        print("TTS Error:", str(e))  # Log error
        return JSONResponse({"error": str(e)}, status_code=500)


# --- 🔁 Full Voice Pipeline (ASR → Translate → TTS) ---
@app.post("/pipeline")
async def pipeline(file: UploadFile = File(...), target_lang: str = Form(...)):
    # 1️⃣ Speech → Text
    transcript = await asr_engine.transcribe_upload(file, lang="en")

    # 2️⃣ Text → Translation
    translation = translator.translate(transcript, target_lang=target_lang)

    # 3️⃣ Translation → Realistic TTS voice
    voice_map = {
        "en": "en-US-JennyNeural",
        "fr": "fr-FR-DeniseNeural",
        "ar": "ar-EG-SalmaNeural",
        "hi": "hi-IN-SwaraNeural"
    }

    selected_voice = voice_map.get(target_lang, "en-US-JennyNeural")

    os.makedirs("temp", exist_ok=True)
    filename = f"tts_{uuid.uuid4().hex}.mp3"
    filepath = os.path.join("temp", filename)

    # tts = edge_tts.Communicate(translation, voice=selected_voice)
    # await tts.save(filepath)
    await safe_edge_tts(translation, selected_voice, filepath)

    with open(filepath, "rb") as f:
        tts_b64 = base64.b64encode(f.read()).decode("utf-8")

    return {
        "transcript": transcript,
        "translation": translation,
        "tts_audio_wav_base64": tts_b64,
    }
