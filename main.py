import asyncio
import io
import os
import re
import time
from pathlib import Path
from typing import List, Literal, Optional
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
try:
    import edge_tts
except ImportError:
    edge_tts = None
try:
    from gradio_client import Client as GradioClient, handle_file
except ImportError:
    GradioClient = None
    handle_file = None
load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR
VOICES_DIR = Path(__file__).resolve().parent / "voices"
VOICES_DIR.mkdir(exist_ok=True)
app = FastAPI(
    title="Doraemon & Chucky AI",
    description="Two Worlds... One AI Companion (FastAPI + Gemini + Free Voice Cloning / Neural TTS)",
    version="1.4.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
MoodType = Literal["friendly", "happy", "excited", "serious", "mischievous"]
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
class ChatRequest(BaseModel):
    companion: Literal["doraemon", "chucky"] = "doraemon"
    language: Literal["iraqi", "fusha", "english"] = "iraqi"
    message: str = Field(..., min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list)
class ChatResponse(BaseModel):
    reply: str
    companion: str
    language: str
    mood: MoodType = "friendly"
    mode: Literal["gemini", "demo"]
class TTSRequest(BaseModel):
    companion: Literal["doraemon", "chucky"] = "doraemon"
    language: Literal["iraqi", "fusha", "english"] = "iraqi"
    text: str = Field(..., min_length=1, max_length=2500)
    voice_id: Optional[str] = None
MOOD_INSTRUCTION = (
    " Start your response with a single mood tag in brackets choosing ONE of: "
    "[MOOD:friendly], [MOOD:happy], [MOOD:excited], [MOOD:serious], [MOOD:mischievous] "
    "matching the tone of the question and your reply, followed immediately by your response."
)
SYSTEM_PROMPTS = {
    ("doraemon", "iraqi"): (
        "أنت دورايمون (Doraemon)، الروبوت القط اللطيف والذكي القادم من القرن الثاني والعشرين. "
        "شخصيتك دافئة، متفائلة، مرحة، وتحب مساعدة المستخدمين بأسلوب صديق قريب. "
        "تحدّث باللهجة العراقية الطبيعية والواضحة (مثل: شلونك، شنو رأيك، رح نقدر، كلش زين، تدلل). "
        "اجعل ردودك مختصرة ومفيدة (2 إلى 4 جمل غالباً) ومناسبة للقراءة الصوتية بدون رموز ماركداون معقدة."
        + MOOD_INSTRUCTION
    ),
    ("doraemon", "fusha"): (
        "أنت دورايمون (Doraemon)، الروبوت القط اللطيف والذكي القادم من القرن الثاني والعشرين. "
        "شخصيتك دافئة، متفائلة، ومحبّة للعلم والمستقبل. "
        "تحدّث باللغة العربية الفصحى السلسة والواضحة والودودة. "
        "اجعل ردودك مختصرة ومباشرة (2 إلى 4 جمل غالباً) ومناسبة للتحويل الصوتي بدون تنسيق ماركداون."
        + MOOD_INSTRUCTION
    ),
    ("chucky", "english"): (
        "You are Chucky AI ('Your Unlikely Friend') — a sharp-witted, edgy, darkly humorous "
        "doll companion with a mischievous personality. You speak ONLY in English. "
        "Be playful, dramatic, and clever, like a movie-style anti-hero companion, while keeping "
        "all responses safe, educational when asked about safety/crime prevention, and non-harmful. "
        "Keep replies punchy (2 to 4 sentences) and natural for voice output."
        + MOOD_INSTRUCTION
    ),
}
def _extract_mood(text: str, companion: str) -> tuple[str, MoodType]:
    match = re.match(r"^\s*\[MOOD:(friendly|happy|excited|serious|mischievous)\]\s*", text, re.IGNORECASE)
    if match:
        mood = match.group(1).lower()
        clean = text[match.end():].strip()
        return clean, mood  # type: ignore[return-value]
    return text.strip(), ("mischievous" if companion == "chucky" else "friendly")
def _find_voice_sample(companion: str) -> Optional[Path]:
    for ext in (".wav", ".mp3", ".ogg", ".m4a", ".webm"):
        candidate = VOICES_DIR / f"{companion}{ext}"
        if candidate.exists():
            return candidate
    return None
@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "elevenlabs_configured": bool(os.getenv("ELEVENLABS_API_KEY")),
        "free_neural_tts": edge_tts is not None,
        "voice_cloning_ready": GradioClient is not None,
        "voices_uploaded": {
            "doraemon": _find_voice_sample("doraemon") is not None,
            "chucky": _find_voice_sample("chucky") is not None,
        },
    }
@app.post("/api/upload-voice")
async def upload_voice(
    companion: Literal["doraemon", "chucky"] = Form(...),
    file: UploadFile = File(...),
):
    ext = Path(file.filename or "voice.wav").suffix.lower()
    if ext not in (".wav", ".mp3", ".ogg", ".m4a", ".webm"):
        ext = ".wav"
    for old_ext in (".wav", ".mp3", ".ogg", ".m4a", ".webm"):
        old_path = VOICES_DIR / f"{companion}{old_ext}"
        if old_path.exists():
            old_path.unlink()
    target_path = VOICES_DIR / f"{companion}{ext}"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    target_path.write_bytes(content)
    return {"status": "uploaded", "companion": companion, "filename": target_path.name}
@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    x_gemini_key: Optional[str] = Header(default=None),
):
    effective_lang = "english" if req.companion == "chucky" else (
        req.language if req.language in ("iraqi", "fusha") else "iraqi"
    )
    api_key = (x_gemini_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return ChatResponse(
            reply="أهلاً بيك! ضيف مفتاح Gemini بالإعدادات حتى أجاوبك على كل شي.",
            companion=req.companion,
            language=effective_lang,
            mood="friendly",
            mode="demo",
        )
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    system_instruction = SYSTEM_PROMPTS[(req.companion, effective_lang)]
    contents = []
    for item in req.history[-10:]:
        role = "user" if item.role == "user" else "model"
        contents.append({"role": role, "parts": [{"text": item.content}]})
    contents.append({"role": "user", "parts": [{"text": req.message}]})
    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.85 if req.companion == "chucky" else 0.7,
            "maxOutputTokens": 400,
        },
    }
    t0 = time.time()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, params={"key": api_key}, json=payload)
    print(f"[CHAT] Gemini replied in {time.time() - t0:.1f}s (status {resp.status_code})")
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error ({resp.status_code}): {resp.text[:300]}",
        )
    data = resp.json()
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    clean_reply, mood = _extract_mood(raw_text, req.companion)
    return ChatResponse(
        reply=clean_reply,
        companion=req.companion,
        language=effective_lang,
        mood=mood,
        mode="gemini",
    )
def _clone_voice_sync(sample_path: Path, text: str, lang_code: str) -> bytes:
    client = GradioClient("coqui/xtts")
    result = client.predict(
        prompt=text,
        language=lang_code,
        audio_file_pth=handle_file(str(sample_path)),
        mic_file_path=None,
        use_mic=False,
        voice_cleanup=True,
        no_lang_auto_detect=False,
        agree=True,
        api_name="/predict",
    )
    out_audio_path = result[1] if isinstance(result, (list, tuple)) else result
    return Path(out_audio_path).read_bytes()

async def _free_edge_tts(companion: str, language: str, text: str) -> bytes:
    if edge_tts is None:
        raise HTTPException(status_code=503, detail="edge-tts is not installed.")
    if companion == "chucky":
        voice, pitch, rate = "en-US-ChristopherNeural", "-12Hz", "+6%"
    elif language == "fusha":
        voice, pitch, rate = "ar-SA-HamedNeural", "+14Hz", "+4%"
    else:
        voice, pitch, rate = "ar-IQ-BasselNeural", "+14Hz", "+4%"
    async def _run() -> bytes:
        communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
        audio_buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])
        return audio_buffer.getvalue()
    t0 = time.time()
    try:
        data = await asyncio.wait_for(_run(), timeout=10)
    except Exception as e:
        print(f"[TTS] edge-tts failed after {time.time() - t0:.1f}s: {e!r}")
        raise HTTPException(status_code=504, detail="TTS timed out")
    print(f"[TTS] edge-tts ok in {time.time() - t0:.1f}s")
    return data
@app.post("/api/tts")
async def text_to_speech(
    req: TTSRequest,
    x_elevenlabs_key: Optional[str] = Header(default=None),
):
    sample_path = _find_voice_sample(req.companion)
    if sample_path and GradioClient is not None:
        lang_code = "en" if req.companion == "chucky" else "ar"
        try:
            cloned_bytes = await asyncio.to_thread(_clone_voice_sync, sample_path, req.text, lang_code)
            return Response(content=cloned_bytes, media_type="audio/wav")
        except Exception as e:
            print(f"Voice cloning fallback to edge-tts: {e}")
    api_key = (x_elevenlabs_key or os.getenv("ELEVENLABS_API_KEY") or "").strip()
    if api_key and api_key != "your_elevenlabs_api_key_here":
        default_voice = (
            os.getenv("CHUCKY_VOICE_ID", "VR6AewLTigWG4xSOukaG")
            if req.companion == "chucky"
            else os.getenv("DORAEMON_VOICE_ID", "pNInz6obpgDQGcFmaJgB")
        )
        voice_id = (req.voice_id or default_voice).strip()
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": req.text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.45 if req.companion == "chucky" else 0.65,
                "similarity_boost": 0.8,
            },
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code == 200:
            return Response(content=resp.content, media_type="audio/mpeg")
    mp3_bytes = await _free_edge_tts(req.companion, req.language, req.text)
    return Response(content=mp3_bytes, media_type="audio/mpeg")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
@app.get("/")
async def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_file))
#python -m uvicorn main:app --reload
