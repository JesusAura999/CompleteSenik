import os
import queue
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

import senik_console as sc
from senik_chat import (
    generate_response_turn,
    generate_voice_response_turn,
    get_system_prompt,
    is_online,
    RAG_ENABLED,
    FIREBASE_MEM_AVAILABLE,
    CAMERA_AVAILABLE,
    is_voice_mode_command,
    is_voice_exit_command,
)

try:
    from senik_tts import synthesize_speech, play_audio
    TTS_ENABLED = True
except ImportError:
    synthesize_speech = None
    play_audio = None
    TTS_ENABLED = False

# Only import if available
try:
    from senik_memory import SenikMemory
except ImportError:
    SenikMemory = None

try:
    from senik_firebase_connector import get_default_mind
except ImportError:
    get_default_mind = None

try:
    from senik_vision import CameraManager
except ImportError:
    CameraManager = None

# Research pipeline (deferred init at startup)
researcher_instance = None
try:
    from senik_research import SenikResearcher
except ImportError:
    SenikResearcher = None

app = FastAPI(title="Senik Hybrid Core API v6.0")

# --- GLOBAL STATE ---
memory_system = None
firebase_mind = None
camera = None

# A simple in-memory session store mapping session_id -> message history
SESSION_HISTORIES: Dict[str, List[Dict[str, str]]] = {}
SESSION_MODES: Dict[str, str] = {}

@app.on_event("startup")
async def startup_event():
    global memory_system, firebase_mind, camera, researcher_instance
    sc.print_boot_sequence()
    sc.log_sys("Initializing API Server components...", "info")

    if RAG_ENABLED and SenikMemory:
        try:
            memory_system = SenikMemory()
            sc.log_sys("Episodic Memory Active.", "success")
        except Exception as e:
            sc.log_sys(f"Memory init failed: {e}", "warning")

    if FIREBASE_MEM_AVAILABLE and get_default_mind:
        try:
            firebase_mind = get_default_mind()
            sc.log_sys("Universal Memory (Firebase) Active.", "success")
        except Exception as e:
            sc.log_sys(f"Firebase init failed: {e}", "warning")

    if CAMERA_AVAILABLE and CameraManager:
        try:
            camera = CameraManager()
            sc.log_sys("Camera Interface Active.", "success")
        except Exception as e:
            sc.log_sys(f"Camera init failed: {e}", "warning")

    # Initialize Multi-Agent Researcher
    if SenikResearcher:
        try:
            sc.log_sys("Initializing Multi-Agent Researcher...", "info")
            researcher_instance = SenikResearcher()
            sc.log_sys("SenikResearcher Online.", "success")
        except Exception as e:
            sc.log_sys(f"Researcher init failed: {e}", "error")

# --- MODELS ---
class ChatRequest(BaseModel):
    session_id: str
    user_input: str = ""
    vision_frame: Optional[str] = None
    audio_b64: Optional[str] = None
    sys_prompt: Optional[str] = None
    mode: Optional[str] = None
    speak_response: bool = True
    msg_history: Optional[List[Dict[str, Any]]] = None

class ChatResponse(BaseModel):
    text: str
    emotion: str
    mode: str
    msg_history: List[Dict[str, Any]]


def maybe_speak_response(text: str, emotion: str, should_speak: bool) -> None:
    if not should_speak or not TTS_ENABLED or not text:
        return
    try:
        audio_path = synthesize_speech(text, emotion=emotion)
        if audio_path:
            play_audio(audio_path)
    except Exception as exc:
        sc.log_sys(f"TTS playback failed: {exc}", "warning")

# --- ROUTES ---
@app.post("/api/chat", response_model=ChatResponse)
async def api_chat(req: ChatRequest):
    if not req.user_input and not req.audio_b64:
        raise HTTPException(status_code=400, detail="user_input cannot be empty")

    session_id = req.session_id

    if req.msg_history is not None:
        SESSION_HISTORIES[session_id] = req.msg_history

    if session_id not in SESSION_HISTORIES:
        sys_prompt_text = req.sys_prompt or get_system_prompt()
        SESSION_HISTORIES[session_id] = []
        if sys_prompt_text:
            SESSION_HISTORIES[session_id].append({"role": "system", "content": sys_prompt_text})

    if session_id not in SESSION_MODES:
        SESSION_MODES[session_id] = "text"

    msg_history = SESSION_HISTORIES[session_id]
    session_mode = req.mode or SESSION_MODES[session_id]

    online = is_online()

    try:
        if is_voice_mode_command(req.user_input):
            if not online:
                return ChatResponse(
                    text="Voice mode requires an online Gemini session right now. The brain is offline.",
                    emotion="sad", mode="text", msg_history=msg_history
                )
            SESSION_MODES[session_id] = "voice"
            maybe_speak_response("Voice mode active. Send audio in audio_b64, or send text to return to text mode.", "happy", req.speak_response)
            return ChatResponse(
                text="Voice mode active. Send audio in `audio_b64`, or send `text` to return to text mode.",
                emotion="happy", mode="voice", msg_history=msg_history
            )

        if is_voice_exit_command(req.user_input):
            SESSION_MODES[session_id] = "text"
            maybe_speak_response("Voice mode disabled.", "neutral", req.speak_response)
            return ChatResponse(
                text="Voice mode disabled.", emotion="neutral", mode="text", msg_history=msg_history
            )

        if req.audio_b64 or session_mode == "voice":
            if not req.audio_b64:
                return ChatResponse(
                    text="Voice mode is active. Send a WAV payload in `audio_b64`, or send `text` to return to text mode.",
                    emotion="neutral", mode="voice", msg_history=msg_history
                )

            voice_turn = generate_voice_response_turn(
                audio_b64=req.audio_b64,
                msg_history=msg_history,
                camera=camera,
                vision_frame=req.vision_frame
            )

            if voice_turn["should_exit"]:
                SESSION_MODES[session_id] = "text"
                maybe_speak_response("Voice mode disabled.", "neutral", req.speak_response)
                return ChatResponse(
                    text="Voice mode disabled.", emotion="neutral", mode="text", msg_history=msg_history
                )

            SESSION_MODES[session_id] = "voice"
            maybe_speak_response(voice_turn["text"], voice_turn["emotion"], req.speak_response)
            return ChatResponse(
                text=voice_turn["text"], emotion=voice_turn["emotion"],
                mode="voice", msg_history=msg_history
            )

        # Generate Turn
        clean_text, emotion = generate_response_turn(
            user_input=req.user_input,
            msg_history=msg_history,
            sys_prompt=req.sys_prompt or get_system_prompt(),
            online=online,
            camera=camera,
            memory_system=memory_system,
            firebase_mind=firebase_mind,
            vision_frame=req.vision_frame
        )

        maybe_speak_response(clean_text, emotion, req.speak_response)
        return ChatResponse(
            text=clean_text, emotion=emotion, mode="text", msg_history=msg_history
        )
    except Exception as e:
        sc.log_sys(f"API Endpoint Error: {e}", "error")
        raise HTTPException(status_code=500, detail=str(e))

# --- RESEARCH ENDPOINT ---
class ResearchRequest(BaseModel):
    query: str

@app.post("/api/research")
async def run_research(req: ResearchRequest):
    """Multi-agent deep research pipeline. Called by Discord bot senik_brain.js."""
    if not req.query:
        raise HTTPException(status_code=400, detail="query cannot be empty")
    if not researcher_instance:
        raise HTTPException(status_code=503, detail="SenikResearcher not available")
    try:
        sc.log_sys(f"[Research API] Starting: {req.query}", "info")
        report = researcher_instance.research(req.query)
        sc.log_sys(f"[Research API] Done. {len(report)} chars.", "success")
        return {"report": report, "query": req.query}
    except Exception as e:
        sc.log_sys(f"[Research API] Error: {e}", "error")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
