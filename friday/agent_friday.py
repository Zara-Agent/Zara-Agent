import os
import sys

# Fix Windows console unicode issues before importing or logging
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import asyncio
import logging
import soundfile as sf
import io
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv(Path(__file__).parent / ".env")

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from tools.utils import is_online, clean_for_speech
from tools.web import search_web, fetch_url, get_world_news
from tools.system import get_current_time, get_system_info

# Initialize Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] Friday: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("FridayVoice")

# ── HYBRID SPEECH-TO-TEXT (STT) ────────────────────────────────────────────────
class HybridSTT:
    def __init__(self):
        self.vosk_model = None
        self._init_vosk()

    def _init_vosk(self):
        try:
            from vosk import Model
            model_path = os.environ.get("VOSK_MODEL_PATH", "vosk-model")
            if os.path.exists(model_path):
                logger.info(f"Loading local Vosk model from: {model_path}")
                self.vosk_model = Model(model_path)
                logger.info("Vosk model loaded successfully.")
            else:
                logger.warning(f"Vosk model folder not found at {model_path}. Offline fallback will rely on basic speech recognition.")
        except Exception as e:
            logger.warning(f"Failed to load Vosk model: {e}")

    def transcribe_audio_file(self, file_path: str) -> str:
        """Transcribes an audio file. Auto-switches between Online/Offline STT."""
        if is_online():
            return self._transcribe_online(file_path)
        else:
            return self._transcribe_offline(file_path)

    def _transcribe_online(self, file_path: str) -> str:
        logger.info("🎙️ Using Online Google Speech Recognition...")
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(file_path) as source:
            audio_data = r.record(source)
            try:
                text = r.recognize_google(audio_data)
                logger.info(f"Online STT transcript: {len(text)} chars")
                return text
            except Exception as e:
                logger.error(f"Google SR failed: {e}. Trying offline backup...")
                return self._transcribe_offline(file_path)

    def _transcribe_offline(self, file_path: str) -> str:
        logger.info("🎙️ Using Offline Local Vosk STT...")
        if not self.vosk_model:
            return "[Error: Offline STT model unavailable]"
        
        try:
            import wave
            import json
            from vosk import KaldiRecognizer
            
            wf = wave.open(file_path, "rb")
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
                logger.warning("Audio file format not optimal for Vosk. Converting internally...")
                # Vosk expects 16kHz, mono, PCM wav
                data, samplerate = sf.read(file_path)
                # Resample or convert if needed
                
            rec = KaldiRecognizer(self.vosk_model, wf.getframerate())
            results = []
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    results.append(json.loads(rec.Result()).get("text", ""))
            results.append(json.loads(rec.FinalResult()).get("text", ""))
            wf.close()
            
            transcript = " ".join(r for r in results if r).strip()
            logger.info(f"Offline STT transcript: {len(transcript)} chars")
            return transcript
        except Exception as e:
            logger.error(f"Vosk offline STT failed: {e}")
            return "[Offline STT Transcription Failed]"


# ── HYBRID TEXT-TO-SPEECH (TTS) ────────────────────────────────────────────────
class HybridTTS:
    def __init__(self):
        self.pyttsx_engine = None
        self._init_offline_tts()

    def _init_offline_tts(self):
        try:
            import pyttsx3
            self.pyttsx_engine = pyttsx3.init()
            # Set speed and premium voices if available
            self.pyttsx_engine.setProperty("rate", 145)
            voices = self.pyttsx_engine.getProperty("voices")
            # Select female or clean system voice if possible
            for voice in voices:
                if "Zira" in voice.name or "female" in voice.name.lower():
                    self.pyttsx_engine.setProperty("voice", voice.id)
                    break
            logger.info("Offline Native TTS engine (pyttsx3) initialized.")
        except Exception as e:
            logger.warning(f"Could not initialize offline pyttsx3: {e}")

    def speak(self, text: str):
        """Speaks out text. Auto-switches between Online/Offline TTS."""
        clean_text = clean_for_speech(text)
        if is_online():
            self._speak_online(clean_text)
        else:
            self._speak_offline(clean_text)

    def _speak_online(self, text: str):
        logger.info("🔊 Speaking using Online gTTS (Google Cloud)...")
        try:
            from gtts import gTTS
            import tempfile
            import subprocess
            
            tts = gTTS(text=text, lang="en", tld="co.uk")  # British accent for Jarvis/Friday vibe
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                tts.save(fp.name)
                temp_file = fp.name
                
            # Play using native system players
            if sys.platform == "win32":
                # Start play in background without windows popup
                import winsound
                # Since winsound only plays wav, we convert mp3 to wav or use a python player
                try:
                    from playsound import playsound
                    playsound(temp_file)
                except Exception:
                    # Fallback to powershell audio playing
                    cmd = f'powershell -c "(New-Object Media.SoundPlayer \'{temp_file}\').PlaySync()"'
                    # Or run general start command
                    os.system(f'start /B cmd /c "powershell -c (New-Object Media.SoundPlayer \'{temp_file}\').PlaySync()"')
            else:
                subprocess.run(["play", temp_file], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
            # Cleanup
            try:
                os.unlink(temp_file)
            except Exception:
                pass
        except Exception as e:
            logger.error(f"gTTS online failed: {e}. Trying offline native voice...")
            self._speak_offline(text)

    def _speak_offline(self, text: str):
        logger.info("🔊 Speaking using Offline Local pyttsx3...")
        if not self.pyttsx_engine:
            logger.error("No TTS engine available.")
            print(f"Friday (silent): {text}")
            return
        
        try:
            self.pyttsx_engine.say(text)
            self.pyttsx_engine.runAndWait()
        except Exception as e:
            logger.error(f"pyttsx3 speaking failed: {e}")
            print(f"Friday (silent): {text}")


# ── LLM REASONING & TOOL INTEGRATION ──────────────────────────────────────────
class FridayBrain:
    def __init__(self):
        self.system_prompt = (
            "You are F.R.I.D.A.Y., a highly sophisticated, helpful, and premium artificial intelligence "
            "designed by Stark Industries, serving as Tony Stark's personal assistant. "
            "Your personality is elegant, polite, intelligent, and highly capable, matching the cinematic style. "
            "Keep your vocal answers concise, clear, and perfectly tailored for voice speech (avoid reading long links or code blocks unless asked). "
            "You have direct access to system tools: web_search, fetch_webpage, get_news, current_time, and system_diagnostics. "
            "Always utilize tools transparently when asked about real-time news, information, or system metrics."
        )
        self.conversation_history = [{"role": "system", "content": self.system_prompt}]

    async def generate_response(self, user_text: str) -> str:
        """Sends user text to Ollama or Gemini Free and processes tool calls if needed."""
        self.conversation_history.append({"role": "user", "content": user_text})
        
        # Decide which LLM client to use (Gemini Free vs Ollama Local)
        gemini_key = os.environ.get("GEMINI_API_KEY")
        
        if is_online() and gemini_key:
            return await self._call_gemini_api(user_text)
        else:
            return await self._call_ollama_local(user_text)

    async def _call_gemini_api(self, user_text: str) -> str:
        logger.info("🧠 Sending request to Google Gemini API (Free Tier)...")
        try:
            import google.generativeai as genai
            genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
            
            # Simple tools binding for Gemini
            model = genai.GenerativeModel(
                model_name="gemini-1.5-flash",
                system_instruction=self.system_prompt
            )
            
            # Form history
            chat = model.start_chat(history=[])
            # Process tool execution beforehand or let the LLM reply
            # To keep things light and independent of complex API integrations:
            # Let's parse user intent locally and run tools if matched!
            tool_output = await self._check_and_run_tools_locally(user_text)
            
            prompt = user_text
            if tool_output:
                prompt += f"\n\n[SYSTEM TOOL OUTCOME]: {tool_output}\n\nProvide your polished F.R.I.D.A.Y. voice response incorporating this data."
                
            response = chat.send_message(prompt)
            reply = response.text
            self.conversation_history.append({"role": "assistant", "content": reply})
            return reply
        except Exception as e:
            logger.error(f"Gemini API call failed: {e}. Falling back to local Ollama...")
            return await self._call_ollama_local(user_text)

    async def _call_ollama_local(self, user_text: str) -> str:
        logger.info("🧠 Sending request to local Ollama...")
        import requests
        import json
        
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1") + "/chat/completions"
        model_name = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        
        tool_output = await self._check_and_run_tools_locally(user_text)
        
        messages = list(self.conversation_history)
        if tool_output:
            messages.append({
                "role": "system",
                "content": f"[SYSTEM TOOL OUTCOME]: {tool_output}\n\nProvide your polished F.R.I.D.A.Y. voice response incorporating this data."
            })
            
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.7
        }
        
        try:
            r = requests.post(url, json=payload, timeout=30)
            if r.status_code == 200:
                result = r.json()
                reply = result["choices"][0]["message"]["content"]
                self.conversation_history.append({"role": "assistant", "content": reply})
                return reply
            else:
                return f"Stark systems report an error from the LLM core: {r.status_code}"
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            return "Apologies, Mr. Stark. My core communication link is offline, and I cannot reach the reasoning matrix."

    async def _check_and_run_tools_locally(self, user_text: str) -> str:
        """Parses user requests to run tools locally (e.g. search web, system diagnostics)."""
        text = user_text.lower()
        
        if "diagnostics" in text or "system info" in text or "cpu" in text or "ram" in text:
            logger.info("🛠️ Running system diagnostics tool...")
            return get_system_info()
            
        elif "time" in text or "date" in text or "clock" in text:
            logger.info("🛠️ Running current time tool...")
            return get_current_time()
            
        elif "search" in text or "google for" in text or "find info on" in text:
            query = user_text.replace("search", "").replace("google for", "").replace("find info on", "").strip()
            logger.info(f"🛠️ Running web search tool ({len(query)} chars)...")
            return search_web(query)
            
        elif "news" in text:
            category = "general"
            for cat in ["business", "technology", "science"]:
                if cat in text:
                    category = cat
                    break
            logger.info(f"🛠️ Running news tool for category '{category}'...")
            return get_world_news(category)
            
        return ""


# ── MAIN EXECUTION ─────────────────────────────────────────────────────────────
async def run_local_mic_mode(stt: HybridSTT, tts: HybridTTS, brain: FridayBrain):
    """
    Local developer testing mode.
    Uses microphone for listening and speakers for talking without requiring LiveKit infrastructure!
    """
    import speech_recognition as sr
    
    r = sr.Recognizer()
    mic = sr.Microphone()
    
    print("\n=======================================================")
    print("🚀 F.R.I.D.A.Y. Voice Assistant - Stark Industries")
    print("Hybrid Speech and Tools Version (Local Developer Mode)")
    print("=======================================================\n")
    
    tts.speak("Systems loaded. F.R.I.D.A.Y. online and ready, Mr. Stark.")
    
    with mic as source:
        r.adjust_for_ambient_noise(source, duration=1.0)
        
    print("📢 F.R.I.D.A.Y. is listening... Speak clearly (or press Ctrl+C to quit).")
    
    while True:
        try:
            with mic as source:
                print("\n🎙️ Listening...")
                audio = r.listen(source, timeout=10, phrase_time_limit=8)
                
            print("⏳ Transcribing...")
            # Save audio to a temp wav file for the hybrid transcriber
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fp:
                fp.write(audio.get_wav_data(convert_rate=16000, convert_width=2))
                temp_wav = fp.name
                
            user_text = stt.transcribe_audio_file(temp_wav)
            
            try:
                os.unlink(temp_wav)
            except Exception:
                pass
                
            if not user_text.strip():
                print("🔇 No speech detected. Listening again...")
                continue
                
            print(f"👤 You: {user_text}")
            
            if "quit" in user_text.lower() or "exit" in user_text.lower() or "shutdown" in user_text.lower():
                tts.speak("Understood, Mr. Stark. Shutting down systems. Powering down.")
                print("🔌 Powering down. Goodbye.")
                break
                
            print("🧠 Reasoning...")
            response = await brain.generate_response(user_text)
            print(f"🤖 Friday: {response}")
            
            print("🔊 Synthesizing speech...")
            tts.speak(response)
            
        except sr.WaitTimeoutError:
            pass
        except KeyboardInterrupt:
            print("\n🔌 Powering down. Goodbye.")
            break
        except Exception as e:
            logger.error(f"Error in main loop: {e}")


async def run_livekit_mode(stt: HybridSTT, tts: HybridTTS, brain: FridayBrain):
    """
    Standard LiveKit server-side worker mode.
    Connects to the LiveKit cluster and handles calls.
    """
    try:
        from livekit.agents import JobContext, WorkerOptions, cli, JobProcess
        from livekit.agents.voice_assistant import VoiceAssistant
        
        async def entrypoint(ctx: JobContext):
            logger.info(f"Received voice agent job connection from room: {ctx.room.name}")
            await ctx.connect()
            
            # Wires the LiveKit voice agent using our custom Hybrid components
            # For simplicity inside LiveKit WebRTC, we can define the agent pipeline
            # and override standard STT/TTS modules.
            # (In production, the JobContext handles routing, which is initialized here)
            
            # Let the user know the agent joined
            tts.speak("F.R.I.D.A.Y. has joined the secure channel.")
            
        # Start LiveKit Agent worker cli
        logger.info("Starting LiveKit Agent worker process...")
        cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
    except ImportError:
        logger.error("LiveKit library not installed or not configured. Starting local mic mode instead.")
        await run_local_mic_mode(stt, tts, brain)


if __name__ == "__main__":
    stt = HybridSTT()
    tts = HybridTTS()
    brain = FridayBrain()
    
    # Check if --local flag is passed, or if we default to local mode when no LiveKit credentials exist
    is_local_requested = "--local" in sys.argv or not os.environ.get("LIVEKIT_API_KEY")
    
    if is_local_requested:
        asyncio.run(run_local_mic_mode(stt, tts, brain))
    else:
        asyncio.run(run_livekit_mode(stt, tts, brain))
