import sys
from pathlib import Path
sys.path.append("/data/data/com.termux/files/home")
from utils import VoiceHandler

def main():
    p = Path("/data/data/com.termux/files/home/zara_uploads/IMG_4944_audio.mp3")
    print("Checking path:", p.exists())
    transcript = VoiceHandler.transcribe(p)
    print("--- TRANSCRIPT START ---")
    print(transcript)
    print("--- TRANSCRIPT END ---")

if __name__ == "__main__":
    main()
