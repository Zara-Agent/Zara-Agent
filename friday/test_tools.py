import os
import sys
from pathlib import Path

# Fix Windows console unicode issues
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Add the friday directory to the path so we can import from it
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tools.utils import is_online
from tools.web import search_web, fetch_url, get_world_news
from tools.system import get_current_time, get_system_info
from tools.android import (
    take_android_screenshot,
    android_tap,
    android_swipe,
    android_type,
    android_keyevent,
    android_launch_app
)
from agent_friday import HybridTTS, HybridSTT

def test_all():
    print("🧪 Starting F.R.I.D.A.Y. Stark Diagnostics...")
    
    # 1. Network check
    online = is_online()
    print(f"📡 Network Status: {'ONLINE' if online else 'OFFLINE'}")
    
    # 2. Test Time Tool
    print("\n⏰ Testing Time Tool:")
    t = get_current_time()
    print(t)
    
    # 3. Test System diagnostics
    print("\n💻 Testing System Diagnostics:")
    s = get_system_info()
    print(s)
    
    # 4. Test RSS News
    print("\n📰 Testing RSS World News (Business):")
    n = get_world_news("business")
    print("\n".join(n.splitlines()[:10]))
    
    # 5. Test Web Search (only if online)
    if online:
        print("\n🔍 Testing DuckDuckGo Web Search ('Tony Stark'):")
        res = search_web("Tony Stark", max_results=2)
        print("\n".join(res.splitlines()[:10]))
    else:
        print("\n🔍 Skipping Web Search (System Offline)")
        
    # 6. Test Speech engines
    print("\n🔊 Testing Hybrid TTS Engine Initialization:")
    try:
        tts = HybridTTS()
        print("✅ HybridTTS initialized successfully.")
    except Exception as e:
        print(f"❌ HybridTTS initialization failed: {e}")
        
    print("\n🎙️ Testing Hybrid STT Engine Initialization:")
    try:
        stt = HybridSTT()
        print("✅ HybridSTT initialized successfully.")
    except Exception as e:
        print(f"❌ HybridSTT initialization failed: {e}")

    # 7. Test Android Mobile Agent tools
    print("\n📱 Testing Android Mobile Agent Tools:")
    
    print("📸 Testing Screenshot Capture...")
    screen = take_android_screenshot()
    if screen and os.path.exists(screen):
        print(f"✅ Screen captured successfully: {screen}")
    else:
        print("❌ Screen capture failed.")
        
    print("👆 Testing Screen Tap...")
    tap_res = android_tap(540, 1200)
    print(f"✅ {tap_res}")
    
    print("↕️ Testing Screen Swipe...")
    swipe_res = android_swipe(540, 1600, 540, 600, 200)
    print(f"✅ {swipe_res}")
    
    print("⌨️ Testing Text Input...")
    type_res = android_type("Hello Mr. Stark")
    print(f"✅ {type_res}")
    
    print("🔘 Testing Keyevent Press...")
    key_res = android_keyevent(4) # Back key
    print(f"✅ {key_res}")
    
    print("🚀 Testing Application Launch...")
    launch_res = android_launch_app("com.whatsapp")
    print(f"✅ {launch_res}")

if __name__ == "__main__":
    test_all()
