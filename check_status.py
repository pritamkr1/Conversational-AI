"""Quick diagnostic script - checks if all services are ready."""
import requests
import sys

print("=" * 60)
print("RESONANCE APP — SERVICE STATUS CHECK")
print("=" * 60)

# Check 1: Flask server
print("\n[1/3] Flask Server")
try:
    r = requests.get('http://localhost:5000/api/health', timeout=2)
    if r.status_code == 200:
        data = r.json()
        print(f"  ✓ Running at http://localhost:5000")
        print(f"    Device: {data.get('device')}")
        print(f"    STT: {data.get('stt')}")
        print(f"    LLM: {data.get('llm_mode')} ({data.get('llm_model')})")
        print(f"    TTS: {data.get('tts')}")
    else:
        print(f"  ✗ Responded with {r.status_code}")
except requests.exceptions.ConnectionError:
    print(f"  ✗ Not running. Start with: python server.py")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Check 2: Ollama
print("\n[2/3] Ollama LLM Service")
try:
    r = requests.get('http://localhost:11434/api/tags', timeout=2)
    if r.status_code == 200:
        models = r.json().get('models', [])
        print(f"  ✓ Running at http://localhost:11434")
        if models:
            for m in models[:3]:
                print(f"    - {m.get('name', 'unknown')}")
            if len(models) > 3:
                print(f"    ... and {len(models)-3} more")
        else:
            print(f"  ⚠ No models found. Run: ollama pull llama3.2:3b")
    else:
        print(f"  ✗ Responded with {r.status_code}")
except requests.exceptions.ConnectionError:
    print(f"  ✗ Not running. Start Ollama desktop app or run: ollama serve")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Check 3: Browser access
print("\n[3/3] Browser Access")
print(f"  → Open: http://localhost:5000")
print(f"  → NOT: http://0.0.0.0:5000 (mediaDevices requires localhost)")

print("\n" + "=" * 60)
print("If both services show ✓, the app should work.")
print("=" * 60)
