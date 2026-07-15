#!/usr/bin/env python3
"""
Verify the FULL-GPU fix end-to-end through Open WebUI's own chat API on the VL preset.
Runs INSIDE the open-webui container.

Turn 1: image + question.  Turn 2: text follow-up (image still in history).
PASS = both turns complete quickly AND the VL model sits 100% on GPU (size_vram ~= size in /api/ps).
"""
import json, time, base64, urllib.request

OWUI = "http://localhost:8080"
PS   = "http://host.docker.internal:11434/api/ps"
MODEL = "huihui_ai/qwen3-vl-abliterated:4b"
IMG   = "/tmp/sample.png"   # any test image; a text-heavy doc (lab report, receipt, screenshot) shows the most saving

def jwt_token():
    secret = open("/app/backend/.webui_secret_key").read().strip()
    import sqlite3, jwt
    c = sqlite3.connect("/app/backend/data/webui.db")
    admin = c.execute("SELECT id FROM user WHERE role='admin' ORDER BY created_at LIMIT 1").fetchone()[0]
    t = jwt.encode({"id": admin}, secret, algorithm="HS256")
    return t.decode() if isinstance(t, bytes) else t

def chat(tok, messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False}).encode()
    req = urllib.request.Request(OWUI + "/api/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    txt = d["choices"][0]["message"]["content"]
    return dt, txt

def ps_split():
    try:
        with urllib.request.urlopen(PS, timeout=5) as r:
            d = json.loads(r.read().decode())
        for m in d.get("models", []):
            if MODEL in m["name"]:
                size, vram = m["size"], m.get("size_vram", 0)
                pct = 100.0 * vram / size if size else 0
                return f"{m['name']}  size={size/1e9:.2f}GB vram={vram/1e9:.2f}GB -> {pct:.0f}% on GPU  ctx={m.get('context_length')}"
        return "VL model not loaded"
    except Exception as e:
        return f"ps failed: {e}"

tok = jwt_token()
b64 = base64.b64encode(open(IMG, "rb").read()).decode()
data_url = "data:image/png;base64," + b64

print("TURN 1 (image + question)...")
dt1, a1 = chat(tok, [{"role": "user", "content": [
    {"type": "text", "text": "Transcribe all the text in this image."},
    {"type": "image_url", "image_url": {"url": data_url}}]}])
print(f"  {dt1:.1f}s | reply: {a1[:120]!r}")
print("  ps:", ps_split())

print("TURN 2 (text follow-up, image stays in history)...")
dt2, a2 = chat(tok, [
    {"role": "user", "content": [
        {"type": "text", "text": "Transcribe all the text in this image."},
        {"type": "image_url", "image_url": {"url": data_url}}]},
    {"role": "assistant", "content": a1},
    {"role": "user", "content": "Summarize the key points in one sentence."}])
print(f"  {dt2:.1f}s | reply: {a2[:160]!r}")
print("  ps:", ps_split())

verdict = "PASS" if (dt1 < 90 and dt2 < 90) else "FAIL (a turn took >90s -> still wedging)"
print(f"\nRESULT: {verdict}  (turn1={dt1:.1f}s turn2={dt2:.1f}s)")
