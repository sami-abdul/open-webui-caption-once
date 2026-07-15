#!/usr/bin/env python3
"""
Verify the mid-chat model-switch fix: an image in history must NOT 500 the text-only instruct model.
Runs INSIDE the open-webui container.

Test 1 (cached image):   seed a caption, send the image to the INSTRUCT model -> expect 200 AND the
                         answer drawn from the caption (mentions the meds), proving the image was
                         swapped for its caption text (not sent raw).
Test 2 (uncached image): send an un-captioned image to the INSTRUCT model -> expect 200 (placeholder),
                         NOT the 500 'image input is not supported / mmproj'.
"""
import json, time, base64, hashlib, sqlite3, urllib.request

OWUI = "http://localhost:8080"
INSTRUCT = "huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M"
IMG = "/tmp/sample.png"   # any test image; the seeded caption below is a synthetic fixture

def jwt_token():
    secret = open("/app/backend/.webui_secret_key").read().strip()
    import jwt
    c = sqlite3.connect("/app/backend/data/webui.db")
    admin = c.execute("SELECT id FROM user WHERE role='admin' ORDER BY created_at LIMIT 1").fetchone()[0]
    t = jwt.encode({"id": admin}, secret, algorithm="HS256")
    return t.decode() if isinstance(t, bytes) else t

def chat(tok, content):
    body = json.dumps({"model": INSTRUCT, "messages": [{"role": "user", "content": content}],
                       "stream": False}).encode()
    req = urllib.request.Request(OWUI + "/api/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode())
        return 200, d["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]

tok = jwt_token()
raw = open(IMG, "rb").read()
h = hashlib.sha256(raw).hexdigest()
data_url = "data:image/png;base64," + base64.b64encode(raw).decode()
con = sqlite3.connect("/app/backend/data/webui.db")

# ---- Test 1: cached caption (synthetic fixture) ----
con.execute("INSERT OR REPLACE INTO caption_cache(hash,caption,created_at) VALUES (?,?,?)",
    (h, "TYPE: receipt\nTEXT: Coffee $4.50, Sandwich $8.00, Tax $1.00, Total $13.50.",
     int(time.time())))
con.commit()
code, ans = chat(tok, [{"type": "text", "text": "What does this receipt say?"},
                       {"type": "image_url", "image_url": {"url": data_url}}])
hit = code == 200 and ("coffee" in ans.lower() or "13.50" in ans.lower() or "total" in ans.lower())
print(f"TEST 1 (cached image -> instruct): HTTP {code} | from-caption={hit}")
print(f"  answer: {ans[:160]!r}")

# ---- Test 2: uncached image (remove the row) ----
con.execute("DELETE FROM caption_cache WHERE hash=?", (h,)); con.commit()
code2, ans2 = chat(tok, [{"type": "text", "text": "What is in this image?"},
                         {"type": "image_url", "image_url": {"url": data_url}}])
ok2 = code2 == 200
print(f"TEST 2 (uncached image -> instruct): HTTP {code2} | no-500={ok2}")
print(f"  answer: {ans2[:160]!r}")
# restore the cache row so the sample image stays captioned
con.execute("INSERT OR REPLACE INTO caption_cache(hash,caption,created_at) VALUES (?,?,?)",
    (h, "TYPE: receipt\nTEXT: Coffee $4.50, Sandwich $8.00, Tax $1.00, Total $13.50.",
     int(time.time())))
con.commit()

verdict = "PASS" if (hit and ok2) else "FAIL"
print(f"\nRESULT: {verdict}  (no 500, image -> caption/placeholder on the text model)")
