#!/usr/bin/env python3
"""
Install/refresh the caption-once Filter + pin the VL preset to FULL-GPU. Idempotent.

The fix this encodes (2026-06-16): on 6GB VRAM, Ollama's automatic layer split offloads ~29% of the
VL model to CPU at 16K, so multi-turn image chats crawl and wedge llama-server. Measured: forcing all
layers onto the GPU (num_gpu=99) loads the VL model 100% on GPU at 16K with ~3.3GB peak (2.8GB spare)
and ~77 tok/s. So we set num_gpu=99 on BOTH:
  - the VL model preset (the user's chat turns), and
  - the caption call (so it reuses the SAME 100%-GPU runner instead of reloading -> no thrash).

RUN (from the host):
  docker cp caption_once.py  open-webui:/tmp/caption_once.py     # refresh function code
  docker cp setup_caption.py open-webui:/tmp/setup_caption.py
  docker exec open-webui python /tmp/setup_caption.py
  docker restart open-webui                                      # reload the module
"""
import os, sys, json, sqlite3, ast

DB = "/app/backend/data/webui.db"
FUNC_ID = "caption_once"
VL_MODEL_ID = "huihui_ai/qwen3-vl-abliterated:4b"  # the "Qwen3-VL 4B (images, 16K)" preset
NUM_GPU = 99       # all layers on GPU (model fits 100% in 6GB at 16K -> no CPU offload, no wedge)
NUM_CTX = 16384
# The abliterated VL ignores think=false AND /no_think -> it "thinks" on every turn and, with no cap,
# occasionally runs away to the 16K limit (~6 min). It self-terminates ~900 tokens normally, so cap
# num_predict at 2048: normal turns untouched, a runaway hard-stops ~30s. Concise system prompt keeps
# answers direct; temperature/repeat_penalty (same as the instruct presets) reduce loop/runaway risk.
# These are SAMPLING params (not num_ctx/num_gpu) so they don't change the runner -> no reload thrash.
VL_PARAMS = {
    "num_ctx": NUM_CTX,
    "num_gpu": NUM_GPU,
    "num_predict": 2048,
    "temperature": 0.4,
    "repeat_penalty": 1.15,
    "system": "You are a vision assistant. Answer directly and concisely from the image or its "
              "transcript. Do not restate the question, and do not add meta-commentary about your "
              "own answer.",
}

c = sqlite3.connect(DB)

# 0) refresh function CODE from a copied-in file (keeps the num_gpu caption-call patch)
code_path = "/tmp/caption_once.py"
if os.path.exists(code_path):
    src = open(code_path, encoding="utf-8").read()
    ast.parse(src)  # SyntaxError if broken
    if "caption_num_gpu" not in src:
        print("WARN: copied-in caption_once.py is missing the num_gpu caption-call patch.")
    row = c.execute("SELECT id FROM function WHERE id=?", (FUNC_ID,)).fetchone()
    if not row:
        sys.exit(f"ERROR: function '{FUNC_ID}' not installed. Paste caption_once.py via "
                 f"Admin Panel -> Functions first.")
    c.execute("UPDATE function SET content=? WHERE id=?", (src, FUNC_ID))
    print(f"refreshed function code from {code_path} ({src.count(chr(10))+1} lines)")

# 1) function ACTIVE + GLOBAL. Global is now SAFE (and necessary): the inlet is model-aware — on a
#    text-only model it strips every image (→ no 500 'image input is not supported' when you switch
#    models mid-chat) and never fires a VL caption call (→ no model swap). It must run on EVERY model
#    to catch a switch to any text model, so global (not VL-only scoping). The swap is still prevented
#    by adaptive_memory_v3 staying non-global (it never runs on a VL turn).
c.execute("UPDATE function SET is_active=1, is_global=1 WHERE id=?", (FUNC_ID,))

# 2) merge num_gpu/num_ctx valves so the caption call matches the preset runner
fv = c.execute("SELECT valves FROM function WHERE id=?", (FUNC_ID,)).fetchone()
fvalves = json.loads(fv[0]) if fv and fv[0] else {}
fvalves.update({"caption_num_gpu": NUM_GPU, "caption_num_ctx": NUM_CTX})
c.execute("UPDATE function SET valves=? WHERE id=?", (json.dumps(fvalves), FUNC_ID))
print(f"caption valves: caption_num_gpu={NUM_GPU} caption_num_ctx={NUM_CTX}")

# 3) pin the VL PRESET to full-GPU: params.num_gpu=99 (keep num_ctx=16384), ensure filter attached
mrow = c.execute("SELECT params, meta FROM model WHERE id=?", (VL_MODEL_ID,)).fetchone()
if not mrow:
    sys.exit(f"ERROR: VL preset '{VL_MODEL_ID}' not found in the model table.")
params = json.loads(mrow[0]) if mrow[0] else {}
meta = json.loads(mrow[1]) if mrow[1] else {}
params.update(VL_PARAMS)
fids = meta.get("filterIds") or []
if FUNC_ID not in fids:
    fids.append(FUNC_ID)
meta["filterIds"] = fids
c.execute("UPDATE model SET params=?, meta=? WHERE id=?",
          (json.dumps(params), json.dumps(meta), VL_MODEL_ID))
c.commit()
print(f"VL preset '{VL_MODEL_ID}': params={json.dumps(params)} filterIds={fids}")
print("DONE. Now reload the module:  docker restart open-webui")
