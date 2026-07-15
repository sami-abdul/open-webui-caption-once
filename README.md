# Caption-Once — an Open WebUI image-token optimizer

A custom [Open WebUI](https://github.com/open-webui/open-webui) **Filter Function** that captions an
uploaded image **once**, then on later turns sends that text caption to the model *instead of*
re-sending the raw image. You still see the original image in the UI — the model just stops
re-paying the vision-token cost on every follow-up.

> **Why:** Open WebUI (like most chat frontends) re-sends every uploaded image as full base64 on
> **every** subsequent turn — roughly **~6K vision tokens per image, per turn**. In a single-image
> chat you discuss over several turns (a lab report, a receipt, a screenshot, a diagram), that
> recurring cost fills the context window and, on a VRAM-constrained GPU, forces layers to spill to
> CPU and slows every reply. Caption-once pays the vision cost **once** and then talks about the
> image as text.

**Measured** (RTX 3060 6GB, Qwen3-VL 4B at 16K context):

| | Before | After |
|---|---|---|
| Per-turn prompt size after the image is stripped | **1292 tokens** | **521 tokens** |
| Multi-turn image chat (CPU-offload wedge, see below) | 12–15 min hang | **~5 s** |
| VL model GPU placement | 71% GPU / 29% CPU | **100% GPU** (3.3 GB peak) |

---

## How it works

Two hooks on the Open WebUI filter pipeline:

- **`inlet`** (before the model sees the payload):
  - Computes each image's age in **user turns**.
  - Keeps only the **most-recent** image full-fidelity, and only for `keep_live_turns` (default **2**)
    turns after upload. Every older image is replaced with a `text` part containing its cached caption:
    `[Image previously shown — transcript/description: …]`.
  - Stashes any not-yet-captioned image (by content hash) for the outlet to caption after the reply.
- **`outlet`** (after the reply is streamed to the user):
  - Captions each stashed image by calling the vision model in a background thread — **zero added
    latency** on your turn — and stores the caption.

**Cache:** captions are keyed by the **SHA-256 of the decoded image bytes** (stable across turns) and
stored in a `caption_cache` table inside `webui.db`, so they **survive container restarts** and are
never recomputed for the same image.

**Model-aware:** the filter is installed **global** but knows which model the turn is on. On the vision
model it keeps images live; on a **text-only** model it strips *every* image to its caption (or a short
placeholder if not yet captioned) — so switching mid-chat to a faster text model with an image still in
history doesn't 500 with `image input is not supported … provide the mmproj`.

---

## The optimizations baked in

These were all found and fixed against a live deployment on a 6 GB GPU. Even if your hardware is
roomier, the reasoning is documented so you can tune the valves:

1. **Caption-once + keep-live window** — the core saving (1292 → 521 tokens per turn). Only the
   most-recent image is ever sent full-fidelity, and only for 2 turns.
2. **Content-hash persistent cache** — an image is captioned exactly once, ever; re-uploading the same
   bytes hits the cache. Survives restarts (`webui.db`).
3. **Background captioning in the outlet** — the vision call runs *after* your reply via
   `run_in_executor`, so it never blocks the event loop or adds latency to your turn.
4. **`num_gpu=99` full-GPU pin** (`setup_caption.py`) — on a 6 GB card, Ollama's automatic layer split
   conservatively offloads ~29% of the vision model to CPU at 16K context. Turn 1 (small context) fits
   on GPU and is fast; turn 2 (image re-sent + history) hammers the CPU-resident layers and
   `llama-server` grinds a single turn for **12–15 minutes**. Forcing all layers onto the GPU loads the
   model 100% on GPU (3.3 GB of 6 GB — measured, no OOM) and fixes it. Pinned on **both** the model
   preset *and* the caption call so they share one runner (no reload thrash).
5. **`num_predict` cap + concise system prompt** — some abliterated vision models "think" on every turn
   and can run away toward the context limit (~6 min). A 2048-token output cap hard-stops a runaway at
   ~30 s while leaving normal turns untouched.
6. **`TYPE:` assistant prefill** — a workaround for vision models that ignore `think=false` and burn
   their whole budget "thinking" (returning empty content). Prefilling the assistant turn with `TYPE:`
   makes the model continue the structured caption directly.

---

## Reference deployment

This was developed and measured on a single **NVIDIA RTX 3060 (6 GB)**, with **Ollama** running
natively and **Open WebUI** in Docker. Only one model is held in VRAM at a time
(`OLLAMA_MAX_LOADED_MODELS=1`), with Flash Attention + a `q4_0` KV cache so a large context fits the
6 GB card. The valve defaults target this stack:

| Role | Model | Notes |
|---|---|---|
| **Vision (what this filter captions with)** | [`huihui_ai/qwen3-vl-abliterated:4b`](https://ollama.com/huihui_ai/qwen3-vl-abliterated) | Qwen3-VL 4B. ~77 tok/s at 16K context, 100% on GPU (~3.3 GB peak) with the `num_gpu=99` pin. |
| **Text (daily driver)** | `huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M` | Qwen3 4B instruct. ~89 tok/s at 32K context, 100% on GPU. No vision tower → faster; the filter strips images to captions when a chat is on this model. |
| **Writing (optional)** | `gemma3:4b-it-qat` | Gemma 3 4B, kept only for prose. Text-only, so the filter strips images on it too. |

All three are 4B, Q4-class models chosen to fit the 6 GB budget. Swap in any image-capable model via the
`vl_model_name` valve — the technique is model-agnostic; only the `num_gpu` / context defaults are tuned
for this specific 6 GB card.

## Requirements

- **Open WebUI** ≥ 0.5.0 (developed against 0.9.6), running in Docker (container name `open-webui` in
  the examples below).
- **Ollama** (or any OpenAI-compatible `/api/chat` endpoint) serving a **vision** model. Defaults target
  a Qwen3-VL build, but any image-capable model works — set the `vl_model_name` valve.
- A GPU is recommended but not required; the `num_gpu` pin is only relevant for VRAM-constrained cards.

## Install

1. **Paste the filter.** Open WebUI → **Admin Panel → Functions → +** → paste
   [`caption_once.py`](caption_once.py) → set the function ID to `caption_once` → Save.

2. **Configure + pin (optional but recommended on a small GPU):**
   ```bash
   docker cp caption_once.py  open-webui:/tmp/caption_once.py
   docker cp setup_caption.py open-webui:/tmp/setup_caption.py
   docker exec open-webui python /tmp/setup_caption.py   # active+global; pins num_gpu=99 on the VL preset
   docker restart open-webui                             # reload the module
   ```
   `setup_caption.py` sets the function **active + global**, points the caption call at your vision
   model, and pins `num_gpu=99` / `num_predict=2048` on the vision preset. Edit the model IDs at the top
   of the script to match your setup.

3. **Verify end-to-end** (drop any test image in as `/tmp/sample.png` first):
   ```bash
   docker cp sample.png            open-webui:/tmp/sample.png
   docker cp verify_caption_gpu.py open-webui:/tmp/verify_caption_gpu.py
   docker exec open-webui python /tmp/verify_caption_gpu.py    # expect RESULT: PASS, both turns fast, 100% GPU

   docker cp verify_modelswitch.py open-webui:/tmp/verify_modelswitch.py
   docker exec open-webui python /tmp/verify_modelswitch.py    # expect RESULT: PASS (no 500 on the text model)
   ```

> **Windows / Git Bash note:** run the `docker exec` lines in PowerShell, or prefix them with
> `MSYS_NO_PATHCONV=1` so `/tmp/...` isn't rewritten to a Windows path.

## Configuration (valves)

Set these in Admin Panel → Functions → *(caption_once)* → **Valves**:

| Valve | Default | What it does |
|---|---|---|
| `enabled` | `true` | Master on/off. |
| `vl_model_name` | `huihui_ai/qwen3-vl-abliterated:4b` | The vision model used to caption images. |
| `vl_api_url` | `http://host.docker.internal:11434/api/chat` | Ollama `/api/chat` endpoint for the caption call. |
| `keep_live_turns` | `2` | The most-recent image stays full-fidelity for this many turns after upload. |
| `caption_num_ctx` | `16384` | `num_ctx` for the caption call — **match your vision preset** so Ollama reuses the runner. |
| `caption_num_gpu` | `99` | `num_gpu` for the caption call — **match your preset** (99 = all layers on GPU). |
| `caption_temperature` | `0.2` | Low → faithful transcription. |
| `max_caption_chars` | `6000` | Hard cap on a stored caption. |
| `max_caption_tokens` | `1500` | `num_predict` cap for the caption call. |
| `request_timeout` | `240` | Seconds to wait for a caption call. |
| `db_path` | `/app/backend/data/webui.db` | Path to the Open WebUI database. |
| `caption_system_prompt` | *(built-in)* | The verbatim-transcription capture prompt. |
| `show_status` | `true` | Emit a small status when older images are swapped for captions. |

## Files

| File | Purpose |
|---|---|
| [`caption_once.py`](caption_once.py) | The filter function — the whole feature. |
| [`setup_caption.py`](setup_caption.py) | Idempotent installer: sets active+global, pins the vision preset to full-GPU. |
| [`verify_caption_gpu.py`](verify_caption_gpu.py) | End-to-end check: a 2-turn image chat stays fast and 100% on GPU. |
| [`verify_modelswitch.py`](verify_modelswitch.py) | Checks that switching to a text-only model with an image in history doesn't 500. |

## Notes & caveats

- **Caption fidelity:** captioning is done by a small (4B) vision model. It transcribes values, tables,
  and charts well, but can occasionally mis-read a detail. The original image always stays in the UI —
  verify anything critical against it. The most-recent image is also full-fidelity for the first
  `keep_live_turns` turns.
- **Cache scope:** the persistent cache lives in `webui.db`; an in-memory layer speeds repeat lookups.
  The in-memory layer is rebuilt from the DB but a caption is only lost if you both delete the DB row
  *and* restart the container before it's re-captioned.
- **Endpoint compatibility:** the caption call uses Ollama's `/api/chat` shape (`images: [b64]`, `think`,
  `options`). Point it at a compatible endpoint or adapt `_caption_image` for a different API.

## License

MIT — see [LICENSE](LICENSE).
