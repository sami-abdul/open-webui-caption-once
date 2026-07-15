"""
title: Caption-Once Image Filter
author: sami-abdul
version: 0.1.0
required_open_webui_version: 0.5.0
description: Captions an uploaded image once via the vision model and, on later turns, replaces the
  raw image in the MODEL payload with that text caption — so the model stops re-paying ~6K vision
  tokens per image every turn. You still see the original image in the UI. Per-turn keep-live window;
  captions cached by image hash in webui.db (survive restarts). See README.md.
"""

import base64
import hashlib
import json
import logging
import sqlite3
import time
import urllib.request
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger("openwebui.plugins.caption_once")
logger.setLevel(logging.INFO)


CAPTION_PROMPT = """You are an image-to-text capture engine. Your output will REPLACE this image in the
conversation — from now on the assistant sees only your text, never the picture. Capture
everything that could matter later, exactly, and add nothing that isn't there.

RULES
1. Transcribe ALL visible text VERBATIM — every word, number, unit, symbol, date, label.
   Never summarize, round, translate, reorder, or "fix" it. Keep exact values and spelling
   (e.g. "LDL cholesterol 142 mg/dL (ref <100) [HIGH]"; "Amoxicillin 500 mg, 1 tab 3x/day x7d").
2. Tables -> reproduce as a Markdown table with every row and column intact.
3. Charts/graphs -> give chart type, axis labels + units, each series, and the actual values
   or trend (start->end, min/max).
4. Diagrams/flowcharts -> list every labelled element and how they connect (A -> B).
5. Code / terminal / equations -> transcribe verbatim; preserve formatting; LaTeX for math.
6. Photos with little/no text -> describe ONLY what is visibly there: objects, counts, colours,
   positions, setting, condition. For a person, describe posture and visible build factually,
   without judgement or identity guesses. For food, name each item and estimate portion size.
7. Flag uncertainty — if anything is blurry, cropped, or unreadable, write [unreadable] or
   [unclear: best guess] instead of inventing it. NEVER fabricate a number or word.
8. Record only. Do not interpret, diagnose, advise, score, or answer any question — a later
   step does that.

OUTPUT — respond with ONLY this, no preamble, no thinking aloud:
TYPE: <lab report | prescription | nutrition label | progress photo | exercise form |
       chart | diagram | screenshot | receipt | handwritten note | other>
TEXT: <verbatim transcription + tables; "none" if the image has no text>
VISUAL: <objective description of non-text content; "none" if purely text>
NOTES: <legibility/uncertainty flags; "none" if all clear>

Be exhaustive in TEXT (transcribe all of it). Be thorough but <=200 words in VISUAL."""


def _as_parts(content: Any) -> Optional[list]:
    """Return the content list if it's a multimodal content array, else None (str/None -> None)."""
    return content if isinstance(content, list) else None


def _data_url_to_b64(url: Any) -> Optional[str]:
    """Extract the raw base64 payload from a 'data:...;base64,XXXX' URL."""
    if isinstance(url, str) and url.startswith("data:") and "base64," in url:
        return url.split("base64,", 1)[1]
    return None


def _hash_image(url: Any) -> Optional[str]:
    """SHA-256 of the DECODED image bytes — stable across turns regardless of base64 framing."""
    b64 = _data_url_to_b64(url)
    if not b64:
        return None
    try:
        return hashlib.sha256(base64.b64decode(b64, validate=False)).hexdigest()
    except Exception:
        return None


def _has_image(parts: list) -> bool:
    return any(isinstance(p, dict) and p.get("type") == "image_url" for p in parts)


class Filter:
    class Valves(BaseModel):
        enabled: bool = Field(default=True, description="Master on/off for caption-once.")
        vl_model_name: str = Field(
            default="huihui_ai/qwen3-vl-abliterated:4b",
            description="Vision model used to caption images (must accept images).",
        )
        vl_api_url: str = Field(
            default="http://host.docker.internal:11434/api/chat",
            description="Ollama /api/chat endpoint for the captioning call.",
        )
        keep_live_turns: int = Field(
            default=2,
            description="The most-recent image stays full-fidelity for this many user turns after "
            "upload (upload turn = 1), then is replaced by its caption.",
        )
        caption_num_ctx: int = Field(
            default=16384,
            description="num_ctx for the caption call — match the VL preset so Ollama doesn't reload "
            "the model (avoids swap thrash).",
        )
        caption_num_gpu: int = Field(
            default=99,
            description="num_gpu (layers on GPU) for the caption call — MUST match the VL preset's "
            "num_gpu so the caption reuses the same runner instead of reloading. 99 = all layers on "
            "GPU. On 6GB the VL model fits 100%% on GPU at 16K (~3.3GB peak); Ollama's auto-split "
            "otherwise offloads ~29%% to CPU, which makes multi-turn image chats crawl/wedge.",
        )
        caption_temperature: float = Field(default=0.2, description="Low = faithful transcription.")
        max_caption_chars: int = Field(default=6000, description="Hard cap on a stored caption (chars).")
        max_caption_tokens: int = Field(
            default=1500, description="num_predict cap for the caption call (bounds runaway output)."
        )
        request_timeout: int = Field(default=240, description="Seconds to wait for a caption call.")
        db_path: str = Field(default="/app/backend/data/webui.db", description="webui.db path.")
        caption_system_prompt: str = Field(default=CAPTION_PROMPT, description="Caption instructions.")
        show_status: bool = Field(
            default=True, description="Emit a small status when older images are swapped for captions."
        )

    def __init__(self):
        # Open WebUI injects the admin valves onto self.valves before each inlet/outlet call
        # (utils/filter.py). Seed defaults here; do NOT rebuild from self.config (that was the
        # adaptive-memory valve-clobber bug).
        self.valves = self.Valves()
        self._mem_cache: dict[str, str] = {}
        self._pending: dict[str, str] = {}  # hash -> data-url, stashed by inlet for the outlet
        self._logged_shape = False
        try:
            self._ensure_table()
        except Exception as e:
            logger.warning(f"caption_once: could not ensure cache table at init: {e}")

    # ---- cache -------------------------------------------------------------
    def _ensure_table(self):
        con = sqlite3.connect(self.valves.db_path, timeout=10)
        try:
            con.execute(
                "CREATE TABLE IF NOT EXISTS caption_cache "
                "(hash TEXT PRIMARY KEY, caption TEXT, created_at INTEGER)"
            )
            con.commit()
        finally:
            con.close()

    def _get_caption(self, h: Optional[str]) -> Optional[str]:
        if not h:
            return None
        if h in self._mem_cache:
            return self._mem_cache[h]
        try:
            con = sqlite3.connect(self.valves.db_path, timeout=10)
            try:
                row = con.execute("SELECT caption FROM caption_cache WHERE hash=?", (h,)).fetchone()
            finally:
                con.close()
        except Exception as e:
            logger.warning(f"caption_once: cache read failed: {e}")
            return None
        if row and row[0]:
            self._mem_cache[h] = row[0]
            return row[0]
        return None

    def _put_caption(self, h: str, caption: str):
        caption = caption[: self.valves.max_caption_chars]
        self._mem_cache[h] = caption
        try:
            con = sqlite3.connect(self.valves.db_path, timeout=10)
            try:
                con.execute(
                    "INSERT OR REPLACE INTO caption_cache(hash, caption, created_at) VALUES (?,?,?)",
                    (h, caption, int(time.time())),
                )
                con.commit()
            finally:
                con.close()
        except Exception as e:
            logger.warning(f"caption_once: cache write failed: {e}")

    # ---- captioning (VL call) ---------------------------------------------
    def _caption_image(self, data_url: str) -> Optional[str]:
        b64 = _data_url_to_b64(data_url)
        if not b64:
            return None
        # Prefill the assistant turn with "TYPE:". The abliterated VL model ignores think=false and
        # otherwise burns its entire budget "thinking" (reasoning lands in a separate field) and
        # returns EMPTY content. Seeding the reply makes it continue the caption directly — verified:
        # think=0, ~16s, faithful verbatim transcription.
        payload = {
            "model": self.valves.vl_model_name,
            "messages": [
                {"role": "system", "content": self.valves.caption_system_prompt},
                {"role": "user", "content": "Capture this image per the rules.", "images": [b64]},
                {"role": "assistant", "content": "TYPE:"},
            ],
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": self.valves.caption_num_ctx,
                "num_gpu": self.valves.caption_num_gpu,  # match the VL preset -> reuse its 100%-GPU runner
                "temperature": self.valves.caption_temperature,
                "num_predict": self.valves.max_caption_tokens,
            },
        }
        try:
            req = urllib.request.Request(
                self.valves.vl_api_url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.valves.request_timeout) as r:
                data = json.loads(r.read().decode())
            raw = (data.get("message") or {}).get("content") or ""
            if not raw.strip():
                return None
            return ("TYPE:" + raw).strip()  # reattach the prefilled prefix
        except Exception as e:
            logger.warning(f"caption_once: caption call failed: {e}")
            return None

    # ---- which model is this turn on? -------------------------------------
    def _is_vision_model(self, model: Optional[str]) -> bool:
        """A text-only model (the instruct presets) cannot accept images AT ALL — sending one yields a
        500 'image input is not supported … provide the mmproj'. So on a non-vision turn we strip every
        image. Only the VL model keeps images live. Unknown/empty model → assume vision (never strip a
        real image out from under the VL model)."""
        m = (model or "").strip().lower()
        if not m:
            return True
        vl = (self.valves.vl_model_name or "").strip().lower()
        return (m == vl) or ("vl" in m) or ("vision" in m)

    # ---- OUTLET: caption the images the inlet stashed this turn ------------
    # The /api/chat/completed body does NOT carry the base64 image, so we caption the copies the
    # inlet stashed in self._pending. Runs post-reply (no added latency) via a thread (run_in_executor)
    # so the blocking HTTP call never freezes the event loop.
    async def outlet(self, body: dict, __user__: Optional[dict] = None, **kwargs) -> dict:
        try:
            if not self.valves.enabled or not self._pending:
                return body
            # Only caption on vision turns — never load the VL model from a text-model turn (no swap).
            if not self._is_vision_model(body.get("model")):
                return body
            import asyncio

            loop = asyncio.get_event_loop()
            for h, url in list(self._pending.items()):
                self._pending.pop(h, None)
                if self._get_caption(h):
                    continue
                caption = await loop.run_in_executor(None, self._caption_image, url)
                if caption:
                    self._put_caption(h, caption)
                    logger.info(f"caption_once: cached caption for {h[:12]} ({len(caption)} chars)")
                else:
                    logger.info(f"caption_once: caption failed for {h[:12]} (will retry next turn)")
        except Exception as e:
            logger.warning(f"caption_once outlet error: {e}")
        return body

    # ---- INLET: replace old images with their cached captions -------------
    async def inlet(
        self, body: dict, __user__: Optional[dict] = None, __event_emitter__=None, **kwargs
    ) -> dict:
        try:
            if not self.valves.enabled:
                return body
            messages = body.get("messages", []) or []
            # Is this turn on the VL model, or a text-only (instruct) model? A text model cannot accept
            # ANY image (it has no mmproj) → we strip every one below. Only stash/caption on vision
            # turns, so switching to a text model never fires a VL caption call (→ no model swap).
            is_vision = self._is_vision_model(body.get("model"))
            if is_vision:
                # Stash every uncached image (the inlet always has the base64) so the outlet can
                # caption it after the reply.
                for m in messages:
                    if m.get("role") != "user":
                        continue
                    parts = _as_parts(m.get("content"))
                    if not parts:
                        continue
                    for part in parts:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            url = (part.get("image_url") or {}).get("url", "")
                            if not self._logged_shape:
                                logger.info(f"caption_once: inlet sees image url prefix={str(url)[:48]!r}")
                                self._logged_shape = True
                            h = _hash_image(url)
                            if h and not self._get_caption(h) and h not in self._pending:
                                self._pending[h] = url
            user_idx = [i for i, m in enumerate(messages) if m.get("role") == "user"]
            if not user_idx:
                return body
            n_user = len(user_idx)
            pos_of = {idx: p for p, idx in enumerate(user_idx)}  # message index -> user position

            # most-recent user message that carries an image
            img_positions = [
                pos_of[i]
                for i, m in enumerate(messages)
                if m.get("role") == "user"
                and _as_parts(m.get("content"))
                and _has_image(m["content"])
            ]
            if not img_positions:
                return body
            most_recent = max(img_positions)

            swapped = 0
            for i, m in enumerate(messages):
                if m.get("role") != "user":
                    continue
                parts = _as_parts(m.get("content"))
                if not parts or not _has_image(parts):
                    continue
                p = pos_of[i]
                age = n_user - p  # current user turn = 1
                # Keep an image live only on the VL model (a text model can't render any image).
                live = is_vision and (p == most_recent) and (age <= self.valves.keep_live_turns)
                if live:
                    continue
                new_parts = []
                for part in parts:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        caption = self._get_caption(_hash_image((part.get("image_url") or {}).get("url", "")))
                        if caption:
                            new_parts.append(
                                {
                                    "type": "text",
                                    "text": f"[Image previously shown — transcript/description:\n{caption}]",
                                }
                            )
                            swapped += 1
                        elif not is_vision:
                            # Text-only model + no caption yet → drop to a placeholder so the request
                            # doesn't 500 (mmproj error). The pixels are gone for this turn, but the
                            # original still renders in the UI; re-ask on the VL model for detail.
                            new_parts.append(
                                {
                                    "type": "text",
                                    "text": "[Image omitted — this text-only model can't view images. "
                                    "Switch to the vision model to analyze it.]",
                                }
                            )
                            swapped += 1
                        else:
                            new_parts.append(part)  # VL turn, not cached yet: keep the image
                    else:
                        new_parts.append(part)
                m["content"] = new_parts

            if swapped:
                logger.info(f"caption_once: replaced {swapped} old image(s) with caption text")
                if self.valves.show_status and __event_emitter__:
                    try:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"🖼️ {swapped} older image(s) sent as caption to save tokens",
                                    "done": True,
                                },
                            }
                        )
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(f"caption_once inlet error: {e}")
        return body
