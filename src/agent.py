# EXPORT_AGENT: imports
# Step 1 — Imports and shared configuration
"""Problem 2: shared B3/B4 agent. Pixels and GT never enter the LLM prompt."""
from __future__ import annotations
import hashlib
import json
import math
import os
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict
from zoneinfo import ZoneInfo
from importlib.metadata import version

import numpy as np
from PIL import Image
from dotenv import load_dotenv
# Disable external tracing: graph State contains local image arrays.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# Works when imported as src.agent or as a notebook definition.
if __package__ == "src":
    from . import dip_tools as dip
else:
    from src import dip_tools as dip

POLICY = {
    "fg_min": 0.003, "fg_max": 0.60,
    "largest_image_max": 0.30, "tiny_fraction_max": 0.20,
    "post_fg_loss_max": 0.40, "post_fg_gain_max": 0.70,
    "uniformity_drop_max": 0.04,
    "shadow_uniformity": 0.86, "low_contrast": 0.22,
    "noisy_neighbor_ratio": 0.15,
    "tiny_warning": 0.03, "stroke_warning": 0.45,
    # Joint local-density / component criteria; conservative, DEV heuristics only.
    "local_bg_drop_warning": 0.18, "local_dark_fraction_max": 0.30,
    "dense_tile_warning": 0.75, "dense_tile_fail": 0.90,
    "blob_fg_warning": 0.055, "blob_fg_fail": 0.10,
    "blob_image_min": 0.002, "retry_foreground_loss_max": 0.45,
    "retry_improvement_min": 0.005,
}
THRESHOLDS = ("otsu", "sauvola", "niblack")
MAX_STEPS = 5
AGENT_VERSION = "v2.1"
RECONSIDER = "reconsider_threshold"
MODEL_SAMPLING = "provider_default"  # Installed wrapper ignores temperature for this model.
PACIFIC = ZoneInfo("America/Los_Angeles")

def validate_shared_config():
    # Detect a partially copied / mixed notebook before any graph or API call.
    required = {
        "fg_min", "fg_max", "largest_image_max", "tiny_fraction_max",
        "post_fg_loss_max", "post_fg_gain_max", "uniformity_drop_max",
        "shadow_uniformity", "low_contrast", "noisy_neighbor_ratio",
        "tiny_warning", "stroke_warning", "local_bg_drop_warning",
        "local_dark_fraction_max", "dense_tile_warning", "dense_tile_fail",
        "blob_fg_warning", "blob_fg_fail", "blob_image_min",
        "retry_foreground_loss_max", "retry_improvement_min",
    }
    missing = required - set(POLICY)
    if missing:
        raise RuntimeError(f"Incomplete v2.1 POLICY: {sorted(missing)}. Restart kernel and Run All.")
    if AGENT_VERSION != "v2.1" or RECONSIDER != "reconsider_threshold" or MODEL_SAMPLING != "provider_default":
        raise RuntimeError("Mixed agent versions. Replace the whole notebook, restart kernel and Run All.")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def image_hash(image):
    a = dip.require_gray(image)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace only after a complete write.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

def load_settings(root):
    root = Path(root).resolve()
    # Only read the project .env; never print its contents.
    load_dotenv(root / ".env", override=True)
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    settings = {
        "model": model,
        "rpm": int(os.getenv("GEMINI_RPM", "10")),
        "tpm": int(os.getenv("GEMINI_TPM", "200000")),
        "rpd": int(os.getenv("GEMINI_RPD", "400")),
        "max_steps": int(os.getenv("MAX_STEPS", "5")),
    }
    if model != "gemini-3.5-flash-lite":
        raise ValueError("Current quota settings were selected for gemini-3.5-flash-lite. Verify any new model quota before switching.")
    if not 1 <= settings["rpm"] <= 10 or not 1 <= settings["rpd"] <= 400:
        raise ValueError("Use RPM <= 10 and RPD <= 400 for the selected free tier.")
    if not 1 <= settings["tpm"] <= 200000 or not 1 <= settings["max_steps"] <= MAX_STEPS:
        raise ValueError("Use TPM <= 200000 and 1..5 steps.")
    return settings

# EXPORT_AGENT: quota
# Step 2 — Persistent quota guard (all retries are counted)
class QuotaPause(RuntimeError):
    """Resume later; do not treat this as a completed B4 prediction."""

class APIUnavailable(RuntimeError):
    """Authentication, model, network or other API failure."""

class QuotaGuard:
    """Serial, restart-safe local reservation ledger, not Google's quota meter."""
    def __init__(self, path, rpm=10, tpm=200000, rpd=400, clock=time.time, sleep=time.sleep):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rpm, self.tpm, self.rpd = int(rpm), int(tpm), int(rpd)
        if not (1 <= self.rpm <= 10 and 1 <= self.tpm <= 200000 and 1 <= self.rpd <= 400):
            raise ValueError("Invalid conservative quota settings.")
        self.clock, self.sleep = clock, sleep
        self.gap = max(7.0, 60.0 / self.rpm + 0.2)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, tokens INTEGER NOT NULL, actual INTEGER, outcome TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS block (id INTEGER PRIMARY KEY CHECK(id=1), until REAL NOT NULL, reason TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS requests_day ON requests(day)")
            db.execute("CREATE INDEX IF NOT EXISTS requests_ts ON requests(ts)")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def day(self, ts=None):
        return datetime.fromtimestamp(self.clock() if ts is None else ts, PACIFIC).date().isoformat()

    def next_reset(self):
        now = datetime.fromtimestamp(self.clock(), PACIFIC)
        return datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), PACIFIC).timestamp()

    def used_today(self):
        with self._connect() as db:
            return db.execute("SELECT COUNT(*) FROM requests WHERE day=?", (self.day(),)).fetchone()[0]

    def remaining_today(self):
        return max(0, self.rpd - self.used_today())

    def block_until(self, until, reason):
        with self._connect() as db:
            db.execute("INSERT INTO block VALUES(1,?,?) ON CONFLICT(id) DO UPDATE SET until=MAX(until,excluded.until), reason=excluded.reason", (float(until), str(reason)))

    def reserve(self, estimated_tokens):
        # One conservative local reservation BEFORE each outbound attempt.
        tokens = int(estimated_tokens)
        if not 1 <= tokens <= self.tpm:
            raise QuotaPause("Prompt estimate exceeds local TPM budget; shorten context.")
        while True:
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                now = self.clock()
                day = self.day(now)
                blocked = db.execute("SELECT until,reason FROM block WHERE id=1").fetchone()
                if blocked and blocked[0] > now:
                    raise QuotaPause(blocked[1])
                if db.execute("SELECT COUNT(*) FROM requests WHERE day=?", (day,)).fetchone()[0] >= self.rpd:
                    raise QuotaPause("Local daily API budget reached; resume after Pacific midnight.")
                recent = db.execute("SELECT ts,tokens FROM requests WHERE ts>? ORDER BY ts", (now-60,)).fetchall()
                last = db.execute("SELECT MAX(ts) FROM requests").fetchone()[0]
                # Respect rolling RPM/TPM and a minimum interval even across restarts.
                wait = max(0.0, (last + self.gap - now) if last is not None else 0.0)
                if len(recent) >= self.rpm or sum(t for _, t in recent) + tokens > self.tpm:
                    wait = max(wait, recent[0][0] + 60.1 - now)
                if wait <= 0:
                    return db.execute("INSERT INTO requests(ts,day,tokens,outcome) VALUES(?,?,?,?)", (now, day, tokens, "reserved")).lastrowid
            self.sleep(max(0.1, wait))

    def finish(self, request_id, actual_input, outcome):
        # Never underestimate a measured usage; leave estimates for failures.
        actual = max(0, int(actual_input or 0))
        with self._connect() as db:
            db.execute("UPDATE requests SET tokens=MAX(tokens,?),actual=?,outcome=? WHERE id=?", (actual, actual, outcome, request_id))

def transport_kind(exc):
    """Inspect errors locally; never store raw server exceptions or secrets."""
    raw = (type(exc).__name__ + " " + str(exc)).lower()
    if "429" in raw or "ratelimit" in raw or "resource_exhausted" in raw:
        if any(s in raw for s in ("perday", "per day", "daily", "requestsperday", "rpd")):
            return "daily"
        return "rate"
    if any(s in raw for s in ("timeout", "timed out", "503", "502", "500", "504", "408", "connectionerror", "connection reset")):
        return "transient"
    return "api_error"

def guarded_invoke(bound_model, messages, guard, declarations, trace):
    # UTF-8 bytes + framing margin is a conservative ESTIMATE, not a token API call.
    estimate = len(json_text(declarations).encode("utf-8")) + 4096
    estimate += sum(len(json.dumps(m.model_dump(mode="json"), ensure_ascii=False, default=str).encode("utf-8")) for m in messages)
    for retry in range(3):  # 1 attempt + at most 2 retries
        rid = guard.reserve(estimate)
        try:
            reply = bound_model.invoke(messages)
        except Exception as exc:
            kind = transport_kind(exc)
            guard.finish(rid, None, kind)
            trace.append({"reservation_id": rid, "outcome": kind, "estimated_input_tokens": estimate, "actual_input_tokens": None})
            if kind == "daily":
                guard.block_until(guard.next_reset(), "Server daily quota exhausted; resume after Pacific midnight.")
                raise QuotaPause("Server daily quota exhausted.") from None
            if kind in ("rate", "transient"):
                if retry < 2:
                    guard.sleep(8 * (2 ** retry))
                    continue
                guard.block_until(guard.clock()+60, "Temporary server limit; resume after one minute.")
                raise QuotaPause("Temporary server/API capacity limit; run paused.") from None
            raise APIUnavailable("Gemini request failed; check key, model, API access and connection.") from None
        usage = getattr(reply, "usage_metadata", None) or {}
        actual = usage.get("input_tokens")
        guard.finish(rid, actual, "ok")
        trace.append({"reservation_id": rid, "outcome": "ok", "estimated_input_tokens": estimate, "actual_input_tokens": actual, "output_tokens": usage.get("output_tokens")})
        return reply

# EXPORT_AGENT: state
# Step 3 — Shared local observations and per-image memory
class AgentState(TypedDict, total=False):
    original_image: np.ndarray
    current_image: np.ndarray
    previous_image: np.ndarray | None
    candidate_image: np.ndarray | None
    best_rejected_image: np.ndarray | None
    best_rejected_observation: dict | None
    best_rejected_rank: float
    prethreshold_image: np.ndarray | None
    prethreshold_observation: dict | None
    incumbent_image: np.ndarray | None
    incumbent_observation: dict | None
    reconsider_count: int
    stage: str
    previous_stage: str
    observation: dict
    previous_observation: dict
    candidate_observation: dict | None
    image_key: str
    step_count: int
    max_steps: int
    attempted: list
    execution_log: list
    messages: list
    pending_message: Any
    pending_request: list
    action: dict
    pre_error: str
    failure_reasons: list
    route: str
    terminal: str
    stop_reason: str
    final_image: np.ndarray | None
    final_observation: dict | None
    final_selection: str
    accepted: bool

def local_ink_densities(mask, tile):
    # Four offset, full-size tile grids capture local dense patches.
    # Ignore incomplete edge tiles so a tiny crop cannot create a false peak.
    h, w = mask.shape
    tile = min(int(tile), h, w)
    if tile < 8:
        return float(mask.mean()), 0.0
    values = []
    for dy, dx in ((0, 0), (tile//2, 0), (0, tile//2), (tile//2, tile//2)):
        ny, nx = (h-dy)//tile, (w-dx)//tile
        if ny and nx:
            blocks = mask[dy:dy+ny*tile, dx:dx+nx*tile].reshape(ny,tile,nx,tile)
            values.append(blocks.mean(axis=(1,3)).ravel())
    v = np.concatenate(values)
    return float(v.max()), float(np.mean(v >= POLICY["dense_tile_warning"]))

def enrich_observation(image, base):
    """Same no-GT features for BOTH controllers; retain all Step 2 measurements."""
    o = dict(base)
    o.update(local_bg_drop_01=None, local_dark_tile_fraction=None,
             local_stain_suspect=None, max_local_ink_density=None,
             dense_ink_tile_fraction=None, local_density_tile_size=None)
    a = dip.require_gray(image)
    if o["stage"] == "grayscale":
        tile = max(16, min(64, min(a.shape)//16))
        grid, _, _ = dip.background_grid(a, tile_size=tile, quantile=0.85)
        med = float(np.median(grid))
        # A dark outlier tile may be obscured by global percentiles.
        drop = (med-float(grid.min()))/255.0
        frac = float(np.mean(grid < med - 255*POLICY["local_bg_drop_warning"]))
        o.update(local_bg_drop_01=drop, local_dark_tile_fraction=frac,
                 local_stain_suspect=bool(drop >= POLICY["local_bg_drop_warning"]
                    and 0 < frac <= POLICY["local_dark_fraction_max"]))
    else:
        # Normalize tile scale by estimated text stroke width, not page size alone.
        tile = min(min(a.shape), max(24, min(128, round(14*o["stroke_width_median"]))))
        peak, dense = local_ink_densities(a == 0, tile)
        o.update(max_local_ink_density=peak, dense_ink_tile_fraction=dense,
                 local_density_tile_size=tile)
    json_text(o)
    return o

def observe_agent(image, stage):
    return enrich_observation(image, dip.observe_image(image, stage=stage))

def init_state(image, max_steps=MAX_STEPS):
    validate_shared_config()
    a = dip.require_gray(image).copy()
    if not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("max_steps must be 1..5.")
    return {
        "original_image": a, "current_image": a, "stage": "grayscale",
        "image_key": image_hash(a), "step_count": 0, "max_steps": int(max_steps),
        "attempted": [], "execution_log": [], "messages": [], "pending_message": None,
        "best_rejected_image": None, "best_rejected_observation": None,
        "best_rejected_rank": float("inf"), "prethreshold_image": None,
        "prethreshold_observation": None, "incumbent_image": None,
        "incumbent_observation": None, "reconsider_count": 0,
        "terminal": "", "stop_reason": "",
    }

def compact_obs(obs):
    if obs is None:
        return None
    return {k: round(v, 5) if isinstance(v, float) else v
            for k,v in obs.items() if k not in ("tool_name","tool_params","tool_details")}

def allowed_names(state):
    names = list(dip.available_tools(state["stage"]))
    remaining = state["max_steps"] - state["step_count"]

    if state["stage"] == "grayscale" and remaining == 1:
        names = [n for n in names if n in THRESHOLDS]

    if state["stage"] == "binary":
        names.append("stop")

        # Allow reconsideration only when safe and useful
        if (
            remaining >= 2
            and state["reconsider_count"] == 0
            and state["prethreshold_image"] is not None
            and meaningful_retry_warning(state["observation"])
        ):
            names.append(RECONSIDER)

    return names


def decision_context(state):
    # No image paths, image IDs, raw pixels, GT, OCR text or scores from GT.
    history = []
    for row in state["execution_log"]:
        history.append({
            "step": row["step"], "tool": row["tool"], "params": row["params"],
            "outcome": row["outcome"], "reason": row["reason"],
            "failure_reasons": row["failure_reasons"], "warnings": row["warnings"],
            "candidate": compact_obs(row["candidate_observation"]),
        })
    tried = [{"tool": a["tool"], "params": a["params"]} for a in state["attempted"]
             if a["image_key"] == state["image_key"]]
    o = state["observation"]
    binary_warnings_fn = globals().get("binary_warnings")

    context = {
        "objective": "Preserve dark text, reject background artifacts, avoid destructive filtering.",
        "observation": compact_obs(o),
        "quality_warnings": (
            binary_warnings_fn(o) if callable(binary_warnings_fn) else []
        ),
        "remaining_steps": state["max_steps"]-state["step_count"],
        "allowed_tools": allowed_names(state),
        "tried_here": tried,
        "history": history,
        "policy": POLICY,
        "incumbent_observation": compact_obs(state["incumbent_observation"]),
    }
    json_text(context)
    return context

# EXPORT_AGENT: failure
# Step 4 — Shared, ground-truth-free failure detector
def suspicious_blob(obs, hard=False):
    if obs["stage"] != "binary":
        return False
    p = POLICY
    # Several independent signs are required; dense titles/ornaments alone are not enough.
    return (obs["max_local_ink_density"] >= p["dense_tile_fail" if hard else "dense_tile_warning"]
            and obs["largest_component_foreground_fraction"] >= p["blob_fg_fail" if hard else "blob_fg_warning"]
            and obs["largest_component_image_fraction"] >= p["blob_image_min"])

def binary_failures(obs):
    if obs["stage"] != "binary":
        return []
    p = POLICY
    errors = []
    if not p["fg_min"] <= obs["foreground_ratio"] <= p["fg_max"]:
        errors.append("Implausible foreground ratio")
    if obs["largest_component_image_fraction"] > p["largest_image_max"]:
        errors.append("One connected region covers too much of the page")
    if obs["tiny_component_pixel_fraction"] > p["tiny_fraction_max"]:
        errors.append("Excessive tiny-component foreground pixels")
    if suspicious_blob(obs, hard=True):
        errors.append("Localized dense foreground blob: possible merged ink/stain")
    return errors

def binary_warnings(obs):
    if obs["stage"] != "binary":
        return []
    warnings = []
    if suspicious_blob(obs):
        warnings.append("Possible localized stain or merged text")
    if obs["tiny_component_pixel_fraction"] > POLICY["tiny_warning"]:
        warnings.append("Residual small components")
    if obs["stroke_width_consistency"] < POLICY["stroke_warning"]:
        warnings.append("Inconsistent stroke widths")
    if obs["border_foreground_fraction"] > 0.12:
        warnings.append("Foreground touches border")
    return warnings

def meaningful_retry_warning(obs):
    # Border contact alone is weak evidence; do not force re-thresholding cropped pages.
    return bool(set(binary_warnings(obs)) - {"Foreground touches border"})

def quality_penalty(obs):
    # Only a no-reference proxy: never F1, CER, WER, or the oracle.
    p = POLICY
    blob = max(0.0, obs["max_local_ink_density"]-p["dense_tile_warning"])
    joint = blob * min(1.0, obs["largest_component_foreground_fraction"] / p["blob_fg_fail"])
    return (4*joint + 2*obs["dense_ink_tile_fraction"]
            + 2*obs["tiny_component_pixel_fraction"]
            + 0.5*max(0.0, p["stroke_warning"]-obs["stroke_width_consistency"])
            + 0.1*obs["border_foreground_fraction"])

def binary_penalty(obs):
    fg = obs["foreground_ratio"]
    return (10*len(binary_failures(obs)) + 100*max(0, POLICY["fg_min"]-fg)
            + 5*max(0, fg-POLICY["fg_max"]) + obs["largest_component_image_fraction"]
            + quality_penalty(obs))

def failure_check(tool, before, after, incumbent=None):
    p = POLICY
    errors = binary_failures(after)
    if after["stage"] == "grayscale":
        if after["bg_uniformity"] < before["bg_uniformity"]-p["uniformity_drop_max"]:
            errors.append("Background uniformity deteriorated")
        if before["wide_contrast_01"] > 0.03 and after["wide_contrast_01"] < 0.01:
            errors.append("Contrast collapsed")
    elif before["stage"] == "binary":
        old, new = before["foreground_ratio"], after["foreground_ratio"]
        if old > 0:
            if (old-new)/old > p["post_fg_loss_max"]:
                errors.append("Post-filter removed too much foreground")
            if (new-old)/old > p["post_fg_gain_max"]:
                errors.append("Post-filter added too much foreground")
        if after["tiny_component_pixel_fraction"] > before["tiny_component_pixel_fraction"]+0.10:
            errors.append("Post-filter increased fragmentation")
        if after["largest_component_image_fraction"] > before["largest_component_image_fraction"]+0.10:
            errors.append("Post-filter merged large regions")
        if quality_penalty(after) > quality_penalty(before)+0.12:
            errors.append("Post-filter worsened no-reference quality indicators")
    elif incumbent is not None:
        # An accepted-but-warned mask was previously reopened; retain it unless improved.
        old = incumbent["foreground_ratio"]
        if old and (old-after["foreground_ratio"])/old > p["retry_foreground_loss_max"]:
            errors.append("Alternative threshold may remove too much prior ink")
        if quality_penalty(after) > quality_penalty(incumbent)-p["retry_improvement_min"]:
            errors.append("Alternative threshold does not improve the saved mask proxy")
    return errors

# EXPORT_AGENT: rule
# Step 5 — B3: adaptive non-LLM rule controller
def action(tool, params=None, reason="", source="rule"):
    return {"tool": str(tool)[:120], "params": {} if params is None else params,
            "reason": str(reason)[:240], "source": source}

def b3_decide(context, messages=None):
    """Use the same observation, legal tool menu, history and budget as B4."""
    o, p = context["observation"], context["policy"]
    tried = {(a["tool"], json_text(dict(sorted(a["params"].items())))) for a in context["tried_here"]}
    allowed = context["allowed_tools"]
    history = context["history"]
    proposals = []
    def propose(name, params, reason):
        proposals.append(action(name, params, reason))
    if o["stage"] == "grayscale":
        # At most one accepted preprocessing operation of each kind.
        accepted = {h["tool"] for h in history if h["outcome"] == "accepted"}
        shadow = o["bg_uniformity"] < p["shadow_uniformity"]
        faded = o["wide_contrast_01"] < p["low_contrast"]
        stain = bool(o["local_stain_suspect"])
        noisy = o["neighbor_difference_01"] / max(o["wide_contrast_01"], 0.05) > p["noisy_neighbor_ratio"]
        if (shadow or stain) and "background_normalize" not in accepted:
            propose("background_normalize", {}, "Uneven or locally dark background: normalize before thresholding.")
        if noisy and "median_denoise" not in accepted:
            propose("median_denoise", {"window_size": 3}, "High relative neighbor variation suggests noise.")
        if faded or shadow or stain:
            propose("sauvola", {"window_size": 35, "k": 0.1 if faded else 0.2}, "Local threshold for weak text or uneven background.")
        else:
            propose("otsu", {}, "Relatively uniform background; try global threshold.")
        # Alternative methods/parameters after rejection, not a fixed sequence.
        propose("sauvola", {"window_size": 25, "k": 0.2}, "Try a smaller local window after prior attempts.")
        propose("otsu", {}, "Alternative global threshold.")
        propose("sauvola", {"window_size": 51, "k": 0.1}, "Alternative larger local window.")
        propose("niblack", {"window_size": 35, "k": -0.2}, "Alternative local threshold if others failed.")
        # Exhaust finite options only if common choices have been tried.
        propose("sauvola", {"window_size": 35, "k": 0.3}, "Alternative conservative local threshold.")
    else:
        if suspicious_blob(o) and RECONSIDER in allowed:
            propose(RECONSIDER, {}, "A dense local component survives; reconsider thresholding.")
        if o["tiny_component_pixel_fraction"] > p["tiny_warning"] and o["stroke_width_median"] >= 2:
            propose("median_denoise", {"window_size": 3}, "Suppress residual tiny foreground components.")
        if o["stroke_width_consistency"] < p["stroke_warning"] and o["tiny_component_pixel_fraction"] <= p["tiny_warning"]:
            propose("morph_close", {"kernel_size": 3, "iterations": 1}, "Try bridging small gaps; check for merges.")
        if RECONSIDER in allowed:
            propose(RECONSIDER, {}, "Residual quality warning: test a different threshold.")
        propose("stop", {}, "Accepted binary result; no further safe change is indicated.")
    for proposal in proposals:
        name = proposal["tool"]
        if name not in allowed:
            continue
        params = {} if name in ("stop", RECONSIDER) else dip.validate_tool_params(name, proposal["params"])
        if (name, json_text(dict(sorted(params.items())))) not in tried:
            proposal["params"] = params
            return proposal, None, []
    return action("invalid", {}, "No untried rule proposal remains."), None, []

# EXPORT_AGENT: llm
# Step 6 — B4: actual native Gemini function calls

def make_declarations():
    declarations = []
    for name, spec in dip.TOOL_SPECS.items():
        props = {}
        for field, rule in spec["parameters"].items():
            # Numeric choices are validated locally to avoid schema enum conversion issues.
            props[field] = {"type": rule["type"],
                            "description": f"Allowed values {rule['choices']}; default {rule['default']}."}
        props["reason"] = {"type": "string", "description": "Short evidence-based decision reason (one sentence)."}
        declarations.append({"type": "function", "function": {
            "name": name,
            "description": spec["description"] + " Allowed stages: " + ", ".join(spec["allowed_stages"]),
            "parameters": {"type": "object", "properties": props, "required": ["reason"]},
        }})
    declarations.append({"type":"function", "function":{
        "name":"stop", "description":"Stop only when the current image is an accepted binary result.",
        "parameters":{"type":"object","properties":{"reason":{"type":"string"}}, "required":["reason"]},
    }})
    declarations.append({"type":"function", "function":{
        "name":RECONSIDER,
        "description":"Restore pre-threshold grayscale to try an alternative once. Retain accepted mask as fallback. Use only when allowed.",
        "parameters":{"type":"object","properties":{"reason":{"type":"string"}},"required":["reason"]},
    }})
    return declarations

SYSTEM_PROMPT = """You are a document binarization controller, not an image processor.
You see ONLY numerical JSON and history, never pixels, ground truth, OCR text or scores.
Black ink=0, white paper=255; null means unavailable. Choose exactly ONE native tool call and a short reason citing actual measurement(s).
Use only allowed_tools and listed parameter values. No duplicate tool+params on the same state.
Read the entire observation, quality_warnings, remaining_steps, history and policy before acting.
Interpret evidence: high contrast alone does not prove uniform lighting. bg_uniformity near 1 is better; use policy.shadow_uniformity as a warning. local_bg_drop_01 is the darkest background tile's deficit relative to the median; local_stain_suspect flags localized darkness. Compare these alongside wide_contrast_01 and neighbor_difference_01.
On grayscale, consider background normalization for broad uneven lighting; local Sauvola/Niblack for spatial variation or weak ink; Otsu for genuinely uniform high-contrast pages. Noise is not the same as stain. Select window/k values for the measured degradation, not arbitrary defaults.
On binary, inspect max_local_ink_density (0..1), dense_ink_tile_fraction, largest component fractions, foreground ratio, fragmentation and stroke consistency together. A large dense patch may hide staining even if global foreground ratio is reasonable. Median filtering may remove speckles but will not remove a solid stain; morph_close may merge strokes.
An accepted result only passes heuristic checks, not verified accuracy. If a meaningful warning remains and reconsider_threshold is permitted, weigh an alternative threshold from the saved grayscale against filtering or stopping. The old accepted mask is retained; a new threshold must improve the shared no-reference proxy. Do not reconsider for a weak border warning alone.
After a failed action the exact previous state is restored; use the failure evidence to select a different approach. Avoid measurement-only tools if the current observation already contains the measurement.
Respect the five-decision budget including STOP, rejected calls and reconsider; if grayscale with one decision left choose a threshold. Stop only on a binary result, and explain remaining warnings honestly. Never invent values or claim perfection.
If native calling is unavailable, output exactly one JSON object with tool, params, reason.
"""

def parse_reply(reply):
    """Native calls first; tightly bounded JSON fallback; reject multiple calls."""
    calls = list(getattr(reply, "tool_calls", []) or [])
    invalid = list(getattr(reply, "invalid_tool_calls", []) or [])
    if invalid or len(calls) > 1:
        return action("invalid", {}, "Expected exactly one valid function call.", "invalid"), None
    if len(calls) == 1:
        c = calls[0]
        if not isinstance(c.get("args"), dict) or not isinstance(c.get("name"), str):
            return action("invalid", {}, "Invalid native arguments.", "invalid"), None
        params = dict(c["args"])
        reason = params.pop("reason", "No reason returned.")
        return action(c["name"], params, reason, "native"), reply if c.get("id") else None
    text = getattr(reply, "text", "")
    if not isinstance(text, str) and callable(text):
        text = text()
    if not isinstance(text, str) or not text:
        text = getattr(reply, "content", "")
    if isinstance(text, str) and len(text) <= 4096:
        raw = text.strip()
        if raw.startswith("```json") and raw.endswith("```"):
            raw = raw[7:-3].strip()
        elif raw.startswith("```") and raw.endswith("```"):
            raw = raw[3:-3].strip()
        try:
            obj = json.loads(raw)
            if set(obj) == {"tool", "params", "reason"} and isinstance(obj["tool"], str) and isinstance(obj["params"], dict) and isinstance(obj["reason"], str):
                return action(obj["tool"], obj["params"], obj["reason"], "json_fallback"), None
        except (TypeError, ValueError):
            pass
    return action("invalid", {}, "Model returned no valid tool request.", "invalid"), None

class GeminiController:
    def __init__(self, root, settings=None, transport=None, guard=None):
        self.root = Path(root)
        self.settings = load_settings(root) if settings is None else settings
        self.model = self.settings["model"]
        self.declarations = make_declarations()
        self.trace = []
        self.guard = guard or QuotaGuard(self.root/"outputs"/"results"/"gemini_usage.sqlite3",
                                        self.settings["rpm"], self.settings["tpm"], self.settings["rpd"])
        if transport is None:
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise APIUnavailable("GEMINI_API_KEY missing from .env.")
            # One SDK attempt: our explicit guard accounts for each retry.
            # No provider-side conversation storage or automatic tool execution.
            try:
                llm = ChatGoogleGenerativeAI(model=self.model, api_key=key, vertexai=False,
                    max_retries=1, timeout=45, max_tokens=1024,
                    use_interactions_api=False)
                self.bound = llm.bind_tools(self.declarations)
            except Exception:
                raise APIUnavailable("Could not initialize Gemini wrapper; check dependencies and configuration.") from None
        else:
            self.bound = transport  # offline tests emulate AIMessage, never billed

    def __call__(self, context, messages):
        request = list(messages) if messages else [
            SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=json_text(context))]
        reply = guarded_invoke(self.bound, request, self.guard, self.declarations, self.trace)
        selected, native = parse_reply(reply)
        # Preserve full AIMessage (including provider signatures) for next turn.
        return selected, native, request

# EXPORT_AGENT: graph
# Step 7 — Shared Observe / Decide / Execute / Check / Rollback
def _validate_action(a, state, legal):
    name = a["tool"]
    if name not in legal:
        raise ValueError("Tool is not allowed at this stage or budget.")
    if not isinstance(a["params"], dict):
        raise ValueError("Parameters must be an object.")
    if name in ("stop", RECONSIDER):
        if a["params"]:
            raise ValueError(f"{name} takes no DIP parameters.")
        return {}
    params = dict(a["params"])
    # JSON providers sometimes encode integral numbers as 35.0.
    for k, v in list(params.items()):
        rule = dip.TOOL_SPECS[name]["parameters"].get(k, {})
        if rule.get("type") == "integer" and isinstance(v, float) and v.is_integer():
            params[k] = int(v)
    params = dip.validate_tool_params(name, params)
    if any(t["image_key"] == state["image_key"] and t["tool"] == name and t["params"] == params
           for t in state["attempted"]):
        raise ValueError("Repeated action on the same accepted image.")
    return params

def observe_node(state):
    # Tool results already contain fresh observations; reuse on accepted/rollback state.
    return {"observation": observe_agent(state["current_image"], state["stage"])} if "observation" not in state else {}

def _record(state, outcome, failures, final_obs, warnings=None):
    a = state["action"]
    # Sanitize invalid parameters so even malformed output is safe JSON.
    try:
        encoded = json_text(a["params"])
        params = json.loads(encoded) if len(encoded) <= 2048 else {"invalid": "oversized parameters"}
    except (ValueError, TypeError, OverflowError):
        params = {"invalid": "non-JSON params"}
    row = {"step": state["step_count"], "tool": a["tool"], "params": params,
        "reason": a["reason"], "decision_source": a["source"], "outcome": outcome,
        "before_image_sha256": state["image_key"],
        "after_image_sha256": image_hash(state["candidate_image"]) if outcome in ("accepted", "reconsidered") else state["image_key"],
        "before": state["previous_observation"], "candidate_observation": state.get("candidate_observation"),
        "after": final_obs, "failure_reasons": list(failures), "warnings": list(warnings or [])}
    json_text(row)
    return row

def _memory_update(state, updates):
    merged = {**state, **updates}
    native = state.get("pending_message")
    if native is None or state["action"]["tool"] not in set(dip.TOOL_SPECS) | {"stop", RECONSIDER}:
        # Invalid/JSON fallback turns start a fresh prompt with the same structured history.
        return []
    tool_call = native.tool_calls[0]
    # Echo the actual tool response, including rollback/accept and updated observation.
    payload = decision_context(merged)
    payload["last_outcome"] = merged["execution_log"][-1]["outcome"]
    return state["pending_request"] + [native, ToolMessage(content=json_text(payload),
        tool_call_id=tool_call["id"], name=tool_call["name"])]

def execute_node(state):
    a = state["action"]
    result = {"previous_image": state["current_image"], "previous_stage": state["stage"],
        "previous_observation": state["observation"], "candidate_image": None,
        "candidate_observation": None, "failure_reasons": []}
    if state["pre_error"]:
        return {**result, "failure_reasons": [state["pre_error"]]}
    if a["tool"] == "stop":
        return result
    if a["tool"] == RECONSIDER:
        # Restore the exact gray image used by the previous threshold, not a new approximation.
        return {**result, "candidate_image": state["prethreshold_image"],
                "candidate_observation": state["prethreshold_observation"]}
    try:
        # Copy protects the exact accepted state even if a tool has a bug.
        candidate, obs = dip.run_tool(a["tool"], state["current_image"].copy(), a["params"], stage=state["stage"])
        return {**result, "candidate_image": candidate, "candidate_observation": enrich_observation(candidate, obs)}
    except Exception as exc:
        return {**result, "failure_reasons": ["DIP execution error: " + type(exc).__name__]}

def check_node(state):
    if state["failure_reasons"]:
        return {"route": "rollback"}
    if state["action"]["tool"] == "stop":
        row = _record(state, "stopped", [], state["observation"], binary_warnings(state["observation"]))
        update = {"execution_log": state["execution_log"]+[row],
            "route": "finish", "terminal": "completed",
            "stop_reason": "controller_stop_with_warnings" if row["warnings"] else "controller_stop"}
        return {**update, "messages": _memory_update(state, update)}
    before, after = state["previous_observation"], state["candidate_observation"]
    if state["action"]["tool"] == RECONSIDER:
        row = _record(state, "reconsidered", [], after, binary_warnings(before))
        updates = {
            "incumbent_image": state["previous_image"],
            "incumbent_observation": before,
            "current_image": state["candidate_image"], "stage": "grayscale",
            "observation": after, "image_key": image_hash(state["candidate_image"]),
            "reconsider_count": state["reconsider_count"]+1,
            "execution_log": state["execution_log"]+[row], "route": "continue",
        }
        return {**updates, "messages": _memory_update(state, updates),
                "previous_image": None, "candidate_image": None, "candidate_observation": None}
    errors = failure_check(state["action"]["tool"], before, after, state["incumbent_observation"])
    if errors:
        return {"route": "rollback", "failure_reasons": errors}
    row = _record(state, "accepted", [], after, binary_warnings(after))
    updates = {"current_image": state["candidate_image"], "stage": after["stage"],
        "observation": after, "image_key": image_hash(state["candidate_image"]),
        "execution_log": state["execution_log"]+[row], "route": "continue"}
    if before["stage"] == "grayscale" and after["stage"] == "binary":
        updates.update(prethreshold_image=state["previous_image"], prethreshold_observation=before)
    if state["step_count"] >= state["max_steps"]:
        updates["route"], updates["stop_reason"] = "finish", "step_budget"
    return {**updates, "messages": _memory_update(state, updates),
        "previous_image": None, "candidate_image": None, "candidate_observation": None}

def rollback_node(state):
    # Keep the best inspected rejected binary only for an explicitly flagged failure output.
    candidate, obs = state.get("candidate_image"), state.get("candidate_observation")
    best = {}
    if candidate is not None and obs is not None and obs["stage"] == "binary":
        rank = binary_penalty(obs)
        if rank < state["best_rejected_rank"]:
            best = {"best_rejected_image": candidate, "best_rejected_observation": obs, "best_rejected_rank": rank}
    row = _record(state, "rolled_back", state["failure_reasons"], state["previous_observation"])
    updates = {**best, "current_image": state["previous_image"], "stage": state["previous_stage"],
        "observation": state["previous_observation"], "execution_log": state["execution_log"]+[row],
        "route": "continue"}
    if state["step_count"] >= state["max_steps"]:
        updates["route"], updates["stop_reason"] = "finish", "step_budget"
    # The failed candidate is not the next input; observation and stage are restored too.
    return {**updates, "messages": _memory_update(state, updates),
        "previous_image": None, "candidate_image": None, "candidate_observation": None}

def finalize_node(state):
    if state["terminal"] in ("paused", "api_error"):
        return {"final_image": None, "final_observation": None, "accepted": False,
                "final_selection": "incomplete"}
    if state["stage"] == "binary":
        return {"final_image": state["current_image"], "final_observation": state["observation"],
                "accepted": True, "terminal": "completed", "final_selection": "current_accepted"}
    if state["incumbent_image"] is not None:
        # An alternative failed or budget ran out. Recover the saved accepted mask.
        return {"final_image": state["incumbent_image"], "final_observation": state["incumbent_observation"],
                "accepted": True, "terminal": "completed", "final_selection": "restored_incumbent",
                "stop_reason": state["stop_reason"]+":previous_accepted_binary"}
    if state["best_rejected_image"] is not None:
        return {"final_image": state["best_rejected_image"], "final_observation": state["best_rejected_observation"],
                "accepted": False, "terminal": "quality_failed", "final_selection": "best_rejected"}
    return {"final_image": None, "final_observation": None, "accepted": False,
            "terminal": "no_binary", "final_selection": "none"}

def build_graph(controller):
    # Only this closure changes between B3 and B4.
    def decide_node(state):
        context = decision_context(state)
        try:
            a, native, request = controller(context, state["messages"])
        except QuotaPause as exc:
            return {"terminal": "paused", "stop_reason": str(exc), "route": "finish"}
        except APIUnavailable as exc:
            return {"terminal": "api_error", "stop_reason": str(exc), "route": "finish"}
        error, attempted = "", list(state["attempted"])
        try:
            a = {**a, "params": _validate_action(a, state, context["allowed_tools"])}
            if a["tool"] not in ("stop", RECONSIDER):
                attempted.append({"image_key": state["image_key"], "tool": a["tool"], "params": a["params"]})
        except (ValueError, KeyError, TypeError) as exc:
            # Preserve the rejected request; feedback distinguishes validation vs image failure.
            error = "Rejected decision: " + str(exc)[:240]
        return {"action": a, "pending_message": native, "pending_request": request,
            "pre_error": error, "attempted": attempted, "step_count": state["step_count"]+1,
            "route": "execute"}

    graph = StateGraph(AgentState)
    graph.add_node("observe", observe_node)
    graph.add_node("decide", decide_node)
    graph.add_node("execute", execute_node)
    graph.add_node("failure_check", check_node)
    graph.add_node("rollback", rollback_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "observe")
    graph.add_edge("observe", "decide")
    graph.add_conditional_edges("decide", lambda s: s["route"], {"execute":"execute", "finish":"finalize"})
    graph.add_edge("execute", "failure_check")
    graph.add_conditional_edges("failure_check", lambda s: s["route"], {"continue":"observe", "rollback":"rollback", "finish":"finalize"})
    graph.add_conditional_edges("rollback", lambda s: s["route"], {"continue":"observe", "finish":"finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()

def run_agent(image, mode, controller=None, max_steps=MAX_STEPS, on_event=None):
    """Reusable backend entry point. Callback receives live node snapshots for future UI."""
    if mode not in ("B3", "B4"):
        raise ValueError("mode must be B3 or B4.")
    if mode == "B3":
        if controller is not None:
            raise ValueError("B3 must use the shared rule controller.")
        controller = b3_decide
    elif controller is None:
        raise ValueError("B4 needs an explicit LLM controller; no silent B3 substitution.")
    trace_start = len(getattr(controller, "trace", []))
    start = time.perf_counter()
    graph = build_graph(controller)
    final = None
    # Bounded graph recursion is a second safety net in addition to action budget.
    for update in graph.stream(init_state(image, max_steps), config={"recursion_limit": 40}, stream_mode="values"):
        final = update
        if on_event is not None:
            on_event(update)
    if final is None or not final.get("terminal"):
        raise RuntimeError("Graph did not finalize.")
    trace = list(getattr(controller, "trace", [])[trace_start:])
    return {"mode": mode, "image": final["final_image"], "observation": final["final_observation"],
        "status": final["terminal"], "accepted": final["accepted"],
        "stop_reason": final["stop_reason"], "steps": final["step_count"],
        "final_selection": final["final_selection"],
        "final_image_sha256": image_hash(final["final_image"]) if final["final_image"] is not None else None,
        "final_warnings": binary_warnings(final["final_observation"]) if final["final_observation"] is not None else [],
        "execution_log": final["execution_log"], "api_trace": trace,
        "api_requests": len(trace), "elapsed_seconds": time.perf_counter()-start}

# EXPORT_AGENT: checkpoint
# Step 8 — Reusable checkpointing and reproducibility fingerprint

def run_signature(root, model, max_steps, label="dev"):
    root = Path(root)
    # Change config, code or libraries -> distinct run folder.
    config = {
        "label": label, "agent_version": AGENT_VERSION, "model": model,
        "sampling": MODEL_SAMPLING, "max_steps": max_steps, "policy": POLICY,
        "agent_sha256": sha256_file(root/"src"/"agent.py"),
        "tools_sha256": sha256_file(root/"src"/"dip_tools.py"),
        "versions": {p: version(p) for p in ("numpy", "langgraph", "langchain-core", "langchain-google-genai", "google-genai", "pillow")},
        "python": sys.version.split()[0],
        "manifest_sha256": sha256_file(root/"data_index.csv") if (root/"data_index.csv").is_file() else None,
        "prompt": SYSTEM_PROMPT,
    }
    return hashlib.sha256(json_text(config).encode()).hexdigest()[:20], config

def run_cached(image, image_id, mode, root, signature, controller=None, max_steps=MAX_STEPS, on_event=None, results_dir="agent_dev"):
    # Explicit run directory isolates dev/demo from future held-out evaluation.
    if not image_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in image_id):
        raise ValueError("Unsafe image ID.")
    if mode not in ("B3", "B4"):
        raise ValueError("Only B3/B4 supported.")
    if len(signature) != 20 or any(c not in "0123456789abcdef" for c in signature):
        raise ValueError("Invalid run signature.")
    folder = Path(root)/"outputs"/results_dir/signature/mode
    folder.mkdir(parents=True, exist_ok=True)
    record, png = folder/f"{image_id}.json", folder/f"{image_id}.png"
    partial = folder/f"{image_id}.partial.json"
    input_digest = image_hash(image)
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if (saved.get("input_sha256") != input_digest or saved.get("signature") != signature
                or saved.get("mode") != mode or saved.get("image_id") != image_id):
            raise RuntimeError("Checkpoint mismatch; use a different run label instead of overwriting.")
        if saved.get("output_sha256") is not None:
            if not png.is_file() or sha256_file(png) != saved["output_sha256"]:
                raise RuntimeError("Saved output corrupted; move checkpoint aside.")
            with Image.open(png) as im:
                output = dip.require_binary(np.array(im))
            if output.shape != image.shape:
                raise RuntimeError("Saved output dimensions changed.")
        else:
            output = None
        return {**saved, "image": output, "cached": True}
    # Reserve enough remaining decision slots before beginning an image (retries may use more).
    if mode == "B4" and hasattr(controller, "guard") and controller.guard.remaining_today() < max_steps:
        return {"mode":mode, "image":None, "status":"paused", "accepted":False,
                "stop_reason":"Insufficient local daily budget for a new image.", "steps":0,
                "execution_log":[], "api_trace":[], "api_requests":0, "elapsed_seconds":0.0, "cached":False}
    result = run_agent(image, mode, controller, max_steps, on_event)
    meta = {k:v for k,v in result.items() if k != "image"}
    meta.update({"image_id":image_id, "input_sha256":input_digest, "signature":signature, "output_sha256":None})
    if result["status"] in ("paused","api_error"):
        # Not considered completed; resume starts this image again with fresh state.
        atomic_json(partial, meta)
    else:
        if result["image"] is not None:
            with tempfile.NamedTemporaryFile(suffix=".png", dir=folder, delete=False) as f:
                tmp = Path(f.name)
            try:
                Image.fromarray(dip.require_binary(result["image"])).save(tmp, format="PNG")
                tmp.replace(png)
            finally:
                tmp.unlink(missing_ok=True)
            meta["output_sha256"] = sha256_file(png)
        else:
            png.unlink(missing_ok=True)  # clear only an uncommitted stale output
        # The JSON commit marker is written last.
        atomic_json(record, meta)
        partial.unlink(missing_ok=True)
    return {**meta, "image": result["image"], "cached":False}
