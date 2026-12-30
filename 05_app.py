"""
05_app.py | Agentic Document Binarization — Organized Streamlit Demo
Run from dip_project/: python -m streamlit run 05_app.py

01–04 stay unchanged. Reuses src/dip_tools.py, src/agent.py and the
frozen 04 evaluation. New live results go ONLY to outputs/demo_ui/.
"""
import hashlib
import io
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ── 1. Project constants & backend import ────────────────────────────────────
ROOT = Path(__file__).resolve().parent
EVAL_SIG = "fb1577318e25e77c59bd"
EVAL = ROOT / "outputs/evaluation" / EVAL_SIG
DEMO = ROOT / "outputs/demo_ui"
METHODS = ["B1", "B2", "B3", "B4", "Oracle"]
FINISHED = {"completed", "quality_failed", "no_binary"}
MAX_WORK_PIXELS = 8_000_000

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

try:
    from src import agent, dip_tools as dip
    IMPORT_ERROR = None
except ImportError as exc:
    IMPORT_ERROR = type(exc).__name__


# ── 2. UI styling & small readable helpers ───────────────────────────────────
APP_CSS = """
<style>
.block-container {max-width: 1240px; padding-top: 1.5rem; padding-bottom: 2.5rem;}
h1 {letter-spacing: -0.03em; margin-bottom: 0.2rem;}
[data-testid="stMetric"] {
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 12px;
    padding: 12px 14px;
    background: rgba(128, 128, 128, 0.04);
}
.hero-bar {
    padding: 0.75rem 1rem;
    border-radius: 12px;
    border: 1px solid rgba(15, 118, 110, 0.25);
    background: rgba(15, 118, 110, 0.07);
    margin-bottom: 1rem;
    font-size: 0.92rem;
}
.pill-row {display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.35rem 0 0.85rem 0;}
.pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid transparent;
}
.pill-green {background: #dcfce7; color: #166534; border-color: #86efac;}
.pill-blue  {background: #dbeafe; color: #1e40af; border-color: #93c5fd;}
.pill-amber {background: #fef3c7; color: #92400e; border-color: #fcd34d;}
.pill-red   {background: #fee2e2; color: #991b1b; border-color: #fca5a5;}
.pill-gray  {background: rgba(128,128,128,0.14); color: inherit; border-color: rgba(128,128,128,0.28);}

/* Color-coded action buttons (muted automatically when disabled) */
div.st-key-btn_local button:not(:disabled) {
    background-color: #0f766e !important;
    color: #ffffff !important;
    border: 1px solid #0d9488 !important;
    font-weight: 600 !important;
}
div.st-key-btn_local button:not(:disabled):hover {
    background-color: #115e59 !important;
}
div.st-key-btn_b4 button:not(:disabled) {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: 1px solid #1d4ed8 !important;
    font-weight: 600 !important;
}
div.st-key-btn_b4 button:not(:disabled):hover {
    background-color: #1d4ed8 !important;
}
div.st-key-btn_rollback button:not(:disabled) {
    background-color: #d97706 !important;
    color: #ffffff !important;
    border: 1px solid #b45309 !important;
    font-weight: 600 !important;
}
div.st-key-btn_rollback button:not(:disabled):hover {
    background-color: #b45309 !important;
}
</style>
"""


def pills(items):
    """Render compact color badges: items = [(text, tone), ...]."""
    html = "".join(f'<span class="pill pill-{tone}">{text}</span>' for text, tone in items)
    st.markdown(f'<div class="pill-row">{html}</div>', unsafe_allow_html=True)


def page_header(title, subtitle, badges):
    st.title(title)
    st.caption(subtitle)
    pills(badges)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def image_path(relative_path):
    path = (ROOT / str(relative_path)).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise FileNotFoundError("Project image is missing or outside the project.")
    return path


def load_gray(path):
    with Image.open(path) as im:
        return dip.require_gray(np.array(im))


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def preview(a):
    """Small display-only thumbnail, never used in the agent."""
    if a is None:
        return None
    im = Image.fromarray(a)
    im.thumbnail((800, 800), Image.Resampling.LANCZOS)
    return np.array(im)


def show_image(label, a):
    st.markdown(f"**{label}**")
    if a is None:
        st.caption("No binary output yet")
    else:
        st.image(preview(a), width="stretch")


def index():
    df = pd.read_csv(ROOT / "data_index.csv", keep_default_na=False, encoding="utf-8-sig")
    if not df.image_id.is_unique or not df.groupby(["dataset", "source_id"]).split.nunique().eq(1).all():
        raise ValueError("Invalid manifest: duplicate ID or source leakage.")
    return df


# ── 3. Upload handling & persistent backend cache (unchanged safety logic) ───
def heldout_match(a):
    """Exact input match; prevents accidentally rerunning known held-out test images."""
    key = agent.image_hash(a)
    for p in (EVAL / "B3").glob("*.json"):
        meta = read_json(p)
        if meta and meta.get("signature") == EVAL_SIG and meta.get("input_sha256") == key:
            return meta.get("image_id")
    return None


def upload_image(content, long_edge=1500):
    """Decode once per upload; optional resize ONLY for external unseen input."""
    if len(content) > 20 * 1024 * 1024:
        raise ValueError("Please upload a file under 20 MB.")
    content_id = hashlib.sha256(content).hexdigest()
    saved = st.session_state.get("upload")
    if saved is None or saved["id"] != content_id:
        with Image.open(io.BytesIO(content)) as src:
            if src.width * src.height > 32_000_000 or getattr(src, "n_frames", 1) != 1:
                raise ValueError("Use a single image under 32 megapixels.")
            if src.mode.startswith("I") or src.mode == "F":
                raise ValueError("Use an 8-bit PNG or JPEG.")
            im = ImageOps.exif_transpose(src)
            if "A" in im.getbands() or "transparency" in im.info:
                im = Image.alpha_composite(
                    Image.new("RGBA", im.size, "white"), im.convert("RGBA")
                )
            original = np.array(im.convert("L"), dtype=np.uint8)
        saved = {
            "id": content_id,
            "original": original,
            "match": heldout_match(original),
            "cap": "unset",
            "working": original,
        }
        st.session_state.upload = saved

    original = saved["original"]
    if saved["match"]:
        return original, original, saved["match"]
    if saved["cap"] != long_edge:
        if long_edge is not None and max(original.shape) > long_edge:
            im = Image.fromarray(original)
            im.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
            saved["working"] = np.array(im, dtype=np.uint8)
        else:
            saved["working"] = original
        saved["cap"] = long_edge
    return original, saved["working"], None


def saved_result(folder, signature, mode, image_id, a, partial=False):
    """Read-only cache loader. Verifies SHA-256 metadata and PNG integrity."""
    path = folder / mode / f"{image_id}.json"
    is_partial = False
    if not path.is_file():
        if not partial:
            return None
        path = folder / mode / f"{image_id}.partial.json"
        is_partial = True
    if not path.is_file():
        return None

    r = read_json(path)
    if (r["signature"], r["mode"], r["image_id"], r["input_sha256"]) != (
        signature, mode, image_id, agent.image_hash(a)
    ):
        raise ValueError("Checkpoint metadata mismatch. No automatic rerun.")

    status = r["status"]
    if is_partial:
        if status not in {"paused", "api_error"} or r.get("output_sha256") is not None:
            raise ValueError("Invalid partial checkpoint.")
        return {**r, "image": None, "cached": False}

    if status not in FINISHED:
        raise ValueError("Checkpoint is not complete.")

    out = None
    if r.get("output_sha256"):
        file = folder / mode / f"{image_id}.png"
        if agent.sha256_file(file) != r["output_sha256"]:
            raise ValueError("Corrupt cached PNG. No automatic rerun.")
        out = dip.require_binary(load_gray(file))
        if out.shape != a.shape or (
            r.get("final_image_sha256") and agent.image_hash(out) != r["final_image_sha256"]
        ):
            raise ValueError("Cached output mismatch.")

    if (status == "no_binary") != (out is None):
        raise ValueError("Saved status and mask disagree.")
    return {**r, "image": out, "cached": True}


def dev_cache(a, dev_id, model, budget, mode):
    """Reuse 03 pilot cache only when its exact configuration still matches."""
    sig, cfg = agent.run_signature(ROOT, model, budget, label="dev_agent_v2_1")
    folder = ROOT / "outputs/agent_dev" / sig
    if not (folder / "run_config.json").is_file():
        return None
    if read_json(folder / "run_config.json") != cfg:
        raise ValueError("Development cache config mismatch.")
    r = saved_result(folder, sig, mode, dev_id, a)
    if r:
        r["origin"] = "03 development cache"
    return r


@contextmanager
def lock_run(mode):
    """Prevent overlapping runs per controller on macOS."""
    import fcntl
    DEMO.mkdir(parents=True, exist_ok=True)
    with (DEMO / f".{mode}.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A live run is already active. Please wait.")
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def run_controller(a, mode, settings, budget, sig, cfg, callback):
    """Invoked ONLY on explicit user button click; checks cache before Gemini init."""
    folder, key = DEMO / sig, agent.image_hash(a)
    with lock_run(mode):
        old = saved_result(folder, sig, mode, key, a)
        if old is not None:
            return old, 0
        config_file = folder / "run_config.json"
        if config_file.exists():
            if read_json(config_file) != cfg:
                raise ValueError("Demo cache configuration mismatch.")
        else:
            agent.atomic_json(config_file, cfg)
        controller = agent.GeminiController(ROOT, settings) if mode == "B4" else None
        r = agent.run_cached(
            a, key, mode, ROOT, sig,
            controller=controller, max_steps=budget,
            on_event=callback, results_dir="demo_ui",
        )
        return r, 0 if r.get("cached") else int(r.get("api_requests", 0))


# ── 4. Step history & live rollback inspection ───────────────────────────────
def rollback_ok(row):
    return (
        row.get("outcome") == "rolled_back"
        and bool(row.get("before_image_sha256"))
        and row["before_image_sha256"] == row.get("after_image_sha256")
        and row.get("before") == row.get("after")
    )


def explain_step(row):
    title = f"Step {row['step']} · `{row['tool']}` → **{row['outcome'].upper()}**"
    if row["outcome"] == "rolled_back":
        st.error(title)
        st.write("**Exact image & observation restored:**", "Yes" if rollback_ok(row) else "No")
    elif row["outcome"] == "reconsidered":
        st.warning(title)
    else:
        st.success(title)

    if row.get("reason"):
        st.write(f"**Decision reason:** {row['reason']}")
    if row.get("failure_reasons"):
        st.write("**Failure rule triggered:**", "; ".join(row["failure_reasons"]))
    if row.get("warnings"):
        st.write("**Warnings:**", "; ".join(row["warnings"]))


def show_frames(frame):
    for col, label, key in zip(
        st.columns(3),
        ["Before Step", "Candidate Output", "After Decision"],
        ["before", "candidate", "after"],
    ):
        with col:
            if frame.get(key) is not None:
                show_image(label, frame[key])
            else:
                st.caption(f"{label}: not applicable")


def live_callback(box, budget):
    """Capture live before/candidate/after previews while LangGraph runs."""
    frames, seen = {}, 0

    def on_event(state):
        nonlocal seen
        count = state.get("step_count", 0)
        logs = state.get("execution_log") or []
        if count and len(logs) < count and state.get("candidate_image") is not None and count not in frames:
            frames[count] = {
                "before": preview(state.get("previous_image")),
                "candidate": preview(state.get("candidate_image")),
            }
        if len(logs) <= seen:
            return
        seen = len(logs)
        row = logs[-1]
        frame = frames.setdefault(row["step"], {})
        frame["after"] = preview(state.get("current_image"))
        if "before" not in frame and rollback_ok(row):
            frame["before"] = frame["after"]
        if box is not None:
            try:
                with box.container():
                    st.progress(min(seen / budget, 1.0), text=f"Decision {seen} of {budget}")
                    explain_step(row)
                    show_frames(frame)
            except Exception:
                pass

    return on_event, frames


def show_history(record, key, frames=None):
    if not record:
        st.info("Run this controller above to inspect its step-by-step decisions.")
        return

    logs = record.get("execution_log") or []
    rollbacks = sum(e["outcome"] == "rolled_back" for e in logs)
    pills([
        (f"Status: {record['status']}", "green" if record["status"] == "completed" else "amber"),
        (f"Steps: {len(logs)}", "blue"),
        (f"Rollbacks: {rollbacks}", "red" if rollbacks else "gray"),
        (f"Stop: {record.get('stop_reason', '—')}", "gray"),
    ])

    if not logs:
        return

    summary_df = pd.DataFrame([
        {
            "Step": e["step"],
            "Tool": e["tool"],
            "Outcome": e["outcome"],
            "Controller": e.get("decision_source", "—"),
            "Reason": e.get("reason", ""),
        }
        for e in logs
    ])
    st.dataframe(summary_df, hide_index=True, width="stretch")

    initial = next((i for i, e in enumerate(logs) if e["outcome"] == "rolled_back"), 0)
    choice = st.selectbox(
        "Inspect individual step",
        list(range(len(logs))),
        index=initial,
        format_func=lambda i: f"Step {logs[i]['step']} · {logs[i]['tool']} ({logs[i]['outcome']})",
        key=f"step-{key}",
    )
    row = logs[choice]
    explain_step(row)

    if frames and row["step"] in frames:
        show_frames(frames[row["step"]])
    else:
        st.caption("Saved logs preserve exact numerical observations; intermediate candidate pixels are live-session only.")

    with st.expander("Numerical JSON observations & parameters (no pixels sent to LLM)"):
        st.json({
            "params": row.get("params"),
            "before": row.get("before"),
            "candidate": row.get("candidate_observation"),
            "after": row.get("after"),
        })
        if row["outcome"] == "rolled_back":
            st.code(
                f"Before SHA-256: {row.get('before_image_sha256')}\n"
                f"After  SHA-256: {row.get('after_image_sha256')}"
            )

    st.download_button(
        "Download full execution log (JSON)",
        json.dumps({k: v for k, v in record.items() if k != "image"}, ensure_ascii=False, indent=2),
        f"{key}.json",
        "application/json",
        key=f"log-{key}",
    )


# ── 5. Page 1: Live Demo (Rubric C6) ─────────────────────────────────────────
def live_demo():
    page_header(
        "1 · Live Document Binarization",
        "Run B2 (Fixed), B3 (Rule Agent), and B4 (Gemini LLM Agent) on the same working image.",
        [
            ("Live Demo", "blue"),
            ("B2 & B3: Local · 0 API", "green"),
            ("B4: Explicit click only", "amber"),
            ("LLM sees JSON only · No pixels", "gray"),
        ],
    )

    settings = agent.load_settings(ROOT)

    # Step 1: Input selection
    with st.container(border=True):
        st.subheader("Step 1 · Choose an Image")
        col_src, col_opt = st.columns([2, 1])
        with col_src:
            source = st.radio(
                "Input source",
                ["Unseen upload", "Development sample"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with col_opt:
            with st.expander("Settings (Resize & Budget)"):
                resize = st.checkbox(
                    "Fast resize for uploaded photos",
                    value=True,
                    disabled=source != "Unseen upload",
                )
                cap = st.selectbox(
                    "Max long edge (px)",
                    [1000, 1500, 2000, 2500],
                    index=1,
                    disabled=not resize or source != "Unseen upload",
                )
                budget = st.selectbox(
                    "Shared B3/B4 decision budget",
                    list(range(1, settings["max_steps"] + 1)),
                    index=settings["max_steps"] - 1,
                )

        dev_id = None
        resized = False
        if source == "Unseen upload":
            file = st.file_uploader(
                "Upload an unseen document image (PNG, JPG, WEBP, BMP)",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
            )
            if file is None:
                st.info("Upload any unseen document above. Zero API calls happen until you explicitly approve and run uncached B4.")
                return
            original, a, match = upload_image(file.getvalue(), cap if resize else None)
            match = match or heldout_match(a)
            if match:
                st.warning(f"This matches held-out test image `{match}`. Open **4 · Saved Test Cases** to view its archived result with 0 API calls.")
                return
            if a.shape != original.shape:
                resized = True
                st.caption(f"Demo working size: {original.shape[1]}×{original.shape[0]} → {a.shape[1]}×{a.shape[0]} px (same input for B1–B4).")
        else:
            df = index()
            c_ds, c_id = st.columns(2)
            with c_ds:
                dataset = st.selectbox("Development dataset", ["dibco", "synthetic_bengali"])
            dev = df.loc[df.split.eq("dev") & df.dataset.eq(dataset)]
            with c_id:
                dev_id = st.selectbox("Development image", dev.image_id.tolist())
            a = load_gray(image_path(dev.set_index("image_id").loc[dev_id, "image_path"]))
            st.caption("Development split sample · original resolution · no Ground Truth loaded.")

        if a.size > MAX_WORK_PIXELS:
            st.error("Working image exceeds 8 MP. Enable Fast resize or choose a smaller image.")
            return

    # Load any existing cache (0 API)
    key = agent.image_hash(a)
    sig, cfg = agent.run_signature(ROOT, settings["model"], budget, label="streamlit_demo_v1")
    cache_key = f"{sig}:{key}"

    results = {}
    for m in ["B3", "B4"]:
        results[m] = saved_result(DEMO / sig, sig, m, key, a, partial=True)
        if dev_id and (results[m] is None or results[m]["status"] not in FINISHED):
            results[m] = dev_cache(a, dev_id, settings["model"], budget, m) or results[m]
    local = st.session_state.get("local_b2")
    results["B2"] = local["result"] if local and local["key"] == cache_key else None

    b3_done = results["B3"] is not None and results["B3"]["status"] in FINISHED
    b4_done = results["B4"] is not None and results["B4"]["status"] in FINISHED

    # Step 2: Action buttons
    with st.container(border=True):
        st.subheader("Step 2 · Run Controllers")
        pills([
            (f"Size: {a.shape[1]}×{a.shape[0]} px", "gray"),
            (f"Budget: {budget} steps", "gray"),
            (f"Cache ID: {key[:10]}", "gray"),
            ("B4 Cached · 0 new API" if b4_done else "B4 Not cached yet", "green" if b4_done else "amber"),
        ])

        col_local, col_b4 = st.columns(2)
        with col_local:
            st.markdown("**Offline Baselines (Free & Instant)**")
            run_local = st.button(
                "Run B2 + B3 (Local · 0 API)",
                key="btn_local",
                width="stretch",
                disabled=results["B2"] is not None and b3_done,
            )
            if results["B2"] is not None and b3_done:
                st.caption("B2 & B3 already ready below.")

        with col_b4:
            st.markdown("**LLM Agent (Explicit Approval Required)**")
            allow = st.checkbox(
                "Approve Gemini API call for B4",
                key=f"allow-{cache_key}",
                disabled=b4_done,
            )
            run_b4 = st.button(
                "Run B4 (Gemini LLM)",
                key="btn_b4",
                width="stretch",
                disabled=b4_done or not allow,
            )
            if b4_done:
                st.caption("Loaded from persistent cache · 0 new API requests.")

    live_box = st.empty()

    if run_local:
        if results["B2"] is None:
            b2 = read_json(ROOT / "outputs/results/b2_fixed_config.json")
            if b2["actions"] != dip.B2_CANDIDATES[b2["selected_name"]]:
                raise ValueError("B2 configuration mismatch.")
            if (
                b2["tool_module_sha256"] != agent.sha256_file(ROOT / "src/dip_tools.py")
                or b2["manifest_sha256"] != agent.sha256_file(ROOT / "data_index.csv")
            ):
                raise ValueError("B2 original fingerprint mismatch.")
            start = time.perf_counter()
            out = dip.require_binary(dip.run_pipeline_pixels(a.copy(), b2["actions"]))
            r = {
                "image": out,
                "status": "completed",
                "steps": len(b2["actions"]),
                "api_requests": 0,
                "elapsed_seconds": time.perf_counter() - start,
                "execution_log": [],
            }
            results["B2"] = r
            st.session_state.local_b2 = {"key": cache_key, "result": r}

        if not b3_done:
            live_box.info("Running B3 (Rule-based LangGraph) locally…")
            callback, frames = live_callback(live_box, budget)
            results["B3"], calls = run_controller(a, "B3", settings, budget, sig, cfg, callback)
            st.session_state["trace_B3"] = {"key": cache_key, "frames": frames}
            st.success(f"B3 finished: {results['B3']['status']} · {calls} API calls")

    if run_b4:
        live_box.info("Running B4 (Gemini LLM) · sending numerical JSON observations only…")
        callback, frames = live_callback(live_box, budget)
        try:
            results["B4"], calls = run_controller(a, "B4", settings, budget, sig, cfg, callback)
            st.session_state["trace_B4"] = {"key": cache_key, "frames": frames}
            if results["B4"]["status"] in FINISHED:
                st.success(f"B4 finished: {results['B4']['status']} · {calls} new API calls")
            else:
                st.warning(f"B4 paused/incomplete: {results['B4'].get('stop_reason', '')} · {calls} attempts.")
        except (agent.APIUnavailable, agent.QuotaPause) as exc:
            live_box.warning(str(exc))

    # Step 3: Side-by-side comparison
    with st.container(border=True):
        st.subheader("Step 3 · Visual Output Comparison")
        names = {
            "B1": "B1 · Working Input" if resized else "B1 · Original",
            "B2": "B2 · Fixed Pipeline",
            "B3": "B3 · Non-LLM (Rule Agent)",
            "B4": "B4 · Gemini LLM",
        }
        for col, m in zip(st.columns(4), ["B1", "B2", "B3", "B4"]):
            with col:
                r = results.get(m)
                out = a if m == "B1" else (r.get("image") if r else None)
                show_image(names[m], out)
                if r:
                    tag = f"{r['status']}" + (" · cached" if r.get("cached") else "")
                    st.caption(tag)
                    if r.get("origin"):
                        st.caption(r["origin"])
                    if out is not None:
                        st.download_button(
                            f"Save {m} PNG",
                            png(out),
                            f"{m}.png",
                            "image/png",
                            key=f"out-{cache_key}-{m}",
                            width="stretch",
                        )

        comparison = []
        for m in ["B2", "B3", "B4"]:
            r = results.get(m)
            if r:
                comparison.append({
                    "Method": m,
                    "Status": r["status"],
                    "Decisions": r.get("steps"),
                    "Rollbacks": sum(e["outcome"] == "rolled_back" for e in r.get("execution_log", [])),
                    "Ink (%)": round(100 * np.mean(r["image"] == 0), 2) if r.get("image") is not None else None,
                    "Time (s)": round(r.get("elapsed_seconds", 0), 3),
                    "API calls": r.get("api_requests", 0),
                })
        if comparison:
            st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch")
            st.caption("Ink (%) is a no-reference heuristic, not ground-truth accuracy.")

    # Step 4: Execution logs
    with st.container(border=True):
        st.subheader("Step 4 · Decision & Execution History")
        tab_b3, tab_b4 = st.tabs(["B3 · Non-LLM Log", "B4 · Gemini LLM Log"])
        for tab, m in zip([tab_b3, tab_b4], ["B3", "B4"]):
            with tab:
                saved = st.session_state.get(f"trace_{m}", {})
                frames = saved.get("frames") if saved.get("key") == cache_key else None
                show_history(results[m], f"{key[:12]}-{sig}-{m}", frames)
                if m == "B4" and results[m]:
                    trace = results[m].get("api_trace", [])
                    parts = []
                    for k, label in [("actual_input_tokens", "Input"), ("output_tokens", "Output")]:
                        vals = [t[k] for t in trace if t.get(k) is not None]
                        if vals:
                            parts.append(f"{label}: {sum(vals):,} tokens ({len(vals)}/{len(trace)} calls)")
                    if parts:
                        st.caption("Recorded token usage · " + " · ".join(parts))


# ── 6. Page 2: Agent Architecture & Rollback Lab (Rubric C2–C3) ──────────────
def workflow():
    page_header(
        "2 · Agent Loop & Live Rollback Lab",
        "Verify failure detection, exact state restoration, and the 8 self-implemented DIP tools.",
        [
            ("Tool Library (8 Tools)", "blue"),
            ("Failure Detection & Rollback", "amber"),
            ("100% Offline · 0 API", "green"),
        ],
    )

    # Put the interactive rollback test first so it takes 1 click during viva
    with st.container(border=True):
        st.subheader("Live Rollback Safety Test (0 Gemini API)")
        a = np.full((180, 320), 230, dtype=np.uint8)
        a[:, 160:] = 95
        for y in range(30, 160, 25):
            for x in range(30, 290, 20):
                a[y : y + 5, x : x + 10] = 15

        left, right = st.columns([1, 2])
        with left:
            show_image("Shadow test fixture", a)
        with right:
            st.markdown(
                "1. Deliberately forces **bad Otsu** on a half-shadow document.\n"
                "2. Failure detector rejects it (excessive ink ratio) and **restores exact prior pixels + SHA-256**.\n"
                "3. Recovers cleanly with `background_normalize` → `sauvola` → `stop`."
            )
            pressed = st.button("Run Live Rollback Test · 0 API", key="btn_rollback")

        live_box = st.empty()
        if pressed:
            actions = iter([
                ("otsu", {}),
                ("background_normalize", {}),
                ("sauvola", {"window_size": 35, "k": 0.2}),
                ("stop", {}),
            ])

            def scripted(context, messages):
                tool, params = next(actions)
                return agent.action(tool, params, "Controlled rollback verification", "scripted_test"), None, []

            callback, frames = live_callback(live_box, 5)
            r = agent.run_agent(a, "B4", controller=scripted, max_steps=5, on_event=callback)
            r["mode"] = "SCRIPTED_TEST"
            st.session_state.rollback = {"record": r, "frames": frames}

        saved = st.session_state.get("rollback")
        if saved:
            r = saved["record"]
            ok = any(rollback_ok(e) for e in r["execution_log"]) and r["api_requests"] == 0
            if ok:
                st.success("Exact pixel & observation rollback verified · 0 Gemini requests")
            else:
                st.warning("Expected rollback not verified; inspect the step log below.")
            show_history(r, "rollback-lab", saved["frames"])

    tab_graph, tab_tools = st.tabs(["Shared LangGraph Workflow", "8 Self-Implemented DIP Tools"])
    with tab_graph:
        graph = agent.build_graph(agent.b3_decide).get_graph()
        try:
            dot = [
                "digraph G {",
                "rankdir=LR;",
                'node [shape=box style="rounded,filled" fillcolor="#e9f5f2" color="#0f766e" fontname="Arial"];',
            ]
            for name in graph.nodes:
                dot.append(f"{json.dumps(name)};")
            for e in graph.edges:
                attrs = ["style=dashed"] if e.conditional else []
                if getattr(e, "data", None) is not None:
                    attrs.append("label=" + json.dumps(str(e.data)))
                attr = " [" + ",".join(attrs) + "]" if attrs else ""
                dot.append(f"{json.dumps(e.source)} -> {json.dumps(e.target)}{attr};")
            dot.append("}")
            st.graphviz_chart("\n".join(dot), width="stretch")
        except Exception:
            st.markdown("**Observe → Decide → Execute → Failure Check → Accept / Rollback → Observe or Finalize**")
            with st.expander("LangGraph Mermaid source"):
                st.code(graph.draw_mermaid(), language="text")
        st.caption("Both B3 (Rule) and B4 (Gemini) run inside this exact compiled graph. Image pixels never enter LLM context.")

    with tab_tools:
        tools_df = pd.DataFrame([
            {"Tool": k, "Purpose": v["description"], "Allowed Stages": ", ".join(v["allowed_stages"])}
            for k, v in dip.TOOL_SPECS.items()
        ])
        st.dataframe(tools_df, hide_index=True, width="stretch")
        st.caption("All core DIP algorithms are self-implemented in src/dip_tools.py using NumPy/OpenCV primitives.")


# ── 7. Page 3: Quantitative Evaluation & Regret (Rubric C4–C5) ───────────────
def frozen_results():
    cfg = read_json(EVAL / "run_config.json")
    df = index()
    test = df.loc[df.split.eq("test")].copy()
    scores = read_csv(EVAL / "per_image_metrics.csv")
    if (
        hashlib.sha256(agent.json_text(cfg).encode()).hexdigest()[:20] != EVAL_SIG
        or cfg["protocol"] != "problem2_heldout_v1"
        or agent.sha256_file(ROOT / "data_index.csv") != cfg["manifest_sha256"]
        or len(test) != 60
        or len(scores) != 300
        or test.dataset.value_counts().to_dict() != {"dibco": 30, "synthetic_bengali": 30}
        or set(cfg["test_ids"]) != set(test.image_id)
        or set(scores.image_id) != set(test.image_id)
        or set(scores.method) != set(METHODS)
        or scores.duplicated(["image_id", "method"]).any()
        or not scores.groupby("image_id").method.nunique().eq(5).all()
        or not scores.loc[scores.method.ne("Oracle"), "status"].isin(FINISHED).all()
    ):
        raise ValueError("Frozen evaluation is incomplete or does not match original 04.")
    expected = test.set_index("image_id")
    if (
        not scores.dataset.eq(scores.image_id.map(expected.dataset)).all()
        or not scores.source_id.astype(str).eq(scores.image_id.map(expected.source_id).astype(str)).all()
    ):
        raise ValueError("Saved score metadata mismatch.")
    for k in ["F1", "PSNR_dB", "DRD", "CER", "WER"]:
        scores[k] = pd.to_numeric(scores[k], errors="raise")
    return df, test, scores


def evaluation():
    page_header(
        "3 · Held-out Evaluation & Analysis",
        "Frozen 04 benchmark on 60 unseen test images (30 DIBCO + 30 Synthetic Bengali).",
        [
            ("Mandatory B1–B4 + Oracle", "blue"),
            ("Regret & B4 vs B3 Analysis", "amber"),
            ("Read-Only Archive · 0 API", "green"),
        ],
    )

    df, test, scores = frozen_results()
    for col, label, val in zip(
        st.columns(4),
        ["Development Split", "Held-out Test Split", "Compared Methods", "New API Calls"],
        [len(df) - len(test), len(test), 5, 0],
    ):
        col.metric(label, val)

    rows = []
    for m in METHODS:
        d = scores.loc[scores.dataset.eq("dibco") & scores.method.eq(m)]
        s = scores.loc[scores.dataset.eq("synthetic_bengali") & scores.method.eq(m)]
        psnr = d.PSNR_dB
        rows.append({
            "Method": m,
            "DIBCO F1 (%) ↑": 100 * d.F1.mean(),
            "DIBCO PSNR (dB) ↑": psnr[np.isfinite(psnr)].mean(),
            "DIBCO DRD ↓": d.DRD.mean(),
            "Bengali CER (%) ↓": 100 * s.CER.mean(),
            "Bengali WER (%) ↓": 100 * s.WER.mean(),
            "DIBCO n": int(d.F1.count()),
            "Bengali n": int(s.CER.count()),
            "Exact PSNR n": int(np.isposinf(psnr).sum()),
            "Quality Failed": int(pd.concat([d, s]).status.eq("quality_failed").sum()),
            "No Binary": int(pd.concat([d, s]).status.eq("no_binary").sum()),
        })
    table = pd.DataFrame(rows).set_index("Method")

    tab_main, tab_cmp, tab_limits = st.tabs([
        "Summary Table & Figures",
        "B4 vs B3 & Oracle Regret",
        "Splits, Degradations & Limits",
    ])

    with tab_main:
        st.subheader("Mandatory Metrics · B1–B4 + Restricted Oracle")
        st.dataframe(table.iloc[:, :5].round(4), width="stretch")
        st.caption("B1 binary metrics use midpoint (128) projection; B1 Bengali OCR runs on raw grayscale. Synthetic Bengali is explicitly labeled synthetic.")
        chart = EVAL / "evaluation_figures.png"
        if chart.is_file():
            st.image(str(chart), width="stretch")
        else:
            c1, c2 = st.columns(2)
            c1.bar_chart(table["DIBCO F1 (%) ↑"])
            c2.bar_chart(table["Bengali CER (%) ↓"])
        with st.expander("Coverage, exact-match PSNR & failure counts"):
            st.dataframe(table.iloc[:, 5:], width="stretch")

    with tab_cmp:
        for heading, name in [
            ("B4 (LLM) vs B3 (Rule) Paired Comparison", "paired_comparison.csv"),
            ("Oracle Regret (Gap to Upper Bound)", "oracle_regret_summary.csv"),
            ("Agent Runtime & Decision Efficiency", "agent_runtime.csv"),
        ]:
            st.subheader(heading)
            path = EVAL / name
            if path.is_file():
                st.dataframe(read_csv(path).round(4), hide_index=True, width="stretch")
            else:
                st.caption(f"Saved file not found: {name}")
        fig = EVAL / "report_b4_vs_b3.png"
        if fig.is_file():
            st.image(str(fig), width="stretch")

    with tab_limits:
        st.subheader("Dataset Split (Whole-Image / Whole-Source Held-out)")
        st.dataframe(df.groupby(["dataset", "split"]).size().rename("Images").reset_index(), hide_index=True)
        for heading, name in [
            ("Performance by Degradation Type", "degradation_summary.csv"),
            ("Paired Gain Uncertainty", "paired_gain_uncertainty.csv"),
        ]:
            if (EVAL / name).is_file():
                st.subheader(heading)
                st.dataframe(read_csv(EVAL / name).round(4), hide_index=True, width="stretch")
        st.info(
            "**Honest Limitations (Rule 7 / C5):** DIBCO images are mostly non-Bengali historical documents; "
            "Bengali OCR metrics are measured on labeled synthetic pages; Oracle is a restricted-search upper bound "
            "using ground truth; B4 parity/slight variance vs B3 is reported transparently."
        )


# ── 8. Page 4: Saved Held-out Test Replay (Rubric C4–C5) ─────────────────────
# ── 8. Page 4: Saved Held-out Test Replay + Quick Rubric Filter (C3–C5) ──────
def format_path(logs):
    """Compact one-line summary of a LangGraph trajectory."""
    if not logs:
        return "—"
    parts = []
    for e in logs:
        tag = ""
        if e.get("outcome") == "rolled_back":
            tag = " [RB]"
        elif e.get("outcome") == "reconsidered":
            tag = " [RC]"
        parts.append(f"{e.get('tool', '?')}{tag}")
    return " → ".join(parts)


@st.cache_data(show_spinner=False)
def build_test_catalog(eval_sig, test_meta_rows, scores_rows):
    """Read-only index of archived B3/B4 LangGraph behaviors across the 60 test cases."""
    scores_df = pd.DataFrame(scores_rows)
    catalog = []
    for iid, ds in test_meta_rows:
        b3 = read_json(EVAL / "B3" / f"{iid}.json")
        b4 = read_json(EVAL / "B4" / f"{iid}.json")
        b3_logs = b3.get("execution_log") or []
        b4_logs = b4.get("execution_log") or []

        b3_rb = sum(e.get("outcome") == "rolled_back" for e in b3_logs)
        b4_rb = sum(e.get("outcome") == "rolled_back" for e in b4_logs)
        b3_rc = sum(e.get("outcome") == "reconsidered" for e in b3_logs)
        b4_rc = sum(e.get("outcome") == "reconsidered" for e in b4_logs)

        sig_b3 = tuple(
            (e.get("tool"), json.dumps(e.get("params") or {}, sort_keys=True), e.get("outcome"))
            for e in b3_logs
        )
        sig_b4 = tuple(
            (e.get("tool"), json.dumps(e.get("params") or {}, sort_keys=True), e.get("outcome"))
            for e in b4_logs
        )
        diff_decision = sig_b3 != sig_b4

        q = scores_df.loc[scores_df.image_id.eq(iid)].set_index("method")
        has_failure = any(
            q.loc[m, "status"] != "completed" for m in ["B2", "B3", "B4"] if m in q.index
        )

        beat_b2, lost_b2 = False, False
        if ds == "dibco":
            b2_v, b3_v, b4_v = q.loc["B2", "F1"], q.loc["B3", "F1"], q.loc["B4", "F1"]
            if pd.notna(b2_v):
                vals = [v for v in (b3_v, b4_v) if pd.notna(v)]
                beat_b2 = any(v > b2_v + 1e-4 for v in vals)
                lost_b2 = any(v < b2_v - 1e-4 for v in vals) or len(vals) < 2
        else:
            b2_v, b3_v, b4_v = q.loc["B2", "CER"], q.loc["B3", "CER"], q.loc["B4", "CER"]
            if pd.notna(b2_v):
                vals = [v for v in (b3_v, b4_v) if pd.notna(v)]
                beat_b2 = any(v < b2_v - 1e-4 for v in vals)
                lost_b2 = any(v > b2_v + 1e-4 for v in vals) or len(vals) < 2

        tags = []
        if b3_rb or b4_rb:
            tags.append(f"RB:B3({b3_rb})/B4({b4_rb})")
        if b3_rc or b4_rc:
            tags.append(f"RC:B3({b3_rc})/B4({b4_rc})")
        if has_failure:
            tags.append("FAIL")
        if diff_decision:
            tags.append("B4≠B3")
        if beat_b2:
            tags.append("↑B2")

        catalog.append({
            "image_id": iid,
            "dataset": ds,
            "b3_rb": b3_rb,
            "b4_rb": b4_rb,
            "has_rollback": (b3_rb + b4_rb) > 0,
            "has_reconsider": (b3_rc + b4_rc) > 0,
            "diff_decision": diff_decision,
            "has_failure": has_failure,
            "beat_b2": beat_b2,
            "lost_b2": lost_b2,
            "b3_path": format_path(b3_logs),
            "b4_path": format_path(b4_logs),
            "tags": " · ".join(tags) if tags else "Clean / Same path",
        })
    return pd.DataFrame(catalog)


def replay():
    page_header(
        "4 · Saved Held-out Test Cases",
        "Instantly filter the 60 archived test images by Rollback, Reconsider, B4≠B3, or Failure cases.",
        [
            ("60 Held-out Images", "blue"),
            ("Rubric Quick Filter (C3 & C5)", "amber"),
            ("Archive Replay · 0 API", "green"),
        ],
    )

    _, test, scores = frozen_results()
    test_meta = tuple(
        test.sort_values("image_id")[["image_id", "dataset"]].itertuples(index=False, name=None)
    )
    scores_min = scores[["image_id", "method", "status", "F1", "CER"]].to_dict("records")
    cat = build_test_catalog(EVAL_SIG, test_meta, scores_min)

    with st.container(border=True):
        st.subheader("Quick Rubric Filter (Find Viva Examples in 1 Click)")
        c_ds, c_flt = st.columns([1, 2])
        with c_ds:
            ds_choice = st.selectbox("Dataset", ["All (60)", "dibco", "synthetic_bengali"])

        pool = cat if ds_choice == "All (60)" else cat.loc[cat.dataset.eq(ds_choice)]

        filter_defs = [
            ("all", "All cases", pool),
            ("rb", "Real Rollback (C3)", pool.loc[pool.has_rollback]),
            ("rc", "Reconsidered Threshold (C3)", pool.loc[pool.has_reconsider]),
            ("diff", "B4 ≠ B3 Decision (C5)", pool.loc[pool.diff_decision]),
            ("fail", "Quality Failed / No Binary (C5)", pool.loc[pool.has_failure]),
            ("win", "Agent Beat Fixed B2 (C5)", pool.loc[pool.beat_b2]),
            ("loss", "Agent Worse Than B2 (C5)", pool.loc[pool.lost_b2]),
        ]
        filter_map = {code: subset for code, _, subset in filter_defs}
        filter_labels = {code: f"{label} ({len(subset)})" for code, label, subset in filter_defs}

        with c_flt:
            flt_code = st.selectbox(
                "Filter by LangGraph / Rubric Event",
                [code for code, _, _ in filter_defs],
                format_func=lambda c: filter_labels[c],
            )

        filtered = filter_map[flt_code].sort_values("image_id")
        if filtered.empty:
            st.info(
                "No test images match this filter in the selected dataset. "
                "Switch Dataset to **All (60)** or choose another filter."
            )
            return

        label_map = {
            r.image_id: f"{r.image_id}  [{r.dataset}]  —  {r.tags}"
            for r in filtered.itertuples(index=False)
        }
        ids = filtered.image_id.tolist()
        default_idx = ids.index("dibco_2018_01") if flt_code == "all" and "dibco_2018_01" in ids else 0
        key = st.selectbox(
            "Select held-out test image",
            ids,
            index=default_idx,
            format_func=lambda i: label_map[i],
        )

        info = filtered.set_index("image_id").loc[key]
        st.markdown(
            '<div style="padding:0.65rem 0.9rem;border-radius:10px;'
            'border:1px solid rgba(128,128,128,0.24);'
            'background:rgba(128,128,128,0.05);font-size:0.88rem;margin-top:0.4rem;">'
            f'<b>B3 (Rule) Path:</b> <code>{info.b3_path}</code><br>'
            f'<b>B4 (Gemini) Path:</b> <code>{info.b4_path}</code>'
            "</div>",
            unsafe_allow_html=True,
        )

    # Exact read-only integrity checks (unchanged)
    row = test.set_index("image_id").loc[key]
    ds = str(row.dataset)
    a = load_gray(image_path(row.image_path))
    gt = dip.require_binary(load_gray(image_path(row.gt_path)))
    rec = read_json(EVAL / "metrics" / f"{key}.json")
    fp = rec["fingerprint"]

    if (
        rec["signature"] != EVAL_SIG
        or rec["image_id"] != key
        or agent.image_hash(a) != fp["input"]
        or agent.image_hash(gt) != fp["gt"]
    ):
        raise ValueError("Saved input/GT fingerprint mismatch.")
    if ds == "synthetic_bengali" and agent.sha256_file(image_path(row.transcript_path)) != fp["transcript"]:
        raise ValueError("Saved Bengali reference transcript mismatch.")

    results = {m: saved_result(EVAL, EVAL_SIG, m, key, a) for m in ["B2", "B3", "B4"]}
    for m, r in results.items():
        if (
            r is None
            or r["status"] != fp["predictions"][m]["status"]
            or (agent.image_hash(r["image"]) if r["image"] is not None else None) != fp["predictions"][m]["hash"]
        ):
            raise ValueError(f"Archived {m} mismatch.")

    op = EVAL / "Oracle" / f"{key}.png"
    if agent.sha256_file(op) != rec["oracle_png_sha256"]:
        raise ValueError("Oracle PNG checksum mismatch.")
    oracle = dip.require_binary(load_gray(op))
    if oracle.shape != a.shape or gt.shape != a.shape:
        raise ValueError("Archived image shape mismatch.")

    tabs = ["Visuals & Scores", "B3 & B4 Execution Logs"] + (["Saved Bengali OCR"] if ds == "synthetic_bengali" else [])
    view_tabs = st.tabs(tabs)

    with view_tabs[0]:
        for col, label, out in zip(
            st.columns(3),
            ["Raw Input (B1)", "Ground Truth", "B2 · Fixed"],
            [a, gt, results["B2"]["image"]],
        ):
            with col:
                show_image(label, out)
        for col, label, out in zip(
            st.columns(3),
            ["B3 · Rule Agent", "B4 · Gemini LLM", "Oracle (GT Best)"],
            [results["B3"]["image"], results["B4"]["image"], oracle],
        ):
            with col:
                show_image(label, out)

        q = scores.loc[scores.image_id.eq(key)].set_index("method").reindex(METHODS)
        table = (
            pd.DataFrame({"F1 (%) ↑": 100 * q.F1, "PSNR (dB) ↑": q.PSNR_dB, "DRD ↓": q.DRD})
            if ds == "dibco"
            else pd.DataFrame({"CER (%) ↓": 100 * q.CER, "WER (%) ↓": 100 * q.WER})
        )
        table["Status"] = q.status
        st.dataframe(table.round(4), width="stretch")
        st.caption(f"Oracle winning candidate: `{rec['oracle_winner']}` · Dataset: `{ds}`")

    with view_tabs[1]:
        t_b3, t_b4 = st.tabs(["B3 · Rule History", "B4 · Gemini History"])
        with t_b3:
            show_history(results["B3"], f"test-{key}-B3")
        with t_b4:
            show_history(results["B4"], f"test-{key}-B4")

    if ds == "synthetic_bengali":
        with view_tabs[2]:
            st.markdown("**Reference Transcript (Synthetic Bengali GT)**")
            st.text(rec.get("ocr_reference") or "[No reference]")
            for m in ["B1", "B3", "B4", "Oracle"]:
                st.markdown(f"**{m} OCR Output**")
                st.text(rec.get("ocr_predictions", {}).get(m, "[Unavailable]"))


# ── 9. Main entry & clean sidebar navigation ─────────────────────────────────
def main():
    st.set_page_config(page_title="Agentic DIP · Problem 2", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    pages = {
        "1 · Live Demo": live_demo,
        "2 · Agent & Rollback": workflow,
        "3 · Evaluation & Regret": evaluation,
        "4 · Saved Test Cases": replay,
    }

    with st.sidebar:
        st.title("Agentic Document Binarizer")
        st.caption("CSE 0619 391L · Problem 2 (Degraded Bengali Documents)")
        page = st.radio("Navigate", list(pages.keys()), label_visibility="collapsed")
        st.divider()


    if IMPORT_ERROR:
        st.error("Backend import unavailable. Activate your .venv and verify src/agent.py and src/dip_tools.py.")
        return
    try:
        agent.validate_shared_config()
        pages[page]()
    except (agent.APIUnavailable, agent.QuotaPause) as exc:
        st.warning(str(exc))
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Stopped: {type(exc).__name__}. Check original project files; no automatic retry.")
if __name__ == "__main__":
    main()