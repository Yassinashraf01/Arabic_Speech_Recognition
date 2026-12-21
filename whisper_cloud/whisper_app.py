"""Streamlit demo for the fine-tuned Whisper model (Paper 3).

    cd whisper_cloud
    streamlit run whisper_app.py        # opens http://localhost:8501

Weights: the repo's model/ folder if it exists, otherwise downloaded from the Hugging Face Hub
(override with the WHISPER_MODEL variable: a folder or a repo id).
"""
import hashlib
import html
import os
import tempfile

import pandas as pd
import streamlit as st

from models.whisper_backend import WhisperTranscriber

HUB_ID = "Yassinashraf-01/whisper-small-casablanca"


def default_model():
    """WHISPER_MODEL if set; otherwise the local ./model folder if it exists; otherwise the Hub copy."""
    env = os.environ.get("WHISPER_MODEL")
    if env:
        return env
    for folder in ("model", os.path.join("..", "model")):      # repo-root model folder, when run locally
        if os.path.exists(os.path.join(folder, "model.safetensors")):
            return folder
    return HUB_ID


MODEL = default_model()
SKIN = """
/* Dark navy + amber skin. Applied here (not in a config file) so this app keeps its own look
   even when it shares a repo with another Streamlit app. */
[data-testid="stApp"], [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:#0E1621; color:#E6EDF3;}
[data-testid="stHeader"] {background:#0E1621;}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {background:#16222F;}
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3,
[data-testid="stApp"] p, [data-testid="stApp"] label, [data-testid="stApp"] li,
[data-testid="stApp"] span, [data-testid="stWidgetLabel"] *, [data-testid="stMetricValue"],
[data-testid="stMetricLabel"] * , [data-testid="stCaptionContainer"] * {color:#E6EDF3;}
[data-testid="stExpander"], [data-testid="stFileUploaderDropzone"], [data-testid="stAudioInput"] {
    background:#16222F; border:1px solid #2A3D52; border-radius:10px;}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stExpander"] summary *, [data-testid="stFileUploaderFile"] * {color:#E6EDF3 !important;}
[data-testid="stFileUploaderFile"] {background:#1F3347; border-radius:8px;}
[data-testid="stTextArea"] textarea {background:#16222F; color:#E6EDF3; border:1px solid #2A3D52;}
button[kind="primary"], [data-testid="stBaseButton-primary"] {background:#F2A33A !important; border:0 !important; color:#0E1621 !important;}
button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {color:#0E1621 !important;}
[data-testid="stBaseButton-secondary"], [data-testid="stFileUploaderDropzone"] button {
    background:#16222F; border:1px solid #F2A33A88; color:#F2A33A;}
[data-testid="stBaseButton-secondary"] *, [data-testid="stFileUploaderDropzone"] button * {color:#F2A33A;}
[data-testid="stButtonGroup"] button {background:#16222F; border:1px solid #2A3D52;}
[data-testid="stButtonGroup"] button[kind$="Active"] {background:#F2A33A !important; border-color:#F2A33A !important;}
[data-testid="stButtonGroup"] button[kind$="Active"] * {color:#0E1621 !important;}
.wer, .wer td, .wer th {color:#E6EDF3;}
.wer th {color:#F2A33A !important;}
.wer {width:100%; border-collapse:collapse; font-size:.85rem;}
.wer th {text-align:right; font-weight:600; padding:4px 6px; border-bottom:1px solid #2A3D52;}
.wer td {text-align:right; padding:4px 6px; border-bottom:1px solid #22344A;}
.wer th:first-child, .wer td:first-child {text-align:left;}
.wer tr.avg td {font-weight:700; border-top:1px solid #F2A33A88;}
"""
FAST, CAREFUL = "Fast (greedy)", "Careful (beam search, slower)"
CSS = """
.hero {padding:22px 26px; border-radius:14px; margin-bottom:18px;
       background:linear-gradient(120deg,#16222F 0%,#1F3347 100%); border-left:6px solid #F2A33A;}
.hero, .hero h1, .hero p {color:#E6EDF3;}
.hero h1 {margin:0; font-size:2rem;}
.hero p {margin:6px 0 0 0; opacity:.8;}
.chip {display:inline-block; margin:10px 8px 0 0; padding:3px 12px; border-radius:20px;
       font-size:.8rem; background:#F2A33A22; border:1px solid #F2A33A88; color:#F2A33A;}
.transcript {font-size:1.7rem; line-height:2.3; padding:18px 20px; border-radius:10px;
             background:#0E1621; color:#E6EDF3; border:1px solid #F2A33A55; direction:rtl; min-height:90px;}
.hint {opacity:.55; padding:30px 0; text-align:center;}
"""
CSS = "<style>" + SKIN + CSS + "</style>"
HERO = """<div class="hero"><h1>Arabic dialect speech recognition</h1>
<p>Say something in any Arabic dialect. No need to choose which one.</p>
<span class="chip">Whisper-small</span><span class="chip">fine-tuned on Casablanca</span>
<span class="chip">8 dialects</span></div>"""
RESULTS = pd.DataFrame(
    {"Zero-shot": [60.0, 67.1, 75.9, 79.2, 76.5, 103.7, 99.6, 106.2, 83.5],
     "Fine-tuned": [47.3, 49.9, 55.2, 60.3, 71.9, 74.9, 79.5, 84.1, 65.4]},
    index=["Jordan", "Palestine", "UAE", "Egypt", "Yemen", "Morocco", "Algeria", "Mauritania", "Average"])


def model_ready(path):
    """A local folder must contain the weights; anything else is treated as a Hub repo id."""
    if os.path.isdir(path):
        return os.path.exists(os.path.join(path, "model.safetensors"))
    return "/" in path and not os.path.exists(path)


@st.cache_resource(show_spinner="Loading the model (the first start can take a minute)...")
def load_model(folder):
    """Streamlit reruns this file on every click; the cache keeps one model in memory."""
    return WhisperTranscriber(folder)


def transcribe(asr, upload, beams, trim):
    suffix = os.path.splitext(upload.name or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(upload.getvalue())
    try:
        return asr.transcribe(f.name, num_beams=beams, trim_repeats=trim)
    finally:
        os.remove(f.name)


def show(res):
    if not res["text"]:
        st.warning("No speech was recognised. Try again closer to the microphone.")
        return
    st.markdown(f'<div class="transcript">{html.escape(res["text"])}</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    conf = res["confidence"]
    a.metric("Confidence", f"{conf:.0%}" if conf is not None else "n/a",
             help="Typical probability the model gave to each word piece it wrote (geometric mean). Works in both Fast and Careful modes.")
    b.metric("Audio length", f"{res['audio_seconds']:.1f} s")
    c.metric("Processing time", f"{res['seconds']:.1f} s")
    if conf is None:
        st.caption("Confidence unavailable: " + (res.get("confidence_error") or "no text pieces were scored"))
    st.text_area("Plain text (select and copy)", res["text"], height=100)


def main():
    st.set_page_config(page_title="Dialect ASR · Whisper", page_icon="🎙️", layout="wide")
    st.markdown(CSS + HERO, unsafe_allow_html=True)
    st.session_state.setdefault("take", 0)        # changing this number gives the widgets a blank slate
    st.session_state.setdefault("result", None)

    with st.sidebar:
        st.header("About")
        st.write("Whisper-small fine-tuned on about 7 hours of the Casablanca corpus "
                 "(epoch-2 checkpoint). Word error rate (%) on the Casablanca test set, lower is better:")
        rows = "".join(f'<tr class="{"avg" if k == "Average" else ""}"><td>{k}</td><td>{r["Zero-shot"]:.1f}</td>'
                       f'<td>{r["Fine-tuned"]:.1f}</td></tr>' for k, r in RESULTS.iterrows())
        st.markdown('<table class="wer"><tr><th></th><th>Zero-shot</th><th>Fine-tuned</th></tr>' + rows + "</table>",
                    unsafe_allow_html=True)
        st.caption("North African dialects remain the hardest. Research and coursework use only.")
        st.caption("build: confidence-v3")

    if not model_ready(MODEL):
        st.error(f"No model found at '{MODEL}'. Put the fine-tuned weights in that folder, "
                 "or set WHISPER_MODEL to a Hugging Face repo id.")
        st.stop()
    asr = load_model(MODEL)

    left, right = st.columns([5, 6], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("1 · Give it some speech")
            mode = st.segmented_control("Source", ["Record", "Upload"], default="Record",
                                        label_visibility="collapsed") or "Record"
            take = st.session_state.take
            if mode == "Record":
                audio = st.audio_input("Press the microphone, speak, press again to stop", key=f"rec{take}")
            else:
                audio = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg", "m4a"], key=f"up{take}")
                if audio:
                    st.audio(audio)
            with st.expander("Settings"):
                method = st.radio("Decoding", [FAST, CAREFUL])
                trim = st.checkbox("Trim repeated words", value=True,
                                   help="Hides the repetition loops Whisper sometimes produces. "
                                        "Not used in the reported error rates.")
            b1, b2 = st.columns(2)
            go = b1.button("Transcribe", type="primary", disabled=audio is None, width="stretch")
            if b2.button("New recording", width="stretch"):
                st.session_state.take += 1
                st.session_state.result = None
                st.rerun()
    key = hashlib.md5(audio.getvalue()).hexdigest() if audio else None

    with right:
        with st.container(border=True):
            st.subheader("2 · Transcript")
            if go:
                try:
                    with st.spinner("Transcribing..."):
                        res = transcribe(asr, audio, 5 if method == CAREFUL else 1, trim)
                    st.session_state.result = {**res, "audio_key": key}
                except Exception as e:
                    st.session_state.result = None
                    st.error(f"This audio could not be processed: {e}")
            res = st.session_state.result
            if res and res["audio_key"] == key:
                show(res)
            else:
                st.markdown('<div class="hint">Your transcript will appear here.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
