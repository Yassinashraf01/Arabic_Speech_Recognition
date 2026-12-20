"""Streamlit demo: record or upload speech, see the transcript, confidence and alternatives.

    streamlit run app.py          # opens http://localhost:8501

The trained model is read from ./release, or from the folder in the ASR_RELEASE variable.
"""
import html
import glob
import os
import tempfile

import streamlit as st

from mlmd_asr.decode import Transcriber
from mlmd_asr.text import script
RELEASE = os.environ.get("ASR_RELEASE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "release"))
BEAM, GREEDY = "Beam search + language model", "Greedy CTC (fastest)"
CSS = """<style>
.asr {font-size:1.5rem; line-height:2.3; padding:16px; border:1px solid #8884; border-radius:8px}
.asr .latin {background:#257de033; border-radius:4px; padding:2px 6px}
</style>"""


def join_model_parts(folder):
    """GitHub's website refuses files over 25 MB, so the repository stores the model in pieces."""
    target = os.path.join(folder, "model.pt")
    parts = sorted(glob.glob(target + ".part*"))
    if parts and not os.path.exists(target):
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            for part in parts:
                with open(part, "rb") as f:
                    out.write(f.read())
        os.replace(out.name, target)


@st.cache_resource(show_spinner="Loading the model...")
def load_model(folder):
    """Streamlit reruns this file on every click; the cache keeps one model in memory."""
    return Transcriber(folder)


def render(text):
    """Right-to-left HTML box in which Latin-script words are highlighted."""
    words = text.split()
    kinds = [script(w) for w in words]
    direction = "rtl" if kinds.count("arabic") >= kinds.count("latin") else "ltr"
    spans = " ".join(f'<span class="{k}" dir="auto">{html.escape(w)}</span>' for w, k in zip(words, kinds))
    return f'{CSS}<div class="asr" dir="{direction}">{spans}</div>'


def transcribe(asr, upload, method):
    """Save the uploaded bytes to a temporary file, because the decoder reads files."""
    suffix = os.path.splitext(upload.name or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(upload.getvalue())
    try:
        return asr.transcribe(f.name, method="beam" if method == BEAM else "greedy")
    finally:
        os.remove(f.name)


def show(result):
    if not result["text"]:
        st.warning("No speech was recognised. Try again closer to the microphone.")
        return
    st.markdown(render(result["text"]), unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Confidence", f"{result['confidence']:.0%}")
    b.metric("Latin-script words", f"{result['scripts'].count('latin')} of {len(result['scripts'])}")
    c.metric("Processing time", f"{result['seconds']:.1f} s", help=f"for {result['audio_seconds']:.1f} s of audio")
    with st.expander("Alternative hypotheses"):
        st.dataframe([{"Segment": f"{s['start']:.1f}-{s['end']:.1f} s", "Rank": i + 1, "Hypothesis": text,
                       "Score": f"{p:.0%}"}
                      for s in result["segments"] for i, (text, p) in enumerate(s["alternatives"])])
    st.text_area("Plain text (to copy)", result["text"])


def main():
    st.set_page_config(page_title="Multilingual Arabic ASR")
    st.title("One model for Arabic dialects, English and French")
    st.write("Record or upload speech. No language or dialect needs to be chosen. Latin-script words are highlighted.")
    join_model_parts(RELEASE)
    if not os.path.exists(os.path.join(RELEASE, "model.pt")):
        st.error(f"No trained model found in '{RELEASE}'. Put the release folder from the training run next to app.py.")
        st.stop()
    asr = load_model(RELEASE)
    source = st.radio("Input", ["Microphone", "Upload a file"], horizontal=True)
    if source == "Microphone":
        audio = st.audio_input("Record your voice")
    else:
        audio = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
        if audio:
            st.audio(audio)
    method = st.radio("Decoding", [BEAM, GREEDY], horizontal=True)
    if st.button("Transcribe", type="primary", disabled=audio is None):
        try:
            with st.spinner("Transcribing..."):
                result = transcribe(asr, audio, method)
        except Exception as e:
            st.error(f"This audio could not be processed: {e}")
        else:
            show(result)


if __name__ == "__main__":
    main()
