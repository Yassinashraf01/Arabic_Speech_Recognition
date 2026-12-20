"""Streamlit demo for the fine-tuned Whisper model (Paper 3).

    streamlit run whisper_app.py        # opens http://localhost:8501

The weights are read from ./model, or from the folder in the WHISPER_MODEL variable.
"""
import html
import os
import tempfile

import streamlit as st

from models.whisper_backend import WhisperTranscriber

MODEL_DIR = os.environ.get("WHISPER_MODEL", "model")
GREEDY, BEAM = "Greedy (fast, shows confidence)", "Beam search, 5 beams (slower)"
CSS = """<style>
.asr {font-size:1.5rem; line-height:2.3; padding:16px; border:1px solid #8884; border-radius:8px}
</style>"""


@st.cache_resource(show_spinner="Loading the model...")
def load_model(folder):
    """Streamlit reruns this file on every click; the cache keeps one model in memory."""
    return WhisperTranscriber(folder)


def transcribe(asr, upload, method, trim):
    suffix = os.path.splitext(upload.name or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(upload.getvalue())
    try:
        return asr.transcribe(f.name, num_beams=5 if method == BEAM else 1, trim_repeats=trim)
    finally:
        os.remove(f.name)


def show(result):
    if not result["text"]:
        st.warning("No speech was recognised. Try again closer to the microphone.")
        return
    st.markdown(f'{CSS}<div class="asr" dir="rtl">{html.escape(result["text"])}</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    conf = result["confidence"]
    a.metric("Confidence", f"{conf:.0%}" if conf is not None else "n/a",
             help="Average probability of the chosen words. Only shown for greedy decoding.")
    b.metric("Audio length", f"{result['audio_seconds']:.1f} s")
    c.metric("Processing time", f"{result['seconds']:.1f} s")
    st.text_area("Plain text (to copy)", result["text"])


def main():
    st.set_page_config(page_title="Arabic dialect ASR (Whisper)")
    st.title("Arabic dialect speech recognition")
    st.write("Whisper-small fine-tuned on dialectal Arabic (Casablanca). "
             "Record or upload speech; no dialect needs to be chosen.")
    if not os.path.exists(os.path.join(MODEL_DIR, "model.safetensors")):
        st.error(f"No model found in '{MODEL_DIR}'. Put the fine-tuned weights in that folder.")
        st.stop()
    asr = load_model(MODEL_DIR)
    source = st.radio("Input", ["Microphone", "Upload a file"], horizontal=True)
    if source == "Microphone":
        audio = st.audio_input("Record your voice")
    else:
        audio = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
        if audio:
            st.audio(audio)
    method = st.radio("Decoding", [GREEDY, BEAM], horizontal=True)
    trim = st.checkbox("Trim repeated words", value=True,
                       help="Hides the repetition loops Whisper sometimes produces. Not used in the reported WER.")
    if st.button("Transcribe", type="primary", disabled=audio is None):
        try:
            with st.spinner("Transcribing..."):
                result = transcribe(asr, audio, method, trim)
        except Exception as e:
            st.error(f"This audio could not be processed: {e}")
        else:
            show(result)
    with st.expander("About this model and its results"):
        st.write("Model: openai/whisper-small, fine-tuned on about 7 hours of Casablanca speech "
                 "(8 Arabic dialects), epoch-2 checkpoint. On the Casablanca test set (6,818 clips), "
                 "normalized WER averaged over dialects fell from 83.5 (zero-shot) to 65.4, "
                 "and CER from 43.1 to 27.7. North African dialects remain the hardest.")


if __name__ == "__main__":
    main()
