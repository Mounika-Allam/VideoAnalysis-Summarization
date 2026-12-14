import json
import os
import tempfile
from pathlib import Path

import streamlit as st

from video_processor import analyze_video
from qa_system import answer_question

st.set_page_config(
    page_title="AI Video Analysis & Summarization",
    page_icon="🎬",
    layout="wide",
)

st.markdown("""
<style>
.main {background: #f7f8fc;}
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
.hero {
    padding: 1.5rem 1.8rem; border-radius: 18px;
    background: linear-gradient(115deg, #182848, #4b6cb7);
    color: white; margin-bottom: 1.2rem;
}
.hero h1 {color: white; margin: 0;}
.hero p {color: #e7edff; margin: .45rem 0 0 0;}
.small-note {color: #64748b; font-size: .9rem;}
.event-card {
    padding: 1rem; border: 1px solid #e2e8f0;
    border-radius: 12px; background: white; margin-bottom: .7rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🎬 AI Video Analysis & Summarization</h1>
  <p>Understand video scenes, discover activities, generate chronological summaries,
  and ask questions about your video.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Analysis settings")
    segment_seconds = st.slider(
        "Seconds per analysis segment", min_value=4, max_value=15, value=8
    )
    max_segments = st.slider(
        "Maximum segments to analyze", min_value=2, max_value=20, value=8
    )
    st.caption("More segments can improve coverage but increase processing time.")
    st.divider()
    st.caption("Models are downloaded automatically on first use. An internet connection is required.")

uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"],
    help="Supported formats: MP4, AVI, MOV and MKV.",
)

if uploaded:
    suffix = Path(uploaded.name).suffix or ".mp4"
    video_bytes = uploaded.getvalue()

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("📹 Video preview")
        st.video(video_bytes)
        st.caption(f"File: {uploaded.name} · {len(video_bytes) / (1024 * 1024):.1f} MB")

    with right:
        st.subheader("🔍 Analyze video")
        st.write(
            "The application samples short clips, recognizes activities with "
            "VideoMAE, and describes representative frames with BLIP."
        )
        run = st.button("▶ Analyze video", type="primary", use_container_width=True)

    if run:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(video_bytes)
            temp_path = temp.name

        try:
            with st.status("Analyzing video. The first run may take longer while models download...", expanded=True) as status:
                progress = st.progress(0)
                results = analyze_video(
                    temp_path,
                    segment_seconds=segment_seconds,
                    max_segments=max_segments,
                    progress_callback=lambda value: progress.progress(value),
                )
                status.update(label="Video analysis completed!", state="complete", expanded=False)
            st.session_state["video_results"] = results
            st.session_state["video_name"] = uploaded.name
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.info(
                "Check your internet connection and installed packages. "
                "On CPU, model loading and analysis can take several minutes."
            )
        finally:
            try:
                os.remove(temp_path)
            except Exception:
                pass

if "video_results" in st.session_state:
    results = st.session_state["video_results"]
    st.divider()
    st.header("📊 Video analysis results")

    m1, m2, m3 = st.columns(3)
    m1.metric("Video duration", f"{results['duration']:.1f} sec")
    m2.metric("Analyzed segments", len(results["events"]))
    m3.metric("Recognition model", "VideoMAE")

    st.subheader("📝 Chronological summary")
    st.write(results["summary"])

    st.subheader("⏱️ Event timeline")
    for event in results["events"]:
        start = event["start"]
        end = event["end"]
        with st.container(border=True):
            st.markdown(f"**{start:.1f}s – {end:.1f}s**")
            st.markdown(f"**Detected activity:** {event['activity']}")
            st.markdown(f"**Frame description:** {event['caption']}")
            st.caption(f"VideoMAE confidence: {event['confidence']:.1%}")

    st.subheader("💬 Ask questions about this video")
    question = st.text_input(
        "Enter your question",
        placeholder="Example: What activity is happening in the video?"
    )
    if st.button("Get answer", disabled=not question.strip()):
        response = answer_question(question, results["events"])
        st.markdown("**Answer**")
        st.info(response)

    report = {
        "video": st.session_state.get("video_name", uploaded.name if uploaded else ""),
        "duration_seconds": results["duration"],
        "summary": results["summary"],
        "events": results["events"],
    }
    st.download_button(
        "⬇ Download analysis report (JSON)",
        data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name="video_analysis_report.json",
        mime="application/json",
    )

st.divider()
st.markdown(
    '<p class="small-note">Note: This is an AI-assisted analysis. '
    'Predictions and captions can be incorrect, especially for unusual actions, '
    'poor-quality footage, or scenes outside the models’ training data. '
    'Do not use the output as the sole basis for safety-critical decisions.</p>',
    unsafe_allow_html=True,
)
