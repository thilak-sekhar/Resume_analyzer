# app.py
# Streamlit frontend + pipeline orchestration (entry point)

import os
import streamlit as st

from config import TEMP_UPLOAD_DIR
from pipeline import parse_resume, parse_job_description, compute_scores
from llm_engine import (
    explain_match,
    suggest_resume_improvements,
    recruiter_feedback,
    career_coaching,
    detect_bias_and_weak_language,
    classify_job_fit_with_reasoning,
)

os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="Explainable Resume Analyzer", layout="wide")

st.title("Explainable AI-Powered Resume Analysis & Career Guidance Framework")
st.caption("Semantic Matching + Local LLM (Ollama) — Fully Private, Runs Locally")

# ---------------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    uploaded_resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

with col2:
    jd_text = st.text_area("Paste Job Description", height=300)

analyze_clicked = st.button("Analyze Resume", type="primary")

# ---------------------------------------------------------
# PIPELINE EXECUTION
# ---------------------------------------------------------

if analyze_clicked:
    if not uploaded_resume or not jd_text.strip():
        st.warning("Please upload a resume and paste a job description.")
        st.stop()

    # Save uploaded PDF temporarily
    resume_path = os.path.join(TEMP_UPLOAD_DIR, uploaded_resume.name)
    with open(resume_path, "wb") as f:
        f.write(uploaded_resume.getbuffer())

    with st.spinner("Parsing resume..."):
        resume_data = parse_resume(resume_path)

    with st.spinner("Parsing job description..."):
        jd_data = parse_job_description(jd_text)

    with st.spinner("Computing semantic match scores..."):
        score_data = compute_scores(resume_data, jd_data)

    # ---------------------------------------------------------
    # DASHBOARD
    # ---------------------------------------------------------

    st.divider()
    st.header("Match Results")

    m1, m2 = st.columns([1, 2])
    with m1:
        st.metric("Overall Match Score", f"{score_data['overall_score']}%")

    with m2:
        st.subheader("Section-wise Scores")
        for section, score in score_data["section_scores"].items():
            st.write(f"**{section.capitalize()}**: {score}%")
            st.progress(min(int(score), 100))

    with st.spinner("Classifying job fit..."):
        job_fit = classify_job_fit_with_reasoning(score_data["overall_score"], score_data)
    st.subheader("Job Fit Category")
    st.info(job_fit)

    st.divider()
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Explainability", "Resume Suggestions", "Recruiter Feedback", "Career Coaching"]
    )

    with tab1:
        with st.spinner("Generating explanation..."):
            explanation = explain_match(resume_data, jd_data, score_data)
        st.write(explanation)

    with tab2:
        with st.spinner("Generating resume improvement suggestions..."):
            suggestions = suggest_resume_improvements(resume_data, jd_data)
        st.write(suggestions)

        with st.spinner("Analyzing resume language..."):
            bias_report = detect_bias_and_weak_language(resume_data.get("raw_text", ""))
        st.subheader("Language & Bias Audit")
        st.write(bias_report)

    with tab3:
        with st.spinner("Generating recruiter feedback..."):
            feedback = recruiter_feedback(resume_data, jd_data)
        st.write(feedback)

    with tab4:
        with st.spinner("Generating career coaching advice..."):
            coaching = career_coaching(resume_data, jd_data)
        st.write(coaching)

    # Clean up temp file
    try:
        os.remove(resume_path)
    except OSError:
        pass