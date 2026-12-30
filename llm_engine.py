# llm_engine.py
# Handles all Ollama LLM calls: explainability, suggestions, feedback,
# career coaching, bias detection, job-fit classification

import ollama
from config import LLM_MODEL, JOB_FIT_THRESHOLDS


def ollama_generate(prompt: str, system: str = "") -> str:
    """Shared wrapper for all LLM calls through Ollama."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(model=LLM_MODEL, messages=messages)
    return response["message"]["content"].strip()


# ---------------------------------------------------------
# EXPLAINABILITY
# ---------------------------------------------------------

def explain_match(resume_data: dict, jd_data: dict, score_data: dict) -> str:
    system = (
        "You are an Explainable AI assistant for resume evaluation. "
        "Explain match scores clearly and concisely, referencing specific "
        "resume and job description content. Avoid generic statements."
    )
    prompt = f"""
Resume Skills: {resume_data.get('skills')}
Resume Experience: {resume_data.get('experience')}
Resume Projects: {resume_data.get('projects')}

JD Required Skills: {jd_data.get('required_skills')}
JD Experience Required: {jd_data.get('experience_required')}

Section Scores: {score_data.get('section_scores')}
Overall Score: {score_data.get('overall_score')}

Explain WHY the candidate received this score. Reference specific overlaps
and gaps between the resume and job description. Keep it under 200 words.
"""
    return ollama_generate(prompt, system)


# ---------------------------------------------------------
# RESUME IMPROVEMENT SUGGESTIONS
# ---------------------------------------------------------

def suggest_resume_improvements(resume_data: dict, jd_data: dict) -> str:
    system = (
        "You are a professional resume writer. Rewrite weak, vague resume "
        "statements into strong, achievement-focused, quantifiable statements "
        "aligned with the target job description."
    )
    prompt = f"""
Resume Experience/Projects section:
{resume_data.get('experience')}
{resume_data.get('projects')}

Target Job Description:
{jd_data.get('raw_text')}

Suggest 3-5 improved, achievement-focused rewrites of weak resume bullet points.
Format as a numbered list: Original -> Improved.
"""
    return ollama_generate(prompt, system)


# ---------------------------------------------------------
# RECRUITER FEEDBACK
# ---------------------------------------------------------

def recruiter_feedback(resume_data: dict, jd_data: dict) -> str:
    system = (
        "You are an experienced technical recruiter. Provide direct, honest, "
        "constructive feedback on this resume as if reviewing it for a real job application."
    )
    prompt = f"""
Resume Summary:
Skills: {resume_data.get('skills')}
Experience: {resume_data.get('experience')}
Projects: {resume_data.get('projects')}
Education: {resume_data.get('education')}

Job Description:
{jd_data.get('raw_text')}

Give recruiter-style feedback: strengths, weaknesses, and what would make this
candidate more competitive for the role. Keep it under 200 words.
"""
    return ollama_generate(prompt, system)


# ---------------------------------------------------------
# CAREER COACHING
# ---------------------------------------------------------

def career_coaching(resume_data: dict, jd_data: dict) -> str:
    system = (
        "You are an AI career coach. Recommend specific certifications, skills "
        "to learn, and a short-term development plan based on the candidate's "
        "current profile and the target job description."
    )
    prompt = f"""
Candidate Skills: {resume_data.get('skills')}
Missing/Required Skills from JD: {jd_data.get('required_skills')}

Provide:
1. Top 3 skill gaps to address
2. Recommended certifications or courses
3. A 3-month improvement roadmap
Keep the response structured and concise.
"""
    return ollama_generate(prompt, system)


# ---------------------------------------------------------
# BIAS & WEAK LANGUAGE DETECTION
# ---------------------------------------------------------

def detect_bias_and_weak_language(resume_text: str) -> str:
    system = (
        "You are a resume language auditor. Identify weak action verbs, "
        "informal phrasing, gender-coded or biased language, and unprofessional "
        "wording in the given resume text."
    )
    prompt = f"""
Resume Text:
{resume_text}

List specific instances of:
- Weak action verbs (with stronger alternatives)
- Informal or unprofessional language
- Gender-biased or non-inclusive wording

Format as a short bulleted list. If none found in a category, say "None found".
"""
    return ollama_generate(prompt, system)


# ---------------------------------------------------------
# JOB FIT CLASSIFICATION
# ---------------------------------------------------------

def classify_job_fit(overall_score: float) -> str:
    """Rule-based classification using thresholds from config (fast, no LLM needed)."""
    for label, threshold in JOB_FIT_THRESHOLDS.items():
        if overall_score >= threshold:
            return label
    return "Poor Fit"


def classify_job_fit_with_reasoning(overall_score: float, score_data: dict) -> str:
    """Optional LLM-backed version that also explains the fit category."""
    label = classify_job_fit(overall_score)
    system = "You are a career advisor summarizing job fit results."
    prompt = f"""
Overall Match Score: {overall_score}
Section Scores: {score_data.get('section_scores')}
Assigned Category: {label}

In 2-3 sentences, explain what this job fit category means for the candidate
and whether they should apply.
"""
    reasoning = ollama_generate(prompt, system)
    return f"{label}\n\n{reasoning}"