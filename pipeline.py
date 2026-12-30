# pipeline.py
# Handles: resume parsing, JD parsing, embeddings, FAISS matching, scoring

import os
import re
import fitz  # PyMuPDF
import spacy
import numpy as np
import faiss
import ollama

from config import EMBED_MODEL, SPACY_MODEL, SECTION_WEIGHTS

# Load spaCy model once
nlp = spacy.load(SPACY_MODEL)

# Common skill keywords list (can be expanded or loaded from a file)
COMMON_SKILLS = [
    "python", "java", "c++", "sql", "flask", "django", "react", "node.js",
    "aws", "azure", "docker", "kubernetes", "machine learning", "deep learning",
    "nlp", "tensorflow", "pytorch", "git", "rest api", "html", "css",
    "javascript", "linux", "excel", "power bi", "tableau", "pandas", "numpy"
]

SECTION_HEADERS = ["education", "experience", "projects", "skills",
                    "certifications", "summary", "objective"]


# ---------------------------------------------------------
# RESUME PARSING
# ---------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts raw text from a PDF resume using PyMuPDF."""
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text


def extract_email(text: str) -> str:
    match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    match = re.search(r"(\+?\d{1,3}[-.\s]?)?\d{10}", text)
    return match.group(0) if match else ""


def extract_name(text: str) -> str:
    """Naive heuristic: first non-empty line is usually the name."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines[0] if lines else "Unknown"


def split_into_sections(text: str) -> dict:
    """Splits resume text into sections based on common headers."""
    sections = {}
    lower_text = text.lower()
    positions = []

    for header in SECTION_HEADERS:
        idx = lower_text.find(header)
        if idx != -1:
            positions.append((idx, header))

    positions.sort(key=lambda x: x[0])

    for i, (idx, header) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        sections[header] = text[idx:end].strip()

    return sections


def extract_skills(text: str) -> list:
    text_lower = text.lower()
    found = [skill for skill in COMMON_SKILLS if skill in text_lower]
    return list(set(found))


def parse_resume(pdf_path: str) -> dict:
    """Main resume parsing function -> structured dict."""
    raw_text = extract_text_from_pdf(pdf_path)
    sections = split_into_sections(raw_text)

    resume_data = {
        "name": extract_name(raw_text),
        "email": extract_email(raw_text),
        "phone": extract_phone(raw_text),
        "skills": extract_skills(raw_text),
        "education": sections.get("education", ""),
        "experience": sections.get("experience", ""),
        "projects": sections.get("projects", ""),
        "certifications": sections.get("certifications", ""),
        "raw_text": raw_text,
    }
    return resume_data


# ---------------------------------------------------------
# JOB DESCRIPTION PARSING
# ---------------------------------------------------------

def parse_job_description(jd_text: str) -> dict:
    """Extracts required skills, keywords, experience, education from JD text."""
    doc = nlp(jd_text)
    text_lower = jd_text.lower()

    required_skills = [skill for skill in COMMON_SKILLS if skill in text_lower]

    exp_match = re.search(r"(\d+)\+?\s*(years|yrs)", text_lower)
    experience_required = exp_match.group(0) if exp_match else "Not specified"

    education_keywords = ["bachelor", "master", "b.tech", "m.tech", "phd", "degree"]
    education_required = [kw for kw in education_keywords if kw in text_lower]

    keywords = list(set([token.lemma_.lower() for token in doc
                          if token.pos_ in ("NOUN", "PROPN") and not token.is_stop]))

    jd_data = {
        "required_skills": required_skills,
        "experience_required": experience_required,
        "education_required": education_required,
        "keywords": keywords,
        "raw_text": jd_text,
    }
    return jd_data


# ---------------------------------------------------------
# EMBEDDINGS (via Ollama - nomic-embed-text)
# ---------------------------------------------------------

def get_embedding(text: str) -> np.ndarray:
    """Generates an embedding vector for a given text using Ollama."""
    if not text or not text.strip():
        text = " "
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(response["embedding"], dtype="float32")


def get_embeddings_batch(texts: list) -> np.ndarray:
    """Generates embeddings for a list of texts."""
    return np.array([get_embedding(t) for t in texts], dtype="float32")


# ---------------------------------------------------------
# FAISS SIMILARITY MATCHING
# ---------------------------------------------------------

def cosine_similarity_score(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computes cosine similarity between two vectors, returned as 0-100 score."""
    if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
        return 0.0
    sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    return float(max(0.0, min(1.0, sim)) * 100)


def semantic_match(resume_section_text: str, jd_section_text: str) -> float:
    """Compares one resume section to one JD section semantically."""
    vec1 = get_embedding(resume_section_text)
    vec2 = get_embedding(jd_section_text)
    return cosine_similarity_score(vec1, vec2)


def faiss_topk_similarity(query_text: str, candidate_texts: list, k: int = 3):
    """Uses FAISS to find top-k most similar candidate texts to a query."""
    if not candidate_texts:
        return []

    candidate_vecs = get_embeddings_batch(candidate_texts)
    dim = candidate_vecs.shape[1]

    index = faiss.IndexFlatIP(dim)  # inner product (use normalized vectors for cosine)
    faiss.normalize_L2(candidate_vecs)
    index.add(candidate_vecs)

    query_vec = get_embedding(query_text).reshape(1, -1)
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, min(k, len(candidate_texts)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append((candidate_texts[idx], float(score) * 100))
    return results


# ---------------------------------------------------------
# SCORING
# ---------------------------------------------------------

def compute_section_scores(resume_data: dict, jd_data: dict) -> dict:
    """Computes match score per section (skills, experience, projects, education)."""
    resume_skills_text = " ".join(resume_data.get("skills", []))
    jd_skills_text = " ".join(jd_data.get("required_skills", []))

    section_scores = {
        "skills": semantic_match(resume_skills_text, jd_skills_text),
        "experience": semantic_match(resume_data.get("experience", ""), jd_data.get("raw_text", "")),
        "projects": semantic_match(resume_data.get("projects", ""), jd_data.get("raw_text", "")),
        "education": semantic_match(resume_data.get("education", ""), " ".join(jd_data.get("education_required", []))),
    }
    return section_scores


def compute_overall_score(section_scores: dict) -> float:
    """Weighted overall score based on section weights defined in config."""
    total = 0.0
    for section, weight in SECTION_WEIGHTS.items():
        total += section_scores.get(section, 0.0) * weight
    return round(total, 2)


def compute_scores(resume_data: dict, jd_data: dict) -> dict:
    """Main scoring function -> returns section scores + overall score."""
    section_scores = compute_section_scores(resume_data, jd_data)
    overall_score = compute_overall_score(section_scores)

    return {
        "section_scores": {k: round(v, 2) for k, v in section_scores.items()},
        "overall_score": overall_score,
    }