# config.py
# Central configuration for models, paths, and thresholds

# ----- Ollama model names -----
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3:8b"

# ----- Ollama connection -----
OLLAMA_HOST = "http://localhost:11434"

# ----- Score thresholds for job-fit classification -----
JOB_FIT_THRESHOLDS = {
    "Excellent Fit": 85,
    "Good Fit": 70,
    "Moderate Fit": 50,
    "Poor Fit": 0,
}

# ----- Section weights for overall score -----
SECTION_WEIGHTS = {
    "skills": 0.4,
    "experience": 0.3,
    "projects": 0.2,
    "education": 0.1,
}

# ----- Temp storage -----
TEMP_UPLOAD_DIR = "temp_uploads"

# ----- spaCy model -----
SPACY_MODEL = "en_core_web_sm"