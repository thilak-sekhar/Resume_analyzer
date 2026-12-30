# Resume Analyzer

A Python-based Resume Analyzer that uses **Ollama** to process and analyze resumes with a locally running Large Language Model (LLM).

The application allows users to upload a resume in PDF format and uses an LLM to extract and evaluate relevant information from the document.

## Features

- Upload resumes in PDF format.
- Process resume content using Python.
- Analyze resume information using a locally hosted LLM.
- Generate analysis results through Ollama.
- Run the language model locally without depending on paid cloud-based LLM APIs.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM Runtime | Ollama |
| Language Model | qwen3:8b |
| Application | Python |
| Document Format | PDF |

## Project Structure

```text
resume-analyzer/
│
├── app.py              # Application entry point
├── config.py           # Configuration settings
├── llm_engine.py       # Ollama LLM integration
├── pipeline.py         # Resume processing pipeline
├── structure.py        # Project structure utility
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
│
├── temp_uploads/       # Temporary uploaded resume files
│
└── .gitignore          # Files excluded from Git
```

## Prerequisites

Make sure the following are installed:

- Python 3.10 or later
- [Ollama](https://ollama.com/)
- Git

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/thilak-sekhar/Resume_analyzer
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Run Ollama

Download and install Ollama from:

https://ollama.com/

Start the Ollama service and download the model configured in `config.py`.

```bash
ollama pull qwen3:8b
```

To test any another model, use the configuration:

```bash
ollama pull <model_name>
```

Make sure the model name in project configuration matches the model available in Ollama.

### 5. Run the Application

```bash
python app.py
```

## How It Works

1. **Resume Upload:** The user provides a resume in PDF format.
2. **Document Processing:** The application processes the uploaded resume and prepares its content for analysis.
3. **LLM Integration:** The processed content is passed to the locally running Ollama model.
4. **Resume Analysis:** The LLM analyzes the provided resume content.
5. **Output Generation:** The application returns the generated analysis.

## Local LLM Integration

This project uses Ollama to run the language model locally.

Instead of sending resume information to an external cloud-based LLM API, the application communicates with the locally running Ollama service. This provides local model execution and reduces dependence on external LLM API services.

## Configuration

Model and application settings are maintained in:

```text
config.py
```

Ensure that the Ollama model configured in the application is installed and available before running the project.

## Future Improvements

- Add job-description matching.
- Provide resume improvement recommendations.
- Include skill and experience gap analysis.
- Support additional document formats.
- Add structured resume scoring and evaluation.

## License

This project is available for educational and development purposes.
