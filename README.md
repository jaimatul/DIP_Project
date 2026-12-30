# Agentic Binarization for Degraded Bengali Documents

A Digital Image Processing Lab project focused on improving the binarization of degraded Bengali documents and evaluating their OCR performance. The project compares four approaches: Fixed Thresholding, Background-Normalized Otsu, a Rule-Based Agent, and a Gemini-Orchestrated LangGraph Pipeline.

## Project Structure

| File / Folder | Description |
|---|---|
| `assets/` | Figures, diagrams, and visual samples |
| `dibco/` | DIBCO / H-DIBCO evaluation datasets and manifests |
| `src/` | Reusable image processing tools and agent modules |
| `synthetic_bengali/` | Synthetic Bengali document variants and transcripts |
| `01_dibco_prepare.ipynb` | Dataset verification and index preparation |
| `02_dip_tools.ipynb` | Core image processing tools and baseline tests |
| `03_agent.ipynb` | LangGraph workflow and agent implementations |
| `04_evaluation.ipynb` | Benchmark evaluation, metrics, and visualizations |
| `05_app.py` | Streamlit application for interactive demonstrations |
| `data_index.csv` | Dataset manifest and index |
| `dataset_readiness.json` | Dataset integrity and split readiness report |
| `.gitignore` | Excludes secrets, virtual environments, caches, and large files |

## Implementation Overview

### 1. Dataset Preparation

`01_dibco_prepare.ipynb` verifies image-mask pairs, prepares dataset splits, and checks dataset integrity and readiness.

### 2. Image Processing Tools

`02_dip_tools.ipynb` and `src/` implement the core image processing methods:

- Illumination estimation and background normalization
- Otsu, Sauvola, and Niblack thresholding
- Median denoising and morphological closing
- Stroke and connected-component analysis

### 3. Agent-Based Binarization

`03_agent.ipynb` implements a shared LangGraph workflow with failure checks and rollback mechanisms.

It compares two controllers:

- **Rule-Based Agent:** Uses predefined rules to control the processing workflow.
- **Gemini-Orchestrated Agent:** Uses Gemini to orchestrate processing decisions through the LangGraph pipeline.

The workflow avoids exposing raw image pixels or ground-truth data to the controller.

### 4. Evaluation

`04_evaluation.ipynb` evaluates the methods on held-out test sets using image quality, binarization, and OCR-related metrics.

### 5. Interactive Application

`05_app.py` provides a Streamlit interface for testing document images and inspecting saved experimental results.

## Quick Setup

### Requirements

- Python
- Tesseract OCR with the Bengali (`ben`) language pack
- Required Python packages listed below

### Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install numpy pandas pillow matplotlib jupyter streamlit langgraph langchain-core langchain-google-genai google-genai python-dotenv
```

Make sure Tesseract OCR is installed and the Bengali language pack is available before running OCR evaluations.

## Evaluation Scope

The project uses two datasets:

| Dataset | Matched Pairs / Variants | Development | Held-out Test |
|---|---:|---:|---:|
| DIBCO / H-DIBCO | 60 pairs | 30 | 30 |
| Synthetic Bengali | 90 variants from 30 source pages | 60 | 30 |

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| F-measure (FM) | Measures binarization accuracy |
| PSNR | Measures image reconstruction quality |
| DRD | Evaluates distance-based visual distortion |
| CER | Measures character recognition errors |
| WER | Measures word recognition errors |
| Oracle Regret | Measures the gap from the best available decision |

## Technologies Used

Python, OpenCV, NumPy, Pandas, Matplotlib, Jupyter Notebook, LangGraph, Gemini API, Streamlit, and Tesseract OCR.
