import io
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pdfminer.high_level as pdfminer
from docx import Document

# Free local embedding model (downloads once, ~90MB)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

# ── Text Extraction ──────────────────────────────────────────────
def extract_text(content: bytes, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        return pdfminer.extract_text(io.BytesIO(content))
    elif filename.lower().endswith(".docx"):
        doc = Document(io.BytesIO(content))
        return "\n".join([p.text for p in doc.paragraphs])
    return content.decode("utf-8", errors="ignore")

# ── Scoring Functions ────────────────────────────────────────────
def compute_context_similarity(resume_text: str, job_desc: str) -> float:
    emb1 = embedder.encode([resume_text])
    emb2 = embedder.encode([job_desc])
    score = float(cosine_similarity(emb1, emb2)[0][0])
    return round(score, 2)

def compute_keyword_score(resume_text: str, skills: str) -> float:
    keywords = [k.strip().lower() for k in skills.split(",")]
    resume_lower = resume_text.lower()
    matched = sum(1 for kw in keywords if kw in resume_lower)
    return round(matched / max(len(keywords), 1), 2)

def compute_impact_score(resume_text: str) -> float:
    impact_words = [
        "improved", "increased", "reduced", "led", "built",
        "designed", "achieved", "delivered", "managed", "optimized",
        "developed", "created", "launched", "automated", "saved"
    ]
    count = sum(resume_text.lower().count(w) for w in impact_words)
    return min(round(count / 10, 2), 1.0)

def ensemble_score(context: float, keyword: float, impact: float) -> float:
    return round((context * 0.45 + keyword * 0.35 + impact * 0.20) * 100, 1)

# ── Ollama Local LLM ─────────────────────────────────────────────
def rewrite_with_ollama(
    resume_text: str,
    job_title: str,
    skills: str,
    experience_level: str,
    industry: str
) -> str:
    prompt = f"""You are an expert resume writer and ATS optimization specialist.

Optimize the resume below for this target role:
- Job Title: {job_title}
- Industry: {industry}
- Experience Level: {experience_level}
- Required Skills: {skills}

Instructions:
1. Keep ALL facts accurate — do NOT invent experience or credentials
2. Add quantified impact statements where naturally possible
3. Use strong action verbs (built, led, designed, optimized, delivered)
4. Incorporate the required skills naturally where the candidate already has them
5. Make it ATS-friendly with relevant keywords
6. Keep formatting clean and professional
7. Return ONLY the improved resume text, no extra commentary

ORIGINAL RESUME:
{resume_text}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120  # give model up to 2 mins to respond
        )
        response.raise_for_status()
        return response.json().get("response", "No response from model.")
    except requests.exceptions.ConnectionError:
        return "ERROR: Ollama is not running. Please start it by running 'ollama serve' in a new Command Prompt."
    except Exception as e:
        return f"ERROR: {str(e)}"

# ── Main Pipeline ────────────────────────────────────────────────
def optimize_resume(
    content: bytes,
    filename: str,
    job_title: str,
    skills: str,
    experience_level: str,
    industry: str
) -> dict:
    resume_text = extract_text(content, filename)

    if not resume_text.strip():
        return {"error": "Could not extract text. Please use a .pdf, .docx, or .txt file."}

    job_desc = f"{job_title} requiring {skills} at {experience_level} level in {industry}"

    context_score = compute_context_similarity(resume_text, job_desc)
    keyword_score = compute_keyword_score(resume_text, skills)
    impact_score  = compute_impact_score(resume_text)
    match_score   = ensemble_score(context_score, keyword_score, impact_score)

    optimized_text = rewrite_with_ollama(
        resume_text, job_title, skills, experience_level, industry
    )

    return {
        "matched_job":              job_title,
        "context_similarity_score": context_score,
        "keyword_relevance_score":  keyword_score,
        "impact_score":             impact_score,
        "overall_match_score":      match_score,
        "optimized_resume":         optimized_text
    }