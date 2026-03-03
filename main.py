"""
Resume Screening System
Ranks resumes against a job description using TF-IDF + Cosine Similarity
and keyword matching.

Author: AI Portfolio Project
Python: 3.10+
"""

import os
import re
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/resume_screening.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RESUMES_DIR = Path("resumes")
REPORTS_DIR = Path("reports")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def setup_directories() -> None:
    for d in [RESUMES_DIR, REPORTS_DIR, Path("logs")]:
        d.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Lowercase, remove special characters, and normalize whitespace.

    Args:
        text: Raw resume or JD text.

    Returns:
        Cleaned text string.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Resume Loading
# ---------------------------------------------------------------------------
def load_resumes_from_dir(directory: Path) -> dict[str, str]:
    """
    Load all .txt resume files from a directory.

    Args:
        directory: Path to folder containing resume .txt files.

    Returns:
        Dict mapping filename → raw text content.
    """
    resumes = {}
    for file in directory.glob("*.txt"):
        try:
            text = file.read_text(encoding="utf-8", errors="ignore")
            resumes[file.name] = text
            logger.info("Loaded resume: %s (%d chars)", file.name, len(text))
        except Exception as exc:
            logger.error("Failed to read %s: %s", file.name, exc)
    if not resumes:
        logger.warning("No .txt resume files found in: %s", directory)
    return resumes


# ---------------------------------------------------------------------------
# Keyword Matching
# ---------------------------------------------------------------------------
def extract_keyword_hits(text: str, keywords: list[str]) -> tuple[int, list[str]]:
    """
    Count how many required keywords appear in the text.

    Args:
        text: Cleaned resume text.
        keywords: List of required skill/keyword strings.

    Returns:
        Tuple of (hit_count, matched_keywords).
    """
    found = [kw for kw in keywords if kw.lower() in text.lower()]
    return len(found), found


# ---------------------------------------------------------------------------
# Scoring Engine
# ---------------------------------------------------------------------------
class ResumeScreener:
    """
    Ranks resumes against a job description using:
      1. TF-IDF cosine similarity (semantic match)
      2. Keyword hit rate (explicit skill matching)
      3. Combined weighted score
    """

    def __init__(
        self,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.4,
    ):
        """
        Args:
            semantic_weight: Weight for TF-IDF cosine similarity (0-1).
            keyword_weight: Weight for keyword match rate (0-1).
        """
        if abs(semantic_weight + keyword_weight - 1.0) > 1e-6:
            raise ValueError("Weights must sum to 1.0")
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        logger.info("ResumeScreener initialized (semantic=%.1f, keyword=%.1f)",
                    semantic_weight, keyword_weight)

    def screen(
        self,
        job_description: str,
        resumes: dict[str, str],
        required_keywords: Optional[list[str]] = None,
        top_n: int = 5,
    ) -> pd.DataFrame:
        """
        Score and rank all provided resumes.

        Args:
            job_description: Full job description text.
            resumes: Dict of {filename: raw_text}.
            required_keywords: List of must-have skills to check.
            top_n: Number of top candidates to return.

        Returns:
            DataFrame of ranked candidates with scores.
        """
        if not resumes:
            logger.error("No resumes provided for screening.")
            return pd.DataFrame()

        required_keywords = required_keywords or []
        clean_jd = clean_text(job_description)
        names = list(resumes.keys())
        clean_resumes = [clean_text(text) for text in resumes.values()]

        # -- TF-IDF Cosine Similarity --
        corpus = [clean_jd] + clean_resumes
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        jd_vector = tfidf_matrix[0]
        resume_vectors = tfidf_matrix[1:]
        cosine_scores = cosine_similarity(jd_vector, resume_vectors)[0]

        # -- Keyword Matching --
        keyword_scores = []
        keyword_details = []
        for raw_text in resumes.values():
            hit_count, matched = extract_keyword_hits(raw_text, required_keywords)
            rate = hit_count / len(required_keywords) if required_keywords else 1.0
            keyword_scores.append(rate)
            keyword_details.append(matched)

        # -- Combined Score --
        combined_scores = (
            self.semantic_weight * np.array(cosine_scores) +
            self.keyword_weight * np.array(keyword_scores)
        )

        results = pd.DataFrame({
            "Resume": names,
            "Cosine_Similarity": np.round(cosine_scores, 4),
            "Keyword_Match_Rate": np.round(keyword_scores, 4),
            "Combined_Score": np.round(combined_scores, 4),
            "Matched_Keywords": [", ".join(kws) for kws in keyword_details],
        }).sort_values("Combined_Score", ascending=False).reset_index(drop=True)

        results.index += 1  # Rank starts at 1
        results.index.name = "Rank"

        logger.info("Screening complete. Top candidate: %s (%.4f)",
                    results.iloc[0]["Resume"], results.iloc[0]["Combined_Score"])
        return results.head(top_n)


# ---------------------------------------------------------------------------
# Sample Data Generator
# ---------------------------------------------------------------------------
def create_sample_resumes() -> None:
    """Create demo resume .txt files for testing."""
    samples = {
        "alice_ml_engineer.txt": """
            Alice Smith | alice@email.com | linkedin.com/in/alicesmith
            Skills: Python, TensorFlow, PyTorch, Scikit-learn, SQL, Docker, AWS, MLflow
            Experience: 4 years as Machine Learning Engineer at DataCorp.
            Built production recommendation systems using deep learning.
            Deployed models using FastAPI and Docker on AWS ECS.
            Education: M.S. Computer Science, Stanford University.
        """,
        "bob_data_analyst.txt": """
            Bob Jones | bob@email.com
            Skills: Excel, Tableau, SQL, Power BI, Python basics
            Experience: 2 years as Data Analyst at RetailCo.
            Created dashboards and monthly reports. No ML experience.
            Education: B.S. Business Analytics, State University.
        """,
        "carol_ai_researcher.txt": """
            Carol Kim | carol@email.com | github.com/carolkim
            Skills: Python, PyTorch, NLP, Transformers, BERT, GPT, Research Publications
            Experience: 3 years PhD research in NLP at MIT AI Lab.
            Published papers on large language models and fine-tuning.
            Familiar with MLOps tools and cloud deployment.
            Education: PhD Computer Science (ongoing), MIT.
        """,
        "dave_backend_dev.txt": """
            Dave Patel | dave@email.com
            Skills: Java, Spring Boot, Kubernetes, PostgreSQL, REST APIs
            Experience: 5 years backend development. Strong system design skills.
            No machine learning or data science background.
            Education: B.E. Information Technology, VIT University.
        """,
    }

    RESUMES_DIR.mkdir(exist_ok=True)
    for filename, content in samples.items():
        fpath = RESUMES_DIR / filename
        if not fpath.exists():
            fpath.write_text(content.strip(), encoding="utf-8")
            logger.info("Created sample resume: %s", filename)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Entry point."""
    import argparse

    setup_directories()

    parser = argparse.ArgumentParser(description="AI Resume Screening System")
    parser.add_argument("--jd", type=str, default=None,
                        help="Job description text as a string. Uses built-in sample if omitted.")
    parser.add_argument("--resumes-dir", type=str, default=str(RESUMES_DIR),
                        help="Directory containing resume .txt files.")
    parser.add_argument("--top", type=int, default=5, help="Number of top candidates to show.")
    parser.add_argument("--semantic-weight", type=float, default=0.6, help="Weight for cosine similarity.")
    parser.add_argument("--keyword-weight", type=float, default=0.4, help="Weight for keyword match.")
    args = parser.parse_args()

    create_sample_resumes()

    job_description = args.jd or """
        We are looking for a Machine Learning Engineer with strong Python skills.
        Must have experience with TensorFlow or PyTorch, model deployment, Docker, and AWS.
        Knowledge of NLP, deep learning, and MLOps tools (MLflow, FastAPI) is a plus.
        Minimum 3 years of industry experience. M.S. or PhD in Computer Science preferred.
    """

    required_keywords = [
        "python", "tensorflow", "pytorch", "docker", "aws", "mlops",
        "machine learning", "deep learning", "nlp", "fastapi",
    ]

    resumes = load_resumes_from_dir(Path(args.resumes_dir))

    screener = ResumeScreener(
        semantic_weight=args.semantic_weight,
        keyword_weight=args.keyword_weight,
    )
    results = screener.screen(job_description, resumes, required_keywords, top_n=args.top)

    if results.empty:
        logger.error("No results to display.")
        return

    print("\n" + "=" * 70)
    print("  RESUME SCREENING RESULTS")
    print("=" * 70)
    print(results.to_string())
    print("=" * 70)

    # Save report
    report_path = REPORTS_DIR / "screening_results.csv"
    results.to_csv(report_path)
    logger.info("Report saved: %s", report_path)


if __name__ == "__main__":
    main()
