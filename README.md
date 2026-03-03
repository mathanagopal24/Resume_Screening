# 📄 AI Resume Screening System

## Overview
An intelligent resume screening tool that ranks candidates against a job description using **TF-IDF cosine similarity** for semantic matching and **keyword hit rate** for skill alignment. Generates a ranked CSV report.

## ✨ Features
- 📐 TF-IDF cosine similarity (semantic matching)
- 🔑 Keyword hit rate scoring (required skills)
- ⚖️ Configurable weighted combined score
- 📋 Ranked CSV report output
- 🗂️ Batch processing of `.txt` resume files
- 🧪 Sample resumes auto-generated for demo

## 🛠️ Tech Stack
| Component         | Technology              |
|-------------------|-------------------------|
| Feature Extraction | TF-IDF (Scikit-learn)  |
| Similarity Metric | Cosine Similarity       |
| Data Handling     | Pandas, NumPy           |
| Language          | Python 3.10+            |

## 📦 Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 📁 Adding Resumes
Place `.txt` resume files in the `resumes/` folder:
```
resumes/
├── alice_ml_engineer.txt
├── bob_data_analyst.txt
└── carol_researcher.txt
```

## 🚀 How to Run

```bash
# Run with sample data
python main.py

# Custom job description
python main.py --jd "We need a Python developer with Django and PostgreSQL experience."

# Custom weights
python main.py --semantic-weight 0.7 --keyword-weight 0.3

# Show top 3 only
python main.py --top 3
```

## 📄 Sample Output
```
======================================================================
  RESUME SCREENING RESULTS
======================================================================
Rank  Resume                     Cosine  Keyword  Combined  Matched
1     carol_ai_researcher.txt    0.8231  1.0000   0.8939    Python, PyTorch...
2     alice_ml_engineer.txt      0.7854  0.9000   0.8312    Python, TF...
3     bob_data_analyst.txt       0.3210  0.2000   0.2726    Python
```

## 🔮 Future Improvements
- [ ] PDF resume parsing (PyMuPDF)
- [ ] BERT sentence embeddings for deeper semantic matching
- [ ] Web UI with drag-and-drop upload
- [ ] ATS score with actionable resume feedback
- [ ] LinkedIn profile import
