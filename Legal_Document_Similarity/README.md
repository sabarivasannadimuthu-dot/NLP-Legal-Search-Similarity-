# ⚖️ Legal Document Similarity Engine (NLP Web App)

An enterprise-grade **Legal Document Similarity & Semantic Intelligence Web App** built with **FastAPI**, **Word2Vec (300D Skip-Gram)**, and **TF-IDF weighted embeddings**.

Trained and indexed on **21,073 legal contract clauses** across **42 legal categories** (Payment, Base Salary, Confidentiality, Indemnification, Investment, Termination, etc.).

---

## 🌟 Key Features

1. **🔍 Semantic Clause Search Engine**:
   - Query contract provisions or covenants in natural language.
   - Combines TF-IDF token weights with domain-tuned Word2Vec 300D embeddings.
   - Filters by Top-K (1–50), Minimum Similarity Threshold (0–100%), and Clause Category.
   - Transparent NLP breakdown showing matched vocabulary tokens and Out-of-Vocabulary (OOV) terms.
   - Export search results to **CSV** or **JSON** with 1 click.

2. **⚖️ Direct Pairwise Clause Comparator**:
   - Compares Document A vs. Document B (e.g., standard template vs. contractor redline).
   - Computes Cosine Similarity, Cosine Distance, and Jaccard Lexical Overlap.
   - Highlights shared legal keywords and displays an automated semantic equivalence verdict.

3. **🧠 Word2Vec Semantic Vector Space Explorer**:
   - Explore nearest semantic neighbors for any legal term (e.g. `tenant`, `indemnify`, `breach`, `confidential`, `salary`, `arbitration`).
   - Visualizes similarity scores in the 300D embedding manifold.

4. **📊 Corpus Analytics & Statistics**:
   - Live interactive Chart.js visualization of clause category distributions across all 21,073 documents.
   - Comprehensive model architecture and training hyperparameters overview.

5. **⚡ Developer Hub & Interactive Swagger Docs**:
   - Interactive OpenAPI documentation available at `/docs` and Redoc at `/redoc`.
   - Ready-to-use cURL and Python `requests` client snippets.

---

## 🚀 Quick Start (Running on Localhost)

### 1. VS Code Terminal Commands

Open the project folder in VS Code:
```powershell
code "c:\Users\acer\Downloads\ProITBridge\NLP\NLP chaapter 2 with projects\NLP (project 4 )document similarity\Legal_Document_Similarity"
```

In the VS Code Terminal (`Ctrl + ~`):
```powershell
# Step 1: Activate the Virtual Environment
.\.venv\Scripts\Activate.ps1

# Step 2: Start the FastAPI Server with Uvicorn
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

### 2. One-Click Runners
- **Windows Batch**: Double-click `run.bat`
- **PowerShell**: Run `.\run.ps1`

### 3. Open in Browser
- **Web Application UI**: [http://127.0.0.1:8000](http://127.0.0.1:8000) or [http://localhost:8000](http://localhost:8000)
- **Interactive Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 🛠️ Project Architecture

```
Legal_Document_Similarity/
├── app.py                     # Production FastAPI backend (search, compare, word-sim, UI)
├── templates/
│   └── index.html             # High-end, responsive Legal-Tech single-page web app
├── models/
│   ├── legal_word2vec.model   # Fine-tuned Word2Vec model (300D, Skip-gram, window 5)
│   ├── tfidf_vectorizer.joblib# Fitted TF-IDF vectorizer (13,339 features)
│   ├── legal_document_vectors.npy # Precomputed (21073, 300) float32 embeddings
│   ├── legal_documents.csv    # 21,073 classified contract clauses
│   └── model_config.json      # Training hyperparameters & metadata
├── run.bat                    # 1-Click Windows Batch launcher
├── run.ps1                    # 1-Click PowerShell launcher
├── requirements.txt           # Dependencies
└── README.md                  # Project documentation
```

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the interactive Web Application UI |
| `POST` | `/api/search` | Semantic search across 21,073 documents with filters |
| `POST` | `/api/compare` | Pairwise comparison between Document A and Document B |
| `GET` | `/api/word-similarity` | Word2Vec semantic neighbors lookup |
| `GET` | `/api/clause-types` | List of 42 clause categories with counts |
| `GET` | `/api/dataset-info` | Corpus & model hyperparameter statistics |
| `GET` | `/api/health` | Health check verification |

---

## 💡 Python Example Request

```python
import requests

url = "http://127.0.0.1:8000/api/search"
payload = {
    "clause_text": "The tenant shall pay the monthly rent to the landlord on the first day of every month.",
    "top_k": 3
}

response = requests.post(url, json=payload)
data = response.json()

print(f"Retrieved {data['total_results']} matches in {data['execution_time_ms']}ms:")
for match in data["results"]:
    print(f"[{match['similarity_percentage']}%] {match['clause_type']}")
    print(match["clause_text"])
    print("-" * 60)
```
