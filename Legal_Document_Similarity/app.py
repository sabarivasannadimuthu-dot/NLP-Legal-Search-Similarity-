import re
import sys
import time
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. TEXT PREPROCESSING & UNPICKLING COMPATIBILITY
# --------------------------------------------------
def clean_and_tokenize(text: Any) -> List[str]:
    """
    Cleans and tokenizes input legal text by:
    - Lowercasing all characters
    - Replacing all non-alphabetical characters with spaces
    - Splitting on whitespace into individual tokens
    """
    text_str = str(text).lower()
    text_clean = re.sub(r"[^a-zA-Z\s]", " ", text_str)
    tokens = text_clean.split()
    return tokens


# Register into __main__ so joblib.load finds clean_and_tokenize reliably
# even when executed under Uvicorn reload workers or multiprocessing.
import __main__
__main__.clean_and_tokenize = clean_and_tokenize
if "__main__" in sys.modules:
    setattr(sys.modules["__main__"], "clean_and_tokenize", clean_and_tokenize)


# --------------------------------------------------
# 2. PROJECT DIRECTORIES & RESOURCE LOADING
# --------------------------------------------------
PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_FOLDER = PROJECT_FOLDER / "models"
TEMPLATES_FOLDER = PROJECT_FOLDER / "templates"

print("[NLP Engine] Loading Word2Vec model...")
word2vec_model = Word2Vec.load(str(MODEL_FOLDER / "legal_word2vec.model"))

print("[NLP Engine] Loading TF-IDF vectorizer...")
tfidf_vectorizer = joblib.load(MODEL_FOLDER / "tfidf_vectorizer.joblib")

print("[NLP Engine] Loading document vectors...")
legal_document_vectors = np.load(MODEL_FOLDER / "legal_document_vectors.npy")

print("[NLP Engine] Loading legal documents dataset...")
legal_dataset = pd.read_csv(MODEL_FOLDER / "legal_documents.csv")

# Load model configuration if present
model_config_file = MODEL_FOLDER / "model_config.json"
if model_config_file.exists():
    with open(model_config_file, "r", encoding="utf-8") as f:
        model_config = json.load(f)
else:
    model_config = {
        "project_name": "Legal Document Similarity",
        "algorithm": "Fine-tuned Word2Vec + TF-IDF Weighted Average",
        "similarity_method": "Cosine Similarity",
        "vector_size": int(legal_document_vectors.shape[1]),
        "number_of_documents": len(legal_dataset),
        "number_of_unique_words": len(word2vec_model.wv)
    }

# --------------------------------------------------
# 3. VECTOR VALIDATION & NORMALIZATION FOR HIGH SPEED
# --------------------------------------------------
if len(legal_dataset) != len(legal_document_vectors):
    raise ValueError("Dataset rows and document vectors count do not match.")

if legal_document_vectors.ndim != 2:
    raise ValueError("Document vectors must be a 2D matrix.")

if legal_document_vectors.shape[1] != word2vec_model.wv.vector_size:
    raise ValueError("Word2Vec and document vector dimensions do not match.")

if not np.isfinite(legal_document_vectors).all():
    raise ValueError("Document vectors contain non-finite values (NaN / Inf).")

# Precompute L2-normalized document vectors for ultra-fast matrix dot product
doc_norms = np.linalg.norm(legal_document_vectors, axis=1, keepdims=True)
doc_norms_safe = np.maximum(doc_norms, 1e-12)
normalized_document_vectors = (legal_document_vectors / doc_norms_safe).astype(np.float32)

print(f"[NLP Engine] Indexed {len(legal_dataset)} documents across {legal_document_vectors.shape[1]} dimensions.")


# --------------------------------------------------
# 4. FASTAPI INITIALIZATION & CORS
# --------------------------------------------------
app = FastAPI(
    title="Legal Document Similarity Engine",
    description="NLP-based Legal Intelligence API powered by fine-tuned Word2Vec and TF-IDF weighted embeddings.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 5. DATA SCHEMAS
# --------------------------------------------------
class LegalClauseInput(BaseModel):
    clause_text: str = Field(..., min_length=1, max_length=50000, description="Legal clause or contract provision.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of top similar clauses to retrieve.")
    clause_type: Optional[str] = Field(default=None, description="Optional category filter (e.g. payment, base-salary).")
    min_similarity: Optional[float] = Field(default=0.0, ge=0.0, le=1.0, description="Minimum similarity threshold (0.0 to 1.0).")


class CompareClausesInput(BaseModel):
    doc_a: str = Field(..., min_length=1, max_length=50000, description="First legal clause.")
    doc_b: str = Field(..., min_length=1, max_length=50000, description="Second legal clause.")


# --------------------------------------------------
# 6. NLP VECTORIZATION & ANALYSIS HELPERS
# --------------------------------------------------
def vectorize_clause_with_analysis(clause_text: str):
    """
    Converts input clause into a 300D vector via TF-IDF weighted average
    of Word2Vec embeddings and returns detailed token breakdown.
    """
    tfidf_vector = tfidf_vectorizer.transform([clause_text])
    feature_names = tfidf_vectorizer.get_feature_names_out()

    word_indices = tfidf_vector.indices
    word_weights = tfidf_vector.data

    weighted_vectors = []
    weights = []
    recognized_tokens = []
    raw_tokens = set(clean_and_tokenize(clause_text))

    for word_index, word_weight in zip(word_indices, word_weights):
        word = feature_names[word_index]
        if word in word2vec_model.wv:
            word_vector = word2vec_model.wv[word]
            weighted_vectors.append(word_vector * word_weight)
            weights.append(word_weight)
            recognized_tokens.append({
                "word": word,
                "weight": float(word_weight)
            })

    # Sort recognized tokens by TF-IDF weight descending
    recognized_tokens.sort(key=lambda x: x["weight"], reverse=True)
    recognized_word_set = {t["word"] for t in recognized_tokens}
    oov_tokens = [tok for tok in raw_tokens if tok not in word2vec_model.wv]

    if not weighted_vectors:
        return None, {
            "recognized_tokens": [],
            "oov_tokens": list(raw_tokens),
            "vector_norm": 0.0
        }

    total_weight = np.sum(weights)
    if total_weight == 0:
        return None, {
            "recognized_tokens": recognized_tokens,
            "oov_tokens": oov_tokens,
            "vector_norm": 0.0
        }

    doc_vector = np.sum(weighted_vectors, axis=0) / total_weight
    v_norm = float(np.linalg.norm(doc_vector))

    analysis = {
        "recognized_tokens": recognized_tokens,
        "oov_tokens": oov_tokens,
        "vector_norm": round(v_norm, 4)
    }

    return doc_vector, analysis


def convert_clause_to_vector(clause_text: str):
    """Legacy helper for backward compatibility."""
    vector, _ = vectorize_clause_with_analysis(clause_text)
    return vector


# --------------------------------------------------
# 7. WEB UI ENDPOINTS
# --------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def serve_home_ui():
    """Serves the modern Legal-Tech single-page web app."""
    index_file = TEMPLATES_FOLDER / "index.html"
    if not index_file.exists():
        return HTMLResponse(
            content="<h1>Template index.html not found. Please check templates folder.</h1>",
            status_code=500
        )
    with open(index_file, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


# --------------------------------------------------
# 8. API ENDPOINTS
# --------------------------------------------------
@app.get("/api/health")
@app.get("/health")
def health_check():
    """Health check endpoint confirming model status and corpus size."""
    return {
        "status": "healthy",
        "service": "Legal Document Similarity Engine",
        "models_loaded": {
            "word2vec": True,
            "tfidf_vectorizer": True,
            "document_vectors": True,
            "legal_dataset": True
        },
        "total_documents": len(legal_dataset),
        "embedding_dimensions": int(legal_document_vectors.shape[1]),
        "vocabulary_size": len(word2vec_model.wv)
    }


@app.get("/api/dataset-info")
@app.get("/dataset-info")
def dataset_info():
    """Comprehensive dataset statistics and category breakdown."""
    clause_type_counts = legal_dataset["clause_type"].value_counts().to_dict()
    return {
        "project_name": model_config.get("project_name", "Legal Document Similarity"),
        "total_documents": len(legal_dataset),
        "vector_dimensions": int(legal_document_vectors.shape[1]),
        "unique_clause_types": int(legal_dataset["clause_type"].nunique()),
        "number_of_unique_words": len(word2vec_model.wv),
        "model_config": model_config,
        "clause_type_distribution": clause_type_counts
    }


@app.get("/api/clause-types")
def get_clause_types():
    """Returns list of unique clause types with document counts for filtering."""
    vc = legal_dataset["clause_type"].value_counts()
    items = [{"name": str(k), "count": int(v)} for k, v in vc.items()]
    return {
        "total_categories": len(items),
        "clause_types": items
    }


@app.post("/api/search")
def search_similar_clauses_api(request: LegalClauseInput):
    """
    Performs semantic search across 21,073 legal documents using
    the fine-tuned Word2Vec + TF-IDF weighted average embedding model.
    """
    start_time = time.perf_counter()
    clause_text = request.clause_text.strip()

    if not clause_text:
        raise HTTPException(status_code=400, detail="Please enter a legal clause to search.")

    query_vector, tokens_analysis = vectorize_clause_with_analysis(clause_text)

    if query_vector is None:
        raise HTTPException(
            status_code=400,
            detail="No recognized legal vocabulary words found. Please include legal terms or clauses."
        )

    q_norm = np.linalg.norm(query_vector)
    if q_norm == 0 or not np.isfinite(query_vector).all():
        raise HTTPException(
            status_code=400,
            detail="The input clause could not produce a valid non-zero vector."
        )

    # Ultra-fast cosine similarity using normalized dot product
    norm_query_vector = (query_vector / q_norm).astype(np.float32)
    similarity_scores = np.dot(normalized_document_vectors, norm_query_vector)

    # Filter by category if requested
    if request.clause_type:
        mask = (legal_dataset["clause_type"] == request.clause_type).values
        similarity_scores = np.where(mask, similarity_scores, -1.0)

    # Filter by minimum similarity if requested
    if request.min_similarity > 0.0:
        similarity_scores = np.where(similarity_scores >= request.min_similarity, similarity_scores, -1.0)

    # Sort and retrieve top indices
    valid_count = int(np.sum(similarity_scores >= 0))
    top_limit = min(request.top_k, valid_count) if valid_count > 0 else 0

    results = []
    if top_limit > 0:
        top_indices = np.argsort(similarity_scores)[::-1][:top_limit]
        for idx in top_indices:
            score = float(similarity_scores[idx])
            if score < 0:
                continue

            doc = legal_dataset.iloc[idx]
            
            # Robust word and letter count retrieval
            total_words = doc.get("totalwords", doc.get("totalword", 0))
            if pd.isna(total_words):
                total_words = len(str(doc["clause_text"]).split())
            else:
                total_words = int(float(total_words))

            total_letters = doc.get("totalletters", 0)
            if pd.isna(total_letters):
                total_letters = len(str(doc["clause_text"]))
            else:
                total_letters = int(float(total_letters))

            results.append({
                "document_id": int(idx),
                "clause_text": str(doc["clause_text"]),
                "clause_type": str(doc["clause_type"]),
                "totalwords": total_words,
                "totalword": total_words,  # backward compatibility
                "totalletters": total_letters,
                "similarity_score": round(score, 4),
                "similarity_percentage": round(score * 100.0, 2)
            })

    exec_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    return {
        "query": clause_text,
        "execution_time_ms": exec_time_ms,
        "total_results": len(results),
        "results": results,
        "tokens_analysis": tokens_analysis,
        "note": "Cosine similarity reflects geometric proximity in the fine-tuned legal embedding space."
    }


@app.post("/search")
def search_similar_clauses_legacy(request: LegalClauseInput):
    """Legacy endpoint preserved for full backward compatibility."""
    return search_similar_clauses_api(request)


@app.post("/api/compare")
def compare_two_clauses(request: CompareClausesInput):
    """
    Direct pairwise semantic comparison of two legal documents or clauses.
    Returns cosine similarity, distance, lexical Jaccard overlap, and shared keywords.
    """
    doc_a = request.doc_a.strip()
    doc_b = request.doc_b.strip()

    if not doc_a or not doc_b:
        raise HTTPException(status_code=400, detail="Both Document A and Document B are required.")

    vec_a, analysis_a = vectorize_clause_with_analysis(doc_a)
    vec_b, analysis_b = vectorize_clause_with_analysis(doc_b)

    if vec_a is None or vec_b is None:
        raise HTTPException(
            status_code=400,
            detail="One or both documents contain no recognizable legal vocabulary words."
        )

    # Compute Cosine Similarity
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        raise HTTPException(status_code=400, detail="Cannot calculate similarity for zero-norm vectors.")

    cos_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    cos_dist = float(1.0 - cos_sim)
    pct = round(cos_sim * 100.0, 2)

    # Lexical / Token Analysis
    tokens_a = set(clean_and_tokenize(doc_a))
    tokens_b = set(clean_and_tokenize(doc_b))

    union_tokens = tokens_a.union(tokens_b)
    intersection_tokens = tokens_a.intersection(tokens_b)

    jaccard = float(len(intersection_tokens) / len(union_tokens)) if union_tokens else 0.0

    # Length analytics
    words_a = len(doc_a.split())
    words_b = len(doc_b.split())
    length_ratio = round(words_a / max(words_b, 1), 2)

    # Human-readable verdict
    if pct >= 85:
        verdict_title = "Virtually Identical Legal Meaning"
        verdict_desc = "The two clauses convey substantially equivalent contractual covenants with near-identical semantic orientation."
    elif pct >= 70:
        verdict_title = "Strong Semantic Alignment"
        verdict_desc = "The clauses address the same core legal subject matter with consistent rights and obligations."
    elif pct >= 50:
        verdict_title = "Moderate Topical Overlap"
        verdict_desc = "The provisions share legal domain terminology but may contain divergent conditions, exceptions, or scopes."
    else:
        verdict_title = "Distinct or Divergent Legal Provisions"
        verdict_desc = "The clauses govern fundamentally distinct legal topics or express conflicting contractual provisions."

    return {
        "cosine_similarity": round(cos_sim, 4),
        "cosine_distance": round(cos_dist, 4),
        "similarity_percentage": pct,
        "jaccard_similarity": round(jaccard, 4),
        "shared_tokens": sorted(list(intersection_tokens)),
        "doc_a_words": words_a,
        "doc_b_words": words_b,
        "doc_a_chars": len(doc_a),
        "doc_b_chars": len(doc_b),
        "length_ratio": length_ratio,
        "verdict_title": verdict_title,
        "verdict_description": verdict_desc
    }


@app.get("/api/word-similarity")
def get_word_similarity(
    word: str = Query(..., min_length=1, description="Legal word to explore"),
    top_n: int = Query(default=10, ge=1, le=30, description="Number of semantic neighbors")
):
    """
    Finds closest semantic neighbors for any legal term inside
    the fine-tuned Word2Vec 300D embedding space.
    """
    clean_word = word.strip().lower()

    if clean_word not in word2vec_model.wv:
        raise HTTPException(
            status_code=404,
            detail=f"The word '{clean_word}' is not in the legal Word2Vec vocabulary."
        )

    raw_neighbors = word2vec_model.wv.most_similar(clean_word, topn=top_n)
    neighbors = [
        {
            "word": neighbor_word,
            "score": round(float(sim), 4),
            "similarity_percentage": round(float(sim) * 100.0, 2)
        }
        for neighbor_word, sim in raw_neighbors
    ]

    return {
        "query_word": clean_word,
        "top_n": top_n,
        "neighbors": neighbors
    }


# --------------------------------------------------
# 9. RUN STANDALONE ENTRY POINT
# --------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    import socket

    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    def get_free_port():
        for p in [8000, 8001, 8080]:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", p))
                    return p
                except OSError:
                    continue
        return 8000

    port = get_free_port()
    print("\n" + "=" * 60)
    print(">>> Starting Legal Document Similarity Engine:")
    print(f"    Web App UI:     http://127.0.0.1:{port}")
    print(f"    Localhost:      http://localhost:{port}")
    print(f"    API Docs:       http://127.0.0.1:{port}/docs")
    print("=" * 60 + "\n")
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False)


