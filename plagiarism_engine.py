import io
import re
from datetime import datetime
import fitz  # PyMuPDF
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_forensic_metadata(file_bytes: bytes, file_name: str) -> dict:
    """Extracts internal Author, CreationDate, and raw text (also detects scanned/handwritten files)."""
    author = "Unknown"
    created_at = "Unknown"
    text = ""
    is_scanned = False
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        meta = doc.metadata or {}
        author = meta.get("author") or meta.get("creator") or "Unknown"
        raw_date = meta.get("creationDate") or ""
        # PDF date format: D:20261206101500+05'30'
        match = re.search(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", raw_date)
        if match:
            created_at = f"{match.group(1)}-{match.group(2)}-{match.group(3)} {match.group(4)}:{match.group(5)}:{match.group(6)}"
        for page in doc:
            text += page.get_text()
        if len(text.strip()) < 30:
            is_scanned = True

    elif lower_name.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        props = doc.core_properties
        author = props.author or "Unknown"
        if props.created:
            created_at = props.created.strftime("%Y-%m-%d %H:%M:%S")
        text = "\n".join([p.text for p in doc.paragraphs])

    elif lower_name.endswith((".png", ".jpg", ".jpeg")):
        author = "Camera / Handwritten Scan"
        is_scanned = True

    return {
        "text": text.strip(),
        "file_author": author.strip(),
        "file_created_at": created_at,
        "is_scanned": is_scanned,
    }

def compute_stylometry(text: str) -> tuple[float, float]:
    """Calculates average sentence length and Type-Token Ratio (vocabulary richness)."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    if not sentences or not words:
        return 0.0, 0.0
    avg_sent_len = round(len(words) / len(sentences), 2)
    vocab_richness = round(len(set(words)) / len(words), 3)
    return avg_sent_len, vocab_richness

def determine_copy_direction(sub_a: dict, sub_b: dict, sim_score: float) -> dict:
    """
    Combines 3 forensic signals to determine who copied from whom:
    1. Internal File Author Name Match
    2. Internal File Creation Timestamp
    3. Portal Submission Timestamp
    """
    score_a_copied_from_b = 0
    score_b_copied_from_a = 0
    reasons = []

    name_a_first = sub_a["student_name"].split()[0].lower()
    name_b_first = sub_b["student_name"].split()[0].lower()
    author_a = (sub_a.get("file_author") or "").lower()
    author_b = (sub_b.get("file_author") or "").lower()

    # Signal 1: Internal File Metadata Author Check (Strongest Forensic Clue)
    if name_b_first in author_a and name_a_first not in author_a:
        score_a_copied_from_b += 50
        reasons.append(f"File metadata author inside {sub_a['student_name']}'s file belongs to '{sub_b['file_author']}'")
    elif name_a_first in author_b and name_b_first not in author_b:
        score_b_copied_from_a += 50
        reasons.append(f"File metadata author inside {sub_b['student_name']}'s file belongs to '{sub_a['file_author']}'")

    # Signal 2: Internal File Creation Timestamp
    c_a = sub_a.get("file_created_at", "Unknown")
    c_b = sub_b.get("file_created_at", "Unknown")
    if c_a != "Unknown" and c_b != "Unknown" and c_a != c_b:
        if c_a > c_b:
            score_a_copied_from_b += 30
            reasons.append(f"{sub_b['student_name']}'s file was created earlier ({c_b} vs {c_a})")
        else:
            score_b_copied_from_a += 30
            reasons.append(f"{sub_a['student_name']}'s file was created earlier ({c_a} vs {c_b})")

    # Signal 3: Portal Submission Timestamp
    t_a = datetime.strptime(sub_a["submitted_at"], "%Y-%m-%d %H:%M:%S")
    t_b = datetime.strptime(sub_b["submitted_at"], "%Y-%m-%d %H:%M:%S")
    diff_mins = abs((t_a - t_b).total_seconds()) / 60.0

    if diff_mins >= 5:  # Ignore negligible < 5 min simultaneous uploads
        if t_a > t_b:
            score_a_copied_from_b += 25
            reasons.append(f"{sub_a['student_name']} submitted {int(diff_mins)} mins later")
        else:
            score_b_copied_from_a += 25
            reasons.append(f"{sub_b['student_name']} submitted {int(diff_mins)} mins later")

    # Final Decision Logic
    net_diff = abs(score_a_copied_from_b - score_b_copied_from_a)

    if net_diff >= 40:
        confidence = "High Confidence"
    elif net_diff >= 20:
        confidence = "Moderate Confidence"
    else:
        # Conflicting signals (e.g., copier submitted earlier & metadata stripped)
        return {
            "similarity_score": round(sim_score * 100, 1),
            "suspected_copier_id": None,
            "suspected_source_id": None,
            "confidence_level": "Ambiguous Cluster (Viva Check)",
            "attribution_reason": "High text overlap, but metadata/timestamps are inconclusive or reversed. Verify via Viva."
        }

    if score_a_copied_from_b > score_b_copied_from_a:
        copier, source = sub_a, sub_b
    else:
        copier, source = sub_b, sub_a

    return {
        "similarity_score": round(sim_score * 100, 1),
        "suspected_copier_id": copier["student_id"],
        "suspected_source_id": source["student_id"],
        "confidence_level": confidence,
        "attribution_reason": f"{copier['student_name']} likely copied from {source['student_name']} — " + "; ".join(reasons)
    }

def run_batch_plagiarism_check(submissions: list[dict], threshold: float = 0.60) -> list[dict]:
    """Runs pairwise TF-IDF + Cosine Similarity and forensic direction analysis."""
    if len(submissions) < 2:
        return []

    texts = [s["extracted_text"] or "" for s in submissions]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    sim_matrix = cosine_similarity(tfidf_matrix)

    flags = []
    n = len(submissions)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i][j])
            if score >= threshold:
                result = determine_copy_direction(submissions[i], submissions[j], score)
                result["student_a_id"] = submissions[i]["student_id"]
                result["student_b_id"] = submissions[j]["student_id"]
                flags.append(result)

    return flags