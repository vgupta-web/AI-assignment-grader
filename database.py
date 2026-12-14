import sqlite3
import hashlib
from datetime import datetime

DB_PATH = "evalai.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    return conn


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    # 1. Users Table (Students & Teachers)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('student', 'teacher')),
        password_hash TEXT NOT NULL,
        department TEXT,
        semester TEXT
    )
    """)

    # 2. Assignments Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS assignments (
        assignment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        subject TEXT NOT NULL,
        rubric TEXT NOT NULL,
        max_marks INTEGER DEFAULT 10,
        created_by TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (created_by) REFERENCES users(user_id)
    )
    """)

    # 3. Submissions Table (Includes file_bytes BLOB for Handwritten Vision OCR)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS submissions (
        submission_id INTEGER PRIMARY KEY AUTOINCREMENT,
        assignment_id INTEGER NOT NULL,
        student_id TEXT NOT NULL,
        file_name TEXT NOT NULL,
        file_bytes BLOB,
        extracted_text TEXT,
        submitted_at TEXT NOT NULL,
        file_author TEXT,
        file_created_at TEXT,
        avg_sentence_len REAL,
        vocab_richness REAL,
        marks REAL,
        strengths TEXT,
        missing_points TEXT,
        viva_questions TEXT,
        status TEXT DEFAULT 'Pending Evaluation',
        FOREIGN KEY (assignment_id) REFERENCES assignments(assignment_id),
        FOREIGN KEY (student_id) REFERENCES users(user_id),
        UNIQUE(assignment_id, student_id)
    )
    """)

    # Auto-add file_bytes column to existing evalai.db without losing data
    cursor.execute("PRAGMA table_info(submissions)")
    existing_cols = [col[1] for col in cursor.fetchall()]
    if "file_bytes" not in existing_cols:
        cursor.execute("ALTER TABLE submissions ADD COLUMN file_bytes BLOB")

    # 4. Forensic Plagiarism Attribution Flags Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS plagiarism_flags (
        flag_id INTEGER PRIMARY KEY AUTOINCREMENT,
        assignment_id INTEGER NOT NULL,
        student_a_id TEXT NOT NULL,
        student_b_id TEXT NOT NULL,
        similarity_score REAL NOT NULL,
        suspected_copier_id TEXT,
        suspected_source_id TEXT,
        confidence_level TEXT,
        attribution_reason TEXT,
        FOREIGN KEY (assignment_id) REFERENCES assignments(assignment_id)
    )
    """)

    # Seed Demo Users (Faculty + Project Team)
    demo_users = [
        ("FAC001", "Prof. R. K. Sharma", "teacher", hash_password("teacher123"), "CSE - Data Science", "Faculty"),
        ("0105CD241218", "Vaishnavi Gupta", "student", hash_password("vaishnavi123"), "CSE - Data Science", "5th Sem"),
        ("0105CD241195", "Shubh Seth", "student", hash_password("shubh123"), "CSE - Data Science", "5th Sem"),
        ("0105CD241186", "Shivi Agarwal", "student", hash_password("shivi123"), "CSE - Data Science", "5th Sem"),
        ("0105CD243D07", "Rishav Raj", "student", hash_password("rishav123"), "CSE - Data Science", "5th Sem"),
    ]
    cursor.executemany("""
    INSERT OR IGNORE INTO users (user_id, name, role, password_hash, department, semester)
    VALUES (?, ?, ?, ?, ?, ?)
    """, demo_users)

    # Seed Default Assignment if Table is Empty
    cursor.execute("SELECT COUNT(*) FROM assignments")
    if cursor.fetchone()[0] == 0:
        default_rubric = (
            "1. Problem Formulation & Tree/Graph Definition (3 Marks)\n"
            "2. Algorithm / Pseudocode & Stepwise Working (4 Marks)\n"
            "3. Time & Space Complexity Analysis + Edge Cases (3 Marks)"
        )
        cursor.execute("""
        INSERT INTO assignments (title, subject, rubric, max_marks, created_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            "Unit 3: Binary Search Trees & AVL Rotations",
            "Data Structures & Algorithms",
            default_rubric,
            10,
            "FAC001",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    conn.commit()
    conn.close()