import os
import json
from datetime import datetime
import pandas as pd
import streamlit as st
import plotly.express as px
from google import genai
from google.genai import types

from database import get_connection, hash_password, init_db
from plagiarism_engine import (
    compute_stylometry,
    extract_forensic_metadata,
    run_batch_plagiarism_check,
)

init_db()

st.set_page_config(
    page_title="EvalAI | Smart Assessment Portal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "user" not in st.session_state:
    st.session_state.user = None


def inject_role_css(role: str):
    """Switches theme cleanly between Student (Mint Green) and Teacher (Royal Blue-Pink)."""
    if role == "student":
        font_url = "https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&display=swap"
        font_family = "'Outfit', sans-serif"
        bg_grad = "radial-gradient(circle at 15% 15%, #065f46 0%, #022c22 50%, #041311 100%)"
        sidebar_bg = "linear-gradient(180deg, #064e3b 0%, #022c22 100%)"
        banner_grad = "linear-gradient(135deg, #059669 0%, #10b981 55%, #06b6d4 100%)"
        btn_grad = "linear-gradient(90deg, #059669 0%, #0891b2 100%)"
        card_bg = "rgba(6, 78, 59, 0.55)"
        card_border = "rgba(52, 211, 153, 0.45)"
        accent_text = "#6ee7b7"
        tab_active = "linear-gradient(90deg, #059669, #10b981)"
    else:
        font_url = "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap"
        font_family = "'Space Grotesk', sans-serif"
        bg_grad = "radial-gradient(circle at 15% 15%, #311042 0%, #1e1b4b 45%, #090d16 100%)"
        sidebar_bg = "linear-gradient(180deg, #1e1b4b 0%, #0f172a 100%)"
        banner_grad = "linear-gradient(135deg, #4f46e5 0%, #9333ea 50%, #ec4899 100%)"
        btn_grad = "linear-gradient(90deg, #4f46e5 0%, #ec4899 100%)"
        card_bg = "rgba(30, 27, 75, 0.65)"
        card_border = "rgba(192, 132, 252, 0.45)"
        accent_text = "#f472b6"
        tab_active = "linear-gradient(90deg, #4f46e5, #ec4899)"

    css = (
        f"<style>"
        f"@import url('{font_url}');"
        f"html, body, .stApp, p, h1, h2, h3, h4, span, div, label, input, button {{"
        f"  font-family: {font_family} !important;"
        f"}}"
        f".stApp {{ background: {bg_grad} !important; color: #ffffff !important; }}"
        f"section[data-testid='stSidebar'] {{ background: {sidebar_bg} !important; border-right: 1px solid {card_border}; }}"
        f"label, .stRadio label p, [data-testid='stWidgetLabel'] p {{"
        f"  color: #ffffff !important; font-weight: 700 !important; font-size: 1rem !important;"
        f"}}"
        f".hero-banner {{"
        f"  background: {banner_grad}; padding: 1.7rem 2rem; border-radius: 20px;"
        f"  box-shadow: 0 10px 30px rgba(0,0,0,0.35); margin-bottom: 1.5rem; color: #ffffff !important;"
        f"}}"
        f".hero-banner h1 {{ margin: 6px 0 4px 0; font-size: 2rem; font-weight: 800; color: #ffffff !important; }}"
        f".hero-banner p {{ margin: 0; font-size: 1rem; color: #f1f5f9 !important; }}"
        f".kpi-card {{"
        f"  background: {card_bg}; backdrop-filter: blur(10px); border: 1px solid {card_border};"
        f"  border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 0.9rem; color: #ffffff !important;"
        f"}}"
        f".kpi-label {{ font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em; color: #e2e8f0 !important; font-weight: 700; }}"
        f".kpi-value {{ font-size: 1.9rem; font-weight: 800; color: {accent_text} !important; margin-top: 4px; }}"
        f".badge-pill {{"
        f"  display: inline-block; background: rgba(255,255,255,0.18); color: #ffffff !important;"
        f"  border: 1px solid rgba(255,255,255,0.45); padding: 4px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;"
        f"}}"
        f".forensic-card {{"
        f"  background: rgba(225, 29, 72, 0.25); border-left: 6px solid #fb7185;"
        f"  border: 1px solid #fb7185; border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 1rem; color: #ffffff !important;"
        f"}}"
        f"div.stButton > button[kind='primary'] {{"
        f"  background: {btn_grad} !important; border: none !important; border-radius: 12px !important;"
        f"  font-weight: 700 !important; color: #ffffff !important; padding: 0.6rem 1.2rem !important;"
        f"}}"
        f".stTabs [data-baseweb='tab-list'] {{ gap: 8px; background: rgba(0,0,0,0.35); padding: 6px; border-radius: 14px; }}"
        f".stTabs [data-baseweb='tab'] {{ border-radius: 10px; padding: 8px 18px; font-weight: 700; color: #e2e8f0 !important; }}"
        f".stTabs [aria-selected='true'] {{ background: {tab_active} !important; color: #ffffff !important; }}"
        f"</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def get_gemini_client(api_key: str):
    return genai.Client(api_key=api_key) if api_key else None


def grade_with_gemini(client, row: dict, rubric: str, max_marks: int) -> dict:
    """Grades both digital text submissions and handwritten/scanned image/PDF submissions via Gemini Vision."""
    text = (row.get("extracted_text") or "").strip()
    file_name = row["file_name"].lower()
    file_bytes = row.get("file_bytes")

    prompt = f"""
    You are an impartial university professor grading a B.Tech assignment (typed or handwritten).
    Maximum Marks: {max_marks}
    Grading Rubric:
    {rubric}

    1. First, transcribe the full student answer accurately (especially if handwritten/scanned).
    2. Evaluate strictly against the rubric and return JSON with:
    - transcribed_text (full extracted text of the submission)
    - marks (number between 0 and {max_marks})
    - strengths (list of 2 short bullet strings)
    - missing_points (list of 2 short bullet strings)
    - viva_questions (list of 2 targeted cross-questions based on missing/weak concepts)
    """

    contents = [prompt]
    if len(text) < 30 and file_bytes:
        mime = "application/pdf" if file_name.endswith(".pdf") else (
            "image/png" if file_name.endswith(".png") else "image/jpeg"
        )
        contents.append(types.Part.from_bytes(data=file_bytes, mime_type=mime))
    else:
        contents.append(f"Student Submission Text:\n{text[:12000]}")

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "transcribed_text": {"type": "STRING"},
                    "marks": {"type": "NUMBER"},
                    "strengths": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "missing_points": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "viva_questions": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["transcribed_text", "marks", "strengths", "missing_points", "viva_questions"],
            },
        ),
    )
    return json.loads(response.text)


# ==========================================
# 1. LIVE DUAL-THEME LOGIN SCREEN
# ==========================================
if st.session_state.user is None:
    role_choice = st.radio(
        "Select Portal Mode:",
        ["👩‍🎓 Student Portal", "👨‍🏫 Teacher Portal"],
        horizontal=True,
    )
    clean_role = "student" if "Student" in role_choice else "teacher"
    inject_role_css(clean_role)

    if clean_role == "student":
        badge_txt = "🌿 STUDENT MODE • OUTFIT ROUNDED UI"
        banner_title = "EvalAI — Student Submission & AI Prep Hub ✨"
    else:
        badge_txt = "⚡ FACULTY MODE • SPACE GROTESK UI"
        banner_title = "EvalAI — Faculty Evaluation & Forensic Grader 🚀"

    st.markdown(
        f'<div class="hero-banner">'
        f'<span class="badge-pill">{badge_txt}</span>'
        f'<h1>{banner_title}</h1>'
        f'<p>Oriental Institute of Science & Technology (OIST), Bhopal • Dept. of CSE – Data Science</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1], gap="large")
    with col_left:
        st.markdown("### 🔐 Sign In to Your Workspace")
        user_id_input = st.text_input(
            "Enrollment Number / Faculty ID",
            placeholder="e.g., 0105CD241218 or FAC001",
        ).strip()
        password_input = st.text_input("Password", type="password", placeholder="Enter password")

        btn_label = "🌿 Enter Student Dashboard" if clean_role == "student" else "🚀 Enter Faculty Dashboard"
        if st.button(btn_label, type="primary", use_container_width=True):
            conn = get_connection()
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM users WHERE user_id = ? AND role = ? AND password_hash = ?",
                (user_id_input, clean_role, hash_password(password_input)),
            )
            row = cur.fetchone()
            conn.close()
            if row:
                st.session_state.user = dict(row)
                st.rerun()
            else:
                st.error("❌ Invalid ID, Password, or Portal Mode selected!")

    with col_right:
        st.markdown(
            '<div class="kpi-card">'
            '<span class="badge-pill">✨ QUICK DEMO CREDENTIALS</span>'
            '<h4 style="margin-top: 12px; color: #fff;">👨‍🏫 Faculty Login</h4>'
            '<p style="font-size: 0.92rem;">ID: <b>FAC001</b> &nbsp;|&nbsp; Pass: <b>teacher123</b></p>'
            '<hr style="border-color: rgba(255,255,255,0.2);">'
            '<h4 style="color: #fff;">👩‍🎓 Student Logins</h4>'
            '<ul style="font-size: 0.9rem; line-height: 1.75;">'
            '<li><b>Vaishnavi:</b> 0105CD241218 / vaishnavi123</li>'
            '<li><b>Shubh:</b> 0105CD241195 / shubh123</li>'
            '<li><b>Shivi:</b> 0105CD241186 / shivi123</li>'
            '<li><b>Rishav:</b> 0105CD243D07 / rishav123</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.stop()


# ==========================================
# LOGGED-IN DASHBOARDS
# ==========================================
user = st.session_state.user
inject_role_css(user["role"])
conn = get_connection()


# ==========================================
# 2. STUDENT DASHBOARD (MINT GREEN + HANDWRITTEN/TYPED UPLOADER)
# ==========================================
if user["role"] == "student":
    df_my = pd.read_sql_query(
        """
        SELECT s.submission_id, s.assignment_id, s.student_id, s.file_name,
               s.extracted_text, s.submitted_at, s.marks, s.strengths,
               s.missing_points, s.viva_questions, s.status,
               a.title, a.subject, a.max_marks
        FROM submissions s
        JOIN assignments a ON s.assignment_id = a.assignment_id
        WHERE s.student_id = ?
        """,
        conn,
        params=(user["user_id"],),
    )
    graded_df = df_my[df_my["marks"].notnull()]
    avg_score = round(graded_df["marks"].mean(), 2) if not graded_df.empty else 0.0

    with st.sidebar:
        st.markdown(
            f'<div class="kpi-card" style="text-align:center;">'
            f'<span class="badge-pill">👩‍🎓 STUDENT HUB</span>'
            f'<h3 style="margin:10px 0 2px 0;">{user["name"]}</h3>'
            f'<p style="font-size:0.85rem; margin:0;">{user["user_id"]}</p>'
            f'<p style="font-size:0.82rem; margin-top:4px;">{user["department"]} • {user["semester"]}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Avg AI Score</div><div class="kpi-value">{avg_score} / 10</div></div>'
            f'<div class="kpi-card"><div class="kpi-label">Total Submitted</div><div class="kpi-value">{len(df_my)} Files</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.user = None
            st.rerun()

    first_name = user["name"].split()[0]
    st.markdown(
        f'<div class="hero-banner">'
        f'<span class="badge-pill">🌿 ACTIVE SEMESTER • {user["semester"]}</span>'
        f'<h1>Hey, {first_name}! Ready to submit? ✨</h1>'
        f'<p>Upload typed PDFs/DOCX or handwritten scanned pages—get instant rubric insights and AI viva questions.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["📤 Upload & Submit", "📈 Performance & AI Feedback"])

    with tab1:
        assignments = pd.read_sql_query("SELECT * FROM assignments ORDER BY assignment_id DESC", conn)
        if assignments.empty:
            st.info("No active assignments posted yet.")
        else:
            selected_title = st.selectbox("🎯 Choose Active Assignment", assignments["title"].tolist())
            asg = assignments[assignments["title"] == selected_title].iloc[0]

            c_info1, c_info2 = st.columns([2, 1])
            with c_info1:
                st.markdown(
                    f'<div class="kpi-card">'
                    f'<span class="badge-pill">{asg["subject"]}</span>'
                    f'<h3 style="margin-top:10px;">{asg["title"]}</h3>'
                    f'<p style="font-size:0.88rem;">Max Marks: <b>{asg["max_marks"]}</b> • Posted on {asg["created_at"]}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with c_info2:
                with st.expander("📋 View Grading Rubric", expanded=True):
                    st.code(asg["rubric"])

            uploaded_file = st.file_uploader(
                "Drop your assignment here (Typed PDF/DOCX or Handwritten Scan JPG/PNG/PDF)",
                type=["pdf", "docx", "png", "jpg", "jpeg"],
            )
            if uploaded_file and st.button("✨ Submit Assignment Now", type="primary"):
                file_bytes = uploaded_file.read()
                forensic = extract_forensic_metadata(file_bytes, uploaded_file.name)
                avg_sent, vocab_rich = compute_stylometry(forensic["text"])
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO submissions (
                        assignment_id, student_id, file_name, file_bytes, extracted_text,
                        submitted_at, file_author, file_created_at,
                        avg_sentence_len, vocab_richness, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending Evaluation')
                    ON CONFLICT(assignment_id, student_id) DO UPDATE SET
                        file_name=excluded.file_name,
                        file_bytes=excluded.file_bytes,
                        extracted_text=excluded.extracted_text,
                        submitted_at=excluded.submitted_at,
                        file_author=excluded.file_author,
                        file_created_at=excluded.file_created_at,
                        avg_sentence_len=excluded.avg_sentence_len,
                        vocab_richness=excluded.vocab_richness,
                        marks=NULL,
                        status='Pending Evaluation'
                    """,
                    (
                        int(asg["assignment_id"]),
                        user["user_id"],
                        uploaded_file.name,
                        file_bytes,
                        forensic["text"],
                        now_str,
                        forensic["file_author"],
                        forensic["file_created_at"],
                        avg_sent,
                        vocab_rich,
                    ),
                )
                conn.commit()
                st.balloons()
                scan_note = " (Handwritten/Scanned Vision Mode ready!)" if forensic.get("is_scanned") else ""
                st.success(f"🎉 Submitted `{uploaded_file.name}` at `{now_str}`{scan_note}!")
                st.rerun()

    with tab2:
        if df_my.empty:
            st.info("No submissions yet. Head over to the Upload tab!")
        else:
            if not graded_df.empty:
                fig = px.bar(
                    graded_df,
                    x="title",
                    y="marks",
                    color="marks",
                    color_continuous_scale=["#059669", "#10b981", "#22d3ee"],
                    title="Your Score Trajectory",
                    range_y=[0, 10],
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(6,78,59,0.3)", font_color="#ffffff")
                st.plotly_chart(fig, use_container_width=True)

            for _, row in df_my.iterrows():
                badge = (
                    f"<span class='badge-pill'>GRADED • {row['marks']}/{row['max_marks']}</span>"
                    if pd.notnull(row["marks"])
                    else "<span class='badge-pill'>⏳ PENDING REVIEW</span>"
                )
                st.markdown(
                    f'<div class="kpi-card">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                    f'<h3 style="margin:0;">{row["title"]}</h3>'
                    f'{badge}'
                    f'</div>'
                    f'<p style="font-size:0.85rem; margin-top:4px;">📄 {row["file_name"]} • Submitted: {row["submitted_at"]}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if pd.notnull(row["marks"]):
                    f1, f2, f3 = st.columns(3)
                    f1.success(f"**✅ Strengths:**\n\n{row['strengths']}")
                    f2.warning(f"**⚠️ Missing Points:**\n\n{row['missing_points']}")
                    f3.info(f"**🎤 Practice Viva:**\n\n{row['viva_questions']}")


# ==========================================
# 3. TEACHER DASHBOARD (ROYAL BLUE-PINK + GEMINI VISION GRADER)
# ==========================================
elif user["role"] == "teacher":
    with st.sidebar:
        st.markdown(
            f'<div class="kpi-card" style="text-align:center;">'
            f'<span class="badge-pill">👨‍🏫 FACULTY COMMAND</span>'
            f'<h3 style="margin:10px 0 2px 0;">{user["name"]}</h3>'
            f'<p style="font-size:0.85rem; margin:0;">ID: {user["user_id"]}</p>'
            f'<p style="font-size:0.82rem; margin-top:4px;">{user["department"]}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        api_key = st.text_input(
            "🔑 Gemini API Key",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
            help="Enter key to unlock AI Rubric & Handwritten Vision Grading",
        )
        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.user = None
            st.rerun()

    st.markdown(
        f'<div class="hero-banner">'
        f'<span class="badge-pill">🕵️ FORENSIC AI + VISION RUBRIC GRADER</span>'
        f'<h1>Faculty Evaluation Hub — {user["name"]}</h1>'
        f'<p>Detect peer-to-peer source attribution, grade typed & handwritten batches, and export sessional marks.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    t_tab1, t_tab2 = st.tabs(["⚡ Batch Evaluation & Plagiarism Forensics", "➕ Post New Assignment"])

    with t_tab2:
        st.markdown("### 📝 Create New Assignment & Custom Rubric")
        c1, c2 = st.columns([2, 1])
        new_title = c1.text_input("Assignment Title", placeholder="e.g., Unit 4: Graph Traversals (BFS & DFS)")
        new_max = c2.number_input("Max Marks", min_value=5, max_value=100, value=10)
        new_subject = st.text_input("Subject", value="Data Structures & Algorithms")
        new_rubric = st.text_area(
            "Evaluation Rubric (Criterion-wise)",
            height=130,
            placeholder="1. Concept & Algorithm Steps (4 Marks)\n2. Dry Run Example (3 Marks)\n3. Time & Space Complexity (3 Marks)",
        )
        if st.button("🚀 Publish Assignment to Student Portal", type="primary"):
            if new_title and new_rubric:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT INTO assignments (title, subject, rubric, max_marks, created_by, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_title,
                        new_subject,
                        new_rubric,
                        int(new_max),
                        user["user_id"],
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
                conn.commit()
                st.success("✅ Assignment published! Live on Student Portal now.")
            else:
                st.warning("Please enter both Title and Rubric.")

    with t_tab1:
        assignments = pd.read_sql_query("SELECT * FROM assignments ORDER BY assignment_id DESC", conn)
        if assignments.empty:
            st.info("No assignments found.")
        else:
            sel_title = st.selectbox("📂 Select Assignment Batch", assignments["title"].tolist())
            asg = assignments[assignments["title"] == sel_title].iloc[0]
            asg_id = int(asg["assignment_id"])

            subs_df = pd.read_sql_query(
                """
                SELECT s.*, u.name AS student_name
                FROM submissions s
                JOIN users u ON s.student_id = u.user_id
                WHERE s.assignment_id = ?
                ORDER BY s.submitted_at ASC
                """,
                conn,
                params=(asg_id,),
            )

            flags_df = pd.read_sql_query(
                "SELECT * FROM plagiarism_flags WHERE assignment_id = ?",
                conn,
                params=(asg_id,),
            )

            k1, k2, k3, k4 = st.columns(4)
            graded_count = int(subs_df["marks"].notnull().sum()) if not subs_df.empty else 0
            class_avg = round(subs_df["marks"].mean(), 2) if graded_count > 0 else 0.0

            k1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Total Submissions</div><div class='kpi-value'>{len(subs_df)}</div></div>", unsafe_allow_html=True)
            k2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Graded Files</div><div class='kpi-value'>{graded_count} / {len(subs_df)}</div></div>", unsafe_allow_html=True)
            k3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Class Avg</div><div class='kpi-value'>{class_avg} / {asg['max_marks']}</div></div>", unsafe_allow_html=True)
            k4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Plagiarism Flags</div><div class='kpi-value'>{len(flags_df)}</div></div>", unsafe_allow_html=True)

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("🕵️ Run Forensic Plagiarism Attribution", use_container_width=True):
                    subs_list = subs_df.to_dict(orient="records")
                    flags = run_batch_plagiarism_check(subs_list, threshold=0.60)
                    cur = conn.cursor()
                    cur.execute("DELETE FROM plagiarism_flags WHERE assignment_id = ?", (asg_id,))
                    for f in flags:
                        cur.execute(
                            """
                            INSERT INTO plagiarism_flags (
                                assignment_id, student_a_id, student_b_id, similarity_score,
                                suspected_copier_id, suspected_source_id, confidence_level, attribution_reason
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                asg_id,
                                f["student_a_id"],
                                f["student_b_id"],
                                f["similarity_score"],
                                f["suspected_copier_id"],
                                f["suspected_source_id"],
                                f["confidence_level"],
                                f["attribution_reason"],
                            ),
                        )
                    conn.commit()
                    st.rerun()

            with col_b:
                if st.button("✨ Grade All with Gemini AI", type="primary", use_container_width=True):
                    client = get_gemini_client(api_key)
                    if not client:
                        st.error("🔑 Please enter your Gemini API Key in the sidebar first!")
                    elif subs_df.empty:
                        st.warning("No submissions to grade yet.")
                    else:
                        cur = conn.cursor()
                        progress = st.progress(0)
                        for idx, row in subs_df.iterrows():
                            res = grade_with_gemini(client, row.to_dict(), asg["rubric"], int(asg["max_marks"]))
                            existing_txt = str(row["extracted_text"] or "")
                            final_text = existing_txt if len(existing_txt.strip()) >= 30 else res["transcribed_text"]
                            cur.execute(
                                """
                                UPDATE submissions
                                SET extracted_text = ?, marks = ?, strengths = ?, missing_points = ?, viva_questions = ?, status = 'Graded'
                                WHERE submission_id = ?
                                """,
                                (
                                    final_text,
                                    res["marks"],
                                    " | ".join(res["strengths"]),
                                    " | ".join(res["missing_points"]),
                                    " | ".join(res["viva_questions"]),
                                    int(row["submission_id"]),
                                ),
                            )
                            progress.progress((idx + 1) / len(subs_df))
                        conn.commit()
                        st.balloons()
                        st.rerun()

            if not flags_df.empty:
                st.markdown("### 🚨 Forensic Plagiarism & Source Attribution")
                for _, fl in flags_df.iterrows():
                    st.markdown(
                        f'<div class="forensic-card">'
                        f'<span class="badge-pill">{fl["confidence_level"].upper()} • {fl["similarity_score"]}% SIMILARITY</span>'
                        f'<h4 style="margin:10px 0 4px 0;">🔍 {fl["attribution_reason"]}</h4>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            if not subs_df.empty:
                if graded_count > 0:
                    fig_t = px.bar(
                        subs_df.dropna(subset=["marks"]),
                        x="student_name",
                        y="marks",
                        color="marks",
                        text="marks",
                        color_continuous_scale=["#f43f5e", "#a855f7", "#10b981"],
                        title="Batch Score Distribution",
                        range_y=[0, int(asg["max_marks"])],
                    )
                    fig_t.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(30,41,59,0.4)", font_color="#ffffff")
                    st.plotly_chart(fig_t, use_container_width=True)

                st.markdown("### 📋 Live Batch Submissions & Metadata Forensics")
                display_cols = [
                    "student_id", "student_name", "file_name", "submitted_at",
                    "file_author", "file_created_at", "marks", "status"
                ]
                st.dataframe(subs_df[display_cols], use_container_width=True)

                csv_data = subs_df[
                    ["student_id", "student_name", "submitted_at", "marks", "strengths", "missing_points", "viva_questions"]
                ].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Export Sessional Marksheet (CSV)",
                    data=csv_data,
                    file_name=f"EvalAI_Marksheet_Asg_{asg_id}.csv",
                    mime="text/csv",
                )

conn.close()