import streamlit as st
import pandas as pd
from google import genai
from core_logic import extract_text, check_plagiarism, grade_submission

st.set_page_config(
    page_title="EvalAI | Smart Assignment Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Colorful Dashboard CSS ---
st.markdown("""
<style>
    /* Main Header Gradient Banner */
    .hero-banner {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(124, 58, 237, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
    }

    /* Colorful KPI Cards */
    .kpi-card {
        padding: 1.2rem 1.4rem;
        border-radius: 14px;
        color: white;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.08);
        margin-bottom: 1rem;
    }
    .kpi-blue { background: linear-gradient(135deg, #2563EB, #38BDF8); }
    .kpi-green { background: linear-gradient(135deg, #059669, #34D399); }
    .kpi-purple { background: linear-gradient(135deg, #7C3AED, #C084FC); }
    .kpi-red { background: linear-gradient(135deg, #DC2626, #FB7185); }

    .kpi-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        opacity: 0.9;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }

    /* Student Feedback Cards */
    .feedback-box-good {
        background-color: #ECFDF5;
        border-left: 5px solid #10B981;
        padding: 1rem;
        border-radius: 8px;
        color: #065F46;
    }
    .feedback-box-bad {
        background-color: #FEF2F2;
        border-left: 5px solid #EF4444;
        padding: 1rem;
        border-radius: 8px;
        color: #991B1B;
    }
    .viva-box {
        background-color: #EEF2FF;
        border-left: 5px solid #6366F1;
        padding: 1rem;
        border-radius: 8px;
        color: #3730A3;
        margin-top: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Top Gradient Hero Banner ---
st.markdown("""
<div class="hero-banner">
    <h1>🎓 EvalAI — Automated Assignment & Project Report Dashboard</h1>
    <p>Hybrid Multimodal OCR • Intra-Batch NLP Plagiarism Detection • Rubric-Driven Gemini Evaluation</p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### ⚙️ Grading Control Panel")
    api_key = st.text_input("🔑 Gemini API Key", type="password", placeholder="AIzaSy...")
    max_marks = st.number_input("🎯 Maximum Marks", min_value=1, max_value=100, value=10)
    rubric = st.text_area(
        "📋 Evaluation Rubric",
        value="1. Technical accuracy & concept clarity (40%)\n2. Implementation depth & logic (30%)\n3. Structure, diagrams & conclusion (30%)",
        height=140
    )
    st.markdown("---")
    st.info("🔒 **Privacy-First:** Stateless RAM processing. No files or API keys are stored.")

# --- Upload Zone ---
uploaded_files = st.file_uploader(
    "📂 Drag & Drop Student Submissions (.pdf / .docx)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

if st.button("✨ Run AI Grading & Plagiarism Analytics", type="primary", use_container_width=True):
    if not api_key:
        st.error("⚠️ Sidebar mein apni Gemini API Key enter karein.")
    elif not uploaded_files:
        st.warning("⚠️ Kam se kam ek PDF ya DOCX file upload karein.")
    else:
        client = genai.Client(api_key=api_key)
        student_texts = {}
        progress_bar = st.progress(0, text="Initializing Hybrid Document Ingestion...")

        # Step 1: Extraction
        for idx, file in enumerate(uploaded_files):
            student_texts[file.name] = extract_text(file, client=client)
            progress_bar.progress((idx + 1) / (len(uploaded_files) * 2), text=f"Extracted: {file.name}")

        # Step 2: Plagiarism Check
        alerts = check_plagiarism(student_texts)

        # Step 3: AI Grading
        results_list = []
        total_files = len(student_texts)
        for idx, (filename, text) in enumerate(student_texts.items()):
            progress_bar.progress(
                0.5 + ((idx + 1) / (total_files * 2)),
                text=f"AI Evaluating ({idx + 1}/{total_files}): {filename}"
            )
            try:
                eval_data = grade_submission(api_key, text, rubric, max_marks)
                results_list.append({
                    "Student File": filename,
                    "Score": float(eval_data.get("score", 0)),
                    "Max Marks": max_marks,
                    "Percentage (%)": round((float(eval_data.get("score", 0)) / max_marks) * 100, 1),
                    "Strengths": eval_data.get("strengths", ""),
                    "Missing Points": eval_data.get("missing_points", ""),
                    "Viva Questions": eval_data.get("viva_questions", [])
                })
            except Exception as e:
                st.error(f"Failed on {filename}: {e}")

        progress_bar.empty()

        if results_list:
            df = pd.DataFrame(results_list)
            avg_score = round(df["Score"].mean(), 2)
            top_score = df["Score"].max()

            # --- Top 4 Colorful KPI Metric Cards ---
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-title">Total Submissions</div><div class="kpi-value">{len(df)}</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="kpi-card kpi-green"><div class="kpi-title">Class Average</div><div class="kpi-value">{avg_score} / {max_marks}</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="kpi-card kpi-purple"><div class="kpi-title">Highest Score</div><div class="kpi-value">{top_score} / {max_marks}</div></div>', unsafe_allow_html=True)
            with c4:
                st.markdown(f'<div class="kpi-card kpi-red"><div class="kpi-title">Plagiarism Alerts</div><div class="kpi-value">{len(alerts)}</div></div>', unsafe_allow_html=True)

            # --- Interactive Dashboard Tabs ---
            tab1, tab2, tab3, tab4 = st.tabs([
                "📊 Score Analytics",
                "🚨 Plagiarism Matrix",
                "📝 Student Scorecards & Viva",
                "📥 Export Marksheet"
            ])

            with tab1:
                st.subheader("📈 Student Score Comparison Chart")
                chart_df = df.set_index("Student File")[["Score"]]
                st.bar_chart(chart_df, color="#7C3AED")

            with tab2:
                st.subheader("🔍 Intra-Cohort Plagiarism Detection (Threshold ≥ 60%)")
                if alerts:
                    st.error(f"⚠️ {len(alerts)} High-Similarity Pair(s) Flagged!")
                    st.dataframe(pd.DataFrame(alerts), use_container_width=True)
                else:
                    st.success("✅ Clean Cohort! All pairwise cosine similarities are below 60%.")

            with tab3:
                st.subheader("🎯 Individual Feedback & Generated Viva Questions")
                for row in results_list:
                    with st.expander(f"📄 {row['Student File']}  |  Score: {row['Score']}/{max_marks} ({row['Percentage (%)']}%)", expanded=True):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f'<div class="feedback-box-good"><b>✅ Strengths</b><br>{row["Strengths"]}</div>', unsafe_allow_html=True)
                        with col_b:
                            st.markdown(f'<div class="feedback-box-bad"><b>❌ Missing Points</b><br>{row["Missing Points"]}</div>', unsafe_allow_html=True)

                        viva_html = "".join([f"<li>{q}</li>" for q in row["Viva Questions"]])
                        st.markdown(f'<div class="viva-box"><b>🎤 Tailored Viva-Voce Questions</b><ol style="margin-bottom:0;">{viva_html}</ol></div>', unsafe_allow_html=True)

            with tab4:
                st.subheader("📋 Complete Gradebook Preview")
                export_df = df.copy()
                export_df["Viva Questions"] = export_df["Viva Questions"].apply(lambda x: " | ".join(x))
                st.dataframe(export_df, use_container_width=True)
                csv_bytes = export_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Official CSV / Excel Marksheet",
                    data=csv_bytes,
                    file_name="EvalAI_Class_Marksheet.csv",
                    mime="text/csv",
                    type="primary"
                )
