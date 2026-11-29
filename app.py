"""
CampusPe AI/ML Candidate-Job Suitability Interactive Application.
Fulfills SecHuman Expert Evaluation
- Job description entry
- Real-time prediction display:
  * Matching score (0-100)
  * Suitability classification (Suitable, Partially Suitable, Unsuitable)
  * Matched skills
  * Missing mandatory requirements
  * Experience and qualification assessment
  * Prediction explanation & information distinction
"""

import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from src.predictor import predict, predict_pdf
from src.preprocessor import extract_text_from_pdf

st.set_page_config(
    page_title="CampusPe AI/ML | Candidate Suitability Evaluator",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #3498db;
        margin-bottom: 10px;
    }
    .badge-suitable {
        background-color: #2ecc71;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
    }
    .badge-partial {
        background-color: #f39c12;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
    }
    .badge-unsuitable {
        background-color: #e74c3c;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
    }
    .pill {
        display: inline-block;
        padding: 3px 8px;
        margin: 2px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 500;
    }
    .pill-green { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
    .pill-red { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
    .pill-gray { background-color: #e2e3e5; color: #383d41; border: 1px solid #d6d8db; }
</style>
""", unsafe_allow_html=True)

st.title("🎯 CampusPe AI/ML | Candidate-Job Suitability Engine")
st.caption("Technical Assessment Solution | Production Stacking Hybrid Model (Sentence-Transformers + Structured Constraints)")

# Preloaded sample templates for fast evaluator testing
SAMPLE_RESUMES = {
    "Custom / Blank": ("", ""),
    "Senior ML Engineer (High Match - Suitable)": (
        """Alex Mercer
Email: alex.mercer@email.com
Professional Summary:
Lead Machine Learning Engineer with 6+ years of experience specializing in Natural Language Processing, Deep Learning, and production ML pipelines. Proven track record deploying Transformer architectures, PyTorch models, and real-time inference APIs using Docker, Kubernetes, and AWS SageMaker.

Core Competencies:
Python, PyTorch, TensorFlow, Scikit-Learn, Docker, Kubernetes, AWS, SQL, CI/CD, MLOps, FastAPI, Git, Linux.

Professional Experience:
Senior ML Engineer | Apex AI Labs (2021 - Present)
- Architected and trained multi-modal semantic search models using Sentence-Transformers, serving 5M+ daily queries.
- Deployed scalable microservices on AWS EKS using Docker and automated CI/CD pipelines.

Machine Learning Engineer | DataCore Systems (2018 - 2021)
- Developed supervised classification and ranking algorithms using Scikit-Learn and PyTorch.
- Reduced model latency by 40% using TensorRT and ONNX optimizations.

Education:
Master of Science in Computer Science | Stanford University (2018)
Bachelor of Technology in Computer Science | 2016
""",
        """Role: Senior Machine Learning Engineer
Department: Core AI Platform
Location: Hybrid

Job Overview:
We are looking for a Senior Machine Learning Engineer to lead the design and deployment of scalable NLP and deep learning systems.

Required Qualifications & Experience:
- Minimum 4+ years of hands-on experience in Machine Learning and Python.
- Must have: Python, PyTorch or TensorFlow, Scikit-Learn, Docker, AWS.
- Strong knowledge of NLP, Transformer models, and vector embeddings.
- Experience with Kubernetes, MLOps, and CI/CD pipelines is preferred.
- Master's or Bachelor's degree in Computer Science, Data Science, or related field.
"""
    ),
    "Junior Web Developer applying for ML Role (Partial Match)": (
        """David Kim
Summary:
Full Stack Developer with 2 years of experience building web applications using Python, JavaScript, Django, and PostgreSQL. Familiar with basic machine learning concepts and eager to transition into applied AI.

Skills:
Python, JavaScript, Django, SQL, PostgreSQL, Git, HTML/CSS, basic Scikit-Learn, Pandas.

Experience:
Web Developer | CodeCraft (2022 - Present)
- Built internal data dashboards using Python, Django, and PostgreSQL.
- Implemented basic regression models in Scikit-Learn for monthly traffic forecasting.

Education:
Bachelor of Science in Information Technology | 2022
""",
        """Role: Machine Learning Engineer
Requirements:
- Minimum 3+ years of experience in Machine Learning.
- Must have: Python, PyTorch, Deep Learning, Docker, AWS.
- Strong understanding of statistical modeling and modern AI architectures.
- Bachelor's or Master's degree in Computer Science.
"""
    ),
    "Sales Associate applying for Senior ML Role (Unsuitable)": (
        """Michael Brown
Professional Summary:
Dynamic Senior Sales Representative with 7 years of experience in retail sales, customer relationship management (CRM), and B2B client acquisition. Proven ability to meet and exceed quarterly revenue quotas through strategic negotiation and active listening.

Key Skills:
Sales Strategy, B2B Negotiation, CRM, Salesforce, Lead Generation, Client Relations, Communication, Microsoft Office, Excel.

Work History:
Senior Sales Lead | Horizon Retail Group (2019 - Present)
- Managed client relationships and closed $1.2M in annual enterprise software sales.
- Trained 15 junior sales associates on CRM workflows and cold calling techniques.

Education:
Bachelor of Business Administration | 2019
""",
        """Role: Senior Machine Learning Engineer
Requirements:
- Minimum 5+ years of experience in Machine Learning and Deep Learning.
- Must have: Python, PyTorch, Scikit-Learn, Docker, AWS, MLOps.
- Advanced degree in Computer Science, Engineering, or Mathematics.
"""
    )
}

# Sidebar Info & Benchmark
with st.sidebar:
    st.header("📌 Model Performance & Specs")
    st.markdown("""
    **Model Architecture:**
    - **Hybrid Stacking Ensemble**
    - Contextual dense semantic embeddings (`all-MiniLM-L6-v2`)
    - Structured lexical & constraint engine (ESCO/O*NET skill ontology, experience gap, qualification check)
    - Calibrated classifier (Sigmoid CV)
    """)
    st.divider()
    st.subheader("📊 Benchmark Results")
    st.markdown("""
    | Model Approach | Accuracy | Macro F1 | ROC-AUC |
    | :--- | :--- | :--- | :--- |
    | **Baseline (TF-IDF)** | 40.2% | 0.283 | 0.500 |
    | **Semantic SBERT** | 50.8% | 0.280 | 0.590 |
    | **Classical ML** | 56.9% | 0.510 | 0.729 |
    | **Hybrid Ensemble** | **56.3%** | **0.434** | **0.719** |
    """)
    st.caption("Evaluated on stratified held-out test set (480 pairs). 5-Fold CV Mean Macro-F1: 0.4013.")

# Quick Scenario Selector
selected_scenario = st.selectbox(
    "💡 Choose a Pre-loaded Test Scenario (or enter your own):",
    list(SAMPLE_RESUMES.keys()),
    index=1
)
default_resume, default_jd = SAMPLE_RESUMES[selected_scenario]

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("1. Candidate Resume")
    input_mode = st.radio("Resume Input Mode:", ["Plain Text Entry", "Upload Resume PDF"], horizontal=True)
    
    resume_text = ""
    if input_mode == "Upload Resume PDF":
        uploaded_file = st.file_uploader("Upload candidate resume (.pdf)", type=["pdf"])
        if uploaded_file is not None:
            try:
                resume_text = extract_text_from_pdf(uploaded_file)
                st.success(f"Successfully extracted {len(resume_text.split())} words from PDF.")
                with st.expander("View Extracted PDF Text"):
                    st.text(resume_text[:1000] + ("..." if len(resume_text) > 1000 else ""))
            except Exception as e:
                st.error(f"Error reading PDF: {e}")
    else:
        resume_text = st.text_area(
            "Paste candidate resume text:",
            value=default_resume,
            height=320,
            placeholder="Paste complete candidate resume text here..."
        )

with col_right:
    st.subheader("2. Job Description")
    st.write("") # spacing
    st.write("") # spacing
    jd_text = st.text_area(
        "Paste job description text:",
        value=default_jd,
        height=355,
        placeholder="Paste full job posting, requirements, and responsibilities here..."
    )

st.divider()

if st.button("🚀 Evaluate Candidate Suitability", type="primary", use_container_width=True):
    if not resume_text.strip():
        st.warning("Please provide a candidate resume (either via text entry or PDF upload).")
    elif not jd_text.strip():
        st.warning("Please provide a job description.")
    else:
        with st.spinner("Analyzing candidate suitability, extracting skills, and assessing qualifications..."):
            result = predict(resume_text, jd_text)

        # Output Summary Cards
        score = result["matching_score"]
        suitability = result["suitability"]
        conf = result["confidence"]

        if suitability == "Suitable":
            badge_html = f'<span class="badge-suitable">SUITABLE</span>'
            score_color = "#2ecc71"
        elif suitability == "Partially Suitable":
            badge_html = f'<span class="badge-partial">PARTIALLY SUITABLE</span>'
            score_color = "#f39c12"
        else:
            badge_html = f'<span class="badge-unsuitable">UNSUITABLE</span>'
            score_color = "#e74c3c"

        st.subheader("🎯 Evaluation Results")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Matching Score", f"{score:.1f} / 100")
        with m2:
            st.markdown(f"**Suitability Classification**<br>{badge_html}", unsafe_allow_html=True)
        with m3:
            st.metric("Model Confidence", f"{conf * 100:.1f}%")
        with m4:
            st.metric("Matched Skills Count", len(result["matched_skills"]))

        # Detailed Breakdown Tabs
        tab_skills, tab_exp, tab_expl, tab_expert, tab_json = st.tabs([
            "🛠️ Skills Analysis",
            "🎓 Experience & Qualification",
            "📝 Explanation & Information Gap",
            "🧑‍💼 Human Expert Evaluation",
            "💻 Raw JSON Response"
        ])

        with tab_skills:
            st.markdown("### Core Technical & Domain Skills")
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**✅ Matched Skills**")
                if result["matched_skills"]:
                    for s in result["matched_skills"]:
                        st.markdown(f'<span class="pill pill-green">✓ {s}</span>', unsafe_allow_html=True)
                else:
                    st.info("No direct skill matches found.")

            with c2:
                st.markdown("**⚠️ Missing Mandatory Requirements**")
                if result["missing_mandatory_requirements"]:
                    for s in result["missing_mandatory_requirements"]:
                        st.markdown(f'<span class="pill pill-red">✕ {s}</span>', unsafe_allow_html=True)
                else:
                    st.success("All mandatory requirements satisfied!")

            with c3:
                st.markdown("**ℹ️ Missing Optional / Nice-to-Have Skills**")
                if result["missing_optional_skills"]:
                    for s in result["missing_optional_skills"][:8]:
                        st.markdown(f'<span class="pill pill-gray">○ {s}</span>', unsafe_allow_html=True)
                else:
                    st.write("None identified.")

        with tab_exp:
            st.markdown("### Experience & Academic Qualifications")
            e1, e2 = st.columns(2)

            with e1:
                st.markdown("**Professional Experience:**")
                exp_data = result["experience_assessment"]
                st.write(f"- **Candidate Experience:** ~{exp_data['candidate_experience_years']:.1f} years")
                st.write(f"- **Required Experience:** {exp_data['required_experience_years']:.1f} years")
                st.write(f"- **Experience Gap:** {exp_data['experience_gap_years']:+.1f} years")
                if exp_data["experience_satisfied"]:
                    st.success(exp_data["summary"])
                else:
                    st.warning(exp_data["summary"])

            with e2:
                st.markdown("**Educational Qualification:**")
                deg_data = result["qualification_assessment"]
                st.write(f"- **Candidate Qualification:** {deg_data['candidate_qualification']}")
                st.write(f"- **Required Qualification:** {deg_data['required_qualification']}")
                if deg_data["qualification_satisfied"]:
                    st.success(deg_data["summary"])
                else:
                    st.warning(deg_data["summary"])

        with tab_expl:
            st.markdown("### Prediction Explanation")
            st.info(result["prediction_explanation"])

            st.markdown("### Information Distinction Analysis")
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Unconfirmed / Missing Resume Information:**")
                st.write(result["distinction_summary"]["missing_information"])
            with d2:
                st.markdown("**Confirmed Mismatches & Dealbreakers:**")
                st.write(result["distinction_summary"]["confirmed_mismatches"])

            st.caption(f"Score Meaning Guide: {result['score_meaning']}")

        with tab_expert:
            st.markdown("### 🧑‍💼 Senior Technical Recruiter & Expert Evaluation")
            st.caption("Human-in-the-Loop (HITL) Assessment: Contextual hiring judgment balancing statistical models.")

            expert = result.get("human_expert_evaluation", {})
            if expert:
                # Top metrics comparing ML vs Human
                ex_c1, ex_c2, ex_c3, ex_c4 = st.columns(4)
                with ex_c1:
                    st.metric("Human Expert Score", f"{expert['expert_score']:.1f} / 100", delta=f"{expert['score_delta_vs_ml']:+.1f} vs ML")
                with ex_c2:
                    ex_badge = "badge-suitable" if expert['expert_suitability'] == "Suitable" else ("badge-partial" if expert['expert_suitability'] == "Partially Suitable" else "badge-unsuitable")
                    st.markdown(f"**Expert Suitability**<br><span class='{ex_badge}'>{expert['expert_suitability'].upper()}</span>", unsafe_allow_html=True)
                with ex_c3:
                    st.metric("Career Stage", expert['career_stage'].split('(')[0].strip())
                with ex_c4:
                    st.metric("Project Depth", expert['project_depth_rating'].split('(')[0].strip())

                st.divider()

                # Recruiter Verdict
                st.markdown("#### 📋 Executive Recruiter Verdict")
                st.info(expert['recruiter_verdict'])

                # Divergence Analysis
                st.markdown("#### 🔍 ML Model vs Human Expert Divergence")
                st.markdown(f"> {expert['divergence_analysis']}")

                # Seniority Fit Matrix & Project Evidence
                h_col1, h_col2 = st.columns(2)
                with h_col1:
                    st.markdown("#### 🎯 Seniority-Tier Fit Matrix")
                    fit_m = expert.get("seniority_fit_matrix", {})
                    st.write(f"- **Intern / Fresher Track:** {fit_m.get('intern_fresher_fit', 'N/A')}")
                    st.write(f"- **Junior Engineer (1-2 yrs):** {fit_m.get('junior_engineer_fit', 'N/A')}")
                    st.write(f"- **Mid-Level Engineer (3-5 yrs):** {fit_m.get('mid_level_engineer_fit', 'N/A')}")
                    st.write(f"- **Senior Lead (5+ yrs):** {fit_m.get('senior_lead_fit', 'N/A')}")

                with h_col2:
                    st.markdown("#### 🚀 Project Execution & Evidence")
                    for ev in expert.get("project_evidence", []):
                        st.markdown(f"- ✅ **{ev}**")
                    if not expert.get("project_evidence"):
                        st.write("No specific deployment or empirical metrics detected.")

                st.divider()

                # Transferable skills & Interview questions
                t_col1, t_col2 = st.columns(2)
                with t_col1:
                    st.markdown("#### 🔄 Transferable Skills & Tooling Equivalencies")
                    if expert.get("transferable_skills"):
                        for t in expert["transferable_skills"]:
                            st.markdown(f"- 💡 {t}")
                    else:
                        st.write("Direct keyword overlap satisfied without major architectural substitutions.")

                with t_col2:
                    st.markdown("#### 🎯 Recommended Technical Interview Questions")
                    for idx, q in enumerate(expert.get("suggested_interview_questions", []), 1):
                        st.markdown(f"**Q{idx}:** {q}")
            else:
                st.info("Human expert evaluation not computed.")

        with tab_json:
            st.markdown("### JSON API Output (Conforms to Section 3)")
            st.json(result)
