
import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt

from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)


# =========================================================
# PROFESSIONAL UI
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

.block-container {
    padding-top: 1.2rem;
    padding-left: 2.3rem;
    padding-right: 2.3rem;
    max-width: 1280px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}

section[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(135deg, #0f172a, #1d4ed8);
    padding: 24px 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0px 10px 25px rgba(15,23,42,0.20);
}

.hero h1 {
    color: white;
    font-size: 34px;
    line-height: 1.2;
    margin-bottom: 8px;
}

.hero p {
    color: #e5e7eb;
    font-size: 15px;
    margin-bottom: 0;
}

[data-testid="metric-container"] {
    background-color: white;
    padding: 16px;
    border-radius: 14px;
    box-shadow: 0px 4px 14px rgba(15,23,42,0.08);
    border: 1px solid #e5e7eb;
}

[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 14px;
    box-shadow: 0px 4px 14px rgba(15,23,42,0.08);
}

[data-testid="stFileUploader"] {
    background-color: #ffffff;
    padding: 12px;
    border-radius: 14px;
    border: 2px dashed #94a3b8;
}

[data-testid="stFileUploader"] * {
    color: #111827 !important;
}

h1, h2, h3 {
    color: #0f172a;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <h1>AI Resume Screening & Job Recommendation</h1>
    <p>
        A deep-learning based resume analysis system using SBERT embeddings,
        MLP classification, skill matching, and recruiter-style recommendations.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_sbert_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


sbert_model = load_sbert_model()


# =========================================================
# JOB DATABASE
# =========================================================

jobs_data = [
    {
        "Job Title": "Information Technology",
        "Description": "IT support, computer systems, networking, software, hardware, troubleshooting, technical support, systems administration, cybersecurity, databases.",
        "Skills": ["computer", "network", "software", "hardware", "technical support", "database", "security", "system", "troubleshooting", "it"]
    },
    {
        "Job Title": "Web Developer",
        "Description": "Website development, frontend, backend, HTML, CSS, JavaScript, React, PHP, MySQL, API integration, responsive design.",
        "Skills": ["html", "css", "javascript", "react", "php", "mysql", "frontend", "backend", "api", "web development"]
    },
    {
        "Job Title": "Data Analyst",
        "Description": "Data cleaning, SQL, Excel, Power BI, Tableau, dashboards, statistics, visualization, business analytics and reporting.",
        "Skills": ["python", "sql", "excel", "power bi", "tableau", "statistics", "dashboard", "analytics", "visualization", "reporting"]
    },
    {
        "Job Title": "Machine Learning Engineer",
        "Description": "Machine learning, deep learning, Python, TensorFlow, PyTorch, neural networks, NLP, model training, classification and regression.",
        "Skills": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "neural network", "nlp", "classification", "regression", "model"]
    },
    {
        "Job Title": "Accountant",
        "Description": "Accounting, bookkeeping, financial reporting, auditing, taxation, payroll, ledger, reconciliation, balance sheet, income statement and Excel.",
        "Skills": ["accounting", "bookkeeping", "financial reporting", "audit", "tax", "payroll", "ledger", "reconciliation", "balance sheet", "excel"]
    },
    {
        "Job Title": "Finance",
        "Description": "Financial analysis, investment, banking, budgeting, forecasting, risk analysis, valuation, cash flow, accounting and financial statements.",
        "Skills": ["finance", "investment", "banking", "budgeting", "forecasting", "risk", "valuation", "cash flow", "financial statements", "excel"]
    },
    {
        "Job Title": "Human Resource",
        "Description": "Human resource management, recruitment, employee relations, training, payroll, performance appraisal, leadership and workplace administration.",
        "Skills": ["hr", "human resource", "recruitment", "training", "employee relations", "payroll", "performance appraisal", "leadership", "communication", "staff"]
    },
    {
        "Job Title": "Engineering",
        "Description": "Engineering design, mechanical systems, manufacturing, maintenance, AutoCAD, SolidWorks, quality control, production and technical problem solving.",
        "Skills": ["engineering", "mechanical", "autocad", "solidworks", "manufacturing", "maintenance", "quality control", "production", "design", "technical"]
    },
    {
        "Job Title": "Business Development",
        "Description": "Business development, sales strategy, client relationship, market research, negotiation, partnership development and revenue growth.",
        "Skills": ["business development", "sales", "client", "market research", "negotiation", "partnership", "revenue", "strategy", "communication", "marketing"]
    },
    {
        "Job Title": "Sales",
        "Description": "Sales, customer relationship, negotiation, targets, product promotion, client management, retail, revenue generation and communication.",
        "Skills": ["sales", "customer", "negotiation", "target", "promotion", "client", "retail", "revenue", "communication", "marketing"]
    },
    {
        "Job Title": "Teacher",
        "Description": "Teaching, lesson planning, classroom management, student assessment, curriculum, education, mentoring and communication.",
        "Skills": ["teaching", "lesson", "classroom", "student", "assessment", "curriculum", "education", "mentoring", "communication", "training"]
    },
    {
        "Job Title": "Healthcare",
        "Description": "Healthcare, patient care, medical records, hospital, clinical support, nursing, treatment, health services and medical terminology.",
        "Skills": ["healthcare", "patient", "medical", "hospital", "clinical", "nursing", "treatment", "health", "records", "care"]
    }
]

jobs_df = pd.DataFrame(jobs_data)


# =========================================================
# TEXT PROCESSING
# =========================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_pdf(uploaded_file):
    text = ""
    try:
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
    except Exception:
        return ""
    return text


def extract_email(text):
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", str(text))
    return match.group(0) if match else "Not found"


def extract_phone(text):
    match = re.search(r"(\+?\d[\d\s\-()]{7,}\d)", str(text))
    return match.group(0).strip() if match else "Not found"


def extract_name(text):
    lines = [line.strip() for line in str(text).split("\n") if line.strip()]
    ignore_words = ["resume", "curriculum vitae", "cv", "email", "phone", "mobile", "address", "linkedin", "github", "profile", "summary"]

    for line in lines[:10]:
        lower_line = line.lower()
        if any(word in lower_line for word in ignore_words):
            continue

        line_clean = re.sub(r"[^a-zA-Z\s]", "", line).strip()
        words = line_clean.split()

        if 2 <= len(words) <= 4 and len(line_clean) <= 40:
            return line_clean.title()

    return "Not found"


def contains_any(text, words):
    text = str(text).lower()
    return any(word.lower() in text for word in words)


def count_years_experience(text):
    text = str(text).lower()
    years = re.findall(r"(\d+)\+?\s*(?:years|year)", text)
    if years:
        return max([int(y) for y in years])
    return 0


def skill_match_score(resume_text, skills):
    matched = []
    for skill in skills:
        if skill.lower() in resume_text.lower():
            matched.append(skill)

    score = len(matched) / len(skills) if skills else 0
    return score, matched


def experience_bonus(resume_text):
    bonus = 0
    years = count_years_experience(resume_text)

    if years >= 5:
        bonus += 0.05
    elif years >= 2:
        bonus += 0.03
    elif years >= 1:
        bonus += 0.02

    if contains_any(resume_text, ["work experience", "employment history", "professional experience"]):
        bonus += 0.02

    if contains_any(resume_text, ["project", "developed", "created", "managed", "implemented", "designed"]):
        bonus += 0.02

    if contains_any(resume_text, ["bachelor", "degree", "diploma", "mba", "certified", "certificate"]):
        bonus += 0.01

    return min(bonus, 0.10)


def suitability_label(score):
    if score >= 80:
        return "Highly Suitable"
    elif score >= 65:
        return "Suitable"
    elif score >= 50:
        return "Moderately Suitable"
    elif score >= 35:
        return "Weak Match"
    else:
        return "Not Recommended"


def generate_strengths(predicted_category, job_title, matched_skills, resume_text):
    strengths = []

    if predicted_category:
        strengths.append(f"The resume is classified as {predicted_category}, showing a clear professional direction.")

    if matched_skills:
        strengths.append("Matched important skills: " + ", ".join(matched_skills[:8]))

    years = count_years_experience(resume_text)
    if years >= 5:
        strengths.append(f"Strong professional experience with around {years}+ years mentioned.")
    elif years >= 1:
        strengths.append(f"Some professional experience with around {years}+ years mentioned.")

    if contains_any(resume_text, ["project", "implemented", "developed", "created", "managed", "designed"]):
        strengths.append("The resume shows practical project or implementation experience.")

    if contains_any(resume_text, ["bachelor", "degree", "diploma", "mba", "certified", "certificate"]):
        strengths.append("Education or certification is clearly mentioned.")

    if not strengths:
        strengths.append("The resume contains general professional information, but role-specific strengths are limited.")

    return strengths


def generate_weaknesses(required_skills, matched_skills, resume_text):
    missing = [skill for skill in required_skills if skill not in matched_skills]
    weaknesses = []

    if missing:
        weaknesses.append("Missing or weakly mentioned skills: " + ", ".join(missing[:6]))

    if count_years_experience(resume_text) == 0:
        weaknesses.append("Years of experience are not clearly stated.")

    if not weaknesses:
        weaknesses.append("No major weakness found based on the selected job role.")

    return weaknesses


def generate_hr_recommendation(job_title, label, score):
    if label in ["Highly Suitable", "Suitable"]:
        return f"The candidate is {label.lower()} for the {job_title} role with a match score of {score}%. The candidate can be considered for interview."
    elif label == "Moderately Suitable":
        return f"The candidate is moderately suitable for the {job_title} role with a match score of {score}%. The candidate may be considered if training is available."
    elif label == "Weak Match":
        return f"The candidate is a weak match for the {job_title} role with a match score of {score}%. The resume has limited alignment with the job requirements."
    else:
        return f"The candidate is not recommended for the {job_title} role with a match score of {score}%. The resume does not show enough relevant skills for this role."


# =========================================================
# DATASET LOADING AND TRAINING
# =========================================================

def load_resume_dataset(uploaded_dataset):
    if uploaded_dataset is not None:
        df = pd.read_csv(uploaded_dataset)
    else:
        df = pd.read_csv("Resume dataset.csv")

    df = df[["Resume", "Category"]].dropna()
    df["Resume"] = df["Resume"].astype(str).apply(clean_text)
    df["Category"] = df["Category"].astype(str).str.strip()
    return df


@st.cache_resource
def train_category_model(dataset_csv_bytes=None):
    from io import BytesIO

    if dataset_csv_bytes is not None:
        df = pd.read_csv(BytesIO(dataset_csv_bytes))
    else:
        df = pd.read_csv("Resume dataset.csv")

    # Validate required columns
    required_columns = ["Resume", "Category"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}. Your CSV must contain Resume and Category.")

    df = df[["Resume", "Category"]].dropna()
    df["Resume"] = df["Resume"].astype(str).apply(clean_text)
    df["Category"] = df["Category"].astype(str).str.strip()

    # Remove very tiny categories if any
    category_counts = df["Category"].value_counts()
    valid_categories = category_counts[category_counts >= 2].index
    df = df[df["Category"].isin(valid_categories)].reset_index(drop=True)

    # Limit sample size so the app runs faster on normal laptops
    max_rows = 1200
    if len(df) > max_rows:
        per_category = max(2, max_rows // df["Category"].nunique())
        df = df.groupby("Category", group_keys=False).apply(
            lambda x: x.sample(min(len(x), per_category), random_state=42)
        ).reset_index(drop=True)

    texts = df["Resume"].tolist()
    labels = df["Category"].tolist()

    X = sbert_model.encode(texts, show_progress_bar=False)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        max_iter=350,
        random_state=42
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "cm": confusion_matrix(y_test, y_pred),
        "loss_curve": clf.loss_curve_,
        "total_resumes": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "categories": list(label_encoder.classes_)
    }

    return clf, label_encoder, metrics, df


def predict_category(resume_text, clf, label_encoder):
    emb = sbert_model.encode([resume_text], show_progress_bar=False)
    pred = clf.predict(emb)[0]
    proba = np.max(clf.predict_proba(emb)[0])
    category = label_encoder.inverse_transform([pred])[0]
    return category, round(proba * 100, 2), emb


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("## AI Resume System")
st.sidebar.caption("Professional resume screening dashboard")

st.sidebar.markdown("---")
st.sidebar.markdown("### Upload Resumes")
uploaded_resumes = st.sidebar.file_uploader(
    "Upload resume PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Menu")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Resume Ranking", "Candidate Report", "Methodology"],
    index=0
)


# Train model using uploaded dataset if available.
# If no dataset is uploaded, the file must be in the same folder as app.py with this exact name:
# Resume dataset.csv

try:
    category_model, label_encoder, training_metrics, dataset_df = train_category_model(None)

except Exception as e:
    st.error("Dataset loading/training error.")
    st.exception(e)
    st.info("Make sure Resume dataset.csv is in the same folder as app.py and has these columns: Resume and Category.")
    st.stop()


# =========================================================
# RESUME EVALUATION
# =========================================================

def evaluate_resume(uploaded_resume):
    raw_text = extract_text_from_pdf(uploaded_resume)
    cleaned_resume = clean_text(raw_text)

    candidate_name = extract_name(raw_text)
    candidate_email = extract_email(raw_text)
    candidate_phone = extract_phone(raw_text)

    predicted_category, category_confidence, resume_embedding = predict_category(cleaned_resume, category_model, label_encoder)

    job_embeddings = sbert_model.encode(jobs_df["Description"].tolist(), show_progress_bar=False)
    semantic_scores = cosine_similarity(resume_embedding, job_embeddings)[0]

    final_results = []

    for i, row in jobs_df.iterrows():
        skill_score, matched_skills = skill_match_score(cleaned_resume, row["Skills"])
        title_words = row["Job Title"].lower().split()
        title_score = 1 if contains_any(cleaned_resume, title_words) else 0
        exp_score = experience_bonus(cleaned_resume)

        # Category alignment score
        category_text = clean_text(predicted_category)
        job_title_text = clean_text(row["Job Title"])
        category_alignment = 1 if any(word in category_text for word in job_title_text.split()) else 0

        final_score = (
            0.35 * semantic_scores[i] +
            0.30 * skill_score +
            0.15 * (category_confidence / 100) +
            0.10 * title_score +
            0.05 * exp_score +
            0.05 * category_alignment
        )

        match_percentage = round(final_score * 100, 2)
        label = suitability_label(match_percentage)

        strengths = generate_strengths(predicted_category, row["Job Title"], matched_skills, cleaned_resume)
        weaknesses = generate_weaknesses(row["Skills"], matched_skills, cleaned_resume)
        recommendation = generate_hr_recommendation(row["Job Title"], label, match_percentage)

        final_results.append({
            "Filename": uploaded_resume.name,
            "Candidate Name": candidate_name,
            "Email": candidate_email,
            "Phone": candidate_phone,
            "Predicted Category": predicted_category,
            "Category Confidence": category_confidence,
            "Recommended Job": row["Job Title"],
            "Semantic Score": round(semantic_scores[i] * 100, 2),
            "Skill Match": round(skill_score * 100, 2),
            "Title Match": round(title_score * 100, 2),
            "Experience Bonus": round(exp_score * 100, 2),
            "Matched Skills": ", ".join(matched_skills) if matched_skills else "None",
            "Match Percentage": match_percentage,
            "Evaluation": label,
            "Strengths": strengths,
            "Weaknesses": weaknesses,
            "HR Recommendation": recommendation,
            "Resume Text": raw_text
        })

    result_df = pd.DataFrame(final_results)
    result_df = result_df.sort_values(by="Match Percentage", ascending=False).reset_index(drop=True)
    result_df.index = result_df.index + 1
    return result_df


# =========================================================
# MAIN APP
# =========================================================

if uploaded_resumes:
    all_best_rows = []
    all_detailed_results = []

    for uploaded_resume in uploaded_resumes:
        result_df = evaluate_resume(uploaded_resume)
        best_row = result_df.iloc[0].copy()
        all_best_rows.append(best_row)
        all_detailed_results.append(result_df)

    summary_df = pd.DataFrame(all_best_rows)
    summary_df = summary_df.sort_values(by="Match Percentage", ascending=False).reset_index(drop=True)
    summary_df.insert(0, "Rank", range(1, len(summary_df) + 1))

    display_summary = summary_df[
        [
            "Rank",
            "Filename",
            "Candidate Name",
            "Email",
            "Phone",
            "Predicted Category",
            "Category Confidence",
            "Recommended Job",
            "Match Percentage",
            "Evaluation",
            "Matched Skills"
        ]
    ]

    if page == "Dashboard":
        st.subheader("Dashboard")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Uploaded Resumes", len(summary_df))
        c2.metric("Highly Suitable", len(summary_df[summary_df["Evaluation"] == "Highly Suitable"]))
        c3.metric("Suitable", len(summary_df[summary_df["Evaluation"] == "Suitable"]))
        c4.metric("Highest Score", str(summary_df["Match Percentage"].max()) + "%")

        st.markdown("### Top Recommended Candidates")
        st.dataframe(display_summary.head(5), use_container_width=True)

        st.markdown("### Match Score by Resume")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(summary_df["Filename"], summary_df["Match Percentage"])
        ax.set_xlabel("Match Percentage")
        ax.set_ylabel("Resume")
        ax.set_title("Best Job Match Score")
        ax.invert_yaxis()
        st.pyplot(fig)

    elif page == "Resume Ranking":
        st.subheader("Overall Resume Ranking")
        st.dataframe(display_summary, use_container_width=True)

    elif page == "Candidate Report":
        st.subheader("Detailed Candidate Report")

        options = [
            f"{row['Filename']} - {row['Recommended Job']} ({row['Match Percentage']}%)"
            for _, row in summary_df.iterrows()
        ]

        selected = st.selectbox("Select Candidate", options)
        selected_index = options.index(selected)

        result_df = all_detailed_results[selected_index]
        best_job = result_df.iloc[0]

        st.write("### Candidate Details")
        col1, col2, col3 = st.columns(3)
        col1.write("**Name:** " + str(best_job["Candidate Name"]))
        col2.write("**Email:** " + str(best_job["Email"]))
        col3.write("**Phone:** " + str(best_job["Phone"]))

        st.write("### AI Final Judgment")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Category", best_job["Predicted Category"])
        m2.metric("Recommended Job", best_job["Recommended Job"])
        m3.metric("Match Score", str(best_job["Match Percentage"]) + "%")
        m4.metric("Evaluation", best_job["Evaluation"])

        st.write("### Candidate Strengths")
        for strength in best_job["Strengths"]:
            st.success("✔ " + strength)

        st.write("### Improvement Areas")
        for weakness in best_job["Weaknesses"]:
            st.warning("⚠ " + weakness)

        st.write("### HR Recommendation")
        st.info(best_job["HR Recommendation"])

        st.write("### Job Ranking for This Resume")
        detailed_display = result_df[
            [
                "Recommended Job",
                "Semantic Score",
                "Skill Match",
                "Title Match",
                "Experience Bonus",
                "Match Percentage",
                "Evaluation",
                "Matched Skills"
            ]
        ]
        st.dataframe(detailed_display, use_container_width=True)

        with st.expander("View Extracted Resume Text"):
            st.text_area("Resume Text", best_job["Resume Text"][:5000], height=240)

    elif page == "Methodology":
        st.subheader("Methodology")

        st.write("""
        The system follows these steps:

        1. Load the resume dataset.
        2. Train a resume category prediction model using SBERT embeddings and MLP classifier.
        3. Upload one or more candidate resumes.
        4. Extract text from PDF resumes.
        5. Predict the resume category.
        6. Compare the resume with job descriptions using semantic similarity.
        7. Match skills with each job requirement.
        8. Calculate final match percentage.
        9. Recommend the most suitable job role.
        10. Generate strengths, weaknesses, and HR-style recommendation.
        """)

        st.subheader("Final Score Formula")
        st.write("""
        Final score is calculated using:

        - 35% semantic similarity
        - 30% skill matching
        - 15% category prediction confidence
        - 10% job title relevance
        - 5% experience and education indicators
        - 5% category-job alignment
        """)

else:
    if page == "Dashboard":
        st.subheader("Dashboard")

        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset Resumes", training_metrics["total_resumes"])
        c2.metric("Categories", len(training_metrics["categories"]))
        c3.metric("Model", "SBERT + MLP")

        st.info("Upload one or more resume PDF files from the sidebar to start screening.")

        st.markdown("### What this system will show")
        st.write("""
        - Predicted resume category
        - Recommended job role
        - Match percentage and suitability level
        - Candidate strengths and weaknesses
        """)

    elif page == "Methodology":
        st.subheader("Methodology")
        st.write("""
        This system trains a category prediction model using your resume dataset.
        It then analyzes uploaded PDF resumes and recommends the best matching job role
        using deep learning embeddings, skill matching, and recruiter-style evaluation.
        """)
    else:
        st.info("Upload resumes from the sidebar to view this page.")
