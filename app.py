import streamlit as st
import pdfplumber
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart CV Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Smart CV Analyzer")

st.write(
    "Analyze your resume against a job description "
    "using NLP, TF-IDF, and Cosine Similarity."
)

st.divider()


# ============================================================
# 2. SKILLS DATABASE
# ============================================================

# Each skill has a canonical name and possible variations.
# This helps recognize terms such as PySpark and Apache Spark.

SKILL_ALIASES = {
    "Python": ["python"],
    "SQL": ["sql"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Excel": ["excel", "microsoft excel"],
    "Machine Learning": ["machine learning"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Statistics": ["statistics", "statistical analysis"],
    "Deep Learning": ["deep learning"],
    "Apache Spark": ["apache spark", "pyspark", "spark"],
    "PySpark": ["pyspark"],
    "Java": ["java"],
    "JavaScript": ["javascript"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Azure Synapse": ["azure synapse", "synapse analytics"],
    "Microsoft Fabric": ["microsoft fabric"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb"],
    "PostgreSQL": ["postgresql", "postgres"],
    "Hadoop": ["hadoop"],
    "Hive": ["apache hive", "hive"],
    "Scala": ["scala"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes"],
    "Git": ["git"],
    "GitHub": ["github"],
    "Linux": ["linux"],
    "ETL": ["etl"],
    "Data Engineering": ["data engineering"],
    "Data Pipelines": ["data pipeline", "data pipelines"],
    "Data Visualization": ["data visualization"],
    "Big Data": ["big data"],
    "Natural Language Processing": ["nlp", "natural language processing"],
    "Streamlit": ["streamlit"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring boot"],
    "REST API": ["rest api", "restful api"],
    "HTML": ["html"],
    "CSS": ["css"],
    "PowerPoint": ["powerpoint"],
    "Word": ["microsoft word", "ms word"],
    "AutoCAD": ["autocad"],
    "SolidWorks": ["solidworks"],
    "CATIA": ["catia"],
    "Finite Element Analysis": ["finite element analysis", "fea"],
    "Thermodynamics": ["thermodynamics"],
    "Fluid Mechanics": ["fluid mechanics"],
    "CNC Machining": ["cnc machining"],
    "Manufacturing": ["manufacturing"],
    "Mechanical Design": ["mechanical design"],
    "Quality Control": ["quality control"]
}


# ============================================================
# 3. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(pdf_file):
    text = ""

    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text.strip()


# ============================================================
# 4. TEXT PREPROCESSING
# ============================================================

def clean_text(text):
    text = text.lower()

    # Keep letters and spaces.
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 5. SKILL EXTRACTION
# ============================================================

def extract_skills(text):
    found_skills = set()

    text = text.lower()

    for skill, aliases in SKILL_ALIASES.items():

        for alias in aliases:

            # Word boundaries prevent false substring matches.
            pattern = (
                r"(?<!\w)"
                + re.escape(alias.lower())
                + r"(?!\w)"
            )

            if re.search(pattern, text):
                found_skills.add(skill)
                break

    return found_skills


# ============================================================
# 6. TF-IDF SIMILARITY
# ============================================================

def calculate_similarity(cv_text, job_text):

    cv_clean = clean_text(cv_text)
    job_clean = clean_text(job_text)

    if not cv_clean or not job_clean:
        return 0.0

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    vectors = vectorizer.fit_transform(
        [cv_clean, job_clean]
    )

    similarity = cosine_similarity(
        vectors[0],
        vectors[1]
    )[0][0]

    return float(similarity * 100)


# ============================================================
# 7. MATCH CLASSIFICATION
# ============================================================

def classify_match(score):

    if score >= 75:
        return "Excellent Match", "🟢"

    elif score >= 50:
        return "Good Match", "🟡"

    elif score >= 25:
        return "Moderate Match", "🟠"

    else:
        return "Low Match", "🔴"


# ============================================================
# 8. USER INTERFACE
# ============================================================

col1, col2 = st.columns(2)

with col1:

    uploaded_file = st.file_uploader(
        "📄 Upload Resume (PDF)",
        type=["pdf"]
    )

with col2:

    job_text = st.text_area(
        "💼 Paste Job Description",
        height=220,
        placeholder="Paste the job requirements here..."
    )


# ============================================================
# 9. ANALYSIS
# ============================================================

if st.button("🔍 Analyze CV", type="primary"):

    if uploaded_file is None:
        st.warning("Please upload a resume PDF.")
        st.stop()

    if not job_text.strip():
        st.warning("Please enter a job description.")
        st.stop()

    try:
        cv_text = extract_pdf_text(uploaded_file)

    except Exception as error:
        st.error(f"Unable to read the PDF: {error}")
        st.stop()

    if not cv_text:
        st.error(
            "No readable text was found in this PDF. "
            "Please upload a text-based PDF."
        )
        st.stop()

    # Calculate textual similarity.
    similarity_score = calculate_similarity(
        cv_text,
        job_text
    )

    # Extract skills.
    cv_skills = extract_skills(cv_text)
    job_skills = extract_skills(job_text)

    # Compare CV and job skills.
    matching_skills = sorted(
        cv_skills.intersection(job_skills)
    )

    missing_skills = sorted(
        job_skills.difference(cv_skills)
    )

    # Calculate skill coverage.
    if job_skills:
        skill_match_score = (
            len(matching_skills) / len(job_skills)
        ) * 100
    else:
        skill_match_score = None

    match_label, match_icon = classify_match(
        similarity_score
    )

    # ========================================================
    # 10. RESULTS DASHBOARD
    # ========================================================

    st.divider()

    st.header("📊 CV Analysis Results")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Text Similarity",
            f"{similarity_score:.2f}%"
        )

    with metric2:
        st.metric(
            "Skills Match",
            (
                f"{skill_match_score:.2f}%"
                if skill_match_score is not None
                else "N/A"
            )
        )

    with metric3:
        st.metric(
            "Match Classification",
            f"{match_icon} {match_label}"
        )

    st.subheader("Text Similarity")

    st.progress(
        min(max(similarity_score / 100, 0), 1)
    )

    st.caption(
        "Text similarity is calculated using "
        "TF-IDF and Cosine Similarity. "
        "It is not a probability of being hired."
    )

    # ========================================================
    # 11. SKILLS ANALYSIS
    # ========================================================

    st.divider()

    st.header("🧠 Skills Analysis")

    left, right = st.columns(2)

    with left:

        st.subheader("✅ Matching Skills")

        if matching_skills:

            for skill in matching_skills:
                st.success(skill)

        else:
            st.info(
                "No matching skills were detected."
            )

    with right:

        st.subheader("❌ Missing Skills")

        if missing_skills:

            for skill in missing_skills:
                st.error(skill)

        elif not job_skills:

            st.info(
                "No skills from the database were "
                "detected in the job description."
            )

        else:
            st.success(
                "All detected job skills were found "
                "in the resume!"
            )

    # ========================================================
    # 12. SKILL COVERAGE
    # ========================================================

    st.divider()

    st.header("📈 Skill Coverage")

    if skill_match_score is not None:

        st.progress(
            min(max(skill_match_score / 100, 0), 1)
        )

        st.write(
            f"**{len(matching_skills)}** out of "
            f"**{len(job_skills)}** detected job skills "
            "were found in the resume."
        )

    else:

        st.info(
            "Skill coverage cannot be calculated "
            "because no known skills were detected "
            "in the job description."
        )

    # ========================================================
    # 13. PERSONALIZED RECOMMENDATIONS
    # ========================================================

    st.divider()

    st.header("💡 Personalized Recommendations")

    if missing_skills:

        st.write(
            "The following skills appear in the job "
            "description but were not detected in "
            "your resume:"
        )

        for skill in missing_skills:

            st.write(
                f"- **{skill}:** If you already have "
                "this skill, highlight it with a "
                "relevant example in your CV. "
                "Otherwise, consider developing it "
                "through training or projects."
            )

    elif not job_skills:

        st.info(
            "Add a more detailed job description "
            "to generate skill-based recommendations."
        )

    else:

        st.success(
            "Your resume mentions all recognized "
            "skills required by this job description."
        )

    if similarity_score < 40:

        st.warning(
            "Your resume has relatively low textual "
            "similarity with this job description. "
            "Consider highlighting relevant experience "
            "and projects more clearly."
        )

    # ========================================================
    # 14. DETECTED SKILLS
    # ========================================================

    st.divider()

    with st.expander("🔎 View All Detected Skills"):

        st.write("**Skills detected in CV:**")
        st.write(sorted(cv_skills))

        st.write("**Skills detected in job description:**")
        st.write(sorted(job_skills))

    # ========================================================
    # 15. EXTRACTED RESUME TEXT
    # ========================================================

    with st.expander("📄 View Extracted Resume Text"):
        st.text_area(
            "Extracted CV Content",
            value=cv_text,
            height=300
        )

    st.caption(
        "Note: Skill detection is based on a predefined "
        "dictionary. A missing skill means it was not "
        "detected in the resume, not necessarily that "
        "the candidate does not possess it."
    )
