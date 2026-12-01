import streamlit as st
import pdfplumber
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Smart CV Analyzer",
    page_icon="📄"
)

st.title("📄 Smart CV Analyzer")

st.write(
    "Upload a resume PDF and compare it with a job description using NLP."
)

skills = [
    "python",
    "sql",
    "power bi",
    "tableau",
    "excel",
    "machine learning",
    "data analysis",
    "statistics",
    "deep learning",
    "spark",
    "java",
    "aws",
    "azure",
    "tensorflow",
    "pandas",
    "mysql",
    "mongodb",
    "hadoop",
    "hive",
    "scala",
    "powerpoint"
]

def extract_pdf_text(pdf_file):
    text = ""

    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


def clean_text(text):
    text = text.lower()

    text = re.sub(
        r'[^a-zA-Z\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    )

    return text.strip()


def extract_skills(text):

    text = text.lower()

    found = []

    for skill in skills:

        if skill in text:
            found.append(skill)

    return found


uploaded_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

job_text = st.text_area(
    "Paste Job Description",
    height=250
)

if st.button("Analyze"):

    if uploaded_file is None:
        st.warning("Please upload a resume PDF.")
        st.stop()

    if not job_text.strip():
        st.warning("Please enter a job description.")
        st.stop()

    cv_text = extract_pdf_text(uploaded_file)

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    vectors = vectorizer.fit_transform(
        [
            clean_text(cv_text),
            clean_text(job_text)
        ]
    )

    score = cosine_similarity(
        vectors[0],
        vectors[1]
    )[0][0]

    cv_skills = extract_skills(cv_text)

    job_skills = extract_skills(job_text)

    matching = list(
        set(cv_skills) &
        set(job_skills)
    )

    missing = list(
        set(job_skills) -
        set(cv_skills)
    )

    st.success(
        f"Compatibility Score: {round(score * 100, 2)}%"
    )

    st.subheader("✅ Matching Skills")
    st.write(matching)

    st.subheader("❌ Missing Skills")
    st.write(missing)

    if missing:

        st.subheader(
            "💡 Recommendations"
        )

        for skill in missing:
            st.write(
                f"Add **{skill}** to your CV."
            )

    st.subheader(
        "📄 Extracted Resume Text"
    )

    with st.expander(
        "Show Resume Text"
    ):
        st.write(cv_text[:3000])
