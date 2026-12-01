import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import re

st.set_page_config(
    page_title="Smart CV Analyzer",
    page_icon="📄"
)

st.title("📄 Smart CV Analyzer")

st.write(
    "Analyze a CV against a Job Description using NLP."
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
    "pandas"
]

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

    return text


def extract_skills(text):

    text = text.lower()

    found = []

    for skill in skills:

        if skill in text:
            found.append(skill)

    return found


cv_text = st.text_area(
    "Paste CV Here",
    height=250
)

job_text = st.text_area(
    "Paste Job Description Here",
    height=250
)

if st.button("Analyze"):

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

    cv_skills = extract_skills(
        cv_text
    )

    job_skills = extract_skills(
        job_text
    )

    matching = list(
        set(cv_skills)
        &
        set(job_skills)
    )

    missing = list(
        set(job_skills)
        -
        set(cv_skills)
    )

    st.success(
        f"Compatibility Score: {round(score*100,2)}%"
    )

    st.subheader(
        "Matching Skills"
    )

    st.write(
        matching
    )

    st.subheader(
        "Missing Skills"
    )

    st.write(
        missing
    )

    if missing:

        st.subheader(
            "Recommendations"
        )

        for skill in missing:

            st.write(
                f"Add {skill} to your CV"
            )
