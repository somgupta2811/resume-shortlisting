import streamlit as st
import matplotlib.pyplot as plt
import PyPDF2
import re
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE SETUP ----------------
st.set_page_config(
    page_title="Smart Applicant Shortlisting",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Smart Applicant Shortlisting")
st.write(
    "Upload your resume (PDF) and paste a job description.\n"
    "This tool uses **TF-IDF + Cosine Similarity (NLP)** to calculate how well your resume matches the job."
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("About")
    st.info("""
    ✅ Measures resume-job similarity  
    ✅ Shows match score  
    ✅ Suggests missing skills  
    """)


# ---------------- HELPER FUNCTIONS ----------------

# Extract text from PDF
def extract_text_from_pdf(uploaded_file):
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text


# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


# Remove stopwords (NO NLTK needed)
def remove_stopwords(text):
    words = text.split()
    return " ".join([w for w in words if w not in ENGLISH_STOP_WORDS])


# Similarity calculation
def calculate_similarity(resume_text, job_text):

    resume_processed = remove_stopwords(clean_text(resume_text))
    job_processed = remove_stopwords(clean_text(job_text))

    # bigram TF-IDF for better NLP
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    tfidf = vectorizer.fit_transform([resume_processed, job_processed])

    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0] * 100

    return round(score, 2), resume_processed, job_processed


# Find missing keywords
def get_missing_keywords(resume_text, job_text):

    resume_words = set(resume_text.split())
    job_words = set(job_text.split())

    missing = job_words - resume_words

    important = [w for w in missing if len(w) > 3]

    return list(important)[:15]


# ---------------- MAIN APP ----------------

def main():

    uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    job_description = st.text_area("Paste Job Description", height=200)

    if st.button("Analyze Match"):

        if not uploaded_file or not job_description:
            st.warning("Please upload resume and paste job description")
            return

        with st.spinner("Analyzing..."):

            resume_text = extract_text_from_pdf(uploaded_file)

            score, resume_processed, job_processed = calculate_similarity(
                resume_text, job_description
            )

            # -------- RESULT --------
            st.subheader("📊 Match Result")
            st.metric("Match Score", f"{score}%")

            # -------- GAUGE BAR --------
            fig, ax = plt.subplots(figsize=(6, 0.5))

            ax.barh([0], [score])
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel("Match %")

            st.pyplot(fig)

            # -------- MESSAGE --------
            if score < 40:
                st.error("Low Match ❌ — Add more relevant skills to resume")
            elif score < 70:
                st.warning("Medium Match ⚠️ — Improve keywords")
            else:
                st.success("Excellent Match ✅ — Strong alignment")

            # -------- MISSING SKILLS --------
            st.subheader("🧠 Suggested Skills to Add")

            missing = get_missing_keywords(resume_processed, job_processed)

            if missing:
                st.write(", ".join(missing))
            else:
                st.write("No major skills missing 🎉")


if __name__ == "__main__":
    main()
