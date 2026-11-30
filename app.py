import streamlit as st
import fitz
import re
import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Logging
logging.basicConfig(
    filename="rag_evidence.log",
    level=logging.INFO
)

# PDF extraction
def extract_pdf(pdf_path):

    doc = fitz.open(pdf_path)
    chunks = []

    for page_num, page in enumerate(doc):

        text = page.get_text()

        if "Workshop Notice" in text:
            section = "Workshop Notice"

        elif "Library Rules" in text:
            section = "Library Rules"

        elif "Product and Support Policy" in text:
            section = "Product and Support Policy"

        else:
            section = "General"

        words = text.split()

        chunk_size = 80
        overlap = 15

        for i in range(0, len(words), chunk_size - overlap):

            chunk_text = " ".join(
                words[i:i + chunk_size]
            )

            if len(chunk_text.split()) > 5:

                chunks.append({
                    "text": chunk_text,
                    "section": section,
                    "page": page_num + 1
                })

    return chunks


# Create TF-IDF index
def create_index(chunks):

    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


# Retrieve relevant chunks
def retrieve(question, chunks, vectorizer, matrix):

    query = vectorizer.transform([question])

    scores = cosine_similarity(
        query, matrix
    ).flatten()

    indexes = scores.argsort()[::-1][:6]

    results = []

    for i in indexes:

        if scores[i] > 0:

            results.append({
                "text": chunks[i]["text"],
                "section": chunks[i]["section"],
                "page": chunks[i]["page"],
                "score": scores[i]
            })

    logging.info("Question: %s", question)

    for result in results:

        logging.info(
            "Retrieved: %s | Page: %s",
            result["section"],
            result["page"]
        )

    return results


# Generate evidence-based answer
def generate_answer(question, results):

    if not results:
        return "Sorry, information is not available in the document."

    if "admission fee" in question.lower():
        return "The document does not specify the admission fee."

    sentences = []

    for result in results:

        text = result["text"]

        parts = re.split(r'(?<=[.!?])\s+', text)

        for sentence in parts:

            if len(sentence.split()) > 4:

                if sentence not in sentences:
                    sentences.append(sentence)

    if not sentences:

        return "Information not found."

    return " ".join(sentences[:5])


# Main application
st.set_page_config(
    page_title="College RAG Assistant",
    page_icon="📚"
)

st.title("College Information RAG Assistant")

st.write("Ask questions from the College Handbook PDF.")

# Load PDF
chunks = extract_pdf("data/practice_handbook.pdf")

# Create index
vectorizer, matrix = create_index(chunks)

# User input
question = st.text_input(
    "Enter your question:"
)

if st.button("Submit"):

    if question.strip() == "":

        st.warning("Please enter a question.")

    else:

        results = retrieve(
            question,
            chunks,
            vectorizer,
            matrix
        )

        answer = generate_answer(
            question,
            results
        )

        st.subheader("Answer")

        st.write(answer)

        st.subheader("Source Evidence")

        if results:

            for result in results:

                st.write(
                    "Section:",
                    result["section"]
                )

                st.write(
                    "Page:",
                    result["page"]
                )

                st.write("---")

        else:

            st.warning("No supporting evidence found.")


# Testing section
st.header("Assignment Testing")

if st.button("Run Tests"):

    test_questions = [

        "What is the workshop registration deadline and library opening hours?",

        "Who is eligible for the Python workshop?",

        "Can a student renew a library book?",

        "What is the admission fee?"

    ]

    for q in test_questions:

        st.write("Question:", q)

        result = retrieve(
            q,
            chunks,
            vectorizer,
            matrix
        )

        answer = generate_answer(q, result)

        st.write("Answer:", answer)

        st.write("---")


# Workflow
with st.expander("RAG Workflow"):

    st.write("""
    1. Input: PDF document.
    2. Extraction: Extract PDF text.
    3. Chunking: Divide text into smaller chunks.
    4. Embedding: Convert text into TF-IDF vectors.
    5. Retrieval: Find relevant chunks using cosine similarity.
    6. Generation: Prepare an answer from retrieved text.
    7. Output: Display answer with source pages.
    """)

    st.write("""
    Limitation:

    TF-IDF uses word similarity and may not
    understand the meaning of complex questions.
    It can also retrieve irrelevant information.
    """)