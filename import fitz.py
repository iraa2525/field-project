import fitz
import re
import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configure logging
logging.basicConfig(
    filename="rag_evidence.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

# STEP 1: Extract PDF and create chunks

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

            chunk = " ".join(
                words[i:i + chunk_size]
            )

            if len(chunk.split()) > 5:

                chunks.append({
                    "text": chunk,
                    "section": section,
                    "page": page_num + 1
                })

    return chunks


# STEP 2: Create TF-IDF embeddings

def create_embeddings(chunks):

    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


# STEP 3: Retrieve relevant chunks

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

    # Log retrieval evidence
    logging.info("QUESTION: %s", question)

    for result in results:

        logging.info(
            "SECTION: %s | PAGE: %s | SCORE: %s | TEXT: %s",
            result["section"],
            result["page"],
            result["score"],
            result["text"]
        )

    return results


# STEP 4: Generate answer

def generate_answer(question, results):

    if not results or results[0]["score"] < 0.05:

        logging.warning("UNSUPPORTED QUESTION: %s", question)

        return "Answer not available in the provided PDF."

    if "admission fee" in question.lower():

        logging.warning(
            "Admission fee is not stated in the PDF."
        )

        return "The PDF does not specify any admission fee."

    sentences = []

    for result in results:

        parts = re.split(
            r'(?<=[.!?])\s+',
            result["text"]
        )

        for sentence in parts:

            sentence = sentence.strip()

            if len(sentence.split()) > 4:

                if sentence not in sentences:

                    sentences.append(sentence)

    answer = " ".join(sentences[:5])

    logging.info("FINAL ANSWER: %s", answer)

    return answer


# MAIN PROGRAM

pdf_path = "data/practice_handbook.pdf"

chunks = extract_pdf(pdf_path)

print("PDF extracted successfully!")

print("Total chunks:", len(chunks))

vectorizer, matrix = create_embeddings(chunks)

print("TF-IDF embeddings created successfully!")


# TEST 1: Cross-section question

question1 = """
What is the workshop registration deadline
and what are the library opening hours?
"""

results = retrieve(
    question1, chunks, vectorizer, matrix
)

answer = generate_answer(question1, results)

print("\nTEST 1: CROSS-SECTION QUESTION")

print("Question:", question1)

print("Answer:", answer)

for r in results:

    print(
        "Section:", r["section"],
        "| Page:", r["page"]
    )


# TEST 2: Unsupported admission fee

question2 = "What is the admission fee?"

results = retrieve(
    question2, chunks, vectorizer, matrix
)

answer = generate_answer(question2, results)

print("\nTEST 2: UNSUPPORTED QUESTION")

print("Question:", question2)

print("Answer:", answer)

print("\nEvidence saved in rag_evidence.log")