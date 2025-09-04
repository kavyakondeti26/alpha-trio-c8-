import streamlit as st
import fitz  # PyMuPDF
import faiss
import numpy as np
import os
import random
from sentence_transformers import SentenceTransformer

# ----------------------------
# SECTION 1: Initialization
# ----------------------------

st.set_page_config(page_title="StudyMate", layout="centered")
st.title("📚 StudyMate — Ask Your PDFs")

# Load model only once
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# Initialize session state variables
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None

# ----------------------------
# SECTION 2: Utility Functions
# ----------------------------

def extract_text_from_pdfs(pdf_files):
    """Extracts and concatenates text from uploaded PDF files."""
    full_text = ""
    for pdf_file in pdf_files:
        doc = fitz.open(pdf_file)
        for page in doc:
            full_text += page.get_text()
        doc.close()
    return full_text

def chunk_text(text, max_length=500):
    """Splits long text into manageable chunks."""
    paragraphs = text.split('\n')
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) <= max_length:
            current_chunk += para + " "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para + " "

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

def embed_chunks(chunks):
    """Embeds each chunk using SentenceTransformers."""
    embeddings = embedding_model.encode(chunks)
    return np.array(embeddings), chunks

def build_faiss_index(embeddings):
    """Creates a FAISS index from chunk embeddings."""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

def search_similar_chunks(question, index, chunks, k=5):
    """Searches the FAISS index for the most relevant text chunks."""
    question_embedding = embedding_model.encode([question])
    distances, indices = index.search(np.array(question_embedding), k)
    results = [chunks[i] for i in indices[0]]
    return results

def generate_answer(question, context_chunks):
    """Simulates an LLM answer using the top context chunks."""
    context = "\n".join(context_chunks)
    answer = (
        f"**Answer based on retrieved context:**\n\n"
        f"{random.choice(context_chunks)}\n\n"
        f"_Note: Replace with real LLM integration for production._"
    )
    return answer

# ----------------------------
# SECTION 3: File Upload UI
# ----------------------------

st.subheader("Step 1: Upload PDF files")

uploaded_files = st.file_uploader(
    "Choose one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("docs", exist_ok=True)
    saved_files = []

    for file in uploaded_files:
        file_path = os.path.join("docs", file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())
        saved_files.append(file_path)

    st.success(f"{len(saved_files)} file(s) uploaded.")

    if st.button("🔍 Process Documents"):
        with st.spinner("Processing documents..."):
            full_text = extract_text_from_pdfs(saved_files)
            chunks = chunk_text(full_text)
            embeddings, chunk_texts = embed_chunks(chunks)
            index = build_faiss_index(embeddings)

            st.session_state.index = index
            st.session_state.chunks = chunk_texts

        st.success("✅ Documents processed and indexed successfully!")

# ----------------------------
# SECTION 4: Q&A Interface
# ----------------------------

st.subheader("Step 2: Ask a Question")

if st.session_state.index is not None and st.session_state.chunks is not None:
    user_question = st.text_input("Enter your question here:")

    if user_question:
        with st.spinner("Finding the best answer..."):
            top_chunks = search_similar_chunks(
                user_question,
                st.session_state.index,
                st.session_state.chunks
            )
            answer = generate_answer(user_question, top_chunks)
            st.markdown(answer)
else:
    st.info("Please upload and process PDF files to enable Q&A.")
