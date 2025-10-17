import streamlit as st
import fitz  
import faiss
import numpy as np
import torch
from   sentence_transformers import SentenceTransformer
from   transformers import AutoTokenizer, AutoModelForCausalLM

# ------------------ Load IBM Granite from Hugging Face ------------------
@st.cache_resource(show_spinner="🔄 Loading IBM Granite model...")
def load_granite():
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
    model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return tokenizer, model

tokenizer, model = load_granite()
device = model.device

# ------------------ Setup ------------------
st.set_page_config(page_title="📘 StudyMate", layout="wide")
st.title("📘 StudyMate – Ask Questions and Generate Quizzes from Your PDFs")

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

if "history" not in st.session_state:
    st.session_state.history = []

# ------------------ PDF Upload ------------------
uploaded_file = st.file_uploader("📄 Upload a PDF", type=["pdf"])

if uploaded_file:
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    raw_text = ""
    pages_img = []

    for page in doc:
        raw_text += page.get_text()
        img = page.get_pixmap(dpi=100).tobytes("png")
        pages_img.append(img)

    # ------------------ Chunking and Embedding ------------------
    def chunk_text(text, chunk_size=500):
        words = text.split()
        return [' '.join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

    chunks = chunk_text(raw_text)
    chunk_embeddings = np.array(embed_model.encode(chunks))
    index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
    index.add(chunk_embeddings)

    def retrieve_chunks(query, k=3):
        query_vec = np.array(embed_model.encode([query]))
        _, I = index.search(query_vec, k)
        return [chunks[i] for i in I[0]]

    def call_granite(question, context_chunks):
        context = "\n\n".join(context_chunks)
        messages = [
            {"role": "system", "content": "You are a helpful academic assistant. Use the context to answer clearly."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"}
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=400)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        return response.strip()

    def generate_quiz():
        context = "\n".join(chunks[:5])
        messages = [
            {"role": "system", "content": "You are a quiz generator."},
            {"role": "user", "content": f"Generate 5 multiple-choice questions based on the content. Each should have 4 options and mark the correct one.\n\n{context}"}
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=700)
        quiz = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        return quiz.strip()

    # ------------------ UI Tabs ------------------
    tab1, tab2, tab3 = st.tabs(["📖 Read PDF", "💬 Ask Questions", "🧠 Quiz Me"])

    with tab1:
        st.subheader("📄 PDF Viewer")
        for i, img in enumerate(pages_img):
            st.image(img, caption=f"Page {i + 1}", use_column_width=True)

    with tab2:
        st.subheader("💬 Ask a Question from the PDF")
        user_question = st.text_input("Enter your question:")

        if user_question:
            top_chunks = retrieve_chunks(user_question)
            answer = call_granite(user_question, top_chunks)
            st.success(answer)

            st.markdown("#### 🔍 Context Used:")
            for i, snippet in enumerate(top_chunks):
                st.info(f"Snippet {i + 1}:\n{snippet}")

            st.session_state.history.append((user_question, answer))

        if st.session_state.history:
            with st.expander("🧠 Previous Questions & Answers"):
                for i, (q, a) in enumerate(st.session_state.history):
                    st.markdown(f"**Q{i + 1}:** {q}")
                    st.markdown(f"**A{i + 1}:** {a}")

    with tab3:
        st.subheader("📝 Auto-Generate Quiz")
        if st.button("Generate Quiz"):
            quiz = generate_quiz()
            st.text_area("📋 Quiz Questions", quiz, height=400)

else:
    st.info("Please upload a PDF to get started.")
