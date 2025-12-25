import os
import logging
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ---------------- CONFIG ----------------
FAISS_INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3"

# ---------------- LOAD EMBEDDINGS ----------------
logger.info("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# ---------------- LOAD VECTOR STORE ----------------
logger.info("Loading FAISS index...")
vectorstore = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# ---------------- LOAD OLLAMA ----------------
logger.info("Loading Ollama model...")
llm = Ollama(
    model=OLLAMA_MODEL,
    temperature=0.0
)

# ---------------- PROMPT ----------------
prompt = PromptTemplate.from_template(
    """
You are a medical assistant.
Answer ONLY using the provided context.

Rules:
- If the answer is not in the context, say:
  "I don't know based on the provided medical documents."
- Do NOT guess or add external medical knowledge.

Context:
{context}

Question:
{question}

Answer:
"""
)

# ---------------- HELPER ----------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ---------------- LCEL RAG CHAIN ----------------
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ---------------- CHAT LOOP ----------------
def chat():
    print("\n🩺 Medical RAG Chatbot (type 'exit' to quit)\n")

    while True:
        query = input("🧑‍⚕️ You: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        answer = rag_chain.invoke(query)

        print("\n🤖 Answer:")
        print(answer)

        # ---- SOURCES ----
        docs = retriever.invoke(query)
        print("\n📚 Sources:")
        for d in docs:
            src = os.path.basename(d.metadata.get("source", "Unknown"))
            page = d.metadata.get("page", "N/A")
            print(f" - {src} (page {page})")

        print("\n" + "-" * 60)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    chat()
