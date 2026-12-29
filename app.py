import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="PDF Q&A / RAG Chatbot", layout="wide")
st.title("PDF Q&A / RAG Chatbot (Local FAISS + Ollama)")

# --- Sidebar: Ingestion & Retrieval Settings ---
st.sidebar.header("RAG Settings")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
)
chunk_size = st.sidebar.slider("Chunk size (chars)", 300, 1500, 800, 100)
chunk_overlap = st.sidebar.slider("Chunk overlap (chars)", 0, 300, 150, 50)
top_k = st.sidebar.slider("Top-K retrieved chunks", 1, 8, 4)

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
    st.session_state.sources = []


def build_vectorstore(files, size: int, overlap: int):
    docs = []
    sources = []
    for f in files:
        sources.append(f.name)
        reader = PdfReader(f)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": f.name, "page": page_num},
                    )
                )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, sources, len(chunks)


if st.sidebar.button("Process PDFs") and uploaded_files:
    with st.spinner("Chunking, embedding, and indexing into FAISS..."):
        vs, sources, n_chunks = build_vectorstore(
            uploaded_files, chunk_size, chunk_overlap
        )
        st.session_state.vectorstore = vs
        st.session_state.sources = sources
    st.sidebar.success(f"Indexed {n_chunks} chunks from {len(sources)} PDF(s)!")

# --- Main Area: Metadata Filter & Q&A ---
if st.session_state.vectorstore is None:
    st.info("Upload PDF(s) in the sidebar and click **Process PDFs** to start.")
else:
    selected_source = st.sidebar.selectbox(
        "Filter by PDF (metadata filter)",
        ["All PDFs"] + st.session_state.sources,
    )

    question = st.text_input(
        "Ask a question about your PDF(s):",
        placeholder="Summarize the key points from this document...",
    )

    if st.button("Ask") and question.strip():
        search_kwargs = {"k": top_k}
        if selected_source != "All PDFs":
            search_kwargs["filter"] = {"source": selected_source}

        retriever = st.session_state.vectorstore.as_retriever(
            search_kwargs=search_kwargs
        )
        retrieved_docs = retriever.invoke(question)

        context = "\n\n".join(
            f"[{d.metadata.get('source')} - Page {d.metadata.get('page')}]\n{d.page_content}"
            for d in retrieved_docs
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer the user's question ONLY using the provided context. "
                "If the answer is not in the context, say 'I could not find this in the uploaded document.' "
                "Keep the answer concise and cite the source file and page number.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ])

        llm = ChatOllama(model="llama3.2", temperature=0.1)
        chain = prompt | llm | StrOutputParser()

        st.subheader("Answer")
        st.write_stream(chain.stream({"context": context, "question": question}))

        with st.expander("View Retrieved Chunks & Metadata"):
            for i, d in enumerate(retrieved_docs, start=1):
                st.markdown(
                    f"**Chunk {i}** — `{d.metadata.get('source')}` (Page {d.metadata.get('page')})"
                )
                st.write(d.page_content)
                st.divider()