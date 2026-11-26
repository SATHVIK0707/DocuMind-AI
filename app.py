import streamlit as st
import tempfile
import os
import json
import hashlib

from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "database" / "faiss_index"
MANIFEST_PATH = DATABASE_PATH / "processed_files.json"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# INITIALIZE MODELS
# ==========================================

@st.cache_resource
def load_models():

    llm = ChatOllama(
        model="qwen2.5:3b",
        temperature=0.2
    )

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    return llm, embeddings


llm, embeddings = load_models()


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

if "vectorstore" not in st.session_state:

    st.session_state.vectorstore = None

    if (DATABASE_PATH / "index.faiss").exists():

        try:

            st.session_state.vectorstore = FAISS.load_local(
                str(DATABASE_PATH),
                embeddings,
                allow_dangerous_deserialization=True
            )

            st.success("Existing database loaded!")

        except Exception as e:

            st.error(f"Database loading failed: {e}")


if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# PROCESSED FILE TRACKING
# ==========================================

if "processed_files" not in st.session_state:

    st.session_state.processed_files = {}

    if MANIFEST_PATH.exists():

        try:

            with open(MANIFEST_PATH, "r") as f:
                st.session_state.processed_files = json.load(f)

        except Exception as e:

            st.error(f"File tracking could not be loaded: {e}")

    elif st.session_state.vectorstore is not None:

        # Recover filenames from an older FAISS database.
        # Their original hashes are unavailable.

        existing_docs = st.session_state.vectorstore.docstore._dict

        legacy_files = {
            Path(doc.metadata.get("source", "")).name
            for doc in existing_docs.values()
            if doc.metadata.get("source")
        }

        st.session_state.processed_files = {
            filename: None for filename in legacy_files
        }


# ==========================================
# FILE HASH FUNCTION
# ==========================================

def calculate_file_hash(file_bytes):

    return hashlib.sha256(file_bytes).hexdigest()


# ==========================================
# SAVE FILE MANIFEST
# ==========================================

def save_file_manifest():

    DATABASE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_manifest = MANIFEST_PATH.with_suffix(".tmp")

    with open(temp_manifest, "w") as f:

        json.dump(
            st.session_state.processed_files,
            f,
            indent=4
        )

    os.replace(temp_manifest, MANIFEST_PATH)


# ==========================================
# HEADER
# ==========================================

st.title("📚 DocuMind AI")

st.write(
    "Upload your PDF documents and ask questions "
    "using AI-powered document intelligence."
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("📂 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    # ======================================
    # INCREMENTAL DOCUMENT PROCESSING
    # ======================================

    if st.button(
        "Process Documents",
        use_container_width=True
    ):

        if uploaded_files:

            try:

                new_files = []
                duplicate_files = []

                # CHECK FOR DUPLICATES

                for uploaded_file in uploaded_files:

                    file_bytes = uploaded_file.getvalue()

                    file_hash = calculate_file_hash(file_bytes)

                    # Same content already indexed,
                    # even if filename is different.

                    if file_hash in st.session_state.processed_files.values():

                        duplicate_files.append(uploaded_file.name)

                        continue

                    # Older database without hash information.
                    # Skip matching legacy filenames.

                    if (
                        uploaded_file.name in st.session_state.processed_files
                        and st.session_state.processed_files[uploaded_file.name] is None
                    ):

                        duplicate_files.append(uploaded_file.name)

                        continue

                    new_files.append(
                        (uploaded_file.name, file_bytes, file_hash)
                    )

                if duplicate_files:

                    st.warning(
                        "Skipped duplicate PDFs: "
                        + ", ".join(duplicate_files)
                    )

                if not new_files:

                    st.info("No new documents to process.")

                else:

                    with st.spinner("Processing new documents..."):

                        all_documents = []

                        successfully_processed = []

                        with tempfile.TemporaryDirectory() as temp_dir:

                            for filename, file_bytes, file_hash in new_files:

                                try:

                                    pdf_path = os.path.join(
                                        temp_dir,
                                        filename
                                    )

                                    with open(pdf_path, "wb") as f:
                                        f.write(file_bytes)

                                    loader = PyPDFLoader(pdf_path)

                                    pages = loader.load()

                                    if not pages:

                                        st.warning(
                                            f"No pages found in {filename}"
                                        )

                                        continue

                                    for page in pages:

                                        page.metadata["source"] = filename
                                        page.metadata["file_hash"] = file_hash

                                    all_documents.extend(pages)

                                    successfully_processed.append(
                                        (filename, file_hash)
                                    )

                                except Exception as e:

                                    st.error(
                                        f"Could not process {filename}: {e}"
                                    )

                        # ==================================
                        # TEXT SPLITTING
                        # ==================================

                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000,
                            chunk_overlap=200
                        )

                        chunks = splitter.split_documents(all_documents)

                        if not chunks:

                            st.warning(
                                "No readable text found in the new PDFs."
                            )

                        else:

                            # ==================================
                            # CREATE OR UPDATE FAISS DATABASE
                            # ==================================

                            if st.session_state.vectorstore is None:

                                st.session_state.vectorstore = FAISS.from_documents(
                                    chunks,
                                    embeddings
                                )

                            else:

                                st.session_state.vectorstore.add_documents(
                                    chunks
                                )

                            # ==================================
                            # SAVE UPDATED DATABASE
                            # ==================================

                            DATABASE_PATH.mkdir(
                                parents=True,
                                exist_ok=True
                            )

                            st.session_state.vectorstore.save_local(
                                str(DATABASE_PATH)
                            )

                            # ==================================
                            # UPDATE FILE MANIFEST
                            # ==================================

                            for filename, file_hash in successfully_processed:

                                st.session_state.processed_files[filename] = file_hash

                            save_file_manifest()

                            # ==================================
                            # SUCCESS INFORMATION
                            # ==================================

                            st.success(
                                f"{len(successfully_processed)} new PDFs added successfully!"
                            )

                            st.info(
                                f"Pages processed: {len(all_documents)}"
                            )

                            st.info(
                                f"New chunks added: {len(chunks)}"
                            )

                            st.metric(
                                "Total Stored Chunks",
                                st.session_state.vectorstore.index.ntotal
                            )

            except Exception as e:

                st.error(
                    f"Document processing failed: {e}"
                )

        else:

            st.warning(
                "Please upload PDF documents first."
            )

    st.divider()

    # ======================================
    # DATABASE STATUS
    # ======================================

    st.subheader("📊 Database Status")

    if st.session_state.vectorstore is not None:

        total_vectors = st.session_state.vectorstore.index.ntotal

        st.success("Database Connected")

        st.metric(
            "Stored Document Chunks",
            total_vectors
        )

        st.metric(
            "Processed PDF Documents",
            len(st.session_state.processed_files)
        )

    else:

        st.warning("No database available")

    st.divider()

    # ======================================
    # CLEAR CONVERSATION
    # ======================================

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# CHAT INTERFACE
# ==========================================

st.subheader("💬 Chat with your documents")


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# USER INPUT
# ==========================================

question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    if st.session_state.vectorstore is None:

        st.warning(
            "Please upload and process PDFs first."
        )

    else:

        # SAVE USER MESSAGE

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                # ==================================
                # CONVERSATION HISTORY
                # ==================================

                history = ""

                for message in st.session_state.messages[:-1]:

                    history += (
                        f"{message['role']}: "
                        f"{message['content']}\n"
                    )

                # ==================================
                # CONVERSATIONAL QUERY REWRITING
                # ==================================

                retrieval_query = question

                if history.strip():

                    rewrite_prompt = f"""
You are a search query rewriting assistant.

Convert the latest user question into a standalone
question suitable for searching a document database.

Use conversation history to resolve references such as:
- it
- this
- that
- they
- those
- the first one
- the second one

Do not answer the question.
Do not add information that is not in the conversation.
Return only the rewritten search query.

Conversation History:
{history}

Latest Question:
{question}

Standalone Search Query:
"""

                    with st.spinner("Understanding your question..."):

                        rewrite_response = llm.invoke(
                            rewrite_prompt
                        )

                        rewritten_query = (
                            rewrite_response.content.strip()
                        )

                        if rewritten_query:

                            retrieval_query = rewritten_query

                # ==================================
                # DOCUMENT RETRIEVAL
                # ==================================

                with st.spinner("Searching documents..."):

                    retriever = st.session_state.vectorstore.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": 5}
                    )

                    docs = retriever.invoke(
                        retrieval_query
                    )

                if not docs:

                    answer = (
                        "I could not find relevant information "
                        "in the uploaded documents."
                    )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                else:

                    # ==================================
                    # EXTRACT SOURCES
                    # ==================================

                    sources = []

                    for doc in docs:

                        filename = Path(
                            doc.metadata.get("source", "Unknown")
                        ).name

                        page = doc.metadata.get(
                            "page",
                            "Unknown"
                        )

                        if isinstance(page, int):

                            page += 1

                        source_item = {
                            "filename": filename,
                            "page": page,
                            "content": doc.page_content
                        }

                        if source_item not in sources:

                            sources.append(source_item)

                    # ==================================
                    # BUILD DOCUMENT CONTEXT
                    # ==================================

                    context = ""

                    for doc in docs:

                        source = Path(
                            doc.metadata.get("source", "Unknown")
                        ).name

                        page = doc.metadata.get(
                            "page",
                            "Unknown"
                        )

                        if isinstance(page, int):

                            page += 1

                        context += f"""
Source: {source}

Page: {page}

Content:
{doc.page_content}

--------------------------------
"""

                    # ==================================
                    # GENERATE RESPONSE
                    # ==================================

                    prompt = ChatPromptTemplate.from_template("""

You are DocuMind AI, an intelligent document assistant.

Instructions:

1. Answer using only the provided document context.
2. Use conversation history to understand follow-up questions.
3. Do not invent information.
4. If information is unavailable, say:
   "I could not find this information in the uploaded documents."
5. Mention source filenames and page numbers when possible.
6. Answer clearly and organize information using bullet points when useful.

Conversation History:

{history}

Document Context:

{context}

Current Question:

{question}

Answer:

""")

                    with st.spinner("Generating answer..."):

                        chain = prompt | llm

                        response = chain.invoke({

                            "history": history,
                            "context": context,
                            "question": question

                        })

                        answer = response.content

                        st.markdown(answer)

                    # ==================================
                    # DISPLAY SOURCE REFERENCES
                    # ==================================

                    if sources:

                        with st.expander(
                            "📚 View Source Documents"
                        ):

                            for i, source in enumerate(sources):

                                st.markdown(
                                    f"### Source {i + 1}"
                                )

                                st.write(
                                    "📄 File:",
                                    source["filename"]
                                )

                                st.write(
                                    "📃 Page:",
                                    source["page"]
                                )

                                st.info(
                                    source["content"][:500]
                                )

                                st.divider()

                    # ==================================
                    # SAVE ASSISTANT RESPONSE
                    # ==================================

                    st.session_state.messages.append({

                        "role": "assistant",
                        "content": answer

                    })

            except Exception as e:

                st.error(
                    f"Response generation failed: {e}"
                )