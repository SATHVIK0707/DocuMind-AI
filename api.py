import os
import json
import hashlib
import tempfile

from pathlib import Path
from typing import List
from contextlib import asynccontextmanager

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Separate API database
DATABASE_PATH = BASE_DIR / "database" / "api_faiss_index"

MANIFEST_PATH = DATABASE_PATH / "processed_files.json"

# Groq model
LLM_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

# Hugging Face embedding model
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Global objects
llm = None
embeddings = None
vectorstore = None

processed_files = {}


# ==========================================
# APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global llm
    global embeddings
    global vectorstore
    global processed_files

    print("Initializing DocuMind AI...")

    # Load environment variables
    groq_api_key = os.getenv("GROQ_API_KEY")
    hf_token = os.getenv("HF_TOKEN")

    # Validate Groq API key
    if not groq_api_key:

        raise RuntimeError(
            "GROQ_API_KEY is missing."
        )

    # Validate Hugging Face token
    if not hf_token:

        raise RuntimeError(
            "HF_TOKEN is missing."
        )

    # ======================================
    # INITIALIZE GROQ
    # ======================================

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0,
        api_key=groq_api_key
    )

    # ======================================
    # INITIALIZE HUGGING FACE EMBEDDINGS
    # ======================================

    embeddings = HuggingFaceEndpointEmbeddings(
        model=EMBEDDING_MODEL,
        task="feature-extraction",
        huggingfacehub_api_token=hf_token
    )

    # ======================================
    # LOAD FAISS DATABASE
    # ======================================

    DATABASE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    index_path = DATABASE_PATH / "index.faiss"

    if index_path.exists():

        try:

            vectorstore = FAISS.load_local(
                str(DATABASE_PATH),
                embeddings,
                allow_dangerous_deserialization=True
            )

            print("Existing FAISS database loaded.")

        except Exception as error:

            raise RuntimeError(
                f"Could not load FAISS database: {error}"
            )

    else:

        vectorstore = None

        print("No existing FAISS database found.")

    # ======================================
    # LOAD PROCESSED FILE MANIFEST
    # ======================================

    if MANIFEST_PATH.exists():

        try:

            with open(MANIFEST_PATH, "r") as file:

                processed_files = json.load(file)

        except Exception as error:

            raise RuntimeError(
                f"Could not load file manifest: {error}"
            )

    print("----------------------------------")
    print("DocuMind AI initialized successfully!")
    print(f"LLM: {LLM_MODEL}")
    print(f"Embeddings: {EMBEDDING_MODEL}")
    print("----------------------------------")

    yield

    print("DocuMind AI shutting down.")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="DocuMind AI API",
    description=(
        "RAG-powered multi-document "
        "question-answering API"
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# CUSTOM OPENAPI SCHEMA
# SWAGGER PDF UPLOAD FIX
# ==========================================

def custom_openapi():

    if app.openapi_schema:

        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes
    )

    upload_schema = (
        schema
        .get("components", {})
        .get("schemas", {})
        .get("Body_upload_documents_upload_post")
    )

    if upload_schema:

        upload_schema["properties"]["files"] = {

            "type": "array",

            "title": "Files",

            "description": "Select one or more PDF documents.",

            "items": {
                "type": "string",
                "format": "binary"
            }

        }

    app.openapi_schema = schema

    return app.openapi_schema


app.openapi = custom_openapi


# ==========================================
# REQUEST MODEL
# ==========================================

class QuestionRequest(BaseModel):

    question: str


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def root():

    return {
        "message": "Welcome to DocuMind AI API",
        "documentation": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health_check():

    return {

        "status": "healthy",

        "application": "DocuMind AI",

        "llm_model": LLM_MODEL,

        "embedding_model": EMBEDDING_MODEL,

        "database_connected": vectorstore is not None,

        "stored_chunks": (
            vectorstore.index.ntotal
            if vectorstore is not None
            else 0
        )

    }


# ==========================================
# FILE HASH
# ==========================================

def calculate_file_hash(file_bytes):

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


# ==========================================
# SAVE MANIFEST
# ==========================================

def save_manifest():

    DATABASE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = MANIFEST_PATH.with_suffix(".tmp")

    with open(temp_path, "w") as file:

        json.dump(
            processed_files,
            file,
            indent=4
        )

    os.replace(
        temp_path,
        MANIFEST_PATH
    )


# ==========================================
# PDF UPLOAD
# ==========================================

@app.post("/upload")
async def upload_documents(

    files: List[UploadFile] = File(
        ...,
        description="Select one or more PDF documents."
    )

):

    global vectorstore

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Upload at least one PDF."
        )

    new_documents = []

    duplicates = []

    successful_files = []

    failed_files = []

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=200

    )

    # ======================================
    # PROCESS EACH PDF
    # ======================================

    for uploaded_file in files:

        filename = Path(
            uploaded_file.filename or "unknown.pdf"
        ).name

        try:

            # Validate extension
            if not filename.lower().endswith(".pdf"):

                failed_files.append({
                    "filename": filename,
                    "error": "File is not a PDF."
                })

                continue

            file_bytes = await uploaded_file.read()

            # Validate PDF signature
            if not file_bytes.startswith(b"%PDF-"):

                failed_files.append({
                    "filename": filename,
                    "error": "Invalid PDF file."
                })

                continue

            # Calculate SHA256
            file_hash = calculate_file_hash(
                file_bytes
            )

            # Check duplicate content
            if file_hash in processed_files.values():

                duplicates.append(filename)

                continue

            # Check legacy manifest entries
            if (
                filename in processed_files
                and processed_files[filename] is None
            ):

                duplicates.append(filename)

                continue

            # ==================================
            # TEMPORARY PDF PROCESSING
            # ==================================

            with tempfile.TemporaryDirectory() as temp_dir:

                pdf_path = (
                    Path(temp_dir) / "uploaded.pdf"
                )

                pdf_path.write_bytes(
                    file_bytes
                )

                # Extract PDF pages
                try:

                    pages = PyPDFLoader(
                        str(pdf_path)
                    ).load()

                except Exception as error:

                    failed_files.append({
                        "filename": filename,
                        "error": str(error)
                    })

                    continue

                # Add metadata
                for page in pages:

                    page.metadata["source"] = filename

                    page.metadata["file_hash"] = file_hash

                # Split into chunks
                chunks = splitter.split_documents(
                    pages
                )

                if not chunks:

                    failed_files.append({
                        "filename": filename,
                        "error": "No extractable text found."
                    })

                    continue

                new_documents.extend(
                    chunks
                )

                successful_files.append({

                    "filename": filename,

                    "hash": file_hash

                })

        finally:

            await uploaded_file.close()

    # ======================================
    # CREATE OR UPDATE FAISS
    # ======================================

    if new_documents:

        try:

            if vectorstore is None:

                vectorstore = FAISS.from_documents(
                    new_documents,
                    embeddings
                )

            else:

                vectorstore.add_documents(
                    new_documents
                )

            DATABASE_PATH.mkdir(
                parents=True,
                exist_ok=True
            )

            vectorstore.save_local(
                str(DATABASE_PATH)
            )

        except Exception as error:

            raise HTTPException(
                status_code=500,
                detail=f"Vector database error: {str(error)}"
            )

        # ==================================
        # UPDATE MANIFEST
        # ==================================

        for item in successful_files:

            processed_files[
                item["filename"]
            ] = item["hash"]

        save_manifest()

    # ======================================
    # RESPONSE
    # ======================================

    return {

        "message": "Document processing completed.",

        "new_documents": len(successful_files),

        "duplicates_skipped": duplicates,

        "processed_files": [
            item["filename"]
            for item in successful_files
        ],

        "failed_files": failed_files,

        "new_chunks": len(new_documents),

        "total_chunks": (
            vectorstore.index.ntotal
            if vectorstore is not None
            else 0
        )

    }


# ==========================================
# QUESTION ANSWERING
# ==========================================

@app.post("/ask")
def ask_question(
    request: QuestionRequest
):

    # Check database
    if vectorstore is None:

        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Upload PDFs first."
        )

    question = request.question.strip()

    # Validate question
    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # ======================================
    # RETRIEVE RELEVANT DOCUMENTS
    # ======================================

    retriever = vectorstore.as_retriever(

        search_type="similarity",

        search_kwargs={
            "k": 5
        }

    )

    try:

        docs = retriever.invoke(
            question
        )

    except Exception as error:

        raise HTTPException(
            status_code=502,
            detail=f"Document retrieval failed: {str(error)}"
        )

    if not docs:

        return {

            "question": question,

            "answer": "No relevant information found.",

            "sources": []

        }

    # ======================================
    # BUILD CONTEXT
    # ======================================

    context = ""

    sources = []

    for doc in docs:

        filename = Path(
            doc.metadata.get(
                "source",
                "Unknown"
            )
        ).name

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        # Convert zero-based page to one-based
        if isinstance(page, int):

            page += 1

        context += f"""

Source: {filename}

Page: {page}

Content:

{doc.page_content}

--------------------------------

"""

        sources.append({

            "filename": filename,

            "page": page

        })

    # ======================================
    # PROMPT TEMPLATE
    # ======================================

    prompt = ChatPromptTemplate.from_template("""

You are DocuMind AI, an intelligent document assistant.

Your task is to answer questions using uploaded documents.

Instructions:

1. Answer only using the provided document context.

2. Do not invent information.

3. If the answer is unavailable, say:

"I could not find this information in the uploaded documents."

4. Mention source filenames and page numbers whenever possible.

5. Give clear and structured answers.

6. If multiple documents contain relevant information,
combine the information into one answer.

Document Context:

{context}

Question:

{question}

Answer:

""")

    # ======================================
    # GENERATE RESPONSE USING GROQ
    # ======================================

    chain = prompt | llm

    try:

        response = chain.invoke({

            "context": context,

            "question": question

        })

    except Exception as error:

        raise HTTPException(
            status_code=502,
            detail=f"AI response generation failed: {str(error)}"
        )

    # ======================================
    # REMOVE DUPLICATE SOURCES
    # ======================================

    unique_sources = {

        (
            source["filename"],
            source["page"]
        ): source

        for source in sources

    }

    # ======================================
    # FINAL RESPONSE
    # ======================================

    return {

        "question": question,

        "answer": response.content,

        "sources": list(
            unique_sources.values()
        )

    }


# ==========================================
# DOCUMENT STATISTICS
# ==========================================

@app.get("/documents")
def get_documents():

    return {

        "total_documents": len(processed_files),

        "documents": [

            {
                "filename": filename,
                "file_hash": file_hash
            }

            for filename, file_hash
            in processed_files.items()

        ],

        "total_chunks": (
            vectorstore.index.ntotal
            if vectorstore is not None
            else 0
        )

    }