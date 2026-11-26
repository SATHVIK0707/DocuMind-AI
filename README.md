📚 DocuMind AI

![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-Framework-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit)
![FAISS](https://img.shields.io/badge/Vector_DB-FAISS-orange)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![License](https://img.shields.io/badge/License-MIT-yellow)

Intelligent Multi-Document Assistant

Upload. Understand. Ask. Discover.

DocuMind AI is an AI-powered multi-PDF document assistant that allows users to upload multiple PDF documents and ask questions about their content using natural language.

Built using Python, LangChain, Ollama, FAISS and Streamlit, it uses Retrieval-Augmented Generation (RAG) to generate context-aware answers based on uploaded documents.

## 🖥️ Application Demo

![DocuMind AI Demo](screenshots/documind-demo.png)

🚀 Features

- Upload and process multiple PDF documents.
- Extract and split PDF text into manageable chunks.
- Generate semantic embeddings using Nomic Embed Text.
- Store and retrieve document vectors using FAISS.
- Answer questions using Qwen 2.5 3B.
- Conversational query rewriting for follow-up questions.
- Incremental PDF uploads.
- SHA-256 duplicate document detection.
- Persistent vector database.
- Display source filenames and page references.
- Interactive Streamlit chat interface.

🛠️ Technology Stack

- Python
- LangChain
- Retrieval-Augmented Generation (RAG)
- Ollama
- Qwen 2.5 3B
- Nomic Embed Text
- FAISS
- Streamlit
- PyPDF

⚙️ Installation

1. Clone the repository

git clone https://github.com/SATHVIK0707/DocuMind-AI.git
cd DocuMind-AI

2. Create a virtual environment

python3 -m venv venv
source venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Install Ollama models

Install Ollama from https://ollama.com/

Run:

ollama pull qwen2.5:3b
ollama pull nomic-embed-text

Make sure Ollama is running.

5. Run the application

streamlit run app.py

💡 How It Works

1. Upload PDF documents.
2. Extract text from PDFs.
3. Split text into smaller chunks.
4. Generate vector embeddings.
5. Store embeddings in FAISS.
6. Retrieve relevant content using semantic search.
7. Generate answers using Qwen 2.5 3B.
8. Display answers with document source references.

🔮 Future Improvements

- Support for DOCX and TXT documents.
- Advanced retrieval and reranking.
- Cloud deployment.
- User authentication.
- Export AI-generated responses.

👨‍💻 Author

Sathvik Reddy

GitHub: https://github.com/SATHVIK0707

flowchart TD
A[📄 PDF Upload] --> B[PDF Text Extraction]
B --> C[Text Chunking]
C --> D[Nomic Embeddings]
D --> E[(FAISS Vector Database)]

    F[User Question] --> G[Conversational Query Rewriting]
    G --> H[Retriever]
    E --> H

    H --> I[Relevant Document Chunks]
    I --> J[Qwen 2.5 3B via Ollama]
    J --> K[Generated Answer with Sources]
    K --> L[Streamlit Chat Interface]

    How It Works

1. PDF Upload: Users upload one or more PDF documents.
2. Text Extraction: PyPDF extracts text from uploaded documents.
3. Chunking: Extracted text is divided into smaller, overlapping chunks.
4. Embeddings: Nomic Embeddings converts text chunks into numerical vectors.
5. Vector Storage: FAISS stores vectors for efficient similarity search.
6. Retrieval: Relevant document chunks are retrieved based on the user’s question.
7. Generation: Qwen 2.5 3B generates an answer using the retrieved context.
8. Source References: The application displays answers with document names and page references.
