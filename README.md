# Private DocChat AI 📚

An end-to-end local Retrieval-Augmented Generation (RAG) system for chatting with internal company documents securely without any data leaving your machine.

## Overview
This project allows you to upload private documents (PDFs, TXT, DOCX), automatically process them into chunks, generate text embeddings locally using HuggingFace models, and store them in a persistent ChromaDB vector store. You can then chat with your documents using a powerful local LLM (like LLaMA 3 via Ollama) integrated through LangChain, all presented in a clean and modern Streamlit web interface.

Because all embeddings and LLM inferences happen locally, **your sensitive data remains 100% private**.

## System Architecture

The architecture of this Private RAG system consists of four main pipelines:

1. **Document Ingestion Pipeline (`src/document_processor.py`)**
   - **Upload**: Files are accepted through the Streamlit interface and saved to the `data/` directory.
   - **Parsing**: `PyPDFLoader`, `TextLoader`, and `Docx2txtLoader` from LangChain extract text from the raw files.
   - **Chunking**: A `RecursiveCharacterTextSplitter` chunks the documents (default chunk size: 1000, overlap: 200) to ensure context windows are respected.

2. **Embedding & Storage Pipeline (`src/vector_store.py`)**
   - **Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace locally to convert text chunks into dense vector embeddings.
   - **Vector Database**: Embeddings and metadata are persisted locally using `ChromaDB` inside the `db/` folder. This ensures you don't have to re-process documents on every run.

3. **Retrieval & LLM Engine (`src/chat_engine.py`)**
   - **Local LLM**: Powered by `Ollama` running locally (defaulting to the `llama3` model).
   - **QA Chain**: LangChain's `RetrievalQA` fetches the top-K (default: 3) most relevant chunks from ChromaDB and injects them into the context window of the LLM to generate an accurate, grounded response.

4. **Frontend UI (`app.py`)**
   - Built with **Streamlit** to provide a fast, responsive chat interface.
   - Manages state for chat history and real-time processing feedback.

## Folder Structure
```
├── app.py                      # Main Streamlit application entry point
├── src/
│   ├── chat_engine.py          # QA chain and LLM interactions
│   ├── config.py               # Shared configurations and constants
│   ├── document_processor.py   # Document parsing and chunking logic
│   └── vector_store.py         # Chroma DB and Embeddings management
├── data/                       # Directory for uploaded raw documents
├── db/                         # Persisted Chroma vector database
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore rules
```

## Prerequisites
1. **Python 3.10+**
2. **Ollama**: Download and install [Ollama](https://ollama.com/) to run local LLMs.
3. Once Ollama is installed, open a terminal and pull the LLaMA 3 model:
   ```bash
   ollama pull llama3
   ```

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/RAG-Based-Private-Document-Chat.git
   cd RAG-Based-Private-Document-Chat
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```
2. Open your browser to the URL provided in the terminal (usually `http://localhost:8501`).
3. In the sidebar, upload your PDF, TXT, or DOCX documents.
4. Click **Process Documents**. Wait for the success message indicating that embeddings have been generated and stored.
5. Start chatting in the main chat window. The bot will answer questions based on the contents of your uploaded documents and provide the sources used.

## Configuration
You can customize the models and chunking parameters in `src/config.py`:
- `EMBEDDING_MODEL`: The HuggingFace model used for embeddings.
- `LLM_MODEL`: The Ollama model name (e.g., `llama3`, `mistral`, `phi3`).
- `CHUNK_SIZE`: Number of characters per document chunk.
- `CHUNK_OVERLAP`: Overlap between adjacent chunks to preserve context.

## Technologies Used
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Orchestration**: [LangChain](https://python.langchain.com/)
- **Vector Store**: [ChromaDB](https://www.trychroma.com/)
- **Embeddings**: [HuggingFace (SentenceTransformers)](https://huggingface.co/)
- **Local LLM**: [Ollama](https://ollama.com/)
