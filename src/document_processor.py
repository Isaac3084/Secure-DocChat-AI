import os
import shutil
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len
        )

    def save_uploaded_file(self, uploaded_file):
        """Save Streamlit uploaded file to the local data directory."""
        filename = secure_filename(uploaded_file.name)
        file_path = os.path.join(DATA_DIR, filename)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        return file_path

    def load_document(self, file_path):
        """Load document based on its extension."""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".docx":
            # Requires docx2txt package if they upload docx
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
            
        return loader.load()

    def process_document(self, uploaded_file):
        """Save file, load it, split into chunks, and return chunks."""
        file_path = self.save_uploaded_file(uploaded_file)
        
        # Load the document
        documents = self.load_document(file_path)
        
        # Split into chunks
        chunks = self.text_splitter.split_documents(documents)
        return chunks
