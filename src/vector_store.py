import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.config import DB_DIR, EMBEDDING_MODEL

class VectorStoreManager:
    def __init__(self):
        self.persist_directory = DB_DIR
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vector_store = self._initialize_vector_store()

    def _initialize_vector_store(self):
        """Initialize ChromaDB vector store."""
        if os.path.exists(self.persist_directory) and os.listdir(self.persist_directory):
            # Load existing DB
            return Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
        else:
            # Create a new empty DB placeholder; will be populated when docs are added
            return None

    def add_documents(self, chunks):
        """Add document chunks to the vector store."""
        if self.vector_store is None:
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
        else:
            self.vector_store.add_documents(chunks)
            
        self.vector_store.persist()

    def get_retriever(self, search_kwargs={"k": 3}):
        """Get the retriever interface for the vector store."""
        if self.vector_store is None:
            return None
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)
