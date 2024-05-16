from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from src.config import LLM_MODEL

class ChatEngine:
    def __init__(self, retriever):
        self.retriever = retriever
        self.llm = self._initialize_llm()
        self.qa_chain = self._initialize_qa_chain()

    def _initialize_llm(self):
        """Initialize the local LLM using Ollama."""
        try:
            return Ollama(model=LLM_MODEL)
        except Exception as e:
            print(f"Error initializing Ollama: {e}")
            print("Please ensure Ollama is installed and running.")
            return None

    def _initialize_qa_chain(self):
        """Initialize the RetrievalQA chain."""
        if self.llm and self.retriever:
            return RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True
            )
        return None

    def chat(self, query):
        """Send a query to the chat engine and return the response."""
        if not self.qa_chain:
            return "Error: QA Chain not initialized. Have you uploaded any documents? Is Ollama running?"
            
        try:
            result = self.qa_chain({"query": query})
            response = result["result"]
            sources = result["source_documents"]
            
            # Format sources nicely
            source_text = "\n\n**Sources:**\n"
            added_sources = set()
            for doc in sources:
                source = doc.metadata.get("source", "Unknown Source")
                page = doc.metadata.get("page", "Unknown Page")
                source_key = f"{source} (Page {page})"
                if source_key not in added_sources:
                    source_text += f"- {source_key}\n"
                    added_sources.add(source_key)
                    
            return response + source_text
        except Exception as e:
            return f"An error occurred during chat: {str(e)}"
