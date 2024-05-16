import streamlit as st
import os
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.chat_engine import ChatEngine
from src.dsa_utils import DocumentQueue, QueryCache

st.set_page_config(
    page_title="Private DocChat AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI styling
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .sidebar .sidebar-content {
        background: #ffffff;
    }
    h1 {
        color: #2c3e50;
    }
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_managers():
    """Initialize core managers once."""
    doc_processor = DocumentProcessor()
    vector_store_manager = VectorStoreManager()
    return doc_processor, vector_store_manager

def main():
    st.title("📚 Private DocChat AI")
    st.markdown("Upload your internal company documents and chat with them securely using local LLMs and embeddings.")

    # Initialize state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "query_cache" not in st.session_state:
        st.session_state.query_cache = QueryCache()
    
    doc_processor, vector_store_manager = get_managers()

    # Sidebar for document upload
    with st.sidebar:
        st.header("1. Upload Documents")
        st.info("Upload PDF, TXT, or DOCX files.")
        uploaded_files = st.file_uploader(
            "Choose files", 
            accept_multiple_files=True, 
            type=["pdf", "txt", "docx"]
        )
        
        if st.button("Process Documents") and uploaded_files:
            with st.spinner("Processing documents (parsing and generating embeddings)..."):
                all_chunks = []
                
                # Use our Custom Queue DSA for processing
                doc_queue = DocumentQueue()
                for file in uploaded_files:
                    doc_queue.enqueue(file)
                
                while not doc_queue.is_empty():
                    file = doc_queue.dequeue()
                    try:
                        chunks = doc_processor.process_document(file)
                        all_chunks.extend(chunks)
                        st.success(f"Processed: {file.name}")
                    except Exception as e:
                        st.error(f"Error processing {file.name}: {e}")
                
                if all_chunks:
                    vector_store_manager.add_documents(all_chunks)
                    st.success(f"Added {len(all_chunks)} chunks to the local vector store!")
                    # Clear chat cache/reinitialize chat engine with new DB
                    st.session_state.chat_engine = None 

        st.divider()
        st.header("2. System Status")
        db_has_docs = vector_store_manager.vector_store is not None
        st.write("Vector DB Initialized: ", "✅" if db_has_docs else "❌")
        st.info("Make sure you have Ollama running locally with the LLaMA 3 model pulled: `ollama run llama3`")

    # Chat interface
    st.header("Chat Interface")
    
    # Initialize chat engine in session state to persist it
    if "chat_engine" not in st.session_state or st.session_state.chat_engine is None:
        retriever = vector_store_manager.get_retriever()
        if retriever:
            st.session_state.chat_engine = ChatEngine(retriever)
        else:
            st.session_state.chat_engine = None

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate assistant response
        with st.chat_message("assistant"):
            if st.session_state.chat_engine is None:
                response = "I don't have any documents to search through yet. Please upload and process some documents first."
                st.markdown(response)
            else:
                # Check our Custom Cache (Hash Map) DSA first
                cached_response = st.session_state.query_cache.get(prompt)
                
                if cached_response:
                    st.success("Retrieved from Cache! ⚡")
                    response = cached_response
                    st.markdown(response)
                else:
                    with st.spinner("Thinking..."):
                        response = st.session_state.chat_engine.chat(prompt)
                        # Add new response to the Hash Map cache
                        st.session_state.query_cache.add(prompt, response)
                        st.markdown(response)
            
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()
