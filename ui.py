import streamlit as st
import time
import os
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import numpy as np
import PyPDF2

# Set page config
st.set_page_config(
    page_title="RAG PDF Question Answering System",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state for models
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
    st.session_state.embedder = None
    st.session_state.generator = None
    st.session_state.documents = []
    st.session_state.doc_embeddings = None
    st.session_state.index = None

def extract_pdf_text(pdf_path):
    """Extract text content from a PDF file"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
    except Exception as e:
        return f"Error reading {pdf_path}: {str(e)}"

def load_documents_from_pdfs():
    """Load and extract text from PDF documents"""
    pdf_files = []
    documents = []
    
    # Look for PDF files in current directory
    for file in os.listdir('.'):
        if file.endswith('.pdf'):
            pdf_files.append(file)
    
    if not pdf_files:
        return ["No PDF files found in the current directory. Please add some PDF files."], pdf_files
    
    for pdf_file in pdf_files:
        text = extract_pdf_text(pdf_file)
        documents.append(text)
    
    return documents, pdf_files

@st.cache_resource
def load_models():
    """Load the RAG models (cached to avoid reloading)"""
    with st.spinner("🔄 Loading RAG models... This may take a moment."):
        try:
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
            generator = pipeline("text2text-generation", model="google/flan-t5-base")
            return embedder, generator, True
        except Exception as e:
            st.error(f"Error loading models: {e}")
            return None, None, False

def initialize_rag_system():
    """Initialize the complete RAG system"""
    if not st.session_state.models_loaded:
        # Load models
        embedder, generator, success = load_models()
        if not success:
            return False
        
        st.session_state.embedder = embedder
        st.session_state.generator = generator
        
        # Load documents
        documents, pdf_files = load_documents_from_pdfs()
        st.session_state.documents = documents
        st.session_state.pdf_files = pdf_files
        
        if documents and documents[0] != "No PDF files found in the current directory. Please add some PDF files.":
            # Create embeddings and FAISS index
            with st.spinner("🔄 Creating document embeddings..."):
                doc_embeddings = embedder.encode(documents)
                st.session_state.doc_embeddings = doc_embeddings
                
                # Create FAISS index
                dimension = doc_embeddings.shape[1]
                index = faiss.IndexFlatL2(dimension)
                index.add(np.array(doc_embeddings))
                st.session_state.index = index
        
        st.session_state.models_loaded = True
    
    return True

def process_query(query):
    """Process a query through the RAG system"""
    if not st.session_state.models_loaded or st.session_state.index is None:
        return [], "RAG system not properly initialized."
    
    try:
        # Step 1: Embed the query
        query_embedding = st.session_state.embedder.encode([query])
        
        # Step 2: Retrieve top documents
        top_k = min(2, len(st.session_state.documents))
        D, I = st.session_state.index.search(query_embedding, top_k)
        retrieved_docs = [st.session_state.documents[i] for i in I[0]]
        
        # Step 3: Generate answer using retrieved context
        context = "\n".join(retrieved_docs)
        input_text = f"Question: {query}\nContext: {context}\nAnswer:"
        
        response = st.session_state.generator(input_text, max_length=150, do_sample=False)
        generated_answer = response[0]['generated_text']
        
        return retrieved_docs, generated_answer
    except Exception as e:
        return [], f"Error processing query: {str(e)}"

# Title and description
st.title("🤖 RAG PDF Question Answering System")
st.markdown("Ask questions and get answers from your PDF documents!")

# Initialize the RAG system
system_ready = initialize_rag_system()

# Sidebar for configuration
st.sidebar.header("⚙️ System Status")

if system_ready and st.session_state.models_loaded:
    st.sidebar.success("✅ Embedding Model: Loaded")
    st.sidebar.success("✅ Generator Model: Loaded")
    
    if st.session_state.index is not None:
        st.sidebar.success("✅ FAISS Index: Ready")
        st.sidebar.info(f"📄 Documents loaded: {len(st.session_state.documents)}")
    else:
        st.sidebar.warning("⚠️ No valid PDF documents found")
else:
    st.sidebar.error("❌ Models not loaded")

# Display PDF files in sidebar
if hasattr(st.session_state, 'pdf_files') and st.session_state.pdf_files:
    with st.sidebar.expander("📚 PDF Documents"):
        for i, pdf_file in enumerate(st.session_state.pdf_files, 1):
            st.write(f"{i}. {pdf_file}")

# File upload section
st.sidebar.header("📁 Add PDF Documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files", 
    type=['pdf'],
    accept_multiple_files=True,
    help="Upload PDF documents to add to your knowledge base"
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        # Save uploaded file temporarily
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.sidebar.success(f"✅ Uploaded: {uploaded_file.name}")
    
    if st.sidebar.button("🔄 Reload Documents"):
        st.session_state.models_loaded = False
        st.rerun()

# Main interface
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💭 Ask a Question")
    
    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What experience does this person have?",
        help="Type your question about the content in your PDF documents"
    )
    
    # Search button
    search_button = st.button("🔍 Search", type="primary")

with col2:
    st.header("📊 Knowledge Base Info")
    
    if st.session_state.models_loaded and hasattr(st.session_state, 'documents'):
        st.metric("PDF Documents", len(st.session_state.get('pdf_files', [])))
        st.metric("Total Text Chunks", len(st.session_state.documents))
        
        # Show sample of document content
        if st.session_state.documents and st.session_state.documents[0] != "No PDF files found in the current directory. Please add some PDF files.":
            with st.expander("📄 Document Preview"):
                preview_text = st.session_state.documents[0][:300] + "..." if len(st.session_state.documents[0]) > 300 else st.session_state.documents[0]
                st.text_area("First document preview:", preview_text, height=100, disabled=True)

# Process query when button is clicked or Enter is pressed
if (search_button or query) and system_ready:
    if query.strip():
        # Create columns for results
        st.divider()
        st.header("🎯 Search Results")
        
        # Process the query
        with st.spinner("🔄 Processing your query..."):
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            
            retrieved_docs, generated_answer = process_query(query)
            progress_bar.empty()
        
        # Display results in columns
        if retrieved_docs and generated_answer:
            result_col1, result_col2 = st.columns([1, 1])
            
            with result_col1:
                st.subheader("📖 Retrieved Documents")
                for i, doc in enumerate(retrieved_docs, 1):
                    st.write(f"**Document {i}:**")
                    # Show first 500 characters of retrieved document
                    preview = doc[:500] + "..." if len(doc) > 500 else doc
                    st.info(preview)
            
            with result_col2:
                st.subheader("🎯 Generated Answer")
                st.success(generated_answer)
                
                # Show confidence indicator
                st.metric("Status", "✅ Answer Generated")
            
            # Query history
            if 'query_history' not in st.session_state:
                st.session_state.query_history = []
            
            st.session_state.query_history.append({
                'query': query,
                'answer': generated_answer,
                'timestamp': time.strftime("%H:%M:%S")
            })
        else:
            st.error("❌ Could not process the query. Please check if PDF documents are loaded correctly.")
            
    else:
        st.warning("⚠️ Please enter a question to search.")

# Query History Section
if 'query_history' in st.session_state and st.session_state.query_history:
    st.divider()
    st.header("📝 Query History")
    
    with st.expander("View Previous Queries", expanded=False):
        for i, item in enumerate(reversed(st.session_state.query_history[-5:]), 1):
            st.write(f"**{item['timestamp']}** - {item['query']}")
            st.write(f"💡 {item['answer']}")
            st.write("---")

# Footer
st.divider()
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Queries", len(st.session_state.get('query_history', [])))

with col2:
    st.metric("PDF Files Loaded", len(st.session_state.get('pdf_files', [])))

with col3:
    if st.button("🗑️ Clear History"):
        st.session_state.query_history = []
        st.rerun()

# Instructions
with st.expander("ℹ️ How to Use This System"):
    st.markdown("""
    ## 📁 Setting Up Your Knowledge Base:
    
    **Method 1: Place PDF files in the same directory**
    1. Put your PDF files (like `resume.pdf`) in the same folder as this script
    2. The system will automatically detect and load them
    
    **Method 2: Upload PDFs using the sidebar**
    1. Use the "Upload PDF files" button in the sidebar
    2. Select one or more PDF files
    3. Click "Reload Documents" to process them
    
    ## 🔍 Using the System:
    1. **Wait for models to load** (this happens automatically on first run)
    2. **Enter your question** about the content in your PDFs
    3. **Click Search** to get answers based on your documents
    4. **View retrieved sections** and the generated answer
    5. **Check query history** to see previous questions
    
    **Sample Questions:**
    - What skills does this person have?
    - What is the person's work experience?
    - What education background is mentioned?
    - Tell me about the projects mentioned
    
    ## 🛠️ Requirements:
    Make sure you have installed:
    ```bash
    pip install streamlit sentence-transformers transformers faiss-cpu PyPDF2
    ```
    """)

# Error handling section
if not system_ready:
    st.error("❌ System initialization failed. Please check that all required packages are installed.")
    st.code("""
    pip install streamlit sentence-transformers transformers faiss-cpu PyPDF2
    """)