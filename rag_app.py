from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import numpy as np
import PyPDF2
import os

def extract_pdf_text(pdf_path):
    """
    Extract text content from a PDF file
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        str: Extracted text content
    """
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return f"Error reading {pdf_path}: {str(e)}"

def load_documents():
    """
    Load and extract text from all PDF documents
    
    Returns:
        list: List of document texts
    """
    pdf_files = ["resume.pdf"]  # Add more PDF files here as needed
    documents = []
    
    for pdf_file in pdf_files:
        if os.path.exists(pdf_file):
            text = extract_pdf_text(pdf_file)
            documents.append(text)
            print(f"Successfully loaded: {pdf_file}")
        else:
            print(f"Warning: {pdf_file} not found")
            documents.append(f"File not found: {pdf_file}")
    
    return documents

# Load documents with actual text content
print("Loading documents...")
documents = load_documents()

# Load models (this will happen once when imported)
print("Loading RAG models...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = embedder.encode(documents)

# Create FAISS index
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# Load generator
generator = pipeline("text2text-generation", model="google/flan-t5-base")
print("RAG models loaded successfully!")

def process_query(query):
    """
    Main function that processes a query through your RAG system
    
    Args:
        query (str): User's question
        
    Returns:
        tuple: (retrieved_docs, generated_answer)
    """
    # Step 1: Embed the query
    query_embedding = embedder.encode([query])
    
    # Step 2: Retrieve top documents
    top_k = min(2, len(documents))  # Don't retrieve more docs than we have
    D, I = index.search(query_embedding, top_k)
    retrieved_docs = [documents[i] for i in I[0]]
    
    # Step 3: Generate answer using retrieved context
    context = "\n".join(retrieved_docs)
    input_text = f"Question: {query}\nContext: {context}\nAnswer:"
    
    response = generator(input_text, max_length=100, do_sample=False)
    generated_answer = response[0]['generated_text']
    
    return retrieved_docs, generated_answer

# Optional: Add more functions if needed
def get_all_documents():
    """Return all documents in the knowledge base"""
    return documents

def get_model_info():
    """Return information about loaded models"""
    return {
        "embedder": "all-MiniLM-L6-v2",
        "generator": "google/flan-t5-base",
        "index_type": "FAISS IndexFlatL2",
        "num_documents": len(documents)
    }

def add_document(pdf_path):
    """
    Add a new PDF document to the knowledge base
    
    Args:
        pdf_path (str): Path to the new PDF file
    """
    global documents, doc_embeddings, index
    
    if os.path.exists(pdf_path):
        text = extract_pdf_text(pdf_path)
        documents.append(text)
        
        # Re-encode all documents and rebuild index
        doc_embeddings = embedder.encode(documents)
        index = faiss.IndexFlatL2(doc_embeddings.shape[1])
        index.add(np.array(doc_embeddings))
        
        print(f"Successfully added: {pdf_path}")
    else:
        print(f"Error: {pdf_path} not found")

# Example usage (uncomment to test):
# if __name__ == "__main__":
#     # Test the system
#     test_query = "What is the person's experience?"
#     retrieved, answer = process_query(test_query)
#     print(f"Query: {test_query}")
#     print(f"Answer: {answer}")
#     print(f"Retrieved docs: {len(retrieved)} documents")