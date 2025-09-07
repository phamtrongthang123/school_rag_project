#!/usr/bin/env python3
"""
RAG System with Qwen Integration
Implements retrieval-augmented generation using crawled website content.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional
import logging
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Document:
    """Document representation for RAG system."""
    content: str
    metadata: Dict
    embedding: Optional[np.ndarray] = None

class RAGSystem:
    def __init__(self, 
                 model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                 embedding_model: str = "BAAI/bge-small-en-v1.5",
                 chunk_size: int = 512,
                 chunk_overlap: int = 50):
        """
        Initialize RAG system.
        
        Args:
            model_name: Hugging Face model name for generation
            embedding_model: Sentence transformer model for embeddings
            chunk_size: Size of text chunks for processing
            chunk_overlap: Overlap between chunks
        """
        self.model_name = model_name
        self.embedding_model_name = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize components
        self.embedding_model = None
        self.tokenizer = None
        self.llm_model = None
        self.index = None
        self.documents: List[Document] = []
        
        # Create directories
        self.vectorstore_dir = Path("vectorstore")
        self.vectorstore_dir.mkdir(exist_ok=True)
        
        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " "]
        )

    def load_embedding_model(self):
        """Load sentence transformer model for embeddings."""
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        logger.info("✅ Embedding model loaded successfully")

    def load_llm_model(self):
        """Load Qwen model for generation."""
        logger.info(f"Loading LLM model: {self.model_name}")
        
        try:
            # Try to load the model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            # Determine device and load model accordingly
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {device}")
            
            if device == "cuda":
                # Load with GPU acceleration
                self.llm_model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            else:
                # Fallback to smaller model for CPU
                logger.warning("CUDA not available. Using smaller model for CPU inference.")
                self.model_name = "microsoft/DialoGPT-medium"  # Fallback model
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.llm_model = AutoModelForCausalLM.from_pretrained(self.model_name)
            
            # Set pad token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("✅ LLM model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading LLM model: {e}")
            logger.info("Using a simple text generation fallback...")
            self.llm_model = None
            self.tokenizer = None

    def load_crawled_data(self, data_file: str = "data/crawled_content.json") -> List[Dict]:
        """Load crawled website data."""
        data_path = Path(data_file)
        if not data_path.exists():
            raise FileNotFoundError(f"Crawled data not found: {data_file}")
        
        logger.info(f"Loading crawled data from: {data_file}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"✅ Loaded {len(data)} pages")
        return data

    def process_documents(self, crawled_data: List[Dict]):
        """Process crawled data into document chunks."""
        logger.info("Processing documents into chunks...")
        
        self.documents = []
        for page in tqdm(crawled_data, desc="Processing pages"):
            # Combine title and content
            full_text = f"Title: {page['title']}\n\n{page['content']}"
            
            # Split into chunks
            chunks = self.text_splitter.split_text(full_text)
            
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) < 50:  # Skip very short chunks
                    continue
                
                metadata = {
                    'url': page['url'],
                    'title': page['title'],
                    'chunk_id': i,
                    'total_chunks': len(chunks),
                    'word_count': len(chunk.split())
                }
                
                doc = Document(content=chunk, metadata=metadata)
                self.documents.append(doc)
        
        logger.info(f"✅ Created {len(self.documents)} document chunks")

    def create_embeddings(self):
        """Create embeddings for all documents."""
        if not self.embedding_model:
            self.load_embedding_model()
        
        logger.info("Creating embeddings for documents...")
        
        # Extract texts
        texts = [doc.content for doc in self.documents]
        
        # Create embeddings in batches
        batch_size = 32
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Creating embeddings"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(batch, show_progress_bar=False)
            embeddings.extend(batch_embeddings)
        
        # Add embeddings to documents
        for doc, embedding in zip(self.documents, embeddings):
            doc.embedding = embedding
        
        logger.info("✅ Embeddings created successfully")

    def build_index(self):
        """Build FAISS index for similarity search."""
        logger.info("Building FAISS index...")
        
        if not self.documents or not self.documents[0].embedding is not None:
            raise ValueError("Documents must have embeddings before building index")
        
        # Get embedding dimension
        embedding_dim = len(self.documents[0].embedding)
        
        # Create FAISS index
        self.index = faiss.IndexFlatL2(embedding_dim)
        
        # Add embeddings to index
        embeddings_matrix = np.array([doc.embedding for doc in self.documents])
        self.index.add(embeddings_matrix.astype('float32'))
        
        logger.info(f"✅ FAISS index built with {self.index.ntotal} vectors")

    def save_index(self, index_file: str = "vectorstore/faiss_index"):
        """Save FAISS index and documents."""
        logger.info(f"Saving index to: {index_file}")
        
        # Save FAISS index
        faiss.write_index(self.index, f"{index_file}.faiss")
        
        # Save documents metadata
        docs_metadata = []
        for doc in self.documents:
            docs_metadata.append({
                'content': doc.content,
                'metadata': doc.metadata
            })
        
        with open(f"{index_file}_docs.json", 'w', encoding='utf-8') as f:
            json.dump(docs_metadata, f, indent=2, ensure_ascii=False)
        
        logger.info("✅ Index and documents saved")

    def load_index(self, index_file: str = "vectorstore/faiss_index"):
        """Load FAISS index and documents."""
        logger.info(f"Loading index from: {index_file}")
        
        # Load FAISS index
        if os.path.exists(f"{index_file}.faiss"):
            self.index = faiss.read_index(f"{index_file}.faiss")
            
            # Load documents
            with open(f"{index_file}_docs.json", 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
            
            self.documents = []
            for doc_data in docs_data:
                doc = Document(
                    content=doc_data['content'],
                    metadata=doc_data['metadata']
                )
                self.documents.append(doc)
            
            logger.info(f"✅ Loaded index with {len(self.documents)} documents")
            return True
        
        return False

    def retrieve_documents(self, query: str, top_k: int = 5) -> List[Document]:
        """Retrieve relevant documents for a query."""
        if not self.embedding_model:
            self.load_embedding_model()
        
        # Create query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Search in FAISS index
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Return relevant documents
        retrieved_docs = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:  # Valid index
                doc = self.documents[idx]
                doc.metadata['retrieval_score'] = float(distances[0][i])
                retrieved_docs.append(doc)
        
        return retrieved_docs

    def generate_answer(self, query: str, context_docs: List[Document]) -> str:
        """Generate answer using Qwen model."""
        if not self.llm_model or not self.tokenizer:
            # Fallback to simple context-based answer
            context = "\n\n".join([doc.content for doc in context_docs])
            return f"Based on the website content:\n\n{context[:1000]}..."
        
        # Prepare context
        context = "\n\n".join([f"Document {i+1}: {doc.content}" 
                              for i, doc in enumerate(context_docs)])
        
        # Create prompt
        prompt = f"""Based on the following context from the website, please answer the question accurately and helpfully.

Context:
{context}

Question: {query}

Answer:"""

        try:
            # Generate response
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            
            with torch.no_grad():
                outputs = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the answer part
            if "Answer:" in response:
                answer = response.split("Answer:")[-1].strip()
            else:
                answer = response[len(prompt):].strip()
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"I found relevant information about your query, but encountered an error generating the response. Here's what I found:\n\n{context[:500]}..."

    def query(self, question: str, top_k: int = 5) -> Dict:
        """Main query method that combines retrieval and generation."""
        logger.info(f"Processing query: {question}")
        
        # Retrieve relevant documents
        retrieved_docs = self.retrieve_documents(question, top_k)
        
        if not retrieved_docs:
            return {
                'question': question,
                'answer': "I couldn't find relevant information to answer your question.",
                'sources': []
            }
        
        # Generate answer
        answer = self.generate_answer(question, retrieved_docs)
        
        # Prepare sources
        sources = []
        for doc in retrieved_docs:
            sources.append({
                'url': doc.metadata['url'],
                'title': doc.metadata['title'],
                'snippet': doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
                'score': doc.metadata.get('retrieval_score', 0)
            })
        
        return {
            'question': question,
            'answer': answer,
            'sources': sources
        }

def setup_rag_system() -> RAGSystem:
    """Set up the complete RAG system."""
    logger.info("Setting up RAG system...")
    
    rag = RAGSystem()
    
    # Try to load existing index
    if rag.load_index():
        logger.info("Using existing index")
        rag.load_embedding_model()
    else:
        logger.info("Creating new index from crawled data")
        # Load and process data
        crawled_data = rag.load_crawled_data()
        rag.process_documents(crawled_data)
        rag.load_embedding_model()
        rag.create_embeddings()
        rag.build_index()
        rag.save_index()
    
    # Load LLM model
    rag.load_llm_model()
    
    logger.info("✅ RAG system setup complete")
    return rag

def main():
    """Main function for testing RAG system."""
    # Setup RAG system
    rag = setup_rag_system()
    
    # Test query
    test_query = "how do i use condo partition"
    print(f"\n🔍 Query: {test_query}")
    print("=" * 50)
    
    result = rag.query(test_query)
    
    print(f"📝 Answer:\n{result['answer']}")
    print(f"\n📚 Sources:")
    for i, source in enumerate(result['sources'], 1):
        print(f"{i}. {source['title']} - {source['url']}")
        print(f"   Snippet: {source['snippet']}")
        print()

if __name__ == "__main__":
    main()
