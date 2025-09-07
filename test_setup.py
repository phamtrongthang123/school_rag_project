#!/usr/bin/env python3
"""
Test setup script to verify all components work properly.
This is a minimal test before running the full demo.
"""

import sys
from pathlib import Path
import json

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent / "scripts"))

def test_imports():
    """Test that all required imports work."""
    print("🔧 Testing imports...")
    
    try:
        import requests
        import bs4
        import sentence_transformers
        import faiss
        import transformers
        import torch
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_crawler():
    """Test basic crawler functionality."""
    print("\n🕷️  Testing crawler...")
    
    try:
        from crawler import WebCrawler
        
        # Test with just 2 pages
        crawler = WebCrawler("http://130.184.31.14:8443/", max_pages=2, delay=0.5)
        results = crawler.crawl()
        
        if results:
            print(f"✅ Crawler works - got {len(results)} pages")
            
            # Show sample data
            sample = results[0]
            print(f"   Sample title: {sample['title'][:50]}...")
            print(f"   Sample content length: {len(sample['content'])} chars")
            return True
        else:
            print("❌ Crawler returned no results")
            return False
            
    except Exception as e:
        print(f"❌ Crawler error: {e}")
        return False

def test_embeddings():
    """Test embedding model."""
    print("\n🔤 Testing embeddings...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        # Use a small, fast model for testing
        model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Test embedding creation
        test_texts = ["This is a test sentence.", "Another test sentence."]
        embeddings = model.encode(test_texts)
        
        print(f"✅ Embeddings work - shape: {embeddings.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Embeddings error: {e}")
        return False

def test_faiss():
    """Test FAISS indexing."""
    print("\n🔍 Testing FAISS...")
    
    try:
        import faiss
        import numpy as np
        
        # Create simple test index
        dimension = 384  # all-MiniLM-L6-v2 dimension
        index = faiss.IndexFlatL2(dimension)
        
        # Add some dummy vectors
        vectors = np.random.random((5, dimension)).astype('float32')
        index.add(vectors)
        
        # Test search
        query = np.random.random((1, dimension)).astype('float32')
        distances, indices = index.search(query, 2)
        
        print(f"✅ FAISS works - found {len(indices[0])} results")
        return True
        
    except Exception as e:
        print(f"❌ FAISS error: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Running Setup Tests")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_embeddings,
        test_faiss,
        test_crawler,
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n📊 Test Results")
    print("=" * 50)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Ready to run the full demo.")
        print("\nNext steps:")
        print("  uv run python demo.py --max-pages 10  # Quick demo")
        print("  uv run python demo.py --interactive    # Interactive mode")
    else:
        print("⚠️  Some tests failed. Check error messages above.")
        print("You may still be able to run parts of the demo.")
    
    return passed == total

if __name__ == "__main__":
    main()
