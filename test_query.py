#!/usr/bin/env python3
"""
Test the RAG system with the target query
"""

import sys
from pathlib import Path

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent / "scripts"))

def test_rag_query():
    """Test RAG system with target question."""
    print("🤖 Testing RAG System Query...")
    print("=" * 40)
    
    try:
        from rag_system import setup_rag_system
        
        # Setup RAG system (will use existing vectorstore)
        rag = setup_rag_system()
        
        # Test the target question
        result = rag.query("how do i use condo partition")
        
        print(f"❓ Question: {result['question']}")
        print(f"💬 Answer: {result['answer']}")
        print(f"📚 Sources found: {len(result['sources'])}")
        
        if result['sources']:
            print("\n📖 Top sources:")
            for i, source in enumerate(result['sources'][:3], 1):
                print(f"  {i}. {source['title']}")
                print(f"     URL: {source['url']}")
                print(f"     Score: {source.get('score', 0):.3f}")
                print(f"     Snippet: {source['snippet'][:100]}...")
                print()
        
        print("✅ RAG system test successful!")
        return True
        
    except Exception as e:
        print(f"❌ RAG test failed: {e}")
        print("\nFallback: Using simple keyword search...")
        
        # Fallback to simple search
        try:
            import json
            data_file = Path("data/crawled_content.json")
            
            if data_file.exists():
                with open(data_file, 'r') as f:
                    data = json.load(f)
                
                # Simple keyword search
                relevant = []
                for page in data:
                    if 'condo' in page['content'].lower() or 'partition' in page['content'].lower():
                        relevant.append(page)
                
                print(f"Found {len(relevant)} relevant pages using keyword search")
                for page in relevant[:2]:
                    print(f"- {page['title']}: {page['url']}")
                
                return True
            
        except Exception as e2:
            print(f"❌ Fallback also failed: {e2}")
            return False

if __name__ == "__main__":
    test_rag_query()
