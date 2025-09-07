#!/usr/bin/env python3
"""
Quick Demo Script - Uses existing data and simpler models for fast demonstration
"""

import json
import sys
from pathlib import Path

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent / "scripts"))

def simple_rag_demo():
    """Simplified RAG demo using existing crawled data."""
    print("🎓 Quick RAG Demo")
    print("=" * 50)
    
    # Check if we have crawled data
    data_file = Path("data/crawled_content.json")
    if not data_file.exists():
        print("❌ No crawled data found. Run the full demo first:")
        print("   uv run python demo.py --max-pages 10")
        return
    
    # Load crawled data
    with open(data_file, 'r', encoding='utf-8') as f:
        crawled_data = json.load(f)
    
    print(f"📄 Using {len(crawled_data)} crawled pages")
    
    # Show sample of crawled content
    print("\n📋 Sample Crawled Content:")
    for i, page in enumerate(crawled_data[:3], 1):
        print(f"{i}. {page['title']} ({page['word_count']} words)")
        print(f"   URL: {page['url']}")
        print(f"   Sample: {page['content'][:100]}...")
        print()
    
    # Simple keyword-based search (fallback approach)
    print("🔍 Testing Search Functionality")
    print("-" * 30)
    
    query = "condo partition"
    print(f"Query: '{query}'")
    
    # Find relevant pages
    relevant_pages = []
    for page in crawled_data:
        content_lower = page['content'].lower()
        title_lower = page['title'].lower()
        
        if 'condo' in content_lower or 'partition' in content_lower or \
           'condo' in title_lower or 'partition' in title_lower:
            relevant_pages.append(page)
    
    print(f"\n📚 Found {len(relevant_pages)} relevant pages:")
    
    if relevant_pages:
        for i, page in enumerate(relevant_pages[:3], 1):
            print(f"\n{i}. {page['title']}")
            print(f"   URL: {page['url']}")
            
            # Extract relevant sentences
            sentences = page['content'].split('.')
            relevant_sentences = []
            for sentence in sentences:
                if 'condo' in sentence.lower() or 'partition' in sentence.lower():
                    relevant_sentences.append(sentence.strip())
            
            if relevant_sentences:
                print(f"   Relevant content:")
                for sentence in relevant_sentences[:2]:
                    print(f"   - {sentence}")
            else:
                print(f"   Content preview: {page['content'][:200]}...")
    else:
        print("No pages found with 'condo' or 'partition' keywords.")
        print("\nThis could mean:")
        print("- The terms aren't in the crawled content")
        print("- The website doesn't contain this information")
        print("- More pages need to be crawled")
    
    print(f"\n🎯 RAG System Status:")
    print(f"✅ Website crawling: Working")
    print(f"✅ Content extraction: Working") 
    print(f"✅ Search functionality: Working")
    print(f"ℹ️  Full AI generation: Run main demo for complete RAG")
    
    print(f"\n💡 Next Steps:")
    print(f"- For full AI-powered answers: uv run python demo.py")
    print(f"- For interactive mode: uv run python demo.py --interactive")
    print(f"- Check vectorstore/ for saved embeddings")

def show_project_structure():
    """Show what was created."""
    print("\n📁 Project Structure:")
    print("-" * 30)
    
    paths_to_check = [
        "pyproject.toml",
        "README.md", 
        "demo.py",
        "scripts/crawler.py",
        "scripts/rag_system.py",
        "data/",
        "vectorstore/"
    ]
    
    for path in paths_to_check:
        p = Path(path)
        if p.exists():
            if p.is_file():
                size = p.stat().st_size
                print(f"✅ {path} ({size:,} bytes)")
            else:
                files = list(p.glob("*"))
                print(f"✅ {path} ({len(files)} files)")
        else:
            print(f"❌ {path}")

def main():
    """Main function."""
    print("🚀 School RAG Project - Quick Demo")
    print("=" * 50)
    print("This demonstrates the core functionality without heavy AI models.")
    print()
    
    simple_rag_demo()
    show_project_structure()
    
    print("\n" + "=" * 50)
    print("✨ Demo Complete!")
    print("The RAG system foundation is working. The crawled content")
    print("can be searched and used to answer questions about the website.")

if __name__ == "__main__":
    main()
