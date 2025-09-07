#!/usr/bin/env python3
"""
RAG Demo Script
Complete demonstration of crawling a website and answering questions using RAG.
"""

import sys
import os
from pathlib import Path
import argparse
import time

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent / "scripts"))

from crawler import WebCrawler
from rag_system import setup_rag_system

def run_crawler(url: str, max_pages: int = 20):
    """Run the web crawler."""
    print("🕷️  Starting Website Crawler...")
    print("=" * 50)
    
    crawler = WebCrawler(url, max_pages=max_pages, delay=1.0)
    results = crawler.crawl()
    
    print(f"\n✅ Crawling completed!")
    print(f"📄 Pages crawled: {len(results)}")
    
    return results

def run_rag_demo():
    """Run the RAG system demo."""
    print("\n🤖 Setting up RAG System...")
    print("=" * 50)
    
    # Setup RAG system
    rag = setup_rag_system()
    
    print("\n🎯 RAG Demo - Question Answering")
    print("=" * 50)
    
    # Demo questions
    demo_questions = [
        "how do i use condo partition",
        "what services are available",
        "how can I contact support",
        "what are the main features"
    ]
    
    for question in demo_questions:
        print(f"\n❓ Question: {question}")
        print("-" * 30)
        
        result = rag.query(question)
        
        print(f"💬 Answer: {result['answer']}")
        
        if result['sources']:
            print(f"\n📚 Sources ({len(result['sources'])} found):")
            for i, source in enumerate(result['sources'][:3], 1):  # Show top 3
                print(f"  {i}. {source['title']}")
                print(f"     URL: {source['url']}")
                print(f"     Snippet: {source['snippet'][:100]}...")
        
        print("\n" + "="*50)
        
        # Small delay for readability
        time.sleep(1)

def interactive_mode():
    """Interactive question-answering mode."""
    print("\n🔄 Interactive Mode")
    print("=" * 50)
    print("Ask questions about the website content. Type 'quit' to exit.")
    
    # Setup RAG system
    rag = setup_rag_system()
    
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("🤔 Thinking...")
            result = rag.query(question)
            
            print(f"\n💬 Answer: {result['answer']}")
            
            if result['sources']:
                print(f"\n📚 Sources:")
                for i, source in enumerate(result['sources'][:2], 1):
                    print(f"  {i}. {source['title']} - {source['url']}")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="School RAG Project Demo")
    parser.add_argument("--url", default="http://130.184.31.14:8443/", 
                       help="Website URL to crawl")
    parser.add_argument("--max-pages", type=int, default=100,
                       help="Maximum pages to crawl")
    parser.add_argument("--skip-crawl", action="store_true",
                       help="Skip crawling and use existing data")
    parser.add_argument("--interactive", action="store_true",
                       help="Run in interactive mode")
    
    args = parser.parse_args()
    
    print("🎓 School RAG Project Demo")
    print("=" * 50)
    print("This demo shows how to:")
    print("1. Crawl a website to extract content")
    print("2. Build a RAG system with the content")
    print("3. Answer questions using the website knowledge")
    print("=" * 50)
    
    # Check if crawled data exists
    data_file = Path("data/crawled_content.json")
    
    if not args.skip_crawl or not data_file.exists():
        print(f"\n🌐 Target Website: {args.url}")
        print(f"📊 Max Pages: {args.max_pages}")
        
        # Run crawler
        try:
            run_crawler(args.url, args.max_pages)
        except Exception as e:
            print(f"❌ Crawling failed: {e}")
            print("You can still try the demo with existing data if available.")
            if not data_file.exists():
                print("No existing data found. Exiting.")
                return
    else:
        print("\n⏭️  Skipping crawl - using existing data")
    
    # Check if we have data to work with
    if not data_file.exists():
        print("❌ No crawled data found. Please run crawling first.")
        return
    
    if args.interactive:
        interactive_mode()
    else:
        # Run demo
        run_rag_demo()
    
    print("\n🎉 Demo completed!")
    print("\n💡 Next Steps:")
    print("- Run with --interactive for custom questions")
    print("- Modify scripts/rag_system.py to use different models")
    print("- Customize crawler.py for different websites")
    print("- Check data/ folder for crawled content")
    print("- Check vectorstore/ folder for embeddings")

if __name__ == "__main__":
    main()
