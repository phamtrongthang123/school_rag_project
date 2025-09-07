#!/usr/bin/env python3
"""
Website Crawler for School RAG Project
Crawls all pages from a domain and saves content for RAG processing.
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
import json
import time
import re
from pathlib import Path
from typing import Set, List, Dict
from tqdm import tqdm
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class WebCrawler:
    def __init__(self, base_url: str, max_pages: int = 100, delay: float = 1.0):
        """
        Initialize the web crawler.
        
        Args:
            base_url: The starting URL to crawl
            max_pages: Maximum number of pages to crawl
            delay: Delay between requests in seconds
        """
        self.base_url = base_url
        self.domain = urlparse(base_url).netloc
        self.max_pages = max_pages
        self.delay = delay
        self.visited_urls: Set[str] = set()
        self.to_visit: List[str] = [base_url]
        self.crawled_data: List[Dict] = []
        
        # Create data directory
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)
        
        # Request session with headers
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        })

    def is_valid_url(self, url: str) -> bool:
        """Check if URL should be crawled."""
        parsed = urlparse(url)
        
        # Only crawl same domain
        if parsed.netloc != self.domain:
            return False
            
        # Skip common file types and admin pages
        skip_extensions = {'.pdf', '.jpg', '.jpeg', '.png', '.gif', '.css', '.js', '.ico', '.xml', '.zip'}
        if any(url.lower().endswith(ext) for ext in skip_extensions):
            return False
            
        # Skip admin/login pages
        skip_patterns = ['admin', 'login', 'logout', 'register', 'password', 'private']
        if any(pattern in url.lower() for pattern in skip_patterns):
            return False
            
        return True

    def clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n', text)
        return text.strip()

    def extract_content(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract meaningful content from HTML."""
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "header", "footer"]):
            script.decompose()
        
        # Extract title
        title = soup.find('title')
        title = title.get_text().strip() if title else ""
        
        # Extract main content
        # Try to find main content areas
        content_selectors = [
            'main', 'article', '[role="main"]', '.content', '.main-content', 
            '#content', '#main', '.container', '.wrapper'
        ]
        
        content_text = ""
        for selector in content_selectors:
            content_elem = soup.select_one(selector)
            if content_elem:
                content_text = content_elem.get_text()
                break
        
        # If no main content found, use body
        if not content_text:
            body = soup.find('body')
            content_text = body.get_text() if body else soup.get_text()
        
        # Clean the text
        content_text = self.clean_text(content_text)
        
        # Extract metadata
        meta_description = soup.find('meta', attrs={'name': 'description'})
        description = meta_description.get('content', '') if meta_description else ''
        
        # Extract headings for structure
        headings = []
        for h in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
            headings.append({
                'level': h.name,
                'text': self.clean_text(h.get_text())
            })
        
        return {
            'url': url,
            'title': title,
            'content': content_text,
            'description': description,
            'headings': headings,
            'word_count': len(content_text.split()),
            'timestamp': time.time()
        }

    def get_links(self, soup: BeautifulSoup, current_url: str) -> List[str]:
        """Extract all valid links from the page."""
        links = []
        for link in soup.find_all('a', href=True):
            url = urljoin(current_url, link['href'])
            # Remove fragments and query parameters for deduplication
            url = url.split('#')[0].split('?')[0]
            if self.is_valid_url(url) and url not in self.visited_urls:
                links.append(url)
        return links

    def crawl_page(self, url: str) -> bool:
        """Crawl a single page."""
        try:
            logger.info(f"Crawling: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            # Only process HTML content
            content_type = response.headers.get('content-type', '').lower()
            if 'text/html' not in content_type:
                logger.warning(f"Skipping non-HTML content: {url}")
                return False
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract content
            page_data = self.extract_content(soup, url)
            
            # Skip pages with minimal content
            if page_data['word_count'] < 50:
                logger.warning(f"Skipping page with minimal content: {url}")
                return False
            
            self.crawled_data.append(page_data)
            
            # Find new links
            new_links = self.get_links(soup, url)
            for link in new_links:
                if link not in self.visited_urls and link not in self.to_visit:
                    self.to_visit.append(link)
            
            # Save individual page data
            filename = self.data_dir / f"page_{len(self.crawled_data)}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(page_data, f, indent=2, ensure_ascii=False)
            
            return True
            
        except Exception as e:
            logger.error(f"Error crawling {url}: {str(e)}")
            return False

    def crawl(self) -> List[Dict]:
        """Main crawling method."""
        logger.info(f"Starting crawl of {self.base_url}")
        logger.info(f"Max pages: {self.max_pages}, Delay: {self.delay}s")
        
        with tqdm(total=min(len(self.to_visit), self.max_pages), desc="Crawling") as pbar:
            while self.to_visit and len(self.crawled_data) < self.max_pages:
                url = self.to_visit.pop(0)
                
                if url in self.visited_urls:
                    continue
                
                self.visited_urls.add(url)
                
                if self.crawl_page(url):
                    pbar.update(1)
                    pbar.set_description(f"Crawled {len(self.crawled_data)} pages")
                
                # Be polite - add delay between requests
                time.sleep(self.delay)
                
                # Update progress bar total if new links found
                pbar.total = min(len(self.to_visit) + len(self.crawled_data), self.max_pages)
        
        # Save all crawled data
        output_file = self.data_dir / "crawled_content.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.crawled_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Crawling completed. {len(self.crawled_data)} pages saved to {output_file}")
        return self.crawled_data

def main():
    """Main function to run the crawler."""
    # Configuration
    BASE_URL = "http://130.184.31.14:8443/"
    MAX_PAGES = 50  # Reasonable limit for demo
    DELAY = 1.0  # 1 second delay between requests
    
    # Create and run crawler
    crawler = WebCrawler(BASE_URL, max_pages=MAX_PAGES, delay=DELAY)
    results = crawler.crawl()
    
    print(f"\n✅ Crawling completed!")
    print(f"📄 Pages crawled: {len(results)}")
    print(f"💾 Data saved to: data/crawled_content.json")
    
    # Show some statistics
    total_words = sum(page['word_count'] for page in results)
    print(f"📊 Total words: {total_words:,}")
    print(f"📈 Average words per page: {total_words/len(results):.0f}")

if __name__ == "__main__":
    main()
