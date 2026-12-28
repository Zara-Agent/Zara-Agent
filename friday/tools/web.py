import logging
import requests
from bs4 import BeautifulSoup
import feedparser

logger = logging.getLogger(__name__)

def search_web(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo (completely free, unlimited, no API key required).
    """
    try:
        from duckduckgo_search import DDGS
        logger.info(f"Searching DuckDuckGo ({len(query)} chars)")
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return f"No results found for '{query}'."
            
            output = []
            for i, r in enumerate(results, 1):
                output.append(f"{i}. **{r.get('title')}**\n   *URL*: {r.get('href')}\n   *Snippet*: {r.get('body')}\n")
            return "\n".join(output)
    except ImportError:
        return "Error: 'duckduckgo-search' library is not installed. Please run pip install duckduckgo-search."
    except Exception as e:
        logger.error(f"DuckDuckGo search error: {e}")
        return f"An error occurred during search: {e}"

def fetch_url(url: str, max_chars: int = 4000) -> str:
    """
    Scrapes the content of a web page and returns a cleaned, readable text summary.
    """
    try:
        logger.info(f"Fetching URL: '{url}'")
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return f"Failed to fetch URL. HTTP status code: {r.status_code}"
        
        soup = BeautifulSoup(r.text, "html.parser")
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
            
        text = soup.get_text()
        
        # Break into lines and remove leading and trailing space on each
        lines = (line.strip() for line in text.splitlines())
        # Break multi-headlines into a line each
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        # Drop blank lines
        cleaned_text = "\n".join(chunk for chunk in chunks if chunk)
        
        if len(cleaned_text) > max_chars:
            return cleaned_text[:max_chars] + "\n\n...[Truncated due to size limit]..."
        return cleaned_text
    except Exception as e:
        logger.error(f"URL fetch error for {url}: {e}")
        return f"An error occurred while fetching the URL: {e}"

def get_world_news(category: str = "general") -> str:
    """
    Fetches the latest news in real-time using free RSS feeds from BBC News and CNBC.
    Supported categories: general, business, technology, science.
    """
    feeds = {
        "general": "http://feeds.bbci.co.uk/news/rss.xml",
        "business": "http://feeds.bbci.co.uk/news/business/rss.xml",
        "technology": "http://feeds.bbci.co.uk/news/technology/rss.xml",
        "science": "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml"
    }
    
    feed_url = feeds.get(category.lower(), feeds["general"])
    try:
        logger.info(f"Fetching RSS news feed: {feed_url}")
        feed = feedparser.parse(feed_url)
        if not feed.entries:
            return "No news stories found at this time."
            
        output = [f"📰 **Latest Stories ({category.capitalize()}):**\n"]
        for i, entry in enumerate(feed.entries[:5], 1):
            title = entry.get("title", "No Title")
            summary = entry.get("summary", "No description available.")
            link = entry.get("link", "")
            # Clean summary from html tags if any
            clean_summary = BeautifulSoup(summary, "html.parser").get_text()
            output.append(f"{i}. **{title}**\n   {clean_summary}\n   *Link*: {link}\n")
            
        return "\n".join(output)
    except Exception as e:
        logger.error(f"RSS parse error: {e}")
        return f"Could not fetch news: {e}"
