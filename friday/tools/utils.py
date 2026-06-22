import socket
import re
import logging

logger = logging.getLogger(__name__)

def is_online(host="8.8.8.8", port=53, timeout=1.0) -> bool:
    """
    Checks if the system has an active internet connection by attempting a quick socket connection.
    Defaults to Google's Public DNS (8.8.8.8).
    """
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except socket.error as ex:
        logger.debug(f"Network offline check: {ex}")
        # Try HTTP request fallback just in case DNS is blocked but HTTP is open
        try:
            import urllib.request
            urllib.request.urlopen("https://www.google.com", timeout=timeout)
            return True
        except Exception:
            return False

def clean_for_speech(text: str) -> str:
    """
    Cleans up response text so it is suitable and clean for Text-to-Speech (TTS) consumption.
    Removes Markdown characters, code block tags, links, and excessive whitespace.
    """
    # Remove markdown link syntax [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    
    # Remove markdown characters (*, _, `, #)
    text = re.sub(r"[\*_`#\-\[\]\(\)]", "", text)
    
    # Remove code blocks entirely
    text = re.sub(r"```.*?```", "[code block omitted]", text, flags=re.DOTALL)
    
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()
