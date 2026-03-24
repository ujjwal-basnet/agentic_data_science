"""Web Search Agent - Search the web for package information using DuckDuckGo."""

import logging

logger = logging.getLogger(__name__)

# Try to import DuckDuckGo - handle case where it's not installed
_ddgs_available = False
try:
    from duckduckgo_search import DDGS

    _ddgs_available = True
except ImportError:
    logger.warning("duckduckgo_search not installed. Web search will be limited.")
    try:
        from langchain_community.tools import DuckDuckGoSearchRun

        _ddgs_available = True
    except ImportError:
        logger.warning("Neither duckduckgo_search nor langchain-community available.")


def web_search(query: str, max_results: int = 3) -> str:
    """Search the web for information.

    Uses DuckDuckGo to search without requiring an API key.

    Args:
        query: The search query
        max_results: Maximum number of results to return

    Returns:
        Search results as a string
    """
    if not _ddgs_available:
        return (
            "Error: No web search package available. Please install duckduckgo-search."
        )

    try:
        # Try duckduckgo_search (DDGS)
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)

        if results:
            output = f"Search results for: {query}\n\n"
            for i, r in enumerate(results, 1):
                output += f"{i}. {r.get('title', 'N/A')}\n"
                output += f"   {r.get('href', 'N/A')}\n"
                output += f"   {r.get('body', 'N/A')[:200]}...\n\n"
            return output
        return f"No results found for: {query}"

    except Exception as e:
        logger.error(f"Web search error: {e}")
        return f"Search error: {str(e)}"


def search_python_package(package_name: str) -> str:
    """Search for how to install a Python package.

    Args:
        package_name: The name of the Python package

    Returns:
        Information about how to install the package
    """
    query = f"pip install {package_name} python package"
    return web_search(query, max_results=2)


if __name__ == "__main__":
    # Test the web search
    print("Testing web search...")
    result = web_search("pip install pandas")
    print(result)
