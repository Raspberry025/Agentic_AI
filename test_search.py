from duckduckgo_search import DDGS

def search_web(query: str):
    # 1. Initialize the search engine
    with DDGS() as ddgs:
        # 2. Run the search and limit it to 3 results
        results = [r for r in ddgs.text(query, max_results=3)]

        # 3. Return the raw results
        return results

# Test it
if __name__ == "__main__":
    results = search_web("current population of Tokyo")
    print(results)
