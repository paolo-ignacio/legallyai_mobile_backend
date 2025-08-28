from typing import List

class SortSourceService:
    def sort_sources(self, query: str, search_results: List[dict]) -> List[dict]:
        try:
            # Filter out entries with missing/short content
            filtered_results = [
                res for res in search_results
                if res.get("content") and len(res["content"].strip()) > 10
            ]

            # Results are already sorted by relevance from Pinecone
            return filtered_results

        except Exception as e:
            print("Sort error:", e)
            return []