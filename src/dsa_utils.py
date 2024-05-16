from collections import deque

class DocumentQueue:
    """
    A simple Queue (First-In-First-Out) data structure.
    Used for managing the sequence of documents to be processed.
    """
    def __init__(self):
        self._queue = deque()
        
    def enqueue(self, document):
        """Add a document to the end of the queue."""
        self._queue.append(document)
        
    def dequeue(self):
        """Remove and return the first document from the queue."""
        if not self.is_empty():
            return self._queue.popleft()
        return None
        
    def is_empty(self):
        """Check if the queue is empty."""
        return len(self._queue) == 0
        
    def size(self):
        """Return the number of documents in the queue."""
        return len(self._queue)

class QueryCache:
    """
    A Hash Map (Dictionary) based cache data structure.
    Used to store recent queries and their responses to avoid redundant LLM calls.
    """
    def __init__(self):
        self._cache = {}
        
    def add(self, query, response):
        """Store a query and its response."""
        # Normalize query for consistent hashing (lowercased and stripped)
        normalized_query = query.strip().lower()
        self._cache[normalized_query] = response
        
    def get(self, query):
        """Retrieve a response if the query exists in the cache."""
        normalized_query = query.strip().lower()
        return self._cache.get(normalized_query)
        
    def clear(self):
        """Clear all entries from the cache."""
        self._cache.clear()
