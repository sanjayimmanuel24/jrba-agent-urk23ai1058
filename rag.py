"""Task 1 - search Kurinji Tiffin Service's policy documents (the R in RAG).

The documents in docs/ are split into paragraphs ("chunks") and every chunk is
scored against the question with BM25. The best chunks are returned.
"""
import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or", "in", "on",
    "for", "my", "i", "me", "you", "your", "we", "our", "it", "this", "that",
    "do", "does", "what", "how", "can", "with", "be", "if", "at", "by", "from",
}


def tokenize(text):
    """Lowercase the text, keep the words (letters and digits) and drop stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]
