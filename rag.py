"""Task 1 - search Kurinji Tiffin Service's policy documents (the R in RAG).

The documents in docs/ are split into paragraphs ("chunks") and every chunk is
scored against the question with BM25. The best chunks are returned.
"""
import math
import os
import re
import sys

K1 = 1.5   # BM25: how fast extra repeats of a word stop adding score
B = 0.75   # BM25: how much long chunks are penalised

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or", "in", "on",
    "for", "my", "i", "me", "you", "your", "we", "our", "it", "this", "that",
    "do", "does", "what", "how", "can", "with", "be", "if", "at", "by", "from",
}


def tokenize(text):
    """Lowercase the text, keep the words (letters and digits) and drop stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# AI-assisted (Claude), checked by me
def load_chunks(docs_dir="docs"):
    """Split every .md file in docs_dir into paragraphs.

    Returns a list of dicts: {"id": "refund_policy.md#2", "source": "refund_policy.md", "text": ...}.
    Headings (blocks starting with "#") and empty blocks are skipped, and the
    chunk number starts again at 1 in each file.
    """
    chunks = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(docs_dir, name), encoding="utf-8") as f:
            text = f.read()
        number = 0
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block or block.startswith("#"):
                continue
            number += 1
            chunks.append({"id": f"{name}#{number}", "source": name, "text": block})
    return chunks


# AI-assisted (Claude), checked by me
class PolicySearch:
    """BM25 search over the policy chunks."""

    def __init__(self, docs_dir="docs"):
        self.chunks = load_chunks(docs_dir)
        self.chunk_words = [tokenize(c["text"]) for c in self.chunks]
        lengths = [len(words) for words in self.chunk_words]
        self.avgdl = sum(lengths) / len(lengths) if lengths else 0

    def score(self, query_words, words):
        """BM25 score of one chunk (its word list) for a set of different query words."""
        n = len(self.chunks)
        dl = len(words)
        total = 0.0
        for w in sorted(query_words):
            tf = words.count(w)
            if tf == 0:
                continue
            df = sum(1 for chunk_words in self.chunk_words if w in chunk_words)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            total += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / self.avgdl))
        return total

    def search(self, query, k=3):
        """Return up to k chunks, best first: dicts with id, source, text and score.

        Equal scores are ordered by id A-Z, and a chunk with score 0 is never returned.
        """
        query_words = set(tokenize(query))
        results = []
        for chunk, words in zip(self.chunks, self.chunk_words):
            score = round(self.score(query_words, words), 3)
            if score > 0:
                results.append({"id": chunk["id"], "source": chunk["source"],
                                "text": chunk["text"], "score": score})
        results.sort(key=lambda r: (-r["score"], r["id"]))
        return results[:k]


# AI-assisted (Claude), checked by me
def main(argv=None):
    """python rag.py "<question>" - print score, id and the first 70 characters of each result."""
    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args).strip()
    if not question:
        print('usage: python rag.py "<question>"', file=sys.stderr)
        return 1
    for result in PolicySearch().search(question):
        print(f"{result['score']:.3f} {result['id']} {result['text'][:70]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
