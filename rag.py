"""Task 1 - search Kurinji Tiffin Service's policy documents (the R in RAG).

The documents in docs/ are split into paragraphs ("chunks") and every chunk is
scored against the question with BM25. The best chunks are returned.
"""
import os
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
