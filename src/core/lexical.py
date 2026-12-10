"""Tiny lexical helpers shared by the offline stand-ins (search ranking, KB re-ranking, heuristic agents)."""
import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "from", "by", "with",
    "about", "as", "into", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "there", "their", "they", "them", "we", "our", "us", "you", "your", "i", "me", "my",
    "he", "she", "his", "her", "do", "does", "did", "done", "can", "could", "would", "should", "will",
    "shall", "may", "might", "what", "whats", "when", "where", "who", "whom", "why", "how", "which", "please",
    "hey", "hi", "hello", "tell", "say", "said", "says", "mean", "means", "meaning", "explain", "also",
    "so", "just", "some", "any", "all", "more", "most", "than", "then", "now", "here", "not", "no", "yes",
    "have", "has", "had", "get", "got", "let", "lets", "know", "think", "okay", "ok", "thanks", "thank",
    "miki", "stand", "stands",
}


def _stem(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def keywords(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in STOPWORDS}


def coverage(query: str, text: str) -> float:
    """Share of the query's content words found in `text` (0..1)."""
    q = keywords(query)
    return len(q & keywords(text)) / len(q) if q else 0.0


def split_sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def strip_speaker(sentence: str) -> str:
    return re.sub(r"^[^:]{1,40}:\s*", "", sentence)
