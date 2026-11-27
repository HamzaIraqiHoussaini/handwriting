from __future__ import annotations


def normalize_text(text: str) -> str:
    return " ".join(text.replace("|", " ").split()).casefold()


def display_text(text: str) -> str:
    return " ".join(text.replace("|", " ").split())


def build_alphabet(texts: list[str]) -> str:
    chars = sorted({ch for text in texts for ch in text})
    return "".join(chars)


def encode_text(text: str, alphabet: str, max_len: int) -> list[int]:
    index = {ch: i + 1 for i, ch in enumerate(alphabet)}
    ids = [index[ch] for ch in text if ch in index][:max_len]
    ids.extend([0] * (max_len - len(ids)))
    return ids


def unknown_chars(text: str, alphabet: str) -> list[str]:
    allowed = set(alphabet)
    return sorted({ch for ch in text if ch not in allowed})
