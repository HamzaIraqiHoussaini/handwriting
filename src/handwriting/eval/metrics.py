from __future__ import annotations


def edit_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (char_left != char_right)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def _collapse(text: str) -> str:
    return " ".join(text.split())


def corpus_cer(hypotheses: list[str], references: list[str], *, lower: bool = False) -> float:
    distance = 0
    length = 0
    for hypothesis, reference in zip(hypotheses, references):
        hyp = _collapse(hypothesis)
        ref = _collapse(reference)
        if lower:
            hyp = hyp.casefold()
            ref = ref.casefold()
        if not ref and not hyp:
            continue
        distance += edit_distance(hyp, ref)
        length += max(len(ref), 1)
    if length == 0:
        return 0.0
    return distance / length


def token_edit_distance(left: list[str], right: list[str]) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, token_left in enumerate(left, start=1):
        current = [i]
        for j, token_right in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (token_left != token_right)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def corpus_wer(hypotheses: list[str], references: list[str], *, lower: bool = False) -> float:
    distance = 0
    length = 0
    for hypothesis, reference in zip(hypotheses, references):
        hyp_words = _collapse(hypothesis).split()
        ref_words = _collapse(reference).split()
        if lower:
            hyp_words = [word.casefold() for word in hyp_words]
            ref_words = [word.casefold() for word in ref_words]
        if not ref_words and not hyp_words:
            continue
        distance += token_edit_distance(hyp_words, ref_words)
        length += max(len(ref_words), 1)
    if length == 0:
        return 0.0
    return distance / length
