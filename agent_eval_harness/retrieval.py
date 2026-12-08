"""Bilingual sparse BM25 (CJK char vs bigram) and weighted RRF ablation helpers."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any


@dataclass(frozen=True)
class SparseConfig:
    tokenizer: str = 'bigram'
    weight: float = 1.0
    limit: int = 12
    offset: int = 60

    def __post_init__(self) -> None:
        if self.tokenizer not in ('char', 'bigram'):
            raise ValueError('invalid_sparse_tokenizer')
        if (type(self.weight) not in (int, float) or not math.isfinite(self.weight) or
                self.weight < 0):
            raise ValueError('invalid_sparse_weight')
        if (type(self.limit) is not int or self.limit < 1 or
                type(self.offset) is not int or self.offset < 0):
            raise ValueError('invalid_sparse_rank_budget')


def tokens(text: str, mode: str = 'bigram') -> list[str]:
    if mode not in ('char', 'bigram'):
        raise ValueError('invalid_sparse_tokenizer')
    if mode == 'char':
        return re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]', text.casefold())
    result = []
    for run in re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]+', text.casefold()):
        if '\u4e00' <= run[0] <= '\u9fff' and len(run) > 1:
            result.extend(run[i:i + 2] for i in range(len(run) - 1))
        else:
            result.append(run)
    return result


class SparseIndex:
    def __init__(self, documents: list[dict[str, Any]],
                 config: SparseConfig = SparseConfig()) -> None:
        self.documents = documents
        self.config = config
        self.counts = [Counter(tokens(doc['text'], config.tokenizer)) for doc in documents]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        self.df = Counter(word for count in self.counts for word in count)

    def rank(self, query: str) -> list[str]:
        ranked = []
        for doc, counts, length in zip(self.documents, self.counts, self.lengths):
            score = 0.0
            for word in set(tokens(query, self.config.tokenizer)):
                freq = counts[word]
                if freq:
                    idf = math.log(1 + (len(self.documents) - self.df[word] + 0.5) /
                                   (self.df[word] + 0.5))
                    score += idf * freq * 2.2 / (freq + 1.2 *
                             (0.25 + 0.75 * length / max(1, self.average)))
            if score > 0:
                ranked.append((score, doc['id']))
        return [key for _, key in sorted(ranked, key=lambda pair: (-pair[0], pair[1]))
                ][:self.config.limit]


def weighted_rrf(sparse: list[str], dense: list[str],
                 config: SparseConfig = SparseConfig()) -> list[str]:
    scores: dict[str, float] = {}
    for weight, ranking in ((config.weight, sparse), (1.0, dense)):
        if len(set(ranking)) != len(ranking):
            raise ValueError('duplicate_rank_identifier')
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + weight / (config.offset + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))[:config.limit]


def recall_at_k(ranked: list[str], gold_ids: set[str], k: int = 3) -> float:
    return float(bool(set(ranked[:k]) & gold_ids))


def mrr_at_k(ranked: list[str], gold_ids: set[str], k: int = 3) -> float:
    for position, doc_id in enumerate(ranked[:k], 1):
        if doc_id in gold_ids:
            return 1.0 / position
    return 0.0
