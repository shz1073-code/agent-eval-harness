"""Bilingual sparse BM25 (CJK char vs bigram), inverted index, RRF, and IR metrics."""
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
    """Inverted-index BM25 retriever with CJK bigram/char tokenization and unique doc IDs."""

    def __init__(self, documents: list[dict[str, Any]],
                 config: SparseConfig = SparseConfig()) -> None:
        doc_ids: list[str] = []
        seen_ids: set[str] = set()
        for doc in documents:
            doc_id = str(doc['id'])
            if doc_id in seen_ids:
                raise ValueError(f'duplicate_document_id:{doc_id}')
            seen_ids.add(doc_id)
            doc_ids.append(doc_id)

        self.documents = documents
        self.doc_ids = doc_ids
        self.config = config
        self.counts = [Counter(tokens(doc['text'], config.tokenizer)) for doc in documents]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for idx, count in enumerate(self.counts):
            for word, freq in count.items():
                self.df[word] += 1
                self.postings.setdefault(word, []).append((idx, freq))
        n_docs = len(self.documents)
        self.idf: dict[str, float] = {
            word: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for word, freq in self.df.items()
        }
        avg_len = max(1.0, self.average)
        self.norm_factors: list[float] = [
            1.2 * (0.25 + 0.75 * length / avg_len) for length in self.lengths
        ]

    def rank(self, query: str) -> list[str]:
        if not self.documents:
            return []
        scores: dict[int, float] = {}
        for word in set(tokens(query, self.config.tokenizer)):
            posting = self.postings.get(word)
            if not posting:
                continue
            idf = self.idf[word]
            for idx, freq in posting:
                denom = freq + self.norm_factors[idx]
                scores[idx] = scores.get(idx, 0.0) + idf * freq * 2.2 / denom
        ranked = [(score, self.doc_ids[idx]) for idx, score in scores.items() if score > 0.0]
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


def hit_at_k(ranked: list[str], gold_ids: set[str], k: int = 3) -> float:
    """Binary Hit@K: 1.0 if any gold document appears in ranked[:k], else 0.0."""
    if k < 1:
        raise ValueError('invalid_k')
    if not gold_ids:
        return 0.0
    return float(bool(set(ranked[:k]) & gold_ids))


def recall_at_k(ranked: list[str], gold_ids: set[str], k: int = 3) -> float:
    """True Recall@K: |ranked[:k] intersect gold_ids| / |gold_ids|."""
    if k < 1:
        raise ValueError('invalid_k')
    if not gold_ids:
        return 0.0
    return len(set(ranked[:k]) & gold_ids) / float(len(gold_ids))


def ndcg_at_k(
    ranked: list[str],
    relevance: set[str] | dict[str, float],
    k: int = 3,
) -> float:
    """Normalized Discounted Cumulative Gain @K for binary sets or graded dicts."""
    if k < 1:
        raise ValueError('invalid_k')
    if isinstance(relevance, set):
        rel_map: dict[str, float] = {doc_id: 1.0 for doc_id in relevance}
    else:
        rel_map = {}
        for doc_id, grade in relevance.items():
            val = float(grade)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f'invalid_relevance_grade:{doc_id}')
            if val > 0.0:
                rel_map[doc_id] = val
    if not rel_map:
        return 0.0

    ideal_grades = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum((2.0 ** g - 1.0) / math.log2(pos + 1) for pos, g in enumerate(ideal_grades, 1))
    if idcg <= 0.0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for pos, doc_id in enumerate(ranked[:k], 1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        grade = rel_map.get(doc_id, 0.0)
        if grade > 0.0:
            dcg += (2.0 ** grade - 1.0) / math.log2(pos + 1)
    return min(1.0, dcg / idcg)


def mrr_at_k(ranked: list[str], gold_ids: set[str], k: int = 3) -> float:
    if k < 1:
        raise ValueError('invalid_k')
    for position, doc_id in enumerate(ranked[:k], 1):
        if doc_id in gold_ids:
            return 1.0 / position
    return 0.0
