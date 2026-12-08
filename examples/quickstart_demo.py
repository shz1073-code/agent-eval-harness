"""Self-contained 40-line example: immutable eval, paired stats, and bigram BM25."""
from __future__ import annotations

from pathlib import Path
import tempfile

from agent_eval_harness.cli import _run_demo
from agent_eval_harness.retrieval import SparseConfig, SparseIndex, weighted_rrf


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        report = _run_demo(Path(tmp))
        print('Paired delta:', f"{report['paired']['delta_b_minus_a']:+.3f}",
              'CI95:', report['paired']['ci95'],
              'McNemar p:', f"{report['mcnemar_exact_two_sided_p']:.4f}")
    docs = [
        {'id': 'guide-en', 'text': 'CIRSE ceiling suspended shield radiation protection.'},
        {'id': 'card-cn', 'text': '通用参考说明中关于防护与参考点的中文短卡片。'},
        {'id': 'target-cn', 'text': '介入放射学像素间距标定与透视剂量控制规范。'},
    ]
    char_rank = SparseIndex(docs, SparseConfig(tokenizer='char')).rank('像素间距标定')
    bi_rank = SparseIndex(docs, SparseConfig(tokenizer='bigram')).rank('像素间距标定')
    fused = weighted_rrf(bi_rank, ['target-cn', 'guide-en'], SparseConfig(weight=0.35))
    print('Char BM25:', char_rank, '| Bigram BM25:', bi_rank, '| Weighted RRF:', fused)


if __name__ == '__main__':
    main()
