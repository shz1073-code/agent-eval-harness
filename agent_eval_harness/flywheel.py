"""Zero-contamination Badcase Data Flywheel: ingest, quarantine frozen test items, export pools."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


_NESTED_CONTAINERS = ('source', 'source_clip', 'metadata', 'meta', 'provenance')
_SAMPLE_ID_KEYS = ('id', 'sample_id')
_VIDEO_ID_KEYS = ('video_id', 'case_id', 'source_video_id')


@dataclass(frozen=True)
class FlywheelConfig:
    frozen_sample_ids: frozenset[str] = frozenset()
    frozen_video_ids: frozenset[str] = frozenset()
    frozen_questions: frozenset[str] = frozenset()
    allowed_dev_sample_ids: frozenset[str] = frozenset()
    allowed_dev_video_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FlywheelRecord:
    fingerprint: str
    sample_id: str
    video_id: str
    run_id: str
    failure_codes: tuple[str, ...]
    question: str
    model_output: str
    expected_hint: str
    destination: str  # 'train_review_pool' | 'quarantined_eval_only'
    quarantine_reason: str = ''

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm(text: str) -> str:
    return ' '.join(text.strip().lower().split())


def _extract_candidate_ids(row: dict[str, Any]) -> tuple[set[str], set[str], bool]:
    """Collect top-level and nested sample/video IDs and detect conflicting source video IDs."""
    sample_ids: set[str] = set()
    video_ids: set[str] = set()
    for key in _SAMPLE_ID_KEYS:
        val = str(row.get(key) or '').strip()
        if val:
            sample_ids.add(val)
    for key in _VIDEO_ID_KEYS:
        val = str(row.get(key) or '').strip()
        if val:
            video_ids.add(val)
    for container in _NESTED_CONTAINERS:
        nested = row.get(container)
        if not isinstance(nested, dict):
            continue
        for key in _SAMPLE_ID_KEYS:
            val = str(nested.get(key) or '').strip()
            if val:
                sample_ids.add(val)
        for key in _VIDEO_ID_KEYS:
            val = str(nested.get(key) or '').strip()
            if val:
                video_ids.add(val)
    conflicting_video = len(video_ids) > 1
    return sample_ids, video_ids, conflicting_video


class BadcaseFlywheel:
    """Collect eval/trace failures while strictly blocking frozen test leakage into training."""

    def __init__(self, config: FlywheelConfig = FlywheelConfig()) -> None:
        self.config = config
        self._norm_questions = {_norm(q) for q in config.frozen_questions if q.strip()}
        self._records: dict[str, FlywheelRecord] = {}
        self.duplicates_skipped = 0

    def _quarantine_reason(
        self,
        sample_ids: set[str],
        video_ids: set[str],
        question: str,
        conflicting_video: bool,
    ) -> str:
        if sample_ids & self.config.frozen_sample_ids:
            return 'frozen_eval_match'
        if video_ids & self.config.frozen_video_ids:
            return 'frozen_eval_match'
        if question and _norm(question) in self._norm_questions:
            return 'frozen_eval_match'
        if conflicting_video:
            return 'conflicting_source_id'
        has_dev_allowlist = bool(
            self.config.allowed_dev_sample_ids or self.config.allowed_dev_video_ids
        )
        if has_dev_allowlist:
            matched_sample = bool(sample_ids & self.config.allowed_dev_sample_ids)
            matched_video = bool(video_ids & self.config.allowed_dev_video_ids)
            if not (matched_sample or matched_video):
                return 'unverified_development_origin'
        return ''

    def ingest_rows(self, run_id: str, rows: list[dict[str, Any]]) -> dict[str, int]:
        """Ingest failed evaluation rows, deduplicating and quarantining frozen-test matches."""
        added = quarantined = dupes = 0
        for row in rows:
            failed = (
                row.get('passed') is False
                or row.get('correct') is False
                or bool(row.get('failure_codes'))
                or bool(row.get('error'))
            )
            if not failed:
                continue
            sample_ids, video_ids, conflicting_video = _extract_candidate_ids(row)
            sample_id = str(row.get('id') or row.get('sample_id') or (
                sorted(sample_ids)[0] if sample_ids else ''
            ))
            video_id = str(row.get('video_id') or row.get('case_id') or (
                sorted(video_ids)[0] if video_ids else ''
            ))
            question = str(row.get('question') or '')
            output = str(row.get('answer') or row.get('output') or row.get('prediction') or '')
            expected = str(row.get('expected') or row.get('label') or '')
            codes_raw = row.get('failure_codes') or (
                [str(row['error'])] if row.get('error') else ['UNSPECIFIED_FAILURE']
            )
            codes = tuple(sorted({str(c) for c in codes_raw}))
            fp_src = (
                f'{"+".join(sorted(sample_ids))}|{"+".join(sorted(video_ids))}'
                f'|{_norm(question)}|{"+".join(codes)}'
            )
            fp = hashlib.sha256(fp_src.encode('utf-8')).hexdigest()[:16]
            if fp in self._records:
                self.duplicates_skipped += 1
                dupes += 1
                continue
            reason = self._quarantine_reason(sample_ids, video_ids, question, conflicting_video)
            dest = 'quarantined_eval_only' if reason else 'train_review_pool'
            if reason:
                quarantined += 1
            else:
                added += 1
            self._records[fp] = FlywheelRecord(
                fingerprint=fp,
                sample_id=sample_id,
                video_id=video_id,
                run_id=run_id,
                failure_codes=codes,
                question=question,
                model_output=output[:400],
                expected_hint=expected[:200],
                destination=dest,
                quarantine_reason=reason,
            )
        return {'added_to_train_pool': added, 'quarantined_eval_only': quarantined,
                'duplicates_skipped': dupes}

    def summary(self) -> dict[str, Any]:
        records = list(self._records.values())
        train_pool = [r for r in records if r.destination == 'train_review_pool']
        quarantined = [r for r in records if r.destination == 'quarantined_eval_only']
        buckets: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        for rec in records:
            for code in rec.failure_codes:
                buckets[code] += 1
            if rec.quarantine_reason:
                reasons[rec.quarantine_reason] += 1
        return {
            'total_unique_badcases': len(records),
            'train_review_pool_count': len(train_pool),
            'quarantined_eval_only_count': len(quarantined),
            'duplicates_skipped': self.duplicates_skipped,
            'contamination_firewall_active': bool(
                self.config.frozen_sample_ids or self.config.frozen_video_ids
                or self._norm_questions or self.config.allowed_dev_sample_ids
                or self.config.allowed_dev_video_ids
            ),
            'quarantine_reasons': dict(reasons.most_common()),
            'failure_buckets': dict(buckets.most_common()),
        }

    def export(self, out_dir: Path) -> dict[str, Any]:
        """Export separated train-review JSONL, quarantined-eval JSONL, and summary JSON."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        train_rows = [
            r.to_dict() for r in self._records.values() if r.destination == 'train_review_pool'
        ]
        eval_rows = [
            r.to_dict() for r in self._records.values() if r.destination == 'quarantined_eval_only'
        ]
        (out_dir / 'sft_dpo_review_pool.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in train_rows)
            + ('\n' if train_rows else ''),
            encoding='utf-8',
        )
        (out_dir / 'quarantined_eval_badcases.jsonl').write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in eval_rows)
            + ('\n' if eval_rows else ''),
            encoding='utf-8',
        )
        meta = self.summary()
        (out_dir / 'flywheel_summary.json').write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8',
        )
        return meta
