"""Bilingual CN/EN n-gram & case-ID source contamination CI linter."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Any

DEFAULT_SUFFIXES = {'.py', '.txt', '.md', '.json', '.yaml', '.yml', '.j2', '.jinja', '.jinja2'}


def fingerprints(text: str, cjk_len: int = 6, en_words: int = 4) -> set[str]:
    result: set[str] = set()
    for run in re.findall(r'[\u4e00-\u9fff]+', text):
        if len(run) >= cjk_len:
            result.update(run[i:i + cjk_len] for i in range(len(run) - cjk_len + 1))
    for run in re.findall(r"[A-Za-z][A-Za-z\s\-',]*", text):
        words = re.findall(r'[a-z]+', run.casefold())
        if len(words) >= en_words:
            result.update(' '.join(words[i:i + en_words])
                          for i in range(len(words) - en_words + 1))
    return result


def scan_source(text: str, samples: list[dict[str, Any]],
                cjk_len: int = 6, en_words: int = 4) -> list[dict[str, str]]:
    literal_text = ''
    try:
        tree = ast.parse(text)
        literal_text = '\n'.join(node.value for node in ast.walk(tree)
                                 if isinstance(node, ast.Constant) and
                                 isinstance(node.value, str))
    except SyntaxError:
        pass
    combined = (text + '\n' + literal_text).casefold()
    normalized = re.sub(r'\s+', ' ', combined)
    english = ' ' + ' '.join(re.findall(r'[a-z]+', combined)) + ' '
    hits: list[dict[str, str]] = []
    for row in samples:
        terms = (fingerprints(str(row.get('question', '')), cjk_len, en_words) |
                 fingerprints(str(row.get('prelude', '')), cjk_len, en_words))
        for term in sorted(terms):
            found = (' ' + term + ' ') in english if term.isascii() else term in normalized
            if found:
                hits.append({'sample_id': str(row.get('id', 'unknown')),
                             'match': term, 'rule': 'question_ngram'})
        for key in ('case_id', 'other_case_id'):
            value = row.get(key)
            if isinstance(value, str) and value and value.casefold() in normalized:
                hits.append({'sample_id': str(row.get('id', 'unknown')),
                             'match': value, 'rule': 'case_literal'})
    return hits


def check_directory(source_dir: Path, suite_paths: list[Path],
                    cjk_len: int = 6, en_words: int = 4) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    resolved_suites: set[Path] = set()
    for suite_path in suite_paths:
        resolved_suites.add(suite_path.resolve())
        payload = json.loads(suite_path.read_text(encoding='utf-8'))
        samples.extend(payload.get('samples', payload if isinstance(payload, list) else []))
    files = sorted(
        p for p in source_dir.rglob('*')
        if p.is_file() and p.suffix in DEFAULT_SUFFIXES
        and '.git' not in p.parts and '__pycache__' not in p.parts
        and p.resolve() not in resolved_suites
    )
    findings = [
        {**hit, 'path': str(path.relative_to(source_dir))}
        for path in files
        for hit in scan_source(path.read_text(encoding='utf-8', errors='ignore'),
                               samples, cjk_len, en_words)
    ]
    return {
        'passed': not findings,
        'files_scanned': len(files),
        'samples_checked': len(samples),
        'violations': findings,
        'thresholds': {'cjk_contiguous_chars': cjk_len, 'english_words': en_words},
    }
