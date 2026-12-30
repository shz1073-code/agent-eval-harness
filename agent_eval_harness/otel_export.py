"""Deterministic offline OTLP/JSON trace export, without prompts or tool payloads.

AgentTrace records durations. Set metadata['start_time_unix_nano'] on a trace
or event for absolute time. Otherwise use a marked synthetic UTC 2000 origin
and consecutive steps. Event tokens default to output tokens unless overridden
by event.metadata['output_tokens']. See https://opentelemetry.io/docs/specs/otlp/.
"""
from __future__ import annotations

import base64
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from agent_eval_harness.replay import AgentTrace, _atomic_write_json, canonical_sha256

_START = 'start_time_unix_nano'
_ORIGIN = 946684800000000000
_TOKENS = 'gen_ai.usage.output_tokens'


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _int64(raw: Any, unsigned: bool = False) -> int:
    _check(isinstance(raw, str) and len(raw) <= 20 and
           bool(re.fullmatch(r'-?(?:0|[1-9][0-9]*)', raw)), 'invalid decimal integer string')
    value = int(raw)
    lo, hi = (0, 2 ** 64) if unsigned else (-2 ** 63, 2 ** 63)
    _check(lo <= value < hi and str(value) == raw, 'out of range integer')
    return value


def _encode(value: Any) -> dict[str, Any]:
    if type(value) is bool:
        return {'boolValue': value}
    if type(value) is int:
        return {'intValue': str(value)}
    if type(value) is float:
        return {'doubleValue': value}
    if isinstance(value, str):
        return {'stringValue': value}
    if isinstance(value, bytes):
        return {'bytesValue': base64.b64encode(value).decode('ascii')}
    if isinstance(value, (list, tuple)):
        return {'arrayValue': {'values': [_encode(v) for v in value]}}
    if isinstance(value, Mapping):
        return {'kvlistValue': {'values': _attributes(value)}}
    raise ValueError('invalid OTLP attribute')


def _attributes(values: Mapping[str, Any]) -> list[dict[str, Any]]:
    _check(all(isinstance(k, str) and k for k in values), 'invalid attribute key')
    return [{'key': k, 'value': _encode(values[k])} for k in sorted(values)]


def _decode(value: Any) -> Any:
    _check(isinstance(value, dict) and len(value) == 1, 'expected one AnyValue variant')
    kind, raw = next(iter(value.items()))
    if kind == 'intValue':
        return _int64(raw)
    if kind in ('stringValue', 'bytesValue'):
        _check(isinstance(raw, str), 'invalid string')
        if kind == 'bytesValue':
            base64.b64decode(raw, validate=True)
    elif kind == 'doubleValue':
        _check(type(raw) in (int, float) and math.isfinite(raw), 'invalid double')
    elif kind == 'boolValue':
        _check(type(raw) is bool, 'invalid boolean')
    elif kind in ('arrayValue', 'kvlistValue'):
        _check(isinstance(raw, dict) and set(raw) == {'values'}
               and isinstance(raw['values'], list), 'invalid container')
        if kind == 'arrayValue':
            for v in raw['values']:
                _decode(v)
        else:
            _read_attributes(raw['values'])
    else:
        raise ValueError('unknown AnyValue variant')
    return raw


def _read_attributes(entries: Any) -> dict[str, Any]:
    _check(isinstance(entries, list), 'expected attributes array')
    result = {}
    for entry in entries:
        _check(isinstance(entry, dict) and set(entry) == {'key', 'value'}, 'bad attribute')
        key = entry['key']
        _check(isinstance(key, str) and key and key not in result, 'duplicate or invalid key')
        result[key] = _decode(entry['value'])
    return result


def _span(
    tid: str, index: int, name: str, start: int, end: int, ok: bool, attrs: dict[str, Any],
    parent: str = '', kind: int = 1,
) -> dict[str, Any]:
    span = {
        'traceId': tid, 'spanId': canonical_sha256([tid, index])[:16], 'name': name,
        'kind': kind, 'startTimeUnixNano': str(start), 'endTimeUnixNano': str(end),
        'attributes': _attributes(attrs), 'status': {'code': 1 if ok else 2},
    }
    if parent:
        span['parentSpanId'] = parent
    return span


def trace_to_otlp_json(
    trace: AgentTrace, *, service_name: str = 'agent-eval-harness',
    resource_attributes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a complete ExportTraceServiceRequest with one root and one span per event."""
    _check(isinstance(service_name, str) and bool(service_name.strip()), 'empty service name')
    resource = dict(resource_attributes or {})
    resource['service.name'] = service_name
    tid = canonical_sha256(['trace', trace.trace_id])[:32]
    starts = [_int64(str(e.metadata[_START]), True) for e in trace.events if _START in e.metadata]
    start = _int64(str(trace.metadata.get(_START, min(starts, default=_ORIGIN))), True)
    root = _span(tid, -1, 'invoke_agent', start, start, trace.succeeded, {
        'gen_ai.operation.name': 'invoke_agent', 'agent.version': trace.agent_version,
        'aeh.synthetic_origin': _START not in trace.metadata and not starts,
    })
    spans = [root]
    cursor = start
    for i, event in enumerate(trace.events):
        _check(math.isfinite(event.latency_ms) and event.latency_ms >= 0, 'invalid latency')
        begin = _int64(str(event.metadata.get(_START, cursor)), True)
        end = begin + round(Decimal(str(event.latency_ms)) * 1000000)
        _check(begin >= start, 'event before trace origin')
        cursor = max(cursor, end)
        output = event.metadata.get('output_tokens', event.tokens)
        _check(all(type(v) is int and v >= 0 for v in (output, event.tokens)), 'invalid tokens')
        attrs = {
            'aeh.event.type': event.event_type, 'aeh.step': event.step,
            'aeh.tokens': event.tokens, 'aeh.derived_start': _START not in event.metadata,
        }
        kind = 1
        name = event.name
        if event.event_type == 'model_call':
            attrs['gen_ai.operation.name'] = 'chat'
            attrs['gen_ai.request.model'] = event.name
            name = 'chat ' + name
            kind = 3
        elif event.event_type in ('tool_invocation', 'tool_result'):
            attrs['gen_ai.operation.name'] = 'execute_tool'
            attrs['gen_ai.tool.name'] = event.name
            name = 'execute_tool ' + name
        if output or event.event_type == 'model_call':
            attrs[_TOKENS] = output
        ok = event.status.lower() in ('ok', 'success', 'succeeded')
        if not ok:
            attrs['error.type'] = event.status
        spans.append(_span(tid, i, name, begin, end, ok, attrs, root['spanId'], kind))
    root['endTimeUnixNano'] = str(cursor)
    payload = {'resourceSpans': [{
        'resource': {'attributes': _attributes(resource)},
        'scopeSpans': [{'scope': {'name': 'agent_eval_harness.replay'}, 'spans': spans}],
    }]}
    validate_otlp_payload(payload)
    return payload


def _items(obj: Any, field: str) -> list[dict[str, Any]]:
    _check(isinstance(obj, dict), 'expected an object')
    items = obj.get(field)
    _check(isinstance(items, list) and items and all(isinstance(i, dict) for i in items),
           f'invalid {field}')
    return items


def _id(value: Any, size: int) -> str:
    _check(isinstance(value, str) and len(value) == size
           and bool(re.fullmatch('[a-fA-F0-9]+', value)) and int(value, 16) != 0, 'bad span ID')
    return value.lower()


def otlp_json_to_trace_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate complete trace trees. Count failed roots separately from failed steps."""
    json.dumps(payload, allow_nan=False)
    trees: dict[str, dict[str, str]] = {}
    count = errors = failed = elapsed = tokens = outputs = 0
    for group in _items(payload, 'resourceSpans'):
        resource = group.get('resource')
        _check(isinstance(resource, dict), 'invalid resource')
        _read_attributes(resource.get('attributes', []))
        for scoped in _items(group, 'scopeSpans'):
            scope = scoped.get('scope', {})
            _check(isinstance(scope, dict) and isinstance(scope.get('name', ''), str), 'bad scope')
            _read_attributes(scope.get('attributes', []))
            for span in _items(scoped, 'spans'):
                tid = _id(span.get('traceId'), 32)
                sid = _id(span.get('spanId'), 16)
                tree = trees.setdefault(tid, {})
                _check(sid not in tree, 'duplicate span ID')
                parent = span.get('parentSpanId', '')
                tree[sid] = _id(parent, 16) if parent != '' else ''
                name = span.get('name')
                _check(isinstance(name, str) and name, 'invalid span name')
                kind = span.get('kind', 0)
                _check(type(kind) is int and 0 <= kind <= 5, 'invalid kind')
                start = _int64(span.get('startTimeUnixNano'), True)
                end = _int64(span.get('endTimeUnixNano'), True)
                _check(end >= start, 'negative span duration')
                status = span.get('status', {})
                _check(isinstance(status, dict), 'invalid status')
                _check(isinstance(status.get('message', ''), str), 'invalid status message')
                code = status.get('code', 0)
                _check(type(code) is int and 0 <= code <= 2, 'invalid status code')
                attrs = _read_attributes(span.get('attributes', []))
                out = attrs.get(_TOKENS, 0)
                total = attrs.get('aeh.tokens', out)
                _check(all(type(v) is int and v >= 0 for v in (out, total)), 'invalid usage')
                count += 1
                errors += code == 2
                tokens += total
                outputs += out
                if not parent:
                    elapsed += end - start
                    failed += code == 2
    for tree in trees.values():
        _check(sum(not p for p in tree.values()) == 1, 'expected one root per trace')
        done: set[str] = set()
        for node in tree:
            path: set[str] = set()
            while node and node not in done:
                _check(node in tree and node not in path, 'missing parent or cycle')
                path.add(node)
                node = tree[node]
            done.update(path)
    return {
        'trace_ids': sorted(trees), 'trace_count': len(trees), 'span_count': count,
        'error_count': errors, 'failed_traces': failed, 'step_errors': errors - failed,
        'total_latency_ns': elapsed, 'total_latency_ms': elapsed / 1e6,
        'total_tokens': tokens, 'output_tokens': outputs,
    }


def validate_otlp_payload(payload: dict[str, Any]) -> bool:
    """Raise ValueError on malformed complete exports, including dangling parents."""
    otlp_json_to_trace_summary(payload)
    return True


def export_otlp_json(
    traces: Iterable[AgentTrace], path: str | Path, *, service_name: str = 'agent-eval-harness',
    resource_attributes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate before atomically replacing the destination using replay's fsync writer."""
    groups = []
    for trace in traces:
        data = trace_to_otlp_json(trace, service_name=service_name,
                                  resource_attributes=resource_attributes)
        groups.extend(data['resourceSpans'])
    payload = {'resourceSpans': groups}
    validate_otlp_payload(payload)
    _atomic_write_json(Path(path), payload)
    return payload
