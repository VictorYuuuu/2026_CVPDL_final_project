"""Fail closed before the official converter can fill missing keys with False."""
import argparse
import ast
import hashlib
import json
import re
from .common import batch_of, index_records, input_records, write_json
from .official import ARTIFACTS, _normalize_artifact, parse_artifact_map

ACCEPTABLE = frozenset(('valid', 'valid-equivalent'))
STATUSES = ('valid', 'valid-equivalent', 'missing-keys', 'error', 'empty')


def lenient_parse(response):
    """Amendment 3 equivalence evidence only; never a downstream artifact map."""
    span = re.search(r'\{.*\}', response, re.S)
    if span:
        candidate = re.sub(r'\b(true|false)\b', lambda m: m[0].title(), span[0])
        try:
            obj = ast.literal_eval(candidate)
        except (ValueError, SyntaxError):
            pass
        else:
            if isinstance(obj, dict):
                return {str(k): str(v).strip().lower() == 'true' for k, v in obj.items()}
    result = {}
    for line in response.splitlines():
        match = re.match(r'^\s*[-*]?\s*"?([^:"]+?)"?\s*:\s*"?(true|false)"?\s*,?\s*$',
                         line, re.I)
        if match:
            result[match[1]] = match[2].lower() == 'true'
    return result


def equivalent(parsed, evidence):
    if not evidence:
        return False
    taxonomy = {_normalize_artifact(k): k for k in ARTIFACTS}
    canonical = {}
    for key, value in evidence.items():
        art = taxonomy.get(_normalize_artifact(key))
        if art is None:
            if value:
                return False
        elif art in canonical and canonical[art] != value:
            return False
        else:
            canonical[art] = value
    return all(parsed.get(k, False) == canonical.get(k, False) for k in ARTIFACTS)


def classify(response):
    if not isinstance(response, str):
        response = '' if response is None else str(response)
    parsed = parse_artifact_map(response)
    missing = [k for k in ARTIFACTS if k not in parsed]
    if '[ERROR]' in response:
        status = 'error'
    elif not response.strip():
        status = 'empty'
    elif missing:
        status = 'valid-equivalent' if equivalent(parsed, lenient_parse(response)) else 'missing-keys'
    else:
        status = 'valid'
    return status, parsed, missing


def validate(rows, handled=()):
    """Handled entries bind task/id + exact response SHA256 + nonempty resolution.

    A handled failure is acknowledged, never changed to a valid all-False map.
    """
    indexed = index_records(rows)
    acknowledgments = {}
    for entry in handled:
        key = (batch_of(entry), str(entry['task']), str(entry['runner_sample_id']), entry['response_sha256'])
        if not str(entry.get('resolution', '')).strip() or key in acknowledgments:
            raise ValueError('Handled list requires unique entries and nonempty resolution')
        acknowledgments[key] = entry
    report = []
    for (batch, task, sid), row in indexed.items():
        response = row.get('response')
        status, parsed, missing = classify(response)
        digest = hashlib.sha256(str(response or '').encode()).hexdigest()
        ack = acknowledgments.get((batch, task, sid, digest))
        taxonomy = {_normalize_artifact(k) for k in ARTIFACTS}
        false_keys = [k for k, v in lenient_parse(str(response or '')).items()
                      if not v and _normalize_artifact(k) not in taxonomy] if status == 'valid-equivalent' else []
        report.append(dict(batch=batch, task=task, runner_sample_id=sid, status=status, missing_keys=missing,
                           non_taxonomy_false_keys=false_keys,
                           artifacts=[k for k, v in parsed.items() if v], response_sha256=digest,
                           handled=bool(ack), redundant=bool(ack) and status == 'valid-equivalent',
                           resolution=ack.get('resolution') if ack else None))
    if not report:
        raise ValueError('No mapping records found')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, action='append', help='Repeat BATCH=PATH for each run')
    p.add_argument('--output', required=True)
    p.add_argument('--handled-list')
    a = p.parse_args()
    handled = json.loads(open(a.handled_list, encoding='utf-8').read()) if a.handled_list else []
    report = validate(input_records(a.input), handled)
    write_json(a.output, report)
    from collections import Counter
    counts = Counter(r['status'] for r in report)
    print({status: counts[status] for status in STATUSES})
    print({'redundant': sum(r['redundant'] for r in report)})
    raise SystemExit(1 if any(r['status'] not in ACCEPTABLE and not r['handled'] for r in report) else 0)


if __name__ == '__main__':
    main()
