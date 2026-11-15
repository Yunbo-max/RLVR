#!/usr/bin/env python3
"""CPU-only locked-cohort and optional real-sandbox preflight for Dual OPSD.

This is an acceptance *gate*, not a benchmark experiment or scorer-equivalence
certificate. Never reads fixed_code or sends calibration/audit labels to a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

COHORT_FILES = (
    'train_public_master64.jsonl',
    'train_calibration.jsonl',
    'train_audit_do_not_train.jsonl',
    'meta_do_not_train.jsonl',
    'eval_private.jsonl',
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jsonl(path: Path, required: set[str]) -> list[dict[str, Any]]:
    output = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f'{path.name}:{line_number}: blank record')
            item = json.loads(line)
            if not isinstance(item, dict) or not required.issubset(item):
                raise ValueError(f'{path.name}:{line_number}: missing required fields')
            output.append(item)
    if not output:
        raise ValueError(f'{path.name}: no records')
    return output


def _inputs(tests: list[dict], label: str) -> set[str]:
    if not isinstance(tests, list) or not tests:
        raise ValueError(f'{label}: empty or malformed test bank')
    ids: list[str] = []
    inputs: list[str] = []
    for test in tests:
        if not isinstance(test, dict) or not {'id', 'input', 'expected'}.issubset(test):
            raise ValueError(f'{label}: test lacks ID, input or expected output')
        if not isinstance(test['input'], str) or not isinstance(test['expected'], str):
            raise ValueError(f'{label}: non-text input/output')
        ids.append(str(test['id']))
        inputs.append(test['input'])
    if len(set(ids)) != len(ids) or len(set(inputs)) != len(inputs):
        raise ValueError(f'{label}: repeated test ID or input')
    return set(inputs)


def _indexed(records: list[dict], label: str) -> dict[str, dict]:
    idx = {}
    for row in records:
        key = str(row['source_id'])
        if key in idx:
            raise ValueError(f'{label}: duplicate source ID {key}')
        idx[key] = row
    return idx


def inspect_cohort(data_dir: Path, *, train_limit: int, eval_limit: int,
                   verifier_train_tests: int, verifier_gate_tests: int,
                   solver_feedback_tests: int, min_per_class: int) -> dict:
    """Validate training/gate/audit role boundaries without touching the GPU.

    Requires the exact frozen Rich64 manifest used by the existing experiment.
    Does not read any private final-evaluation answers into training prompts.
    """
    if min(train_limit, eval_limit, verifier_train_tests, verifier_gate_tests,
           solver_feedback_tests, min_per_class) < 1:
        raise ValueError('all limits and test partitions must be positive')
    if verifier_gate_tests < min_per_class:
        raise ValueError('gate cannot have required positive/negative case count')
    manifest_path = data_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'eesd-rich64-frozen-v1':
        raise ValueError('unexpected RunBugRun frozen manifest schema')
    locked = manifest.get('file_sha256')
    if not isinstance(locked, dict) or set(locked) != set(COHORT_FILES):
        raise ValueError('manifest must seal exactly the five known cohort files')
    for filename in COHORT_FILES:
        if sha256_file(data_dir / filename) != locked[filename]:
            raise ValueError(f'locked cohort digest mismatch: {filename}')

    train = jsonl(data_dir / COHORT_FILES[0],
                  {'source_id', 'problem_id', 'task', 'buggy_code', 'public_tests'})
    calibration = _indexed(jsonl(data_dir / COHORT_FILES[1],
                  {'source_id', 'problem_id', 'calibration_tests'}), 'calibration')
    audit = _indexed(jsonl(data_dir / COHORT_FILES[2],
                  {'source_id', 'problem_id', 'audit_tests'}), 'audit')
    meta = jsonl(data_dir / COHORT_FILES[3], {'source_id', 'problem_id', 'evaluation_tests'})
    final = jsonl(data_dir / COHORT_FILES[4],
                  {'source_id', 'problem_id', 'task', 'buggy_code', 'evaluation_tests'})
    sources = _indexed(train, 'train')
    if set(sources) != set(calibration) or set(sources) != set(audit):
        raise ValueError('training/calibration/audit source ID sets differ')
    if len(train) != int(manifest['train_bug_instances']):
        raise ValueError('train row count does not match locked manifest')
    if len(final) != int(manifest['eval_distinct_problem_ids']):
        raise ValueError('final evaluation row count mismatch')
    if len({str(r['problem_id']) for r in final}) != len(final):
        raise ValueError('final evaluation contains repeated problem IDs')

    train_pids = {str(r['problem_id']) for r in train}
    meta_pids = {str(r['problem_id']) for r in meta}
    final_pids = {str(r['problem_id']) for r in final}
    if train_pids & meta_pids or train_pids & final_pids or meta_pids & final_pids:
        raise ValueError('train/meta/final problem ID overlap')
    if len(meta_pids) != len(meta) or len(meta_pids) != int(manifest['meta_distinct_problem_ids']):
        raise ValueError('meta task identity or row count mismatch')
    if train_limit > len(train_pids) or eval_limit > len(final_pids):
        raise ValueError('requested distinct train/eval problems exceed locked bank')
    chosen = []
    seen = set()
    for item in train:
        pid = str(item['problem_id'])
        if pid not in seen:
            chosen.append(item)
            seen.add(pid)
        if len(chosen) == train_limit:
            break

    partitions = verifier_train_tests + verifier_gate_tests + solver_feedback_tests
    for row in train:
        sid = str(row['source_id'])
        if str(calibration[sid]['problem_id']) != str(row['problem_id']) or \
           str(audit[sid]['problem_id']) != str(row['problem_id']):
            raise ValueError('calibration/audit task identity mismatch')
        public = row['public_tests']
        cal = calibration[sid]['calibration_tests']
        holdout = audit[sid]['audit_tests']
        if len(public) != int(manifest['min_public_feedback_tests']) or \
           len(cal) != int(manifest['calibration_tests']) or \
           len(holdout) != int(manifest['reserved_audit_tests']):
            raise ValueError('per-source frozen test bank lengths mismatch')
        a, b, c = (_inputs(public, f'{sid}:public'),
                   _inputs(cal, f'{sid}:calibration'),
                   _inputs(holdout, f'{sid}:audit'))
        if a & b or a & c or b & c:
            raise ValueError(f'{sid}: feedback/calibration/reserved audit input contamination')
        if partitions > len(public):
            raise ValueError('requested verifier/solver roles exceed public test bank')

    for idx, row in enumerate(meta):
        _inputs(row['evaluation_tests'], f'meta:{idx}')
    for idx, row in enumerate(final):
        _inputs(row['evaluation_tests'], f'final:{idx}')
    return {
        'schema': 'dual-verifier-preflight-v1',
        'status': 'cohort_integrity_passed_runtime_unverified',
        'manifest_sha256': sha256_file(manifest_path),
        'train_bug_instances': len(train),
        'train_distinct_problems': len(train_pids),
        'selected_train_problems': len(chosen),
        'selected_eval_problems': eval_limit,
        'meta_reserved_problems': len(meta_pids),
        'test_only_eval_problems': len(final_pids),
        'selected_train_source_ids_sha256': hashlib.sha256(
            json.dumps([str(r['source_id']) for r in chosen], separators=(',', ':')).encode()
        ).hexdigest(),
        'role_test_counts': {
            'verifier_training': verifier_train_tests,
            'verifier_admission_gate': verifier_gate_tests,
            'solver_feedback': solver_feedback_tests,
            'verifier_reserved_audit': manifest['reserved_audit_tests'],
            'independent_behavior_calibration': manifest['calibration_tests'],
        },
        'invariant': 'train/gate/solver feedback drawn from public bank; independent audit never used for selecting/updating',
        'limitation': 'No official RunBugRun scorer-equivalence or GPU model certification',
    }


def sandbox_smoke() -> dict:
    """Use the actual mandatory-bwrap codepath on a harmless known checker."""
    from eesd.strict_execution import run_test
    from eesd.dual_verifier import VerdictCase, execute_verifier
    result = run_test('print(47)', {'input': '', 'expected': '47'})
    if result.status != 'PASS':
        raise RuntimeError('strict bubblewrap program execution did not pass')
    source = (
        'def verify(input_text, candidate_output):\n'
        '    return int(candidate_output.strip()) == 2 * int(input_text.strip())\n'
    )
    examples = [
        VerdictCase('positive', '4', '8', True, 'preflight'),
        VerdictCase('negative', '4', '9', False, 'preflight'),
    ]
    verdicts = execute_verifier(source, examples)
    if verdicts != [True, False]:
        raise RuntimeError(f'bubblewrap verifier returned unexpected verdicts: {verdicts!r}')
    return {'status': 'strict_bwrap_and_synthetic_verifier_passed', 'cases': 2}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--init-adapter', type=Path,
                   help='Optional local adapter directory check, does not load model weights')
    p.add_argument('--train-limit', type=int, default=4)
    p.add_argument('--eval-limit', type=int, default=4)
    p.add_argument('--verifier-train-tests', type=int, default=8)
    p.add_argument('--verifier-gate-tests', type=int, default=8)
    p.add_argument('--solver-feedback-tests', type=int, default=8)
    p.add_argument('--min-per-class', type=int, default=4)
    p.add_argument('--sandbox-smoke', action='store_true',
                   help='Opt-in actual bwrap subprocess test; no model or dataset code is executed')
    p.add_argument('--output', type=Path, help='Write a new JSON report; never overwrite')
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = inspect_cohort(
        args.data_dir, train_limit=args.train_limit, eval_limit=args.eval_limit,
        verifier_train_tests=args.verifier_train_tests,
        verifier_gate_tests=args.verifier_gate_tests,
        solver_feedback_tests=args.solver_feedback_tests,
        min_per_class=args.min_per_class,
    )
    if args.init_adapter is not None:
        if not (args.init_adapter / 'adapter_config.json').is_file():
            raise FileNotFoundError('initial LoRA adapter_config.json not found')
        report['initial_adapter_config_present'] = True
    if args.sandbox_smoke:
        report['sandbox_smoke'] = sandbox_smoke()
    else:
        report['sandbox_smoke'] = 'not_requested'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write('\n')
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
