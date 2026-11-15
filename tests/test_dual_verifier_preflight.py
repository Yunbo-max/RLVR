"""CPU-only tests of the frozen-cohort verifier/solver separation gate."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

CODE = Path(__file__).resolve().parents[1] / 'scripts' / 'preflight_dual_verifier.py'
spec = importlib.util.spec_from_file_location('dual_preflight_test_impl', CODE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def make_cohort(root: Path, *, broken: str | None = None) -> Path:
    root.mkdir()
    def tests(prefix: str, n: int):
        return [{'id': f'{prefix}_{k}', 'input': f'{prefix} input {k}', 'expected': str(k)}
                for k in range(n)]
    train = []
    cal = []
    audit = []
    for idx in (1, 2, 3):
        sid = f's{idx}';pid=f'problem-{idx}'
        pub=tests(f'public-{idx}', 8)
        c=tests(f'cal-{idx}', 2)
        a=tests(f'audit-{idx}', 2)
        if broken=='overlap' and idx==1:
            c[0]['input']=pub[0]['input']
        train.append({'source_id':sid,'problem_id':pid,'task':'test','buggy_code':'print(1)',
                      'public_tests':pub})
        cal.append({'source_id':sid,'problem_id':pid,'calibration_tests':c})
        audit.append({'source_id':sid,'problem_id':pid,'audit_tests':a})
    meta=[{'source_id':'meta-1','problem_id':'meta-pid',
           'evaluation_tests':tests('meta',2)}]
    eval_rows=[{'source_id':'eval-1','problem_id':'eval-pid','task':'test',
                'buggy_code':'print(1)','evaluation_tests':tests('eval',2)}]
    if broken=='eval_leak':eval_rows[0]['problem_id']='problem-1'
    payload=dict(zip(module.COHORT_FILES,[train,cal,audit,meta,eval_rows]))
    for name, records in payload.items():
        (root / name).write_text(''.join(json.dumps(record)+'\n' for record in records))
    hashes={name:module.sha256_file(root/name) for name in module.COHORT_FILES}
    manifest={'schema':'eesd-rich64-frozen-v1','train_bug_instances':3,
              'eval_distinct_problem_ids':1,'meta_distinct_problem_ids':1,
              'min_public_feedback_tests':8,'calibration_tests':2,
              'reserved_audit_tests':2,'file_sha256':hashes}
    (root/'manifest.json').write_text(json.dumps(manifest))
    return root


def check(root: Path, **kw):
    args=dict(train_limit=2,eval_limit=1,verifier_train_tests=2,
              verifier_gate_tests=2,solver_feedback_tests=2,min_per_class=2)
    args.update(kw)
    return module.inspect_cohort(root, **args)


def test_valid_cohort_requires_no_gpu_or_bwrap(tmp_path):
    p=make_cohort(tmp_path/'cohort')
    report=check(p)
    assert report['selected_train_problems']==2
    assert report['train_distinct_problems']==3
    assert report['role_test_counts']['verifier_reserved_audit']==2
    assert 'sandbox_smoke' not in report  # pure cohort inspection cannot execute code


def test_disjoint_input_enforced(tmp_path):
    p=make_cohort(tmp_path/'cohort',broken='overlap')
    with pytest.raises(ValueError,match='contamination'):
        check(p)


def test_final_evaluation_disjoint(tmp_path):
    p=make_cohort(tmp_path/'cohort',broken='eval_leak')
    with pytest.raises(ValueError,match='overlap'):
        check(p)


def test_cohort_digest_detects_mutation(tmp_path):
    p=make_cohort(tmp_path/'cohort')
    f=p/'train_calibration.jsonl'
    f.write_text(f.read_text()+'\n')
    with pytest.raises(ValueError,match='digest mismatch'):
        check(p)


def test_gate_requires_enough_cases(tmp_path):
    p=make_cohort(tmp_path/'cohort')
    with pytest.raises(ValueError,match='gate cannot'):
        check(p,min_per_class=3)


def test_bad_scheme_rejected(tmp_path):
    p=make_cohort(tmp_path/'cohort')
    m=p/'manifest.json'
    manifest=json.loads(m.read_text());manifest['schema']='something-else';m.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='schema'):
        check(p)


def test_cli_readonly_and_does_not_overwrite(tmp_path,capsys):
    p=make_cohort(tmp_path/'cohort')
    output=tmp_path/'report.json'
    args=['--data-dir',str(p),'--train-limit','2','--eval-limit','1',
          '--verifier-train-tests','2','--verifier-gate-tests','2',
          '--solver-feedback-tests','2','--min-per-class','2','--output',str(output)]
    module.main(args)
    report=json.loads(output.read_text())
    assert report['sandbox_smoke']=='not_requested'
    assert report['status']=='cohort_integrity_passed_runtime_unverified'
    with pytest.raises(FileExistsError):
        module.main(args)
