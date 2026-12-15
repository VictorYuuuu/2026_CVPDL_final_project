"""CPU FIT-only heads and claim-conditioned cross-fit priors for frozen H r2.

Port attribution: 吳朋員, rd_pengyuan/image_eval.py, lr/concept_head,
commit e9825f8c09713d856485dd6486abe9117321e2fe. Preserved pooled
16-artifact StandardScaler + LogisticRegression(C=.1, max_iter=5000), and
real-image all-zero targets. Changed closures to serializable fitted pipelines;
all learned operations use FIT only (r1/r2); V and both detection diagnostics
are added as specified. No MQT. sklearn imports are CPU-only and lazy.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import pickle

import numpy as np

from .common import write_json
from .h_extract import (IMAGE_ARTIFACTS, TASKS, checked, signed, load_features)
from .m3_common import new_output, sha256
from .p0 import digest

SCHEMA = 'H-heads-r2'
VERBAL_ORDER = ['rung2']+['category:'+a for a in IMAGE_ARTIFACTS]+['task:'+t for t in TASKS]


def lr(x, y):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    if set(np.asarray(y).tolist()) != {0, 1}:
        raise ValueError('Both labels required for each learned head')
    return make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000)).fit(x, y)


def verbal_features(z):
    if any(t not in TASKS for t in z['task']):
        raise ValueError('Unknown FIT task')
    rung = z['art_lp'][..., 0]-z['art_lp'][..., 1]
    n = len(rung)
    return np.concatenate([rung[..., None], np.broadcast_to(np.eye(16), (n, 16, 16)),
        np.broadcast_to((z['task'][:, None] == np.array(TASKS)[None, :])[:, None, :], (n, 16, 5))], axis=-1).reshape(-1, 22)


def fit_heads(z, targets):
    """Caller supplies only the validated FIT feature population."""
    y = np.asarray(targets, dtype=np.int8).copy()
    if y.shape != (len(z['ids']), 16):
        raise ValueError('Expected FIT artifact labels [N,16]')
    y[z['label'] == 0] = 0
    if not np.isin(y, [0, 1]).all() or not np.any(z['label'] == 0) or not np.any(z['label'] == 1):
        raise ValueError('Binary targets and both image labels required')
    if np.any(y.sum(axis=0) < 1):
        raise ValueError('At least one FIT positive per artifact required; stop this part')
    x = z['art_last'].astype(np.float32)
    heads = dict(icb=lr(x.reshape(-1, x.shape[-1]), y.ravel()),
        verbal=lr(verbal_features(z), y.ravel()),
        detection24=lr(z['det_last'][:, 0].astype(np.float32), z['label']),
        detection30=lr(z['det_last'][:, 1].astype(np.float32), z['label']))
    return heads, y


def predict(heads, z):
    if not len(z.get('ids', [])):
        return {}
    n, _, d = z['art_last'].shape
    return dict(H=heads['icb'].decision_function(z['art_last'].astype(np.float32).reshape(-1, d)).reshape(n, 16),
        V=heads['verbal'].decision_function(verbal_features(z)).reshape(n, 16),
        rung2=(z['art_lp'][..., 0]-z['art_lp'][..., 1]).astype(float),
        detection24=heads['detection24'].decision_function(z['det_last'][:, 0].astype(np.float32)),
        detection30=heads['detection30'].decision_function(z['det_last'][:, 1].astype(np.float32)))


def fit(membership, features, gt_root, output):
    out = new_output(output)
    m = checked(membership, 'H-membership-r2')
    z, inventory, config = load_features(features, membership, 'FIT')
    if inventory['failures_N'] or set(z.get('ids', [])) != set(m['ids']['FIT']):
        raise ValueError('FIT extraction incomplete; no silent training subset allowed')
    from . import official
    from inference.cal_score import parse_bool_truth
    # Filter identity BEFORE interpreting annotations: the shared official store
    # materializes every split's labels and is inappropriate before H freeze.
    wanted = {str(sid) for sid, label in zip(z['ids'], z['label']) if label}
    annotations = {}
    for task in sorted(set(z['task'])):
        for suffix in ('', '_com'):
            path = Path(gt_root)/(task+suffix+'.csv')
            if not path.exists():
                continue
            with path.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if not set(IMAGE_ARTIFACTS) <= set(reader.fieldnames or []):
                    raise ValueError('FIT GT missing artifact columns')
                for row in reader:
                    sid = (row.get('sample_path') or '').strip()
                    if sid not in wanted:
                        continue
                    if sid in annotations:
                        raise ValueError('Duplicate FIT GT path')
                    annotations[sid] = [int(parse_bool_truth(row[a])) for a in IMAGE_ARTIFACTS]
    targets, gt_hashes = [], {}
    for i, sid in enumerate(z['ids']):
        if not z['label'][i]:
            targets.append([0]*16)
            continue
        if sid not in annotations:
            raise ValueError(f'FIT GT not matched by canonical path: {sid}')
        targets.append(annotations[sid])
    # Record annotation sources; only FIT row labels enter fitting.
    gt_hashes = {str(p.resolve()): sha256(p) for p in sorted(Path(gt_root).glob('img_*.csv'))}
    heads, y = fit_heads(z, targets)
    import sklearn
    out.mkdir(parents=True)
    with (out/'heads.pkl').open('xb') as f:
        pickle.dump(heads, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out/'fit_targets.npz').open('xb') as f:
        np.savez(f, ids=z['ids'], targets=y, image_label=z['label'])
    fake = z['label'] == 1
    manifest = signed(dict(schema=SCHEMA, membership_sha256=sha256(membership),
        feature_config_sha256=sha256(Path(features)/'config.json'),
        feature_inventory_sha256=sha256(Path(features)/'inventory.json'), revision=config['revision'],
        fit_ids=list(z['ids']), fit_groups=sorted(set(z['group'])), verbal_order=VERBAL_ORDER,
        code_sha256=sha256(__file__), C=.1, max_iter=5000, real_targets='all zero',
        versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        artifacts=IMAGE_ARTIFACTS, tasks=TASKS, gt_sources=gt_hashes,
        prevalence_descriptive={a: float(y[fake, j].mean()) for j, a in enumerate(IMAGE_ARTIFACTS)},
        files={name: sha256(out/name) for name in ('heads.pkl', 'fit_targets.npz')}))
    write_json(out/'artifacts.json', manifest)
    return manifest


def load_heads(root, membership):
    root = Path(root)
    manifest = checked(root/'artifacts.json', SCHEMA)
    m = checked(membership, 'H-membership-r2')
    if (manifest['membership_sha256'] != sha256(membership) or
        set(manifest['fit_ids']) != set(m['ids']['FIT']) or manifest['verbal_order'] != VERBAL_ORDER or
        manifest['artifacts'] != IMAGE_ARTIFACTS or manifest['tasks'] != TASKS):
        raise ValueError('FIT artifact membership/feature order mismatch')
    for name, signature in manifest['files'].items():
        if sha256(root/name) != signature:
            raise ValueError('Fitted artifact changed')
    # Only load our locally produced, signature-checked artifact; never external pickle.
    with (root/'heads.pkl').open('rb') as f:
        heads = pickle.load(f)
    return heads, manifest


def prior_table(claims):
    """R5 training-fold claims only; fallback also excludes held-out labels."""
    rows = [r for r in claims if r['scoring']]
    if not rows:
        raise ValueError('No training-fold R5 claims for global prior')
    cats, cells = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in rows:
        for bucket in (cats[r['artifact']], cells[r['artifact']+'|'+r['task']]):
            bucket[0] += int(r['supported'])
            bucket[1] += 1
    return dict(global_precision=sum(r['supported'] for r in rows)/len(rows),
        categories={k: dict(s=s, n=n, p=(s+1)/(n+2)) for k, (s, n) in sorted(cats.items())},
        cells={k: dict(s=s, n=n) for k, (s, n) in sorted(cells.items())},
        formulas=dict(P_cat='(s+1)/(n+2); unseen -> training-fold global precision',
                      P_cat_task='(s+5*P_cat)/(n+5)', m=5), claims_N=len(rows))


def prior_scores(table, artifact, task):
    cat = table['categories'].get(artifact, {}).get('p', table['global_precision'])
    cell = table['cells'].get(artifact+'|'+task, dict(s=0, n=0))
    return cat, (cell['s']+5*cat)/(cell['n']+5)


def crossfit_priors(images, claims):
    """Fold on every selected DEV image, including zero-claim images."""
    from sklearn.model_selection import StratifiedGroupKFold
    images = sorted(images, key=lambda r: r['sample_path'])
    if len({r['sample_path'] for r in images}) != len(images):
        raise ValueError('Duplicate DEV images')
    folds = {}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for fold, (_, held) in enumerate(cv.split(np.zeros(len(images)), [r['task'] for r in images], [r['group_id'] for r in images])):
        for i in held:
            folds[images[i]['sample_path']] = fold
    by_group = defaultdict(set)
    for r in images:
        by_group[r['group_id']].add(folds[r['sample_path']])
    if any(len(v) != 1 for v in by_group.values()):
        raise ValueError('Prior group fold leakage')
    tables = {str(f): prior_table([r for r in claims if folds[r['sample_path']] != f]) for f in range(5)}
    scores = {}
    for r in claims:
        scores[r['id']] = prior_scores(tables[str(folds[r['sample_path']])], r['artifact'], r['task'])
    return signed(dict(schema='H-priors-r2', folds=folds, tables=tables,
        val_table=prior_table(claims), scores={k: list(v) for k, v in scores.items()},
        fold_parameters=dict(n_splits=5, shuffle=True, random_state=0, strata='task', groups='group_id')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['fit'])
    for k in ('membership', 'features', 'gt-root', 'output'):
        p.add_argument('--'+k, required=True)
    a = p.parse_args()
    fit(a.membership, a.features, a.gt_root, a.output)


if __name__ == '__main__':
    main()
