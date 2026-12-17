"""EX r1 CPU region heads, shrunk prior, frozen items and prompts.

Head/prior ported from analysis/region_probe.py: own art24 + artifact/task
one-hot, StandardScaler, twelve C=.1 logistic regressions, artifact shrinkage
2 then task shrinkage 5. No probe scores are reused.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import canonical, read_csv, write_json
from .h_extract import IMAGE_ARTIFACTS as ART, TASKS, load_features
from .m3_common import read_json, sha256

REGIONS = ['Back', 'Background', 'Cervical Region', 'Ear', 'Eyes Region',
           'Lower Limb', 'Midface', 'Nasal/Oral Region', 'Object', 'Trunk/Torso',
           'Upper Head', 'Upper Limb']
GLOSSES = ['back of the body', 'scene behind the subject', 'neck', 'ears',
           'eyes and their surrounding area', 'legs and feet', 'cheeks and central face',
           'nose and mouth', 'non-body objects', 'chest, abdomen and torso',
           'top of head, forehead and hair', 'arms and hands']
CONDITIONS = ('W1', 'W2', 'W3', 'W1-gray')
MAPPER_SYSTEM = 'You extract information from text. Reply with JSON only.'
WRITER_SYSTEM = ''
ABSTAIN = 'If you cannot see the artifact, leave the brackets empty.'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def seal(value):
    return dict(value, sha256=digest(value))


def checked(path):
    value = read_json(path)
    unsigned = {k: v for k, v in value.items() if k != 'sha256'}
    if value.get('sha256') != digest(unsigned):
        raise ValueError(f'Frozen manifest changed: {path}')
    return value


def first_line(artifact):
    from .verify import DEFINITIONS
    return (f'This image has been identified as manipulated. A classifier reports the artifact '
            f'"{artifact}": {DEFINITIONS[artifact]}.\n')


def writer_prompt(artifact, condition, head, prior):
    if condition not in CONDITIONS:
        raise ValueError('Unknown writer condition')
    hint = head if condition == 'W2' else prior if condition == 'W3' else None
    return (first_line(artifact)
            + (f'It may affect: {", ".join(hint)}.\n' if hint is not None else '')
            + 'In 2-3 sentences, describe where this artifact is visible and what looks wrong. '
            'Describe only what you can see; if you cannot see it, say so.\n'
            'After the description, write exactly one final line: Regions: [names chosen from: '
            + ', '.join(REGIONS) + ']. ' + ABSTAIN)


def mapper_prompt(prose, artifact):
    return (f'Text: {prose}\nList only the regions that the text asserts show the artifact '
            f'"{artifact}". Exclude regions that are negated, uncertain, or mentioned only as context.\n'
            'Map wording to these names: '
            + '; '.join(f'{r}: {g}' for r, g in zip(REGIONS, GLOSSES))
            + '. Answer {"regions": [...]}; use [] if none.')


def gt_index(root):
    result = {}
    for path in sorted(Path(root).glob('img_*.csv')):
        for row in read_csv(path)[1]:
            sid = canonical(row['sample_path'])
            if sid in result:
                raise ValueError('Duplicate GT sample path')
            result[sid] = row
    if not result:
        raise ValueError('No image GT CSV rows')
    return result


def gt_regions(value):
    """Official false/empty values are absent; other non-list text is unlocalized."""
    value = (value or '').strip()
    if not value or value.lower() in ('false', '0', 'none', 'null') or value == '[]':
        return 'absent', []
    if value.startswith('['):
        labels = ast.literal_eval(value)
        if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
            raise ValueError('Invalid GT region list')
        if set(labels) - set(REGIONS):
            raise ValueError(f'Unknown GT regions: {labels}')
        return ('scorable' if labels else 'absent'), [r for r in REGIONS if r in labels]
    return 'no_region', []


def feature_matrix(z, pairs):
    if not pairs:
        raise ValueError('Empty region items')
    ii, kk = np.array(pairs, int).T
    oh = np.hstack([np.eye(len(ART))[kk],
                    np.array([[t == u for u in TASKS] for t in z['task'][ii]], float)])
    return np.hstack([z['art_last'][ii, kk].astype(np.float32), oh])


def select_regions(probabilities):
    p = np.asarray(probabilities)
    chosen = np.flatnonzero(p > .5).tolist() or [int(p.argmax())]
    return [REGIONS[j] for j in chosen]


def fit_arrays(z, gt):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    pairs, targets = [], []
    for i, sid in enumerate(z['ids']):
        if z['label'][i] != 1:
            continue
        if sid not in gt:
            raise ValueError(f'Missing FIT GT row: {sid}')
        for k, artifact in enumerate(ART):
            if artifact not in gt[sid]:
                raise ValueError(f'Missing GT artifact column: {artifact}')
            status, regions = gt_regions(gt[sid][artifact])
            if status == 'scorable':
                pairs.append((i, k))
                targets.append([r in regions for r in REGIONS])
    X, Y = feature_matrix(z, pairs), np.array(targets, int)
    if any(len(np.unique(Y[:, j])) != 2 for j in range(len(REGIONS))):
        raise ValueError('Infeasible: a FIT region lacks both classes; no head fallback allowed')
    scaler = StandardScaler().fit(X)
    heads = [LogisticRegression(C=.1, max_iter=5000).fit(scaler.transform(X), Y[:, j])
             for j in range(len(REGIONS))]
    if any(int(h.n_iter_.max()) >= 5000 for h in heads):
        raise ValueError('Region head did not converge')
    kk = np.array([k for _, k in pairs])
    tt = np.array([z['task'][i] for i, _ in pairs])
    prior = {}
    for k, artifact in enumerate(ART):
        a = kk == k
        pa = (Y[a].sum(0) + Y.mean(0)*2)/(a.sum()+2)
        prior[artifact] = {}
        for task in TASKS:
            cell = a & (tt == task)
            prior[artifact][task] = ((Y[cell].sum(0)+5*pa)/(cell.sum()+5)).tolist()
    return dict(schema='EX-region-r1', regions=REGIONS, artifacts=ART, tasks=TASKS,
                C=.1, max_iter=5000, m=5, artifact_m=2, threshold='p > .5; argmax if none',
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                coef=[h.coef_[0].tolist() for h in heads],
                intercept=[float(h.intercept_[0]) for h in heads], prior=prior,
                fit_items=len(pairs), fit_groups=sorted(set(str(z['group'][i]) for i, _ in pairs)))


def predict(model, z, pairs):
    X = (feature_matrix(z, pairs)-np.array(model['mean']))/np.array(model['scale'])
    logits = X @ np.array(model['coef']).T + np.array(model['intercept'])
    head = 1/(1+np.exp(-np.clip(logits, -700, 700)))
    prior = np.array([model['prior'][ART[k]][str(z['task'][i])] for i, k in pairs])
    return head, prior


def fit(h, gt_root, output):
    h, output = Path(h), Path(output)
    if output.exists():
        raise FileExistsError('EX output must not pre-exist')
    membership = h/'membership_full/membership.json'
    z, _, _ = load_features(h/'features_FIT', membership, 'FIT')
    model = fit_arrays(z, gt_index(gt_root))
    model.update(membership_sha256=sha256(membership),
                 features_inventory_sha256=sha256(h/'features_FIT/inventory.json'),
                 gt_sha256={p.name: sha256(p) for p in sorted(Path(gt_root).glob('img_*.csv'))},
                 code_sha256=sha256(__file__))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'region.json', seal(model))


def a5_rows(path, population):
    rows = [r for r in read_json(path) if r['arm'] == 'A5']
    by_path = {}
    for row in rows:
        sid = canonical(row['sample_path'])
        if sid in by_path:
            raise ValueError('Duplicate A5 image')
        if not isinstance(row['output_list'], list) or len(set(row['output_list'])) != len(row['output_list']):
            raise ValueError('Invalid A5 output_list')
        by_path[sid] = row
    # Exports can include video records; require complete coverage of H images.
    if set(population) - set(by_path):
        raise ValueError('A5 export missing population images')
    return by_path


def choose_examples(candidates, n=12, seed=0):
    """Round-robin task strata, randomized within task. Input contains no GT."""
    if n != 12 or len(candidates) < n:
        raise ValueError('Exactly 12 val examples required; insufficient eligible fakes')
    rng = np.random.default_rng(seed)
    cells = defaultdict(list)
    for row in sorted(candidates, key=lambda r: r['sample_path']):
        cells[row['task']].append(row)
    for task in sorted(cells):
        rng.shuffle(cells[task])
    selected = []
    while len(selected) < n:
        for task in sorted(cells):
            if cells[task] and len(selected) < n:
                selected.append(cells[task].pop())
    return selected


def items(h, gt_root, bi, output, split='DEV', examples=None, seed=0):
    h, output = Path(h), Path(output)
    model = checked(output/'region.json')
    membership = h/'membership_full/membership.json'
    if sha256(membership) != model['membership_sha256']:
        raise ValueError('Frozen membership changed')
    m = read_json(membership)
    population = {r['sample_path']: r for r in m['sets'][split]}
    if len(population) != len(m['sets'][split]):
        raise ValueError('Duplicate population image')
    a5 = a5_rows(bi, population)
    candidates = [r for sid, r in population.items() if r['label'] == 'fake'
                  and a5[sid]['verdict'] == 'Likely Manipulated']
    selection = None
    if split == 'val':
        # Selection precedes opening any GT and does not depend on feature success.
        candidates = choose_examples(candidates, examples, seed)
        selection = dict(seed=seed, method='task round-robin, shuffled within task; GT not read',
                         paths=[r['sample_path'] for r in candidates])
    elif examples is not None:
        raise ValueError('--examples is only valid for val')
    z, _, _ = load_features(h/f'features_{split}', membership, split)
    index = {str(s): i for i, s in enumerate(z['ids'])}
    if set(model['fit_groups']) & {r['group_id'] for r in candidates}:
        raise ValueError('FIT/evaluation group overlap')
    gt = gt_index(gt_root)  # val GT may annotate already selected examples only
    counts = Counter(a5_called_fake_images=len(candidates), listed_scorable=0,
                     listed_absent=0, listed_no_region=0, listed_nonquality=0)
    rows, pairs = [], []
    for r in candidates:
        sid = r['sample_path']
        if sid not in index:
            raise ValueError(f'Infeasible: selected image lacks features: {sid}')
        if split == 'DEV' and sid not in gt:
            raise ValueError(f'Missing DEV GT row: {sid}')
        for artifact in a5[sid]['output_list']:
            if artifact not in ART:
                counts['listed_nonquality'] += 1
                continue
            if sid in gt and artifact not in gt[sid]:
                raise ValueError(f'Missing GT column: {artifact}')
            status, regions = gt_regions(gt.get(sid, {}).get(artifact))
            counts['listed_'+status] += 1
            if split == 'DEV' and status != 'scorable':
                continue
            row = dict(item_id=digest([sid, artifact]), sample_path=sid, artifact=artifact,
                       task=r['task'], group_id=r['group_id'], gt_regions=regions,
                       gt_status=status, split=split, examples=split == 'val')
            rows.append(row)
            pairs.append((index[sid], ART.index(artifact)))
    if not rows:
        raise ValueError('Empty EX item population')
    head, prior = predict(model, z, pairs)
    for row, hp, pp in zip(rows, head, prior):
        row.update(head=select_regions(hp), prior=select_regions(pp),
                   head_probabilities=hp.tolist(), prior_probabilities=pp.tolist())
    rows.sort(key=lambda r: (r['sample_path'], ART.index(r['artifact'])))
    prompts = dict(schema='EX-prompts-r1', writer_system=WRITER_SYSTEM,
                   mapper_system=MAPPER_SYSTEM, mapper_template=mapper_prompt('<prose>', '{artifact}'),
                   prompts={r['item_id']: {c: writer_prompt(r['artifact'], c, r['head'], r['prior'])
                                          for c in CONDITIONS} for r in rows})
    dest = output/split
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir()
    write_json(dest/'prompts.json', seal(prompts))
    manifest = dict(schema='EX-items-r1', split=split, examples=split == 'val', items=rows,
                    counts=dict(counts), selected_examples=selection,
                    region_file_sha256=sha256(output/'region.json'), region_path='../region.json',
                    prompts_file_sha256=sha256(dest/'prompts.json'),
                    bi_file_sha256=sha256(bi), membership_sha256=sha256(membership),
                    gt_sha256={p.name: sha256(p) for p in sorted(Path(gt_root).glob('img_*.csv'))},
                    feature_inventory_sha256=sha256(h/f'features_{split}/inventory.json'),
                    code_sha256=sha256(__file__))
    write_json(dest/'items.json', seal(manifest))
    return manifest


def load_bundle(path):
    path = Path(path)
    m = checked(path)
    prompts = checked(path.parent/'prompts.json')
    if (sha256(path.parent/m['region_path']) != m['region_file_sha256'] or
            sha256(path.parent/'prompts.json') != m['prompts_file_sha256']):
        raise ValueError('Frozen region/prompts file changed')
    checked(path.parent/m['region_path'])
    return m, prompts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fit')
    i = sub.add_parser('items')
    for cmd in (f, i):
        for name in ('h', 'gt', 'output'):
            cmd.add_argument('--'+name, required=True)
    i.add_argument('--bi', required=True, help='BI per_image.json, final A5 output_list')
    i.add_argument('--split', choices=('DEV', 'val'), required=True)
    i.add_argument('--examples', type=int)
    i.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.command == 'fit':
        fit(a.h, a.gt, a.output)
    else:
        items(a.h, a.gt, a.bi, a.output, a.split, a.examples, a.seed)


if __name__ == '__main__':
    main()
