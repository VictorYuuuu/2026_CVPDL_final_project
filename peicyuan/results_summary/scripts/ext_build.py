"""Frozen EXT bundle; CPU only. PYTHONPATH must point at the read-only peicyuan package."""
import argparse, ast, csv, hashlib, importlib.util, json, re, sys, types
from collections import Counter
from pathlib import Path, PurePosixPath
import numpy as np
sys.dont_write_bytecode = True


def cpu():
    """Compile exact source definitions, excluding unrelated inference imports. No stubs."""
    spec = importlib.util.find_spec('rd_hallucination')
    if spec is None: raise ImportError('Add peicyuan to PYTHONPATH')
    root = Path(next(iter(spec.submodule_search_locations)))
    def take(file, names, env):
        tree = ast.parse((root/file).read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names)
                 or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(root/file), 'exec'), env)
    e = dict(np=np, json=json, hashlib=hashlib, Path=Path, PurePosixPath=PurePosixPath, csv=csv, ast=ast, re=re)
    take('common.py', {'canonical', 'read_csv', 'write_json'}, e)
    take('m3_common.py', {'sha256', 'read_json'}, e)
    take('h_extract.py', {'IMAGE_ARTIFACTS', 'TASKS'}, e); e['ART'] = e['IMAGE_ARTIFACTS']
    take('ex_region.py', {'REGIONS', 'ABSTAIN', 'WRITER_SYSTEM', 'digest', 'seal', 'checked', 'gt_regions',
                         'select_regions', 'first_line', 'load_bundle'}, e)
    # first_line's local verify import would pull in inference; supply the identical
    # function body with only that import removed, using official literal definitions.
    prompt_file = root.parent.parent/'TriDF/3_Benchmark/mapping_prompt.py'
    tree = ast.parse(prompt_file.read_text(encoding='utf-8'))
    prompt = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'mapping_prompt' for t in n.targets))
    definitions = {a: json.loads(v)[0] for a, v in re.findall(
        r'^\* \*\*(.*?)\*\*\s*\n\s*\* \*\*Definition\*\*: (\[.*\])', prompt, re.M)}
    if not set(e['ART']) <= definitions.keys(): raise ValueError('Missing official definitions')
    e['DEFINITIONS'] = definitions
    tree = ast.parse((root/'ex_region.py').read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'first_line')
    fn.body = [n for n in fn.body if not isinstance(n, ast.ImportFrom)]
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(root/'ex_region.py'), 'exec'), e)
    take('ex_write.py', {'record_key', 'load_records', 'parse_line', 'parse_map', 'normalized_regions'}, e)
    take('ex_analyze.py', {'metrics', 'bootstrap_weights', 'interval', 'complete'}, e)
    take('ex_w4.py', {'CONDITIONS', 'PROFILE', 'w4_prompt', 'load_w4_bundle', 'pooled', 'pair_stat', 'keep_rates'}, e)
    e['source_root'] = root
    return types.SimpleNamespace(**e)


def splits(path, split, C):
    rows = C.read_csv(path)[1]; result = {}
    for r in rows:
        sid = C.canonical(r['sample_path'])
        if split not in r['split'].split('+'): raise ValueError('Split mismatch')
        if r['task'] not in C.TASKS: continue
        if r['label'] not in ('fake', 'real') or not r['group_id']: raise ValueError('Invalid label/group')
        if sid in result: raise ValueError('Duplicate split image')
        result[sid] = dict(r, sample_path=sid)
    return result


def gt_rows(paths, wanted, C):
    result = {}
    for p in paths:
        for r in C.read_csv(p)[1]:
            sid = C.canonical(r['sample_path'])
            if sid not in wanted: continue
            if sid in result: raise ValueError('Duplicate GT image')
            result[sid] = r
    if set(wanted) - result.keys(): raise ValueError('Missing fake GT row')
    return result


def fit_prior(train, gt, C):
    targets, arts, tasks = [], [], []
    for sid, r in sorted(train.items()):
        if r['label'] != 'fake': continue
        if sid not in gt: raise ValueError('Missing train fake GT row')
        for a in C.ART:
            st, reg = C.gt_regions(gt[sid][a])
            if st == 'scorable':
                targets.append([x in reg for x in C.REGIONS]); arts.append(a); tasks.append(r['task'])
    if not targets: raise ValueError('No scorable train pairs')
    Y = np.asarray(targets, float); aa, tt = np.array(arts), np.array(tasks); out = {}
    for a in C.ART:
        mask = aa == a; pa = (Y[mask].sum(0)+2*Y.mean(0))/(mask.sum()+2)
        for t in C.TASKS:
            cell = mask & (tt == t)
            out[a, t] = (Y[cell].sum(0)+5*pa)/(cell.sum()+5)
    return out, len(Y)


def build(npz, final_json, splits_dir, gt_dir, out, expect=1709):
    C = cpu(); npz, final_json, splits_dir, gt_dir, out = map(Path, (npz, final_json, splits_dir, gt_dir, out))
    if out.exists(): raise FileExistsError(out)
    train = splits(splits_dir/'train.csv', 'train', C); test = splits(splits_dir/'test_id.csv', 'test_id', C)
    if {r['group_id'] for r in train.values()} & {r['group_id'] for r in test.values()}:
        raise ValueError('Train/test group overlap')
    final = C.read_json(final_json); order = final['A']['artifacts']
    if len(order) != len(C.ART) or set(order) != set(C.ART): raise ValueError('Artifact set mismatch')
    rows = []
    with np.load(npz, allow_pickle=False) as z:
        # Deliberately never access task: identity, task and eval eligibility come from split v1.
        paths = [C.canonical(x) for x in z['rel'].astype(str)]
        labels, verdict, listed = z['y'], z['S_MQT'], z['C_ICB']
        if len(set(paths)) != len(paths): raise ValueError('Duplicate NPZ image')
        if labels.shape != (len(paths),) or verdict.shape != (len(paths),) or listed.shape != (len(paths), len(order)):
            raise ValueError('NPZ shape mismatch')
        if not np.isfinite(verdict).all() or not np.isfinite(listed).all(): raise ValueError('Nonfinite scores')
        eligible = {s for s, r in test.items() if r['label'] == 'fake' or r['eval_real'] == '1'}
        if set(paths) != eligible: raise ValueError('NPZ/test eval set mismatch')
        for i, sid in enumerate(paths):
            r = test[sid]; label = str(labels[i])
            label = {'0': 'real', '1': 'fake'}.get(label, label)
            if label != r['label']: raise ValueError('NPZ/split label mismatch')
            if verdict[i] <= 0: continue
            for a in C.ART:
                if listed[i, order.index(a)] > 0:
                    rows.append(dict(item_id=C.digest([sid, a]), sample_path=sid, artifact=a, label=label,
                                     task=r['task'], group_id=r['group_id'], split='test_id', examples=False))
    if len(rows) != expect or not rows: raise ValueError('Item count mismatch')
    files = sorted(gt_dir.glob('img_*.csv'))
    prior, _ = fit_prior(train, gt_rows(files, {s for s, r in train.items() if r['label'] == 'fake'}, C), C)
    rows.sort(key=lambda r: (r['sample_path'], C.ART.index(r['artifact'])))
    for r in rows:
        p = prior[r['artifact'], r['task']]; r.update(prior=C.select_regions(p), prior_probabilities=p.tolist())
    prompts = C.seal(dict(schema='EX-prompts-r4', writer_system=C.WRITER_SYSTEM,
        prompts={r['item_id']: {c: C.w4_prompt(r['artifact'], r['prior']) for c in C.CONDITIONS} for r in rows}))
    # Selection, hints, and prompt bytes are fixed before test GT is attached.
    gt = gt_rows(files, {r['sample_path'] for r in rows if r['label'] == 'fake'}, C)
    for r in rows:
        st, reg = C.gt_regions(gt[r['sample_path']][r['artifact']]) if r['label'] == 'fake' else ('real_image', [])
        r.update(gt_status=st, gt_regions=reg)
    hashes = {str(p.resolve()): C.sha256(p) for p in [npz, final_json, splits_dir/'train.csv', splits_dir/'test_id.csv', *files, Path(__file__)]}
    code = {p.name: C.sha256(p) for p in [*(C.source_root/n for n in
        ('ex_w4.py', 'ex_write.py', 'ex_region.py', 'ex_analyze.py', 'common.py', 'm3_common.py', 'h_extract.py')),
        C.source_root.parent.parent/'TriDF/3_Benchmark/mapping_prompt.py']}
    counts = dict(N=len(rows), by_label=dict(Counter(r['label'] for r in rows)), by_artifact=dict(Counter(r['artifact'] for r in rows)))
    dest = out/'test_id'; dest.mkdir(parents=True)
    C.write_json(dest/'prompts.json', prompts)
    C.write_json(dest/'items.json', C.seal(dict(schema='EX-items-r4', split='test_id', examples=False,
        items=rows, counts=counts, profile=C.PROFILE, prompts_file_sha256=C.sha256(dest/'prompts.json'),
        code_sha256=C.sha256(__file__), input_sha256=hashes, package_code_sha256=code)))
    C.load_w4_bundle(dest/'items.json')
    report = dict(**counts, input_sha256=hashes, package_code_sha256=code,
                  hint_sizes=dict(Counter(str(len(r['prior'])) for r in rows)),
                  generation='Pass --conditions W4 explicitly to both ex_w4 write and map; no smoke on test.')
    C.write_json(out/'build_report.json', report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('npz', 'final_json', 'splits_dir', 'gt_dir', 'out'): p.add_argument(name)
    p.add_argument('--expect', type=int, default=1709)
    a = p.parse_args(); build(**vars(a))
