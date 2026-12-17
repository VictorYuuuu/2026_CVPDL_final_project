"""Declared before running. Does the writer claim a defect that GT says is absent? claim = nonempty Regions line.
Primary: W4 claim rate on GT-absent vs GT-present (253 scored + 175 without regions), and the difference standardized to the
absent items' artifact x task mix (cells with both). Same for W1 (no hint). 2000 group bootstrap, seed 0."""
import json, sys
from pathlib import Path
import numpy as np
run = Path(sys.argv[1]); J = lambda p: json.load(open(p, encoding='utf-8'))
def claims(d, c): return {r['item_id']: bool(r['parsed']['regions']) for f in (d/'records').glob('*.json') for r in [J(f)] if r['condition'] == c}
A, B = J(run/'ex_absent/src/DEV/items.json')['items'], J(run/'ex_r3/DEV/items.json')['items']; rows = A+B
ab = np.array([r['gt_status'] == 'absent' for r in rows]); cell = np.array([r['artifact']+'|'+r['task'] for r in rows]); g = np.unique([r['group_id'] for r in rows], return_inverse=True)[1]
W = np.stack([np.bincount(d, minlength=g.max()+1)[g] for d in np.random.default_rng(0).integers(g.max()+1, size=(2000, g.max()+1))]).astype(float)
out = {}
for c, new, old in (('W4', 'w4_writer', 'ex_r4/dev_writer'), ('W1', 'w1_writer', 'ex_r3/dev_writer')):
    m = {**claims(run/'ex_absent'/new, c), **claims(run/old, c)}; y = np.array([m[r['item_id']] for r in rows], float)
    def st(w):
        a, p = (w*ab) @ y/(w*ab).sum(), (w*~ab) @ y/(w*~ab).sum(); n = d = 0
        for k in set(cell[ab]):
            i, j = (cell == k) & ab, (cell == k) & ~ab
            if w[i].sum() and w[j].sum(): n += w[i].sum()*(w[j] @ y[j]/w[j].sum()-w[i] @ y[i]/w[i].sum()); d += w[i].sum()
        return a, p, p-a, n/d if d else np.nan
    e = st(np.ones(len(y))); b = np.array([st(w) for w in W]); q = np.nanpercentile(b, [2.5, 97.5], axis=0)
    out[c] = {k: [float(e[i]), float(q[0, i]), float(q[1, i])] for i, k in enumerate(('claim_absent', 'claim_present', 'present-absent', 'matched_present-absent'))}
    out[c]['N'] = dict(absent=int(ab.sum()), present=int((~ab).sum()), absent_in_shared_cells=int(sum(((cell == k) & ab).sum() for k in set(cell[ab]) if ((cell == k) & ~ab).any())))
    out[c]['absent_by_artifact'] = {k: [int(y[ab & np.array([r['artifact'] == k for r in rows])].sum()), int((ab & np.array([r['artifact'] == k for r in rows])).sum())] for k in sorted({r['artifact'] for r, t in zip(rows, ab) if t})}
(run/'ex_absent/result.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
T = {r['item_id']: r for r in A if r['gt_status'] == 'absent'}; n = 0
for f in sorted((run/'ex_absent/w4_writer/records').glob('*.json')):
    r = J(f)
    if r['item_id'] in T and n < 6: n += 1; print('##', T[r['item_id']]['sample_path'], T[r['item_id']]['artifact'], '\n', r['raw_text'])
