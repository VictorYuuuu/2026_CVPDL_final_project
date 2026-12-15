"""Build an EX bundle of A5-listed DEV artifacts that EX did not score: GT-absent (false listing) and GT-present without region labels.
Same head/prior/prompt functions and frozen region.json as ex_r3. DEV only."""
import json, shutil, sys
from collections import Counter
from pathlib import Path
from rd_hallucination.common import write_json
from rd_hallucination.m3_common import read_json, sha256
from rd_hallucination.h_extract import load_features, IMAGE_ARTIFACTS as ART
from rd_hallucination.ex_region import (a5_rows, checked, digest, gt_index, gt_regions, predict, select_regions, seal, writer_prompt, load_bundle, CONDITIONS)
h, gtr, bi, r3, out = map(Path, sys.argv[1:6]); mem = h/'membership_full/membership.json'
model = checked(r3/'region.json'); pop = {r['sample_path']: r for r in read_json(mem)['sets']['DEV']}; a5 = a5_rows(bi, pop)
z, _, _ = load_features(h/'features_DEV', mem, 'DEV'); ix = {str(s): i for i, s in enumerate(z['ids'])}; gt = gt_index(gtr); rows, pairs = [], []
for s, r in pop.items():
    if r['label'] != 'fake' or a5[s]['verdict'] != 'Likely Manipulated': continue
    for a in a5[s]['output_list']:
        st, reg = gt_regions(gt[s][a])
        if st == 'scorable': continue
        rows.append(dict(item_id=digest([s, a]), sample_path=s, artifact=a, task=r['task'], group_id=r['group_id'], gt_regions=reg, gt_status=st, split='DEV', examples=False)); pairs.append((ix[s], ART.index(a)))
hp, pp = predict(model, z, pairs)
for r, x, y in zip(rows, hp, pp): r.update(head=select_regions(x), prior=select_regions(y))
rows.sort(key=lambda r: (r['sample_path'], ART.index(r['artifact']))); c = Counter(r['gt_status'] for r in rows); assert c == dict(absent=52, no_region=175), c
(out/'DEV').mkdir(parents=True); shutil.copy(r3/'region.json', out/'region.json')
write_json(out/'DEV/prompts.json', seal(dict(schema='EX-prompts-r1', prompts={r['item_id']: {k: writer_prompt(r['artifact'], k, r['head'], r['prior']) for k in CONDITIONS} for r in rows})))
write_json(out/'DEV/items.json', seal(dict(schema='EX-items-r1', split='DEV', examples=False, items=rows, counts=dict(c), region_path='../region.json',
    region_file_sha256=sha256(out/'region.json'), prompts_file_sha256=sha256(out/'DEV/prompts.json'), code_sha256=sha256(__file__))))
load_bundle(out/'DEV/items.json'); print(c, Counter((r['gt_status'], r['artifact']) for r in rows))
