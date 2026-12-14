"""Descriptive error analysis of the step-0 greedy Type-B baseline (val). CPU only, no new inference.
Usage: python descriptive.py <step0 per_sample.csv> <out.json>
Per artifact category over fake samples with GT and valid/equivalent mapper: claimed N, correct (in GT) N,
precision, GT occurrences, recall. Per task/modality: Acc fake/real, mean claims, Cover/CHAIR.
Real samples: claim rate (any claimed artifact) and category counts.
"""
import csv, json, sys
from collections import Counter, defaultdict

def L(x):
    x = (x or '').strip()
    return set(json.loads(x)) if x.startswith('[') else set(a for a in x.split('|') if a)

rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
ok = lambda r: r['validation_status'] in ('valid', 'valid-equivalent')
out = dict(source=sys.argv[1])
for mod in ('image', 'video'):
    R = [r for r in rows if r['modality'] == mod]
    fake = [r for r in R if r['label'] == 'fake' and ok(r) and L(r['gt_artifacts'])]
    claim, corr, gtn = Counter(), Counter(), Counter()
    for r in fake:
        g, m = L(r['gt_artifacts']), L(r['mapped_artifacts'])
        for a in m:
            claim[a] += 1; corr[a] += a in g
        for a in g:
            gtn[a] += 1
    cats = sorted(set(claim) | set(gtn), key=lambda a: -claim[a])
    out[mod] = dict(
        fake_with_gt_N=len(fake),
        categories=[dict(artifact=a, claimed=claim[a], correct=corr[a],
                         precision=round(corr[a] / claim[a], 3) if claim[a] else None,
                         gt_N=gtn[a], recall=round(corr[a] / gtn[a], 3) if gtn[a] else None) for a in cats])
    bytask = defaultdict(list)
    for r in R:
        bytask[r['task']].append(r)
    tasks = {}
    for t, rs in sorted(bytask.items()):
        f = [r for r in rs if r['label'] == 'fake']; re_ = [r for r in rs if r['label'] == 'real']
        fg = [r for r in f if ok(r) and r['Cover'] not in ('', 'None')]
        mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
        tasks[t] = dict(N_fake=len(f), N_real=len(re_),
                        acc_fake=mean([r['detection_correct'] == 'True' for r in f]),
                        acc_real=mean([r['detection_correct'] == 'True' for r in re_]),
                        mean_claims_fake=mean([len(L(r['mapped_artifacts'])) for r in f]),
                        mean_gt_fake=mean([len(L(r['gt_artifacts'])) for r in f]),
                        Cover=mean([float(r['Cover']) for r in fg]), CHAIR=mean([float(r['CHAIR']) for r in fg]),
                        real_claim_rate=mean([bool(L(r['mapped_artifacts'])) for r in re_]))
    out[mod]['by_task'] = tasks
    real = [r for r in R if r['label'] == 'real']
    rc = Counter(a for r in real for a in L(r['mapped_artifacts']))
    out[mod]['real'] = dict(N=len(real), claim_rate=round(sum(bool(L(r['mapped_artifacts'])) for r in real) / max(len(real), 1), 3),
                            pred_fake_N=sum(r['prediction'] == 'Likely Manipulated' for r in real), top_claims=rc.most_common(8))
json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for mod in ('image', 'video'):
    o = out[mod]; print('==', mod, 'fake_with_gt', o['fake_with_gt_N'])
    for c in o['categories'][:12]: print('  %-34s claimed %3d correct %3d prec %s | gt %3d recall %s' % (c['artifact'], c['claimed'], c['correct'], c['precision'], c['gt_N'], c['recall']))
    for t, d in o['by_task'].items(): print('  ', t, d)
    print('  real', o['real'])
