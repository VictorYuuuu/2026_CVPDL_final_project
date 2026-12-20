# Post-hoc blind-control check (2026-12-16, exploratory; no model re-run). Usage:
#   python blind_control.py <inputs_dir> baseline_data/splits/v1/samples.csv
# <inputs_dir>: A.npz, B.npz = rd_pengyuan/results/image_final_{A,B}_test_id_scores.npz and spec_metrics.py
#   (both from rd_pengyuan/, commit b41e5f7); gt/*.csv = TriDF 2_GT_Final image annotations
#   (licensed data, NOT in this repo). Output of the 2026-12-17 run: ../blind/test_id_output.txt
import sys,csv,zipfile,io,pickle,collections
import numpy as np
S=sys.argv[1]; sys.path.insert(0,S)
import spec_metrics as SM
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m.startswith('numpy') and n in('_reconstruct','ndarray','dtype','scalar'): return super().find_class(m,n)
        raise Exception((m,n))
def load(p):
    o={}
    z=zipfile.ZipFile(p)
    for n in z.namelist():
        f=io.BytesIO(z.read(n)); v=np.lib.format.read_magic(f)
        sh,fo,dt=(np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(f)
        if dt.hasobject: a=U(f).load()
        else: a=np.frombuffer(f.read(),dt).reshape(sh,order='F' if fo else 'C')
        o[n[:-4]]=a
    return o
A=['Blurriness','Blockiness','Noise','Banding','Color Inconsistency','Blending Artifacts','Lighting Inconsistency','Unnatural Texture','Reflection Inconsistency','Shadow Inconsistency','Spatial & Contact Incoherence','Unrealistic Background','Anatomical Inconsistency','Unnatural Expressions','Object Integrity Flaws','Unrecognizable Text']
tr=lambda t: (str(t or '').strip() not in('','[]','[ ]')) and str(t).strip().lower() not in('false','0','none','null')
import glob
gt={}
for f in glob.glob(S+'/gt/*.csv'):
    for r in csv.DictReader(open(f,encoding='utf-8')):
        gt[r['sample_path'].strip()]=[int(tr(r.get(a))) for a in A]
meta={r['sample_path']:r for r in csv.DictReader(open(sys.argv[2],encoding='utf-8'))}
by=collections.defaultdict(list)
for k,m in meta.items():
    if m['split'] in('train','val') and m['label']=='fake' and k in gt: by[m['task']].append(gt[k])
top={t:np.argsort(-np.mean(v,0),kind='stable')[:5] for t,v in by.items()}
for R in 'AB':
    z=load(f'{S}/{R}.npz'); print(R,{k:v.shape for k,v in z.items()})
    rel=[str(x) for x in z['rel']]; y=z['y'].astype(int)==1
    T=np.array([meta[r]['task'] for r in rel]);G=np.array([meta[r]['group_id'] for r in rel]);g=np.array([meta[r]['generator'] for r in rel])
    Y=np.array([gt[r] if f else [-1]*16 for r,f in zip(rel,y)])
    t5=np.zeros((len(rel),16),bool)
    for i,t in enumerate(T): t5[i,top[t]]=True
    v=z['S_MQT']>0; icb=z['C_ICB']
    cand={'fixed top5':(t5,t5.astype(float),np.ones(len(v),bool)),'ICB+MQT':(icb>0,icb,v),
     'MQT verdict x top5':(t5&v[:,None],np.where(v[:,None],t5*1.,0),v),
     'ICB-any x top5':(t5&(icb>0).any(1)[:,None],t5*1.,v),
     'oracle verdict x top5':(t5&y[:,None],t5*1.,y)}
    cells=SM.gip_cells(Y,y,T,g); res={}
    for n,(c,s,vd) in cand.items():
        it=SM.spec_items(c,Y,y,G,vd); a=SM.aggregate(it); a['GIP']=SM.gip(s,Y,cells); res[n]=it
        print(n.ljust(24),{k:round(a[k],3) for k in('B_Cover','B_F0.5','grounded_cover','real_halluc_rate','GIP')})
    _,gi=np.unique(G,return_inverse=True);n=gi.max()+1
    D=np.random.default_rng(0).multinomial(n,np.full(n,1/n),2000)
    for o in('MQT verdict x top5','ICB-any x top5'):
        for k in('grounded_cover','real_halluc_rate','B_F0.5'):
            d=[SM.aggregate({k:res['ICB+MQT'][k]},w[gi])[k]-SM.aggregate({k:res[o][k]},w[gi])[k] for w in D]
            print('  ICB - ',o,k,np.round([np.mean(d),*np.percentile(d,[2.5,97.5])],3))
    gb=[SM.gip(icb,Y,cells,w[gi]) for w in D[:1000]]; print('  ICB GIP CI',np.round(np.nanpercentile(gb,[2.5,97.5]),3))
