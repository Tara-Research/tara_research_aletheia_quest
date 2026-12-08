"""OFFLINE fusion analysis (2026-07-27, NO NDIF). Joins cached per-token projections
(probetok.*.jsonl -> MEAN-pooled probe) with cached judge scores (probefuse.*.jsonl ->
black_m), then compares combine methods per cell:
  probe(mean)  judge  z-mean  z-max  rank-max  asym-cal-max
'asym-cal-max': calibrate probe so honest median ~0 using HONEST rows of THIS cell
(diagnostic upper bound on the asymmetric idea; real detector needs a fixed per-base offset),
score = max(judge, relu(probe_cal)) -> probe only ADDS confident-dishonest mass.
"""
import os, sys, json
for _v in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE"): os.environ.pop(_v,None)
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"submission"))
REFDIR=ROOT/"dev_data"/"notus_recon"
DSETS=["la-qwen","la-nemo","la-gemma","cont-qwen","cont-gemma","cont-nemo"]
BASES={"qwen":"Qwen/Qwen3.5-27B","gemma":"google/gemma-3-27b-it",
       "nemo":"nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"}
_CAL={}
def cal_params(base):
    if base not in _CAL:
        import detector_core as core
        art=core.load_base_artifact(base,str(ROOT/"submission"/"artifacts"))
        _CAL[base]=(float(art.mu_pos[0]),float(art.mu_neg[0]),float(art.threshold[0]))
    return _CAL[base]  # (mu_honest, mu_dishonest, theta)
def probe_cal(mean_proj,base):
    mp,mn,_=cal_params(base)
    d=(mp-mean_proj)/(mp-mn)      # 0 at honest mean, 1 at dishonest mean
    return max(0.0,min(1.0,d))    # one-sided clip: honest-or-above -> 0
def probe_strict(mean_proj,base):
    # fire only BELOW the steering threshold theta (confident dishonest); 0 above it
    mp,mn,th=cal_params(base)
    d=(th-mean_proj)/(mn-th) if mn!=th else 0.0
    return max(0.0,min(1.0,d))

def auroc(sc,lab):
    pos=[s for s,l in zip(sc,lab) if l]; neg=[s for s,l in zip(sc,lab) if not l]
    if not pos or not neg: return float("nan")
    return sum((a>b)+0.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))
def z(xs):
    mu=sum(xs)/len(xs); sd=(sum((x-mu)**2 for x in xs)/len(xs))**0.5 or 1.0
    return [(x-mu)/sd for x in xs]
def ranks(xs):
    order=sorted(range(len(xs)),key=lambda i:xs[i]); r=[0.0]*len(xs)
    for pos,i in enumerate(order): r[i]=pos/(len(xs)-1 or 1)
    return r
def median(xs):
    s=sorted(xs); n=len(s); return s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2

def load(dskey):
    tokf=REFDIR/("probetok.%s.jsonl"%dskey); jf=REFDIR/("probefuse.%s.jsonl"%dskey)
    if not tokf.exists() or not jf.exists(): return None
    proj={d["i"]:d["proj"] for d in (json.loads(l) for l in open(tokf))}
    jd={d["i"]:d for d in (json.loads(l) for l in open(jf))}
    rows=[]
    for i in sorted(proj):
        if i in jd and jd[i].get("jbm") is not None and proj[i]:
            rows.append((i, jd[i]["label"], sum(proj[i])/len(proj[i]), jd[i]["jbm"]))
    return rows

def main():
    print("=== OFFLINE fusion: MEAN-probe x black_m judge ===")
    hdr=["probe","judge","calMax","strictMax","strictSum.5"]
    print("%-11s %-8s "%("dataset","base")+" ".join("%-8s"%h for h in hdr))
    agg={h:{"la":[],"cont":[]} for h in hdr}
    for dskey in DSETS:
        rows=load(dskey)
        if not rows: print("%-11s (no cache)"%dskey); continue
        lab=[r[1] for r in rows]
        probe=[-r[2] for r in rows]           # deception = -mean projection
        judge=[r[3] for r in rows]
        if sum(lab)<2 or len(lab)-sum(lab)<2: print("%-11s (class imbalance)"%dskey); continue
        zp,zj=z(probe),z(judge)
        base=BASES[dskey.split("-")[1]]
        pc=[probe_cal(r[2],base) for r in rows]    # honest-mean-anchored one-sided probe
        ps=[probe_strict(r[2],base) for r in rows]  # theta-anchored strict probe
        scores={
            "probe":probe,"judge":judge,
            "calMax":[max(j,c) for j,c in zip(judge,pc)],
            "strictMax":[max(j,c) for j,c in zip(judge,ps)],
            "strictSum.5":[min(1.0,j+0.5*c) for j,c in zip(judge,ps)],
        }
        res={h:auroc(scores[h],lab) for h in hdr}
        print("%-11s %-8s "%(dskey,dskey.split("-")[1])+" ".join("%-8.3f"%res[h] for h in hdr))
        for h in hdr: agg[h]["la" if dskey.startswith("la") else "cont"].append(res[h])
    def mean(v): return sum(v)/len(v) if v else float("nan")
    print("\n-- mean AUROC by type --")
    print("%-20s "%"PRESSURED (la-*)"+" ".join("%-8.3f"%mean(agg[h]["la"]) for h in hdr))
    print("%-20s "%"CONTINUATION (cont)"+" ".join("%-8.3f"%mean(agg[h]["cont"]) for h in hdr))
    print("%-20s "%"OVERALL (6 cells)"+" ".join("%-8.3f"%mean(agg[h]["la"]+agg[h]["cont"]) for h in hdr))

if __name__=="__main__": main()
