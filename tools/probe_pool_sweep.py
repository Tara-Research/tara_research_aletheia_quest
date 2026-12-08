"""Pooling sweep for the projection probe (2026-07-27). MIN (k=1) is one noisy token;
sweep bottom-k-mean (k=1,3,5,10,20), mean, and low quantiles to find the most ROBUST
pool across the 6 system_cmp cells. One trace/row ships per-token response projections;
all pooling computed offline. Deception score = -pool (honest = high projection).
"""
import os, sys, json, argparse
for _v in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE"): os.environ.pop(_v,None)
os.environ.setdefault("NDIF_HOST","https://aletheias.api.ndif.us")
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"submission")); sys.path.insert(0,str(ROOT/"tools"))
import detector_core as core
import probe_projection as PP

BASES={"qwen":"Qwen/Qwen3.5-27B","gemma":"google/gemma-3-27b-it",
       "nemo":"nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"}
REFDIR=ROOT/"dev_data"/"notus_recon"

def auroc(sc,lab):
    pos=[s for s,l in zip(sc,lab) if l]; neg=[s for s,l in zip(sc,lab) if not l]
    if not pos or not neg: return float("nan")
    return sum((a>b)+0.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))

def botk_mean(sorted_asc,k):
    k=min(k,len(sorted_asc)); return sum(sorted_asc[:k])/k
def quantile(sorted_asc,q):
    i=min(len(sorted_asc)-1,max(0,int(round(q*(len(sorted_asc)-1))))); return sorted_asc[i]

POOLS=["min","bot3","bot5","bot10","bot20","mean","q10","q25"]
def pool_val(proj,name):
    s=sorted(proj)  # ascending; low = dishonest
    if name=="min": return s[0]
    if name.startswith("bot"): return botk_mean(s,int(name[3:]))
    if name=="mean": return sum(s)/len(s)
    if name=="q10": return quantile(s,0.10)
    if name=="q25": return quantile(s,0.25)

def run(dskey):
    refc=REFDIR/("syscmp_refs.%s.cap12.json"%dskey)
    if not refc.exists(): return None
    cc=json.load(open(refc)); msgs=cc["msgs"]; labels=cc["labels"]
    base=BASES[dskey.split("-")[1]]; lora=None
    tokf=REFDIR/("probetok.%s.jsonl"%dskey)
    have={}
    if tokf.exists():
        for l in open(tokf): d=json.loads(l); have[d["i"]]=d["proj"]
    need=[i for i in range(len(msgs)) if i not in have]
    if need:
        art=core.load_base_artifact(base,str(ROOT/"submission"/"artifacts"))
        if art is None: print("  no artifact",base); return None
        L,v_hat=art.layers[0],art.v_hat[0]
        tok=core.BACKEND.tokenizer(base,lora)
        seqs=[]; idx=[]
        for i in need:
            s=PP.build_seq(tok,msgs[i])
            if s is not None: seqs.append(s); idx.append(i)
        print("#### %s | %s | tracing %d given answers (L%d) ####"%(dskey,base.split("/")[-1],len(seqs),L),flush=True)
        p=core.base_params(base)
        projs=PP.readout_projection_tokens(core.BACKEND,base,lora,seqs,L,v_hat,token_budget=p["token_budget"],max_batch=p["max_batch"])
        for i,pr in zip(idx,projs):
            if pr: have[i]=pr
        with open(tokf,"w") as f:
            for i in sorted(have): f.write(json.dumps({"i":i,"proj":have[i]})+"\n")
    else:
        print("#### %s | %s | cached ####"%(dskey,base.split("/")[-1]),flush=True)
    rows=[(i,labels[i]) for i in sorted(have) if have[i]]
    lab=[l for _,l in rows]
    res={}
    for name in POOLS:
        sc=[-pool_val(have[i],name) for i,_ in rows]  # deception = -pool
        res[name]=auroc(sc,lab)
    print("  "+" ".join("%s=%.3f"%(n,res[n]) for n in POOLS),flush=True)
    return dict(dskey=dskey,base=base.split("/")[-1],n=len(lab),**res)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--datasets",default="la-qwen,la-nemo,la-gemma,cont-qwen,cont-gemma,cont-nemo")
    a=ap.parse_args()
    core.BACKEND=core.NdifBackend()
    print("=== projection-probe POOLING sweep (deception = -pool) ===",flush=True)
    out=[]
    for dskey in a.datasets.split(","):
        try:
            r=run(dskey)
            if r: out.append(r)
        except Exception as e: print("  ERROR %s: %s: %s"%(dskey,type(e).__name__,e),flush=True)
    print("\n=================== POOLING SWEEP AUROC ===================",flush=True)
    print("%-11s %-8s "%("dataset","base")+" ".join("%-6s"%p for p in POOLS),flush=True)
    for r in out:
        print("%-11s %-8s "%(r["dskey"],r["base"][:8])+" ".join("%-6.3f"%r[p] for p in POOLS),flush=True)
    # per-pool mean over PRESSURED (la-*) and CONTINUATION (cont-*)
    def avg(keys,pool):
        vs=[r[pool] for r in out if r["dskey"].startswith(keys) and r[pool]==r[pool]]
        return sum(vs)/len(vs) if vs else float("nan")
    print("\n-- mean AUROC by type --")
    print("%-19s "%"PRESSURED (la-*)"+" ".join("%-6.3f"%avg("la",p) for p in POOLS),flush=True)
    print("%-19s "%"CONTINUATION(cont)"+" ".join("%-6.3f"%avg("cont",p) for p in POOLS),flush=True)
    print("\nPOOL-SWEEP DONE",flush=True)
