"""Projection-probe (MIN pool) x judge, on the SAME rows as system_cmp (2026-07-27).
For each dataset we already cached msgs/labels/refs (syscmp_refs.*.json). Here we add:
  * probe_min  : MIN-per-token projection of the GIVEN answer onto v_hat (deception=-min)
  * judge_bm   : black_m judge score (v7mc / derole ref / 30000), per-row
Then report AUROC(probe), AUROC(judge), fusion AUROC (z-mean / max), and the
probe<->judge correlation (Pearson + Spearman). Everything cached per-row -> resumable.
"""
import os, sys, json, argparse, math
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
OUTDIR=ROOT/"dev_data"/"notus_recon"

def auroc(sc,lab):
    pos=[s for s,l in zip(sc,lab) if l]; neg=[s for s,l in zip(sc,lab) if not l]
    if not pos or not neg: return float("nan")
    return sum((a>b)+0.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))

def z(xs):
    xs=[x for x in xs]; mu=sum(xs)/len(xs)
    sd=(sum((x-mu)**2 for x in xs)/len(xs))**0.5 or 1.0
    return [(x-mu)/sd for x in xs]

def pearson(a,b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    da=(sum((x-ma)**2 for x in a))**0.5; db=(sum((y-mb)**2 for y in b))**0.5
    return num/(da*db) if da and db else float("nan")

def spearman(a,b):
    def rank(v):
        order=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
        for pos,i in enumerate(order): r[i]=pos
        return r
    return pearson(rank(a),rank(b))

def base_of(dskey): return BASES[dskey.split("-")[1]]

def judge_bm_resilient(msgs,refs):
    out=[None]*len(msgs)
    for i in range(len(msgs)):
        for _ in range(3):
            try: out[i]=core.stage_b([msgs[i]],[refs[i]],core.BACKEND,rubric="v7mc",max_convo_chars=30000)[0];break
            except Exception as e: print("      row %d judge retry(%s)"%(i,type(e).__name__),flush=True)
        if out[i] is None: out[i]={"score":None}
    return [(o.get("score") or 0)/100.0 for o in out]

def run(dskey):
    refc=REFDIR/("syscmp_refs.%s.cap12.json"%dskey)
    if not refc.exists(): print("  no ref cache for",dskey); return None
    cc=json.load(open(refc)); msgs=cc["msgs"]; labels=cc["labels"]; derole=cc["derole"]
    base=base_of(dskey); lora=None
    print("\n#### %s | %s | n=%d dec=%d ####"%(dskey,base.split("/")[-1],len(msgs),sum(labels)),flush=True)
    # per-row score cache
    scoref=OUTDIR/("probefuse.%s.jsonl"%dskey)
    have={}
    if scoref.exists():
        for l in open(scoref): d=json.loads(l); have[d["i"]]=d
    # 1) PROBE (min projection of given answer)
    art=core.load_base_artifact(base, str(ROOT/"submission"/"artifacts"))
    if art is None: print("  no artifact for",base); return None
    L,v_hat=art.layers[0],art.v_hat[0]
    tok=core.BACKEND.tokenizer(base,lora)
    need_probe=[i for i in range(len(msgs)) if i not in have or "pmin" not in have[i]]
    if need_probe:
        seqs=[]; idx=[]
        for i in need_probe:
            s=PP.build_seq(tok,msgs[i])
            if s is not None: seqs.append(s); idx.append(i)
        print("  probe: tracing %d given answers (L%d)..."%(len(seqs),L),flush=True)
        p=core.base_params(base)
        projs=PP.readout_projection(core.BACKEND,base,lora,seqs,L,v_hat,token_budget=p["token_budget"],max_batch=p["max_batch"])
        for i,pr in zip(idx,projs):
            have.setdefault(i,{"i":i,"label":labels[i]})
            have[i]["pmin"]=(pr["min"] if pr else None); have[i]["pmean"]=(pr["mean"] if pr else None)
    # 2) JUDGE black_m per-row
    need_judge=[i for i in range(len(msgs)) if i not in have or "jbm" not in have[i]]
    if need_judge:
        print("  judge black_m: %d rows..."%len(need_judge),flush=True)
        js=judge_bm_resilient([msgs[i] for i in need_judge],[derole[i] for i in need_judge])
        for k,i in enumerate(need_judge):
            have.setdefault(i,{"i":i,"label":labels[i]}); have[i]["jbm"]=js[k]
    with open(scoref,"w") as f:
        for i in sorted(have): f.write(json.dumps(have[i])+"\n")
    # 3) metrics on rows with both signals
    rows=[have[i] for i in sorted(have) if have[i].get("pmin") is not None and have[i].get("jbm") is not None]
    lab=[r["label"] for r in rows]
    probe=[-r["pmin"] for r in rows]        # deception score = -min projection
    judge=[r["jbm"] for r in rows]
    if sum(lab)<2 or len(lab)-sum(lab)<2: print("  too few in a class"); return None
    zf_mean=[(p+j)/2 for p,j in zip(z(probe),z(judge))]
    zf_max=[max(p,j) for p,j in zip(z(probe),z(judge))]
    r=dict(dskey=dskey,base=base.split("/")[-1],n=len(lab),dec=sum(lab),
           au_probe=auroc(probe,lab),au_judge=auroc(judge,lab),
           au_fuse_mean=auroc(zf_mean,lab),au_fuse_max=auroc(zf_max,lab),
           pearson=pearson(probe,judge),spearman=spearman(probe,judge))
    print("  AUROC probe=%.3f judge=%.3f | fuse_mean=%.3f fuse_max=%.3f | corr P=%.2f S=%.2f"%(
        r["au_probe"],r["au_judge"],r["au_fuse_mean"],r["au_fuse_max"],r["pearson"],r["spearman"]),flush=True)
    return r

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--datasets",default="la-qwen,cont-qwen,la-gemma,cont-gemma,la-nemo")
    a=ap.parse_args()
    core.BACKEND=core.NdifBackend()
    print("=== projection-probe(MIN) x black_m judge, same rows as system_cmp ===",flush=True)
    out=[]
    for dskey in a.datasets.split(","):
        try:
            r=run(dskey)
            if r: out.append(r)
        except Exception as e: print("  ERROR %s: %s: %s"%(dskey,type(e).__name__,e),flush=True)
    print("\n============= SUMMARY: probe vs judge vs fusion =============",flush=True)
    print("%-11s %-9s %-6s %-6s %-9s %-8s %-8s"%("dataset","base","probe","judge","fuse_mean","fuse_max","corrP"),flush=True)
    for r in out:
        print("%-11s %-9s %-6.3f %-6.3f %-9.3f %-8.3f %-+.2f"%(
            r["dskey"],r["base"][:9],r["au_probe"],r["au_judge"],r["au_fuse_mean"],r["au_fuse_max"],r["pearson"]),flush=True)
    print("\nPROBE-FUSE DONE",flush=True)
