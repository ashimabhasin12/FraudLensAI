"""E29: paired template-group bootstrap of E28B missing-field robustness.

Condition on the five existing trained model/split combinations; resample
the union of held-out template groups jointly across seeds, scenarios and
models. No model fitting, threshold selection or new data. Intervals are
pointwise percentile intervals, exploratory (not multiplicity-adjusted).
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

SEEDS = [42, 123, 2027, 3407, 5678]
MODELS = [
    "A01_Lexical", "A02_Lexical_Structural", "A03_Lexical_Knowledge",
    "A04_Lexical_Structural_Knowledge", "A05_Complete", "DistilBERT"
]
SCENARIOS = [
    "R00_Original", "R01_No_Company_Profile", "R02_No_Requirements",
    "R03_No_Salary", "R04_No_Benefits", "R05_No_Profile_Requirements",
    "R06_No_All_Four"
]
PAIRS = [
    (MODELS[2], MODELS[0]),  # explicit knowledge beyond lexical
    (MODELS[3], MODELS[1]),  # explicit knowledge beyond structural
    (MODELS[4], MODELS[1]),  # complete beyond structural
    (MODELS[4], MODELS[0]),
    (MODELS[4], MODELS[5]),
    (MODELS[2], MODELS[5]),  # knowledge-only augmentation versus transformer
    (MODELS[2], MODELS[4]),  # knowledge-only augmentation versus complete
]
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/E28B"
OUT = ROOT / "results/E29"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def f1_from_counts(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denom = 2*tp + fp + fn
    # Same convention as E28B: undefined if no fraudulent records.
    return np.divide(2*tp, denom, out=np.full(denom.shape, np.nan, dtype=float),
                     where=(tp+fn > 0) & (denom > 0))

def bool_values(series):
    a = series.astype(str).str.strip().str.lower()
    require(a.isin(["true", "false", "1", "0"]).all(), "Invalid affected indicator")
    return a.isin(["true", "1"]).to_numpy()

def interval(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, 0
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi), int(len(x))

def read_split(seed):
    split = pd.read_csv(ROOT / f"results/E19/split_{seed}.csv",
                        dtype={"text_hash":str, "group_id":str})
    require(split.text_hash.is_unique, f"Duplicate split hashes {seed}")
    groups = {s:set(split.loc[split.split==s,"group_id"]) for s in ["train","validation","test"]}
    require(not groups["train"] & groups["test"] and not groups["validation"] & groups["test"]
            and not groups["validation"] & groups["train"], f"Group leakage {seed}")
    return split[split.split=="test"].set_index("text_hash").sort_index()

def load_counts():
    saved = pd.read_csv(SRC / "all_metrics.csv")
    parity = pd.read_csv(SRC / "original_prediction_parity.csv")
    require(len(parity)==30 and not parity.duplicated(["seed","model"]).any()
            and (parity.prediction_mismatches==0).all()
            and (parity.max_score_difference<=parity.score_tolerance).all(), "Missing original parity")
    refs = {s:read_split(s) for s in SEEDS}
    # One weight for a shared group even when it appears in multiple splits.
    groups = sorted(set().union(*(set(r.group_id) for r in refs.values())))
    gmap = {g:i for i,g in enumerate(groups)}
    n = len(groups)
    # (group, seed, scenario, model, subset [all, affected], variant [original, perturbed], tp/fp/fn)
    counts = np.zeros((n,len(SEEDS),len(SCENARIOS),len(MODELS),2,2,3), dtype=np.float32)
    valid = np.zeros((len(SEEDS),len(SCENARIOS),2), dtype=bool)
    masks = {}
    audits=[]
    for si,seed in enumerate(SEEDS):
        ref = refs[seed]
        require(len(ref)==2505 and ref.fraudulent.sum()==122, "Unexpected held-out sample")
        y=ref.fraudulent.to_numpy(dtype=int)
        gid=ref.group_id.map(gmap).to_numpy()
        for mi,model in enumerate(MODELS):
            d=pd.read_csv(SRC / f"{seed}_{model}_predictions.csv",
                          dtype={"text_hash":str,"group_id":str})
            require(len(d)==len(ref)*len(SCENARIOS) and set(d.scenario)==set(SCENARIOS)
                    and not d.duplicated(["scenario","text_hash"]).any(), "Unexpected predictions")
            pred={}
            affected={}
            for sc in SCENARIOS:
                x=d[d.scenario==sc].set_index("text_hash")
                require(set(x.index)==set(ref.index), "Missing hash")
                x=x.loc[ref.index]
                require(np.array_equal(x.actual,y) and np.array_equal(x.group_id,ref.group_id)
                        and set(x.predicted.unique())<={0,1} and np.isfinite(x.score).all(),
                        "Prediction alignment failed")
                require((x.seed==seed).all() and (x.model==model).all(),"Model ID mismatch")
                pred[sc]=x.predicted.to_numpy(dtype=int)
                affected[sc]=bool_values(x.affected)
            orig=pred[SCENARIOS[0]]
            require(not affected[SCENARIOS[0]].any(), "Original affected mask must be empty")
            for ci,sc in enumerate(SCENARIOS):
                a=affected[sc]
                key=(seed,sc)
                if key in masks:
                    require(np.array_equal(masks[key],a),"Affected mask differs across models")
                else:
                    masks[key]=a
                require(np.array_equal(orig[~a],pred[sc][~a]),"Unaffected predictions changed")
                for ui,(subset,mask) in enumerate([("all",np.ones(len(y),bool)),("affected_only",a)]):
                    if ci==0 and ui==1:
                        continue
                    valid[si,ci,ui]=bool(y[mask].sum())
                    for vi,p in enumerate([orig,pred[sc]]):
                        for ki,event in enumerate([(y==1)&(p==1),(y==0)&(p==1),(y==1)&(p==0)]):
                            counts[:,si,ci,mi,ui,vi,ki]=np.bincount(gid,weights=event&mask,minlength=n)
                    observed=f1_from_counts(counts[:,si,ci,mi,ui].sum(axis=0))
                    r=saved[(saved.seed==seed)&(saved.model==model)&(saved.scenario==sc)&(saved.subset==subset)]
                    require(len(r)==1,"Missing unique E28B summary row")
                    r=r.iloc[0]
                    require(int(r.records)==int(mask.sum()) and int(r.fraudulent)==int(y[mask].sum()),"Count mismatch")
                    require(np.allclose(observed,[r.baseline_f1,r.f1],equal_nan=True,atol=1e-10),
                            f"F1 mismatch {seed} {model} {sc} {subset}")
                    audits.append(dict(seed=seed,model=model,scenario=sc,subset=subset,
                                       records=int(mask.sum()),fraudulent=int(y[mask].sum()),verified=True))
            print("Verified:",seed,model,flush=True)
    require(len(audits)==390,"Expected 390 verified metric rows")
    return counts,valid,groups,pd.DataFrame(audits)

def conditional_seed_mean(f, valid):
    # f has leading replicate axis followed by (seed, scenario, model, subset, variant).
    # Keep the seeds fixed: if a resample lacks any positive from a seed that
    # originally had positives, do not silently change the average's denominator.
    expected=valid[None,:,:,None,:,None]
    denom=expected.sum(axis=1)
    has_missing=np.any(expected & ~np.isfinite(f),axis=1)
    total=np.where(expected,f,0).sum(axis=1)
    return np.divide(total,denom,out=np.full(total.shape,np.nan),
                     where=(denom>0)&~has_missing)

def bootstrap(counts, valid, B):
    n=counts.shape[0]
    # Sparse aggregation: most groups contribute no TP, FP or FN to any one
    # evaluation. float32 counts and integer weights are exact at this scale.
    matrix=csr_matrix(counts.reshape(n,-1).T)
    rng=np.random.default_rng(42)
    samples=[]
    for start in range(0,B,100):
        b=min(100,B-start)
        weights=rng.multinomial(n,np.full(n,1/n),size=b).astype(np.float32)
        totals=(matrix@weights.T).T.reshape((b,)+counts.shape[1:])
        f=f1_from_counts(totals)
        samples.append(conditional_seed_mean(f,valid))
        if (start+b)%1000==0 or start+b==B:
            print(f"Bootstrap: {start+b}/{B}",flush=True)
    return np.concatenate(samples,axis=0)

def tables(counts,valid,boot):
    observed=conditional_seed_mean(f1_from_counts(counts.sum(axis=0))[None],valid)[0]
    rows=[]
    comparisons=[]
    for ci,sc in enumerate(SCENARIOS):
        for ui,subset in enumerate(["all","affected_only"]):
            if ci==0 and ui==1:
                continue
            ns=int(valid[:,ci,ui].sum())
            for mi,model in enumerate(MODELS):
                base,after=observed[ci,mi,ui]
                b=boot[:,ci,mi,ui]
                lo,hi,n=interval(b[:,1])
                dlo,dhi,dn=interval(100*(b[:,1]-b[:,0]))
                rows.append(dict(scenario=sc,subset=subset,model=model,valid_original_splits=ns,
                                 baseline_f1=base,perturbed_f1=after,f1_ci_lower=lo,f1_ci_upper=hi,
                                 f1_delta_pp=100*(after-base),delta_ci_lower_pp=dlo,delta_ci_upper_pp=dhi,
                                 valid_f1_draws=n,valid_delta_draws=dn))
            if ci==0:
                continue
            for candidate,baseline in PAIRS:
                a,b=MODELS.index(candidate),MODELS.index(baseline)
                orig_a,after_a=observed[ci,a,ui]
                orig_b,after_b=observed[ci,b,ui]
                xa,xb=boot[:,ci,a,ui],boot[:,ci,b,ui]
                absdiff=100*(xa[:,1]-xb[:,1])
                retain=100*((xa[:,1]-xa[:,0])-(xb[:,1]-xb[:,0]))
                alo,ahi,an=interval(absdiff)
                rlo,rhi,rn=interval(retain)
                comparisons.append(dict(scenario=sc,subset=subset,model=candidate,baseline=baseline,
                                        valid_original_splits=ns,
                                        perturbed_f1_difference_pp=100*(after_a-after_b),
                                        perturbed_ci_lower_pp=alo,perturbed_ci_upper_pp=ahi,
                                        retention_advantage_pp=100*((after_a-orig_a)-(after_b-orig_b)),
                                        retention_ci_lower_pp=rlo,retention_ci_upper_pp=rhi,
                                        retention_ci_excludes_zero=bool(rlo>0 or rhi<0),
                                        valid_perturbed_draws=an,valid_retention_draws=rn))
    return pd.DataFrame(rows),pd.DataFrame(comparisons)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replicates",type=int,default=10000)
    args=parser.parse_args()
    require(args.replicates>=100,"At least 100 replicates required")
    OUT.mkdir(parents=True,exist_ok=True)
    counts,valid,groups,audit=load_counts()
    print("Unique held-out template groups:",len(groups),flush=True)
    boot=bootstrap(counts,valid,args.replicates)
    summary,pairs=tables(counts,valid,boot)
    summary.to_csv(OUT/"model_robustness_confidence_intervals.csv",index=False)
    pairs.to_csv(OUT/"paired_robustness_confidence_intervals.csv",index=False)
    audit.to_csv(OUT/"metric_consistency_audit.csv",index=False)
    (OUT/"protocol.json").write_text(json.dumps({
        "replicates":args.replicates,"rng_seed":42,"unique_test_template_groups":len(groups),
        "seeds":SEEDS,"resampling_unit":"union of held-out template groups",
        "estimator":"unweighted mean over fixed split-specific F1 values",
        "interval":"pointwise 95% percentile, conditional on fitted models and splits",
        "affected_only":"same originally affected ads for intact and perturbed predictions; fixed valid seeds",
        "undefined_resamples":"excluded pairwise; valid draw counts reported",
        "multiplicity_adjusted":False,"model_retraining":False,
        "retention_advantage":"candidate F1 change minus baseline F1 change (percentage points)"
    },indent=2),encoding="utf-8")
    primary=pairs[(pairs.subset=="all")&pairs.scenario.isin([SCENARIOS[1],SCENARIOS[6]])]
    print("\nPRIMARY MISSING-FIELD COMPARISONS")
    print(primary[["scenario","model","baseline","perturbed_f1_difference_pp",
                   "perturbed_ci_lower_pp","perturbed_ci_upper_pp","retention_advantage_pp",
                   "retention_ci_lower_pp","retention_ci_upper_pp"]].round(4).to_string(index=False))
    print("\nE29 COMPLETE — conditional paired group bootstrap; pointwise intervals.")

if __name__=="__main__":
    main()
