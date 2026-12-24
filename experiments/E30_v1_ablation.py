from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve, auc, matthews_corrcoef, roc_auc_score)
sys.path.insert(0, str(Path.cwd()))
from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2
OUT = Path('results/E30'); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42,123,2027,3407,5678]

RULES = [f"R{i:02d}" for i in range(1, 9)]
CONFIGS = {
    "G07_Lexical_Knowledge_V1": ["lexical", "knowledge_v1"]
}
CONFIGS.update({
    f"Drop_{rule}": ["lexical", "knowledge_v1"]
    for rule in RULES
})

df = pd.concat([pd.read_csv(f'data/processed/grouped/{s}.csv') for s in ['train','validation','test']],ignore_index=True).sort_values('text_hash').reset_index(drop=True)
assert df.text_hash.is_unique and df.group_id.notna().all()
y = df.fraudulent.to_numpy(); groups = df.group_id.to_numpy(); texts = df.text.fillna('').tolist()
assert set(y)=={0,1}
print('Records:',len(df),'Fraud:',sum(y),'Groups:',len(set(groups)),flush=True)

engine = FraudKnowledgeEngine()
features = pd.DataFrame([
    engine.analyze(t)["features"] for t in texts
]).fillna(0)

assert list(features.columns) == RULES

raw = {"knowledge_v1": features.to_numpy()}
results=[]; audits=[]; selected=[]
for seed in SEEDS:
    print('\nSEED',seed,flush=True)
    folds=[b for _,b in StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=seed).split(df,y,groups)]
    idx={'test':folds[0],'validation':folds[1],'train':np.concatenate(folds[2:])}
    gs=[set(groups[i]) for i in idx.values()]; assert all(not a&b for j,a in enumerate(gs) for b in gs[j+1:])
    for s,i in idx.items():
        assert len(set(y[i]))==2
        audits.append(dict(seed=seed,split=s,records=len(i),fraudulent=int(y[i].sum()),groups=len(set(groups[i])),group_overlap=0))
    pd.concat([df.iloc[i][['text_hash','group_id','fraudulent']].assign(split=s) for s,i in idx.items()]).to_csv(OUT/f'split_{seed}.csv',index=False)
    v=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2,sublinear_tf=True).fit([texts[j] for j in idx['train']])
    feats={'lexical':{s:v.transform([texts[j] for j in i]) for s,i in idx.items()}}
    for name,a in raw.items():
        scaler=StandardScaler().fit(a[idx['train']]); feats[name]={s:csr_matrix(scaler.transform(a[i])) for s,i in idx.items()}
    fitted={}; valrows=[]
    def matrix(parts,s):
        return hstack([
            feats["lexical"][s],
            feats["knowledge_v1"][s][:, parts[2]]
            if len(parts) == 3
            else feats["knowledge_v1"][s]
        ]).tocsr()
    def score(m,x): return m.predict_proba(x)[:,1] if hasattr(m,'predict_proba') else m.decision_function(x)
    def evaluate(name,s,z,t):
        actual=y[idx[s]]; pred=(z>=t).astype(int); p,r,_=precision_recall_curve(actual,z)
        return dict(seed=seed,model=name,split=s,threshold=t,precision=precision_score(actual,pred,zero_division=0),recall=recall_score(actual,pred,zero_division=0),f1=f1_score(actual,pred,zero_division=0),average_precision=average_precision_score(actual,z),pr_auc=auc(r,p),mcc=matthews_corrcoef(actual,pred),roc_auc=roc_auc_score(actual,z))
    for name,parts in CONFIGS.items():
        if name.startswith("Drop_"):
            removed = name.replace("Drop_", "")
            parts = parts + [[
                j for j, rule in enumerate(RULES)
                if rule != removed
            ]]
        m=LinearSVC(class_weight='balanced',random_state=42,dual=False,max_iter=100000) if name.startswith(('G01','G11','G12')) else LogisticRegression(class_weight='balanced',random_state=42,max_iter=10000)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning); m.fit(matrix(parts,'train'),y[idx['train']])
        z=score(m,matrix(parts,'validation')); p,r,t=precision_recall_curve(y[idx['validation']],z); threshold=float(t[np.argmax(2*p[:-1]*r[:-1]/(p[:-1]+r[:-1]+1e-12))]); row=evaluate(name,'validation',z,threshold); valrows.append(row); fitted[name]=(m,parts,threshold)
    winner=max(valrows,key=lambda row:row['f1'])['model']; results.extend(valrows)
    for name,(m,parts,t) in fitted.items():
        z=score(m,matrix(parts,'test')); row=evaluate(name,'test',z,t); results.append(row)
        pd.DataFrame({'text_hash':df.iloc[idx['test']].text_hash.to_numpy(),'group_id':groups[idx['test']],'actual':y[idx['test']],'score':z,'predicted':(z>=t).astype(int)}).to_csv(OUT/f'{seed}_{name}_test.csv',index=False)
        if name==winner: selected.append(row)
        print(name,'test F1',round(row['f1'],4),flush=True)
    pd.DataFrame(results).to_csv(OUT/'all_metrics.csv',index=False); pd.DataFrame(audits).to_csv(OUT/'split_audit.csv',index=False); pd.DataFrame(selected).to_csv(OUT/'validation_selected_models.csv',index=False)
    print('Validation-selected:',winner,flush=True)

res = pd.DataFrame(results)
test = res[res.split == "test"].copy()
assert len(test) == 45

reference = "G07_Lexical_Knowledge_V1"

for seed in SEEDS:
    old = pd.read_csv(
        Path("results/E19") / f"{seed}_{reference}_test.csv"
    ).sort_values("text_hash").reset_index(drop=True)

    new = pd.read_csv(
        OUT / f"{seed}_{reference}_test.csv"
    ).sort_values("text_hash").reset_index(drop=True)

    for col in ["text_hash", "group_id", "actual", "predicted"]:
        assert old[col].equals(new[col]), (seed, col)

    np.testing.assert_allclose(
        old.score, new.score, atol=1e-8, rtol=1e-6
    )

    print("Reference parity passed:", seed)

wide = test.pivot(
    index="seed", columns="model", values="f1"
)

rows = []

for rule in RULES:
    d = 100 * (wide[reference] - wide[f"Drop_{rule}"])

    rows.append({
        "rule": rule,
        "full_f1": wide[reference].mean(),
        "without_rule_f1": wide[f"Drop_{rule}"].mean(),
        "contribution_pp": d.mean(),
        "std_pp": d.std(),
        "wins": int((d > 1e-10).sum()),
        "losses": int((d < -1e-10).sum()),
        "ties": int((d.abs() <= 1e-10).sum())
    })

summary = pd.DataFrame(rows)
summary.to_csv(
    OUT / "rule_effectiveness_summary.csv",
    index=False
)

print(summary.round(4).to_string(index=False))
print("E30 COMPLETE", flush=True)
