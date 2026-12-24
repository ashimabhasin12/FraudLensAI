from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve, auc, matthews_corrcoef, roc_auc_score)
sys.path.insert(0, str(Path.cwd()))
from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2
OUT = Path('results/E20'); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42,123,2027,3407,5678]
CONFIGS = {'G01_Linear_SVM':['lexical'],'G02_Logistic_Regression':['lexical'],'G03_Semantic':['semantic'],'G04_Knowledge_V1':['knowledge_v1'],'G05_Knowledge_V2':['knowledge_v2'],'G06_Lexical_Semantic':['lexical','semantic'],'G07_Lexical_Knowledge_V1':['lexical','knowledge_v1'],'G08_Lexical_Knowledge_V2':['lexical','knowledge_v2'],'G09_Hybrid_V1':['lexical','semantic','knowledge_v1'],'G10_Hybrid_V2':['lexical','semantic','knowledge_v2'],'G11_SVM_Knowledge_V2':['lexical','knowledge_v2'],'G12_SVM_Full_V2':['lexical','semantic','knowledge_v2']}
df = pd.concat([pd.read_csv(f'data/processed/grouped/{s}.csv') for s in ['train','validation','test']],ignore_index=True).sort_values('text_hash').reset_index(drop=True)
assert df.text_hash.is_unique and df.group_id.notna().all()
y = df.fraudulent.to_numpy(); groups = df.group_id.to_numpy(); texts = df.text.fillna('').tolist()
assert set(y)=={0,1}
print('Records:',len(df),'Fraud:',sum(y),'Groups:',len(set(groups)),flush=True)
encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cuda' if torch.cuda.is_available() else 'cpu')
semantic = csr_matrix(encoder.encode(texts,batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True))
raw = {name:pd.DataFrame([engine.analyze(t)['features'] for t in texts]).fillna(0).to_numpy() for name,engine in [('knowledge_v1',FraudKnowledgeEngine()),('knowledge_v2',FraudKnowledgeEngineV2())]}
results=[]; audits=[]; selected=[]
for seed in SEEDS:
    print('\nSEED',seed,flush=True)
    folds=[b for _,b in StratifiedKFold(n_splits=7,shuffle=True,random_state=seed).split(df,y)]
    idx={'test':folds[0],'validation':folds[1],'train':np.concatenate(folds[2:])}
    gs = {s: set(groups[i]) for s, i in idx.items()}
    train_groups = gs['train']
    test_overlap = gs['test'] & train_groups
    exposed = np.isin(groups[idx['test']], list(train_groups))
    print('Test groups overlapping training:', len(test_overlap), flush=True)
    print('Test records exposed:', int(exposed.sum()), flush=True)
    assert len(np.unique(np.concatenate(list(idx.values())))) == len(df)
    for s,i in idx.items():
        assert len(set(y[i]))==2
        audits.append(dict(seed=seed,split=s,records=len(i),fraudulent=int(y[i].sum()),groups=len(set(groups[i])),group_overlap=len(set(groups[i]) & set(groups[np.concatenate([j for k,j in idx.items() if k!=s])])),train_group_overlap=len(set(groups[i]) & train_groups) if s!='train' else 0,records_exposed_to_train=int(np.isin(groups[i],list(train_groups)).sum()) if s!='train' else 0))
    pd.concat([df.iloc[i][['text_hash','group_id','fraudulent']].assign(split=s) for s,i in idx.items()]).to_csv(OUT/f'split_{seed}.csv',index=False)
    v=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2,sublinear_tf=True).fit([texts[j] for j in idx['train']])
    feats={'lexical':{s:v.transform([texts[j] for j in i]) for s,i in idx.items()},'semantic':{s:semantic[i] for s,i in idx.items()}}
    for name,a in raw.items():
        scaler=StandardScaler().fit(a[idx['train']]); feats[name]={s:csr_matrix(scaler.transform(a[i])) for s,i in idx.items()}
    fitted={}; valrows=[]
    def matrix(parts,s): return hstack([feats[p][s] for p in parts]).tocsr()
    def score(m,x): return m.predict_proba(x)[:,1] if hasattr(m,'predict_proba') else m.decision_function(x)
    def evaluate(name,s,z,t):
        actual=y[idx[s]]; pred=(z>=t).astype(int); p,r,_=precision_recall_curve(actual,z)
        return dict(seed=seed,model=name,split=s,threshold=t,precision=precision_score(actual,pred,zero_division=0),recall=recall_score(actual,pred,zero_division=0),f1=f1_score(actual,pred,zero_division=0),average_precision=average_precision_score(actual,z),pr_auc=auc(r,p),mcc=matthews_corrcoef(actual,pred),roc_auc=roc_auc_score(actual,z))
    for name,parts in CONFIGS.items():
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
metrics=['precision','recall','f1','average_precision','pr_auc','mcc','roc_auc']
res=pd.DataFrame(results); test=res[res.split=='test']; summary=test.groupby('model')[metrics].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary.to_csv(OUT/'random_summary.csv'); pd.DataFrame(selected)[metrics].agg(['mean','std']).to_csv(OUT/'selection_policy_summary.csv')
wide=test.pivot(index='seed',columns='model',values='f1'); pd.DataFrame({'G07_minus_G02':wide['G07_Lexical_Knowledge_V1']-wide['G02_Logistic_Regression']}).to_csv(OUT/'paired_f1_differences.csv')
print(summary.round(4).to_string()); print('E20 COMPLETE',flush=True)
