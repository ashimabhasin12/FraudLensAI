import csv,json,re,sys,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.knowledge_engine import FraudKnowledgeEngine
from src.knowledge_engine_v2 import FraudKnowledgeEngineV2
v1=FraudKnowledgeEngine()
v2=FraudKnowledgeEngineV2()
sources=list(csv.DictReader((ROOT/'knowledge_base/source_registry.csv').open(encoding='utf-8-sig')))
mapping=list(csv.DictReader((ROOT/'knowledge_base/rule_provenance.csv').open(encoding='utf-8-sig')))
sid={r['source_id'] for r in sources}
ids=[r['id'] for r in v1.rules+v2.rules]
mapped=[k for r in mapping for k in r['rule_ids'].split(';')]
assert len(ids)==len(set(ids)) and Counter(ids)==Counter(mapped)
assert all(set(r['source_ids'].split(';')) <= sid for r in mapping)
# One constructed positive probe per regex (not real-world test data).
probes={
'K01':['Pay a fee.','Registration fee.','Payment required.'],
'K02':['Your personal bank account will receive payments.','Receive money for commission.','Deposit a check.'],
'K03':['Guaranteed income.','Easy money.','Earn daily with no experience.','Get rich.'],
'K04':['No interview.','Guaranteed employment.','Hired without an interview.'],
'K05':['Apply today.','Limited positions.','Urgent hiring.'],
'K06':['Send your passport.','Bank password.'],
'K07':['Contact us on Telegram.','WhatsApp interview.'],
'K08':['Reship the packages.','Receive packages and forward them.'],
'K09':['No previous experience required.','Everyone can apply.','No qualifications required.'],
'K10':['Work from home.','Part-time for extra cash.','Home-based opportunity.']}
rows=[]
for r in v1.rules:
 for i,phrase in enumerate(r['patterns'],1):
  raw = (v1.analyze(phrase)['features'][r['id']]==1)
  rows.append([r['id'],i,phrase,phrase,'literal phrase and category output',raw])
for r in v2.rules:
 for i,(pat,probe) in enumerate(zip(r['patterns'],probes[r['id']]),1):
  raw=bool(re.search(pat,probe.lower(),re.I))
  engine=v2.analyze(probe)['features'][r['id']]==1
  rows.append([r['id'],i,pat,probe,'regex and category output',raw and engine])
 assert len(probes[r['id']])==len(r['patterns'])
assert len(rows)==68
out=ROOT/'results/provenance_generated'
out.mkdir(parents=True,exist_ok=True)
with (out/'pattern_implementation_checks.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['rule_id','pattern_index','pattern','synthetic_positive_probe','check','passed']);w.writerows(rows)
print('Pattern positives:',sum(row[-1] for row in rows),'/',len(rows))
assert all(row[-1] for row in rows)
from importlib import import_module
edgecases=[
('Clean control','A professional engineering position at a verified employer.','K01',0,'No payment language'),
('Negation suppression','Never pay a registration fee.','K01',0,'Preceding never; local negation rule'),
('Negation limitation','No registration fee is required.','K01',1,'No is not covered by the prefix rule'),
('Benign urgency','Apply today to our graduate internship.','K05',1,'Ordinary deadline is not fraud'),
('Benign remote','Work from home for our established software company.','K10',1,'Remote status alone is not fraud'),
('Benign entry-level','No experience required.','K09',1,'Entry-level eligibility alone is not fraud'),
('Benign logistics','Reship the packages as part of our warehouse duties.','K08',1,'Logistics context can be legitimate'),
('Benign authorized financial duty','Deposit a check at the company bank.','K02',1,'Cheque handling may be legitimate'),
('Benign interview channel','Contact us on WhatsApp for an interview.','K07',1,'Messaging application alone is not fraud'),
('Benign compensation','Unlimited earnings with commission.','K03',1,'Legitimate commission jobs may use earnings claims'),
('Benign post-hire identity','Send your passport after verified onboarding.','K06',1,'The pattern does not check hiring stage'),
('Benign rapid decision','Guaranteed employment in an internal program.','K04',1,'Pattern does not verify context'),
('Interaction remote/low barrier','Work from home. No experience required.','I01_remote_low_barrier',1,'Conjunction of K09 and K10'),
('Interaction payment/pressure','Pay a fee. Apply today.','I02_payment_pressure',1,'Conjunction of K01 and K05'),
('Interaction unofficial/sensitive','Contact us on Telegram. Send your passport.','I03_unofficial_sensitive',1,'Conjunction of K07 and K06'),
('Interaction compensation/low barrier','Guaranteed income. No experience required.','I04_income_low_barrier',1,'Conjunction of K03 and K09')]
with (out/'edge_case_checks.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','synthetic_text','feature','expected_current_behavior','observed','matches_expectation','interpretation'])
 for name,t,rule,exp,why in edgecases:
  obs=v2.analyze(t)['features'][rule];w.writerow([name,t,rule,exp,obs,exp==obs,why])
  assert exp==obs,(name,obs,exp)
print('Edge behavior probes:',len(edgecases),'/',len(edgecases))
features=list(v2.analyze('Example')['features'])
assert len(features)==20
with (out/'feature_names.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['feature']);w.writerows([[v] for v in features])
print('Feature totals:',Counter(x[0] for x in features))
print('Rule mapping coverage:',len(mapped),'/',len(ids),'entries; source count:',len(sid),'status:',Counter(r['evidence_status'] for r in mapping))
