from pathlib import Path

source = Path("experiments/E19_repeated_grouped.py")
target = Path("experiments/E20_random_split.py")

code = source.read_text(encoding="utf-8-sig")

replacements = [
    (
        "from sklearn.model_selection import StratifiedGroupKFold",
        "from sklearn.model_selection import StratifiedKFold"
    ),
    (
        "Path('results/E19')",
        "Path('results/E20')"
    ),
    (
        "StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=seed).split(df,y,groups)",
        "StratifiedKFold(n_splits=7,shuffle=True,random_state=seed).split(df,y)"
    ),
    (
        "    gs=[set(groups[i]) for i in idx.values()]; assert all(not a&b for j,a in enumerate(gs) for b in gs[j+1:])",
        """    gs = {s: set(groups[i]) for s, i in idx.items()}
    train_groups = gs['train']
    test_overlap = gs['test'] & train_groups
    exposed = np.isin(groups[idx['test']], list(train_groups))
    print('Test groups overlapping training:', len(test_overlap), flush=True)
    print('Test records exposed:', int(exposed.sum()), flush=True)
    assert len(np.unique(np.concatenate(list(idx.values())))) == len(df)"""
    ),
    (
        "group_overlap=0",
        "group_overlap=len(set(groups[i]) & set(groups[np.concatenate([j for k,j in idx.items() if k!=s])])),train_group_overlap=len(set(groups[i]) & train_groups) if s!='train' else 0,records_exposed_to_train=int(np.isin(groups[i],list(train_groups)).sum()) if s!='train' else 0"
    ),
    (
        "OUT/'grouped_summary.csv'",
        "OUT/'random_summary.csv'"
    ),
    (
        "E19 COMPLETE",
        "E20 COMPLETE"
    )
]

for old, new in replacements:
    assert code.count(old) == 1, f"Unexpected source: {old}"
    code = code.replace(old, new)

compile(code, str(target), "exec")
target.write_text(code, encoding="utf-8")

print("E20 script created successfully.")
print("Original E19 script preserved.")
