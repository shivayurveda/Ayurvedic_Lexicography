"""Agreement between the consolidated Sanskrit rating and the Ayurveda rating (Table 10).
Usage: python analyse_agreement.py sanskrit.xlsx ayurveda.xlsx"""
import sys
import pandas as pd

def load(path):
    return pd.read_excel(path, sheet_name="Random_100").set_index("id")

def kappa(a, b):
    po = (a == b).mean()
    pe = sum((a == k).mean() * (b == k).mean() for k in set(a) | set(b))
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0

s, a = load(sys.argv[1]), load(sys.argv[2])
for col, binary in [("L2 judgement", True), ("L1 wording vs print", True),
                    ("L1 verse number vs print", False)]:
    both = pd.concat([s[col], a[col]], axis=1, keys=["s", "a"]).dropna()
    if binary:  # correct/identical against everything else
        both = both.isin(["correct", "identical"])
    po, k = kappa(both.s, both.a)
    print(f"{col}: n={len(both)}, agreement={100*po:.1f}%, kappa={k:.2f}")
