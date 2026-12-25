"""Export calibrated risk per eligible request and conditional coverage."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from blind_report import csv_write
from fit4060 import load,save

def export(out):
    rows=[]
    for key,w in load(out/'predictions.json')['waves'].items():
        for s,m in zip(w['specs'],w['arms']['combined']['risk'],strict=True):
            if m['available']:
                rows.append(dict(wave=key,session=s['session'],turn=s['turn'],
                                 max_prefix=m['available'],prob_loss=m['loss'],prob_full_miss=m['miss'],
                                 expected_hits=m['expected'],hit_pmf=json.dumps(m['pmf'])))
    csv_write(out/'prefix-risk.csv',rows)
    with (out/'ablation.csv').open() as f:
        records=list(csv.DictReader(f))
    results={}
    for model in sorted({r['arm'] for r in records}):
        group=[r for r in records if r['arm']==model]
        nonzero=[r for r in group if float(r['width'])>0]
        results[model]=dict(nonzero=len(nonzero),covered=sum(int(r['inside']) for r in nonzero),
                           width=mean(float(r['width']) for r in nonzero) if nonzero else None)
    save(out/'conditional.json',results)
if __name__=='__main__':
    export(Path(sys.argv[1]))
