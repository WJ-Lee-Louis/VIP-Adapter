"""Aggregate CSD by paired case and reference. Run after evaluate.py."""
import csv, math
from statistics import mean
from evaluate import ROOT, METHODS, save_csv

dest=ROOT/'csd_eval/modal'
with (dest/'per_image.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==360
pairs=[]
for a,b in zip(rows[:180],rows[180:],strict=True):
    assert [a['method'],b['method']]==METHODS
    keys=['case_id','reference_id','style','reference_sha256']
    assert all(a[k]==b[k] for k in keys)
    x,y=float(a['CSD']),float(b['CSD'])
    assert -1<=x<=1 and -1<=y<=1
    pairs.append(dict(case_id=a['case_id'],reference_id=a['reference_id'],style=a['style'],
                      USO=x,VIP_Adapter_0_8=y,VIP_minus_USO=y-x))
assert len({p['case_id'] for p in pairs})==180
save_csv(dest/'paired.csv',pairs)

def compare(group):
    return dict(cases=len(group),USO=mean(p['USO'] for p in group),
                VIP_Adapter_0_8=mean(p['VIP_Adapter_0_8'] for p in group),
                VIP_minus_USO=mean(p['VIP_minus_USO'] for p in group),
                USO_wins=sum(p['VIP_minus_USO']<0 for p in group),
                VIP_wins=sum(p['VIP_minus_USO']>0 for p in group))

styles=[]
for ref in sorted(set(p['reference_id'] for p in pairs)):
    group=[p for p in pairs if p['reference_id']==ref]
    assert len(group)==9
    styles.append(dict(reference_id=ref,style=group[0]['style'],**compare(group)))
assert len(styles)==20
overall=compare(pairs)
for k in ('USO','VIP_Adapter_0_8','VIP_minus_USO'):
    assert math.isclose(overall[k],mean(p[k] for p in styles),abs_tol=1e-10)
overall['VIP_style_wins']=sum(p['VIP_minus_USO']>0 for p in styles)
overall['USO_style_wins']=sum(p['VIP_minus_USO']<0 for p in styles)
save_csv(dest/'by_style.csv',styles)
save_csv(dest/'summary.csv',[overall])
print(overall)
