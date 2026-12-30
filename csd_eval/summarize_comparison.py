"""Aggregate the comparison, recheck the full set and reproduce the previous run."""
import csv, json, math
from statistics import mean
from evaluate import ROOT, save_csv

dest=ROOT/'csd_eval/comparison'
old=ROOT/'csd_eval/modal'
meta=json.loads((dest/'run.json').read_text())
previous=json.loads((old/'run.json').read_text())
for k in ('revision','sha256','clip','tf32','preprocess','metric','torch','pillow'):
    assert meta[k]==previous[k],k
methods=meta['methods']
ids=[f'{i}-{j:02}' for i in range(160,180) for j in range(9)]
with (dest/'per_image.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(methods)==14 and len(rows)==2520
scores={}
for i,method in enumerate(methods):
    group=rows[i*180:(i+1)*180]
    assert [r['case_id'] for r in group]==ids
    assert len({r['generated_sha256'] for r in group})==180
    for j,row in enumerate(group):
        assert row['method']==method and row['reference_id']==f'dreambench_plus/style/{j//9:02}'
        assert row['reference_sha256']==rows[j//9*9]['reference_sha256']
        assert -1<=float(row['CSD'])<=1
        scores[method,row['case_id']]=row
assert len({r['reference_sha256'] for r in rows})==20
diffs=[]
with (old/'per_image.csv').open() as f:
    for row in csv.DictReader(f):
        new=scores[row['method'],row['case_id']]
        assert all(row[k]==new[k] for k in row if k!='CSD')
        diffs.append(abs(float(new['CSD'])-float(row['CSD'])))
print('prior run',len(diffs),max(diffs))
assert len(diffs)==360 and max(diffs)<1e-5
paired=[dict(case_id=cid,reference_id=rows[i]['reference_id'],style=rows[i]['style'],
             **{m:float(scores[m,cid]['CSD']) for m in methods}) for i,cid in enumerate(ids)]
styles=[dict(reference_id=paired[i]['reference_id'],style=paired[i]['style'],cases=9,
             **{m:mean(p[m] for p in paired[i:i+9]) for m in methods}) for i in range(0,180,9)]
summary=[]
for m in methods:
    avg=mean(p[m] for p in paired)
    assert math.isclose(avg,mean(p[m] for p in styles),abs_tol=1e-12)
    summary.append(dict(method=m,cases=180,references=20,resolution=scores[m,ids[0]]['resolution'],CSD=avg))
summary.sort(key=lambda r:-r['CSD'])
save_csv(dest/'summary.csv',summary)
save_csv(dest/'paired.csv',paired)
save_csv(dest/'by_style.csv',styles)
(dest/'validation.json').write_text(json.dumps(dict(methods=len(methods),cases=len(rows),
    unique_png_hashes=len({r['generated_sha256'] for r in rows}),references=20,
    prior_rows_checked=len(diffs),prior_max_abs_difference=max(diffs)),indent=2)+'\n')
print((dest/'summary.csv').read_text())
