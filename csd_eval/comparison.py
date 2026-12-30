"""Check the 14 downloaded sets against their original generation records."""
import csv, hashlib, json, math
from pathlib import Path
from statistics import mean

def verify(root, data, cases, index):
    base=root/'Orthogonalization-InstantX-IP-Adapter/results'
    files={'DreamO':root/'dreamo/results/reports/dreambench_plus_scores.json',
           'MegaStyle':root/'megastyle/results_512/scores.json',
           'Kontext':root/'csd_eval/kontext_style_records.json',
           'VIP-Adapter(0.8)':base/'runpod/full/metrics/scores.json'}
    for scale in ['0.5','0.6','0.8','0.9']:
        files[f'IP-Adapter({scale})']=base/(f'dbpp_baseline/scale-{scale}-scores.json' if scale<'0.7' else f'runpod/ablation_20261026/baseline_{scale}/metrics/scores.json')
    for scale in ['0.6','0.9','1.0']:
        files[f'VIP-Adapter({scale})']=base/'runpod/scale_sweep_20261025/metrics/scores.json'
    expected={}
    for method in sorted([*files,'IP-Adapter(0.7)','VIP-Adapter(0.7)','USO']):
        directory=data/method
        if method.endswith('(0.7)'):
            directory=directory/'dreambench_plus'
        if method in files:
            records={s['generated_sha256']:s for s in json.loads(files[method].read_text())['scores'] if s['case_id'] in cases}
        for cid,r in cases.items():
            image=directory/(cid+'.png')
            sha=hashlib.sha256(image.read_bytes()).hexdigest()
            if method=='USO':
                assert sha==index['tgt_image/'+r['id']+'.png']['sha256']
            elif method.endswith('(0.7)'):
                rec=json.loads((data/method/'execution_records/dreambench_plus'/(cid+'.json')).read_text())
                assert rec['png_sha256']==sha and rec['settings']['ip_adapter_scale']==0.7
                assert rec['settings']['condition']==('baseline' if method.startswith('IP') else 'source_target_ssg')
                s=rec['row']
                assert s['image_path'].endswith('/style/'+r['reference_id'].split('/')[-1]+'.jpg')
            else:
                s=records[sha]
                assert s['reference_sha256']==r['reference_sha256'], (method,cid)
            if method!='USO':
                assert (s['case_id'],s['reference_id'],s['target_prompt'])==(cid,r['reference_id'],r['prompt']), (method,cid)
            expected.setdefault(method,{})[cid]=(image,sha)
        print(method,len(expected[method]),'verified',flush=True)
    return expected

if __name__=='__main__':
    from evaluate import ROOT,DATA
    run=next((ROOT/'uso/results/dreambench_plus').glob('uso1024-*'))
    cases={r['case_id']:r for r in map(json.loads,(run/'manifest.jsonl').read_text().splitlines()) if r['category']=='style'}
    verify(ROOT,DATA,cases,json.loads((run/'bundle_index.json').read_text())['members'])
