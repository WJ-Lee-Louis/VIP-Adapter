"""Run from repository root with .venv-flux/bin/python csd_eval/evaluate.py [prepare|modal|local|comparison]."""
import csv, hashlib, io, json, os, sys
from pathlib import Path
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'DreamBench_Plus_images'
METHODS = ['USO','VIP-Adapter(0.8)']
REV = '5bc26a6fb0487f3f00a2a7313135103a005b1b67'
SHA = '40e92fad63a361b8136100cd234c42d401ef9b34ff1748234318929ebcc7e7a1'
URL = f'https://huggingface.co/tomg-group-umd/CSD-ViT-L/resolve/{REV}/pytorch_model.bin?download=true'
CLIP = 'https://raw.githubusercontent.com/openai/CLIP/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py'
CLIP_SHA = '9902cbe5ee90a1da2aa3e6f043e8a23dc1f8831193b963785c9af03d5c7bef2c'

def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def prepare(comparison=False):
    run = ROOT/'uso/results/dreambench_plus/uso1024-dreambench_plus-s42-736623e31bbbb95d'
    cases = [r for r in map(json.loads,(run/'manifest.jsonl').read_text().splitlines()) if r['category']=='style']
    cases.sort(key=lambda r:r['case_id'])
    assert [r['case_id'] for r in cases]==[f'{i}-{j:02}' for i in range(160,180) for j in range(9)]
    index = json.loads((run/'bundle_index.json').read_text())['members']
    pixels, rows = [], []
    def add(path, expected=None):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected and digest != expected:
            raise ValueError(f'Checksum mismatch {path}')
        with Image.open(io.BytesIO(raw)) as im:
            w,h = im.size
            size = (224, int(h*224/w)) if w<h else (int(w*224/h),224)
            x,y = [round((s-224)/2) for s in size]
            pixels.append(im.convert('RGB').resize(size, Image.Resampling.BICUBIC).crop((x,y,x+224,y+224)).tobytes())
        return digest, f'{w}x{h}'
    refs = {}
    for r in cases:
        key = r['reference_id']
        if key not in refs:
            refs[key] = (len(refs), add(ROOT/'flux_kontext/data'/r['reference'],r['reference_sha256'])[0])
        assert refs[key][1]==r['reference_sha256']
    assert len(refs)==20
    if comparison:
        from comparison import verify
        verified=verify(ROOT,DATA,{r['case_id']:r for r in cases},index)
    for method in (verified if comparison else METHODS):
        for i,r in enumerate(cases):
            ref, sha = refs[r['reference_id']]
            assert ref==i//9
            expected = index['tgt_image/'+r['id']+'.png']['sha256'] if method=='USO' else None
            path=DATA/method/(r['case_id']+'.png')
            if comparison:
                path,expected=verified[method][r['case_id']]
            digest,size = add(path,expected)
            rows.append(dict(method=method,case_id=r['case_id'],reference_id=r['reference_id'],
                             style=r['subject_word'],resolution=size,generated_sha256=digest,reference_sha256=sha))
    print(len(refs),'references,',len(rows),'outputs,',len(set(r['generated_sha256'] for r in rows)),'unique outputs',set(r['resolution'] for r in rows),flush=True)
    return b''.join(pixels), rows

def encode(pixels,device,checkpoint,clip_source):
    import torch, time
    from pathlib import Path
    import hashlib
    start = time.monotonic()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    with open(checkpoint,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Invalid CSD checkpoint')
    source = Path(clip_source).read_bytes()
    if hashlib.sha256(source).hexdigest()!=CLIP_SHA:
        raise ValueError('Invalid CLIP implementation')
    model_module = {}
    exec(compile(source,clip_source,'exec'),model_module)
    import numpy as np, argparse
    torch.serialization.add_safe_globals([argparse.Namespace, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
                                          np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType])
    state = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)['model_state_dict']
    state = {k.removeprefix('module.'):v for k,v in state.items()}
    # Official CSD style_output = normalize(backbone(x) @ last_layer_style).
    # Use the built-in visual projection for the identical matrix product.
    weights = {k[9:]:v for k,v in state.items() if k.startswith('backbone.')}
    weights['proj'] = state['last_layer_style']
    with torch.device('meta'):
        model = model_module['VisionTransformer'](224,14,1024,24,16,768)
    model.load_state_dict(weights,strict=True,assign=True)
    model.eval().float().to(device)
    x = torch.frombuffer(bytearray(pixels),dtype=torch.uint8).reshape(-1,224,224,3).permute(0,3,1,2)
    mean = torch.tensor([.48145466,.4578275,.40821073],device=device)[:,None,None]
    std = torch.tensor([.26862954,.26130258,.27577711],device=device)[:,None,None]
    embeddings = []
    with torch.inference_mode():
        for batch in x.split(16):
            out = model((batch.to(device).float()/255-mean)/std)
            embeddings.append(torch.nn.functional.normalize(out,dim=1).cpu())
        z = torch.cat(embeddings)
        assert z.shape==(len(x),768) and (z.norm(dim=1)-1).abs().max()<1e-5
        scores = (z[20:].reshape(-1,20,9,768)*z[:20][None,:,None,:]).sum(-1)
    return scores.flatten().tolist(),dict(device=torch.cuda.get_device_name() if device=='cuda' else device,
            torch=str(torch.__version__),elapsed_seconds=time.monotonic()-start)

def remote(pixels):
    import subprocess
    for k in ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'):
        os.environ.pop(k,None)
    profiles=json.loads(subprocess.check_output([sys.executable,'-m','modal','profile','list','--json']))
    os.environ['MODAL_PROFILE']=next(p['name'] for p in profiles if p['workspace']=='woojin716')
    import modal
    app=modal.App('dreambench-plus-csd-style')
    image=(modal.Image.debian_slim(python_version='3.11').apt_install('curl')
           .pip_install('torch==2.8.0','numpy','pillow==11.3.0')
           .run_commands(f'curl -fsSL --retry 2 "{URL}" -o /csd.bin && echo "{SHA}  /csd.bin" | sha256sum -c -',
                         f'curl -fsSL "{CLIP}" -o /clip_model.py && echo "{CLIP_SHA}  /clip_model.py" | sha256sum -c -'))
    worker=app.function(image=image,gpu='L4',timeout=300,max_containers=1,retries=0,serialized=True)(encode)
    with modal.enable_output(),app.run():
        scores,meta=worker.remote(pixels,'cuda','/csd.bin','/clip_model.py')
        meta['modal_run']='https://modal.com/apps/woojin716/main/'+app.app_id
        return scores,meta

if __name__=='__main__':
    mode=sys.argv[1]
    pixels,rows=prepare(mode=="comparison")
    if mode=='prepare':
        sys.exit()
    if mode in ('modal','comparison'):
        scores,meta=remote(pixels)
        meta['workspace']='woojin716'
    elif mode=='local':
        scores,meta=encode(pixels,'mps','/tmp/vipcsd.bin','/tmp/csd_clip_model.py')
    else:
        raise ValueError(mode)
    dest=ROOT/'csd_eval'/mode
    dest.mkdir(exist_ok=True)
    for row,score in zip(rows,scores,strict=True):
        row['CSD']=score
    save_csv(dest/'per_image.csv',rows)
    meta.update(model='tomg-group-umd/CSD-ViT-L',revision=REV,sha256=SHA,clip=CLIP,
        pillow=pillow_version,preprocess='RGB bicubic shortest side 224, center crop 224, CLIP normalization',
        tf32=False,metric='FP32 cosine similarity, CSD last_layer_style, no rescaling',methods=list(dict.fromkeys(r['method'] for r in rows)))
    (dest/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)
