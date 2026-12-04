"""Same-crop OCR retry baseline (paper Sec. 6.1): accept the first-pass OCR date when the headset OCR port (desktop x86 build)
rerun on the same enlarged x2 crop the VLM would read agrees; compare with OCR repeat and the cross-check, strict scoring.
Needs the OCR port (onloc_dump_x86 + ONNX models) and the saved crops; set OCR_LOC and CAPTURES. Run from the repo root.
"""
from pathlib import Path
from collections import Counter
import json,sys,subprocess,statistics as st
sys.path.insert(0,'policies')
import real_eval as re_
import replay_time as rt
home=Path.home()
import os
ocr=Path(os.environ.get('OCR_LOC',home/'qwen/phone_bench/ocr_loc'))
root=Path(os.environ.get('CAPTURES',home/'qwen/phone_bench/questcap_captures/pilot2'))
hv={x['image']:x for x in map(json.loads, rt.VLM.open())}
def result(a,t):
    return rt.strict(re_.outcome(a,t),a,t)
def run(tier):
    opt=tier=='v5'
    re_.L=re_.SET/('clips' if opt else 'clips_ppocrv6/tiny')
    local=root/('loc' if opt else 'loc_v6/tiny')
    paths=[]; out={}
    for p in sorted(re_.TRUTH):
        if p<'p004':continue
        for c in 'abdc':
            d=f'{p}_{c}_rot0'
            keys=sorted(json.loads((re_.L/d/'reads_cap1024.json').read_text()))[:7]
            frames=rt.clip_frames(p,c,hv,{})
            for f,m in zip(keys,frames):
                m['v']=m['vlm']
                if m['ocr']!=rt.rp.NONE:
                    m['row']=len(paths)
                    paths.append(local/d/'x2'/f)
            out[p,c]=frames
    det,rec,dic=('PP-OCRv5_mobile_det','latin_PP-OCRv5_mobile_rec','latin_dict') if opt else ('PP-OCRv6_tiny_det','PP-OCRv6_tiny_rec','v6tiny_dict')
    rows=subprocess.run([ocr/'onloc_dump_x86',ocr/(det+'.onnx'),ocr/(rec+'.onnx'),ocr/(dic+'.txt'),'/dev/stdin','/dev/stdout','','2'],input=''.join(f'{x}\n' for x in paths),capture_output=True,encoding='utf-8',check=True)
    records=[l.split('\t',8) for l in rows.stdout.split('\n') if l]
    assert len(records)==len(paths), (len(records),len(paths),rows.stderr[:300])
    assert all(r[0]==x.name for r,x in zip(records,paths))
    def date(r):
        return tuple(int(k) if k.isdigit() else None for k in r[2].split('-')) if r[2]!='NONE' else rt.rp.NONE
    cnt={k:Counter() for k in ('retry','vlm','repeat')}; joint=Counter()
    for (p,c),frames in out.items():
        ground=None if c=='c' else tuple(re_.TRUTH[p])
        a='abstain'
        for f in frames:
            if 'row' in f and f['ocr']==date(records[f['row']]):
                a=f['ocr']
                break
        res={}
        for k,b in {'retry':a,'vlm':rt.ocr_confirmed_skip(frames)[0],'repeat':rt.ocr_until2(frames)[0]}.items():
            res[k]=result(b,ground)
            cnt[k][res[k]]+=1
        joint[res['vlm']=='correct',res['retry']=='correct']+=1
    print(tier,len(paths),[sum(float(r[i]) for i in (5,6,7)) for r in records[:2]],'desktop med ms',st.median(sum(float(r[i]) for i in (5,6,7)) for r in records))
    for k,c in cnt.items(): print(k,[c[i] for i in ('correct','wrong','false')])
    print('strict correct joint',dict(joint),flush=True)
for t in ('v5','v6tiny'):
    run(t)
