"""Prespecified gray hashes and technical QC. No predictors, learned features or labels in hashes."""
from collections import Counter, defaultdict
import io
from PIL import Image
from v3_source import valid, bytes_sha
import numpy as np
from scipy.fft import dctn
import struct


def gray(a,w,h):return np.asarray(a.resize((w,h),Image.Resampling.LANCZOS))


def bits(b):return int.from_bytes(np.packbits(b.ravel(),bitorder='big').tobytes(),'big')>>((-b.size)%8)


def dh(a):
    v=gray(a,9,8)
    return bits(v[:,1:]>v[:,:-1])


def ph(a):
    d=dctn(gray(a,32,32).astype('float64'),type=2,norm='ortho')[:8,:8].ravel()[1:]
    return bits(d>np.median(d))


def pixel_record(b):
    with Image.open(io.BytesIO(b)) as a:
        a.load()
        assert valid(a)
        w,h=a.size
        rgb=a.convert('RGB')
        native=bytes_sha(struct.pack('>II',w,h)+rgb.tobytes())
        x=rgb.convert('L')
        c=x.crop((w//10,h//10,w-w//10,h-h//10))
        return dict(raw=bytes_sha(b),rgb=native,inp=bytes_sha(gray(x,224,224).tobytes()),dh=dh(x),ph=ph(x),
                    crop=bytes_sha(gray(c,224,224).tobytes()),cdh=dh(c))


def image_headers(z,g):
    out={}
    for paths in g.values():
        for n in paths:
            with Image.open(io.BytesIO(z.read(n))) as im:
                w,h=im.size
                assert im.format in {'PNG','JPEG'} and im.mode in {'RGB','L','P'} and w>0 and h>0
                out[n]=(w,h,im.format,im.mode)
    return out


def geometry(groups,labels,headers):
    by_class=[]
    for y in [0,1]:
        cs=[ns for k,ns in groups.items() if labels[k]==y]
        ims=[headers[n] for ns in cs for n in ns]
        shapes=Counter(f'{w}x{h}' for w,h,f,m in ims)
        correct=[sum(int((headers[n][0]==headers[n][1])==bool(y)) for n in ns) for ns in cs]
        by_class.append(dict(y=y,cases=len(cs),images=len(ims),sizes=dict(sorted(shapes.items())),
            square=sum(w==h for w,h,f,m in ims),formats=dict(Counter(x[2] for x in ims)),
            modes=dict(Counter(x[3] for x in ims)),square_rule_correct=sum(correct),
            square_rule_case_sum=sum(v/len(ns) for v,ns in zip(correct,cs))))
    ims=sum(x['images'] for x in by_class)
    cases=sum(x['cases'] for x in by_class)
    numerator=sum(x['square_rule_correct'] for x in by_class)
    return dict(classes=by_class,shared_sizes=len(set(by_class[0]['sizes'])&set(by_class[1]['sizes'])),
        square_rule_image_correct=numerator,images=ims,cases=cases,
        square_rule_case_weighted=sum(x['square_rule_case_sum'] for x in by_class)/cases if cases else None,
        full_separation=bool(ims and numerator in (0,ims) and all(x['cases'] for x in by_class)))


def graph(chosen,rec,branch):
    """Evaluate all unordered image pairs before excluding either endpoint."""
    paths=[n for t in chosen.values() for n in t]
    owners={n:k for k,t in chosen.items() for n in t}
    n=len(paths)
    assert len(owners)==n and set(paths)==set(rec)
    def col(field):return [rec[p][field] for p in paths]
    reasons=defaultdict(list)
    for field in ['raw','rgb','inp']+(['crop'] if branch=='crop' else []):
        seen=defaultdict(list)
        for i,digest in enumerate(col(field)):
            for j in seen[digest]:reasons[j,i].append(field)
            seen[digest].append(i)
    thresholds={'dh':8 if branch=='strict' else 4}
    if branch=='strict':thresholds['ph']=6
    if branch=='crop':thresholds['cdh']=4
    for f,dist in thresholds.items():
        a=np.array(col(f),dtype=np.uint64)
        for i in range(0,n,128):
            diff=np.bitwise_count(a[i:i+128,None]^a[None,:])
            rows,cols=np.nonzero(diff<=dist)
            for r,c in zip(rows.tolist(),cols.tolist()):
                if i+r<c:reasons[i+r,c].append(f)
    within=set()
    across=set()
    edges=[]
    for (i,j),flags in sorted(reasons.items()):
        p,q=paths[i],paths[j]
        u,v=owners[p],owners[q]
        if u==v:within.add(u)
        else:across.update([u,v])
        edges.append((p,q,int(u==v),'+'.join(flags),(rec[p]['dh']^rec[q]['dh']).bit_count(),
                      (rec[p]['ph']^rec[q]['ph']).bit_count(),(rec[p]['cdh']^rec[q]['cdh']).bit_count()))
    tally={}
    for state in (0,1):
        flags=[e[3] for e in edges if e[2]==state]
        tally['within' if state else 'across']=dict(total=len(flags),by_rule=dict(Counter(f for s in flags for f in s.split('+'))))
    return within,across,edges,dict(screened_images=n,comparisons=n*(n-1)//2,
             both_types_cases=len(within&across),alarms=tally)
