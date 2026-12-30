"""V4 training runs. Preserves order of every frozen V3 arm and label assignment."""
import sys
from collections import defaultdict
from v4_env import (np,rows,write_json,sha,read,branch_list,branch_data,
                    checks,task_root,safe_run,unit,BUS,LIV)

def load_data(root,lib,b):
    assert (lib,b) in branch_list()
    k=unit(lib,b)
    ch=branch_data(lib,b)
    assert ch['gate']=='eligible' and ch['second_implementation']['residual_alarms']==0
    bg=rows(lib,b+'_background')
    pairs=rows(lib,b+'_pairs')
    n,m=len(bg),len(pairs)
    assert n==ch['total']['background'] and m==ch['total']['pairs']
    bkeys=[z['case_token'] for z in bg]
    ts={p[c]:(p['t'+c],p['s'+c]) for p in pairs for c in ('a','b')}
    assert len(ts)==2*m and len(set(bkeys))==n and not set(bkeys)&ts.keys()
    assert all(int(z['index'])==j for group in (bg,pairs) for j,z in enumerate(group))
    labels={z['case_token']:int(z['y']) for z in bg}
    labels.update({p[c]:int(p['y']) for p in pairs for c in ['a','b']})
    assert min(sum(labels[x]==h for x in bkeys) for h in [0,1])>=10
    assert [sum(int(q['y'])==h for q in pairs) for h in [0,1]]==[a['pairs'] for a in ch['strata']]
    order=[z['image_token'] for z in bg]+[i for v in ts.values() for i in v]
    assert len(set(order))==len(order)==n+4*m
    with np.load(root/'features'/(k+'.npz'),allow_pickle=False) as data:
        x=data['x']
        assert data['i'].tolist()==order and x.dtype==np.float64 and np.isfinite(x).all()
        assert x.shape==(len(order),6084 if b=='hog' else 512)
        assert np.max(np.abs(np.linalg.norm(x,axis=1)-1))<1e-12
    lookup={a:j for j,a in enumerate(bkeys)}
    image={v:(n+2*j,n+2*j+1) for j,v in enumerate(ts)}
    grouping=[(p['a'],p['b']) for p in pairs]
    return dict(matrix=x,base=bkeys,labels=labels,groups=grouping,ix=lookup,image=image)

def repeated(lib):
    schedules={}
    for kind,total in [('repaired',20),('subset',50),('pseudo',20)]:
        groups=defaultdict(list)
        for q in rows(lib,kind):groups[int(q['r'])].append(q)
        assert sorted(groups)==list(range(1,total+1))
        schedules[kind]=groups
    return schedules

def randomization(d,plan,kind,r):
    bg,labels,groups=d['base'],d['labels'],d['groups']
    if kind=='repaired':
        groups=[(p['a'],p['b']) for p in plan[kind][r]]
        assert all(labels[p['a']]==int(p['y'])==labels[p['b']] for p in plan[kind][r])
    elif kind=='subset':
        bg=[p['case_token'] for p in plan[kind][r]]
        selected=set(bg)
        assert bg==[z for z in d['base'] if z in selected]
    elif kind=='pseudo':
        labels={p['case_token']:int(p['pseudo_label']) for p in plan[kind][r]}
        assert set(labels)==set(d['labels']) and set(labels.values())=={0,1}
    else:assert kind in ('main','swap')
    assert min(sum(labels[k]==h for k in bg) for h in (0,1))>=10
    assert len(groups)==len(d['groups']) and {k for g in groups for k in g}==d['image'].keys()
    assert all(labels[a]==labels[b] and d['labels'][a]==d['labels'][b] for a,b in groups)
    return bg,labels,groups

def precheck(root):
    manifest={}
    for lib,b in branch_list():
        d=load_data(root,lib,b)
        k=unit(lib,b)
        manifest[k]=sha(root/'features'/(k+'.npz'))
        if b=='primary':
            plan=repeated(lib)
            for kind, rounds in plan.items():
                for r in rounds:randomization(d,plan,kind,r)
    # Confirm independent generation under identical single-image transforms.
    for lib in (BUS,LIV):
        pri=load_data(root,lib,'primary')
        for h,b in branch_list():
            if h!=lib or b in ('crop','primary','hog'):continue
            new=load_data(root,h,b)
            for name in new['base']:
                assert np.array_equal(new['matrix'][new['ix'][name]],pri['matrix'][pri['ix'][name]])
            for name in new['image'].keys()&pri['image'].keys():
                assert np.array_equal(new['matrix'][list(new['image'][name])],pri['matrix'][list(pri['image'][name])])
    write_json(root/'logs/features.json',manifest)
    print('PASS: independent branch features, source order, roles, membership and input checks for all 10 branches.',flush=True)

def estimate(d,plan,kind,r,controls=False):
    # Always call the prespecified solver. It starts at zero and returns
    # only after the full unpenalized-intercept gradient also passes tolerance.
    from solver import logit
    bg,labels,groups=randomization(d,plan,kind,r)
    xx=d['matrix']
    n,m=len(bg),len(groups)
    X=np.empty((n+1,xx.shape[1]),dtype=np.float64)
    X[:n]=xx[[d['ix'][k] for k in bg]]
    yb=np.empty(n+1,dtype=np.float64)
    yb[:n]=[labels[k] for k in bg]
    y=np.array([[labels[a],labels[b]] for a,b in groups],dtype=np.float64)
    rev=int(kind=='swap')
    test=np.array([[d['image'][a][rev],d['image'][b][rev]] for a,b in groups])
    donor=np.array([[d['image'][a][1-rev],d['image'][b][1-rev]] for a,b in groups])
    assert not np.intersect1d(test,donor).size and len(np.unique(test))==len(np.unique(donor))==2*m
    # In the fixed feature matrix background rows precede all paired rows.
    assert min(int(test.min()),int(donor.min()))>=len(d['base'])
    arms=np.empty((m,2,2))
    baseline=None
    if kind=='main':
        baseline=logit(X[:n],yb[:n],xx[test.flatten()]).reshape(m,2)
        assert np.isfinite(baseline).all()
    count=[0,0]
    maxref=maxidentical=0.
    for j in range(m):
        t=xx[test[j]]
        h=int(y[j,0])
        yb[-1]=h
        def fit(c):
            X[-1]=xx[donor[j,c]]
            return logit(X,yb,t)
        arms[j,0]=fit(0)
        arms[j,1]=fit(1)
        if controls and count[h]<5:
            ref=np.stack([fit(0),fit(1)])
            dupe=np.stack([fit(0),fit(0)])
            maxref=max(maxref,float(np.max(np.abs(arms[j]-ref))))
            maxidentical=max(maxidentical,float(np.max(np.abs(dupe[0]-dupe[1]))),
                             float(np.max(np.abs((dupe[0]-h)**2-(dupe[1]-h)**2))))
            assert maxref<=1e-10 and maxidentical<=1e-10
            count[h]+=1
    assert not controls or count==[5,5]
    assert np.isfinite(arms).all() and np.all((arms>=0)&(arms<=1))
    p1=arms[:,[0,1],[0,1]]
    p0=arms[:,[1,0],[0,1]]
    raw=dict(y=y,p0=p0,p1=p1,a=np.array([x[0] for x in groups]),b=np.array([x[1] for x in groups]),
             arm_a=arms[:,0],arm_b=arms[:,1])
    if baseline is not None:raw['pb']=baseline
    info=dict(kind=kind,round=r,n_bg=n,pairs=m,fits=2*m+int(baseline is not None)+4*sum(count),
              control_pairs=sum(count),max_probability_replay=maxref,max_zero_control=maxidentical)
    return raw,info

def jobs():
    # Independent repetitions, not additional subjects. Every fit is single-threaded.
    result=[(l,b,'main',0) for l,b in branch_list()]
    for lib in [BUS,LIV]:
        for kind,n in [('swap',1),('repaired',20),('pseudo',20),('subset',50)]:
            result.extend((lib,'primary',kind,r) for r in range(1,n+1))
    return result
def stem(lib,b,kind,r):
    return unit(lib,b) if kind=='main' else f'{lib}_{kind}_{r:02d}'

def fit_worker(root,index,nworker):
    import solver as frozen
    frozen.torch.set_num_threads(1)
    frozen.torch.set_num_interop_threads(1)
    frozen.torch.use_deterministic_algorithms(True)
    frozen.torch.manual_seed(20261230)
    assert frozen.P['gradient_limit']==1.e-8
    schedules={l:repeated(l) for l in (BUS,LIV)}
    feat_sha=read(root/'logs/features.json')
    active=None
    todo=jobs()[index::nworker]
    for j,(lib,b,kind,r) in enumerate(todo,1):
        key=unit(lib,b)
        if key!=active:
            assert sha(root/'features'/(key+'.npz'))==feat_sha[key]
            data=load_data(root,lib,b)
            active=key
        if j==1 or j%5==0:checks(root)
        raw,info=estimate(data,schedules[lib],kind,r,controls=(b=='primary' and kind=='main'))
        tag=stem(lib,b,kind,r)
        target=root/'predictions'/(tag+'.npz')
        with target.open('xb') as f:np.savez(f,**raw)
        write_json(root/'logs'/(tag+'.json'),dict(lib=lib,branch=b,**info,sha256=sha(target)))
        if j%5==0 or j==len(todo):
            print('FIT CHECKPOINT',index,j,len(todo),flush=True)
def main():
    root=task_root(sys.argv[1])
    if sys.argv[2]=='check':precheck(root)
    else:fit_worker(root,int(sys.argv[2]),int(sys.argv[3]))
if __name__=='__main__':safe_run(main)
