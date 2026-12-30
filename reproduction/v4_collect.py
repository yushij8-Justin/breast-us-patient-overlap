"""Fail closed on incomplete runs. Only aggregate numbers are exported."""
import csv,math
from collections import defaultdict
from v4_env import (np,A,rows,read,sha,branch_data,branch_list,checks,BUS,LIV)
from v4_fit import jobs,stem
from v4_stats import summarize,repeat_summary
from v4_verify import verify

def write_table(path,data):
    assert len(data)>0 and all(set(d)==set(data[0]) for d in data)
    with path.open('x',newline='',encoding='utf8') as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        for row in data:
            for v in row.values():
                if isinstance(v,float):assert math.isfinite(v)
            writer.writerow(row)

def audit_prediction(lib,b,kind,r,folder,ledger,staged):
    tag=stem(lib,b,kind,r)
    path=folder/'predictions'/(tag+'.npz')
    meta=read(folder/'logs'/(tag+'.json'))
    assert sha(path)==meta['sha256']
    assert (meta['lib'],meta['branch'],meta['kind'],meta['round'])==(lib,b,kind,r)
    assert meta['max_probability_replay']<=1e-10 and meta['max_zero_control']<=1e-10
    group=staged[lib,'repaired',r] if kind=='repaired' else ledger[lib,b]
    total=branch_data(lib,b)['total']
    n_bg=len(staged[lib,'subset',r]) if kind=='subset' else total['background']
    assert meta['pairs']==len(group)==total['pairs'] and n_bg==meta['n_bg']
    assert meta['control_pairs']==(10 if b=='primary' and kind=='main' else 0)
    assert meta['fits']==len(group)*2+(kind=='main')+4*meta['control_pairs']
    with np.load(path,allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    m=len(group)
    for key in ('a','b'):
        assert raw[key].tolist()==[p[key] for p in group]
    if kind=='pseudo':
        lookup={q['case_token']:int(q['pseudo_label']) for q in staged[lib,'pseudo',r]}
        expected=[[lookup[p['a']],lookup[p['b']]] for p in group]
    else:
        expected=[[int(p['y'])]*2 for p in group]
    assert np.array_equal(expected,raw['y'])
    assert np.all(raw['y'][:,0]==raw['y'][:,1])
    for k,v in raw.items():
        if k not in ('a','b'):
            assert v.shape==(m,2) and v.dtype==np.float64 and np.isfinite(v).all() and v.min()>=0. and v.max()<=1.
    y=raw['y']
    left,right=raw['arm_a'],raw['arm_b']
    assert np.array_equal(raw['p0'],np.c_[right[:,0],left[:,1]])
    assert np.array_equal(raw['p1'],np.c_[left[:,0],right[:,1]])
    # Recompute directly from donor rows, separately for both target columns.
    la=(left-y)**2
    lb=(right-y)**2
    d=np.c_[lb[:,0]-la[:,0],la[:,1]-lb[:,1]]
    delta=math.fsum(d.flat)/d.size
    assert abs(delta-(((raw['p0']-y)**2).mean()-((raw['p1']-y)**2).mean()))<=1e-10
    return raw,delta,{k:v for k,v in meta.items() if k!='sha256'}

def diagnostics(lib,b,d):
    t=branch_data(lib,b)['total']
    return dict(lib=lib,branch=b,paired_cases=t['paired_cases'],background=t['background'],
            multi=t['multi'],within_clear=t['within_clear'],clear_rate=t['within_clear']/t['multi'],
            within_alarm=t['within'],cross_only=t['cross_only'],unpaired=t['unpaired'],
            technical_failure=t['technical_failure'],missing_d=int(np.isnan(d).sum()),
            all_finite=bool(np.isfinite(d).all()))

def collect(root,target=None):
    checks(root)
    fl=read(A/'flow.json')['datasets']
    ledger={(l,b):rows(l,b+'_pairs') for l,b in branch_list()}
    staged=defaultdict(list)
    for lib in [BUS,LIV]:
        for kind in ['repaired','pseudo','subset']:
            for q in rows(lib,kind):staged[lib,kind,int(q['r'])].append(q)
    for k,h in read(root/'logs/features.json').items():
        assert sha(root/'features'/(k+'.npz'))==h
    planned=jobs()
    assert len(planned)==len(list((root/'predictions').glob('*.npz')))
    contrasts=[];groups=[];process=[];qa=[];audit=[]
    values=defaultdict(list);detail=[];controls=[]
    for lib,b,kind,r in planned:
        raw,delta,info=audit_prediction(lib,b,kind,r,root,ledger,staged)
        process.append(info)
        if kind=='main':
            s,c=summarize(lib,b,raw['y'],raw['p0'],raw['p1'],raw['pb'])
            assert abs(s['delta']-delta)<=1e-10
            a=verify(lib,b,root/'predictions',s)
            assert a['verified']
            audit.append(a)
            contrasts.append(s)
            groups+=c
            qa.append(diagnostics(lib,b,(raw['p0']-raw['y'])**2-(raw['p1']-raw['y'])**2))
            if b=='primary':controls.append(info)
        else:
            values[lib,kind].append(delta)
            detail.append(dict(lib=lib,kind=kind,round=r,cases=2*info['pairs'],background=info['n_bg'],delta=delta))
    counts={'repaired':20,'subset':50,'pseudo':20,'swap':1}
    assert len(values)==2*len(counts) and all(len(v)==counts[k] for (_,k),v in values.items())
    assert len(contrasts)==10 and len(groups)==20 and len(controls)==2
    assert sum(d['confirmatory'] for d in contrasts)==1
    assert sum(d['fits'] for d in process)==124910
    repeats=[repeat_summary(l,k,v) for (l,k),v in values.items()]
    flow=[];by_size=[];technical=[];overlap=[]
    for lib,b in branch_list():
        v=branch_data(lib,b)
        for row in v['strata']:flow.append(dict(lib=lib,branch=b,**row))
        if b=='primary' and lib==BUS:
            for k,r in v['prior_overlap_retained'].items():
                overlap.append(dict(lib=lib,branch=k,prior_keys=fl[lib]['prior']['totals_n_positive']['any_old' if k=='old300' else 'union'][0],**r))
    liver=fl[LIV]
    for level,g in [('linked',liver['geometry_linked']),('primary_test',liver['branches']['primary']['geometry_T'])]:
        for c in g['classes']:
            technical.append(dict(lib=LIV,level=level,y=c['y'],cases=c['cases'],images=c['images'],square=c['square'],
                                  jpeg=c['formats'].get('JPEG',0),png=c['formats'].get('PNG',0),rgb=c['modes'].get('RGB',0),
                                  correct=c['square_rule_correct'],image_rate=c['square_rule_correct']/c['images'],
                                  case_rate=c['square_rule_case_sum']/c['cases'],shared_sizes=g['shared_sizes']))
            for s,n in c['sizes'].items():
                w,h=map(int,s.split('x'))
                by_size.append(dict(lib=LIV,level=level,y=c['y'],width=w,height=h,images=n))
    order=['primary','old300','old391','strict','crop','hog']
    for ls in [contrasts,groups,audit,qa,flow]:
        ls.sort(key=lambda x:([BUS,LIV].index(x['lib']),order.index(x['branch'])))
    tables=dict(contrasts=contrasts,strata=groups,replicates=detail,stability=repeats,
                eligibility=qa,patient_flow=flow,original_geometry=technical,geometry_sizes=by_size,
                prior_overlap=overlap,controls=controls,fit_log=process,verification=audit)
    if target is None:target=root/'outputs'
    checks(target)
    assert not any(target.iterdir())
    for label,data in tables.items():write_table(target/(label+'.csv'),data)
    print('|Data|Branch|Cases|Brier other|Brier same|Delta|95% lower|95% upper|')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for s in contrasts:
        print('|{lib}|{branch}|{cases}|{brier0:.7f}|{brier1:.7f}|{delta:.7f}|{lo:.7f}|{hi:.7f}|'.format(**s))
    print('Audit:',len(audit),'branches,',len(process),'tasks,',sum(p['fits'] for p in process),'solver returns.')
    print('Independent verification: max error',max(r['max_abs_diff'] for r in audit))
