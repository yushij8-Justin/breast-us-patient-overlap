"""Assignments and local-only schedules. No model fitting or scoring."""
import csv
from v3_source import BUS, LIV, H, canon, ordering, token, name_token
from independent_pairs import audit
from pixel_audit import graph,geometry


def csv_out(p,name,header,rows):
    with (p/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def order(keys,lib,kind,*args):
    return sorted(keys,key=lambda k:(H(lib,kind,*args,k),canon(k).encode()))


def match(lib,keys,y,r=0):
    out=[];odd=set()
    for h in (0,1):
        v=order((k for k in keys if y[k]==h),lib,'pair',r)
        if len(v)%2:odd.add(v.pop())
        out.extend((h,v[i],v[i+1]) for i in range(0,len(v),2))
    return out,odd


def threshold(m,b):
    if min(b)<10 or min(m)<1:return 'not_estimable'
    if min(m)<30 or sum(m)<100:return 'descriptive_only'
    return 'eligible'


def balanced(order,r):
    """Alternate the extra positive across odd-sized strata by round."""
    return {k:int(i<(len(order)+r%2)//2) for i,k in enumerate(order)}


def schedule(out,lib,tok,bg,pairs,y,chosen,rec):
    """Rematch cases, recode whole pairs, and subsample each background stratum."""
    eval_set={k for _,a,b in pairs for k in (a,b)}
    assert len(eval_set)==2*len(pairs) and not eval_set&set(bg)
    rematch=[];subset=[];fake=[];skip=0
    # For the primary set every B/T/S image belongs to an alarm-free induced subgraph.
    # Re-assignment leaves the selected image set unchanged.
    active={k:chosen[k] for k in list(bg)+sorted(eval_set)}
    ar={n:rec[n] for v in active.values() for n in v}
    wc,cc,ed,_=graph(active,ar,'primary')
    assert not wc and not cc and not ed
    for r in range(1,21):
        rp,odd=match(lib,eval_set,y,r)
        assert not odd and len(rp)==len(pairs) and {k for _,a,b in rp for k in [a,b]}==eval_set
        for idx,(h,a,b) in enumerate(rp):
            assert a!=b and y[a]==y[b]==h
            rematch.append([r,idx,h,tok[a],tok[b]])
        for h in (0,1):
            ix=[(a,b) for d,a,b in pairs if h==d]
            ix.sort(key=lambda p:(H(lib,'pseudo',r,*p),canon(p[0]).encode(),canon(p[1]).encode()))
            z=balanced(ix,r)
            bk=order([k for k in bg if y[k]==h],lib,'pseudobase',r)
            bz=balanced(bk,r)
            for k in bk:fake.append([r,'B',tok[k],bz[k]])
            for u,v in ix:
                for k in [u,v]:fake.append([r,'pair',tok[k],z[u,v]])
    for r in range(1,51):
        selected=set()
        for h in (0,1):
            x=order([k for k in bg if y[k]==h],lib,'sub',r)
            selected.update(x[:len(x)*4//5])
        if min(sum(y[k]==h for k in selected) for h in (0,1))<10:
            skip+=1
            continue
        assert selected<=set(bg) and selected.isdisjoint(eval_set)
        subset.extend([r,i,tok[k]] for i,k in enumerate([u for u in bg if u in selected]))
    assert len(fake)==20*(len(bg)+2*len(pairs))
    csv_out(out,lib+'_repaired','r index y a b',rematch)
    csv_out(out,lib+'_subset','r index case_token',subset)
    csv_out(out,lib+'_pseudo','r role case_token pseudo_label',fake)
    return dict(repair_rounds=20,subset_rounds=50-skip,subset_n=len(subset)//(50-skip) if skip<50 else 0,
                pseudo_rounds=20,swap_rounds=1,retrain_or_score_performed=False)


def branch_plan(out,lib,branch,all_g,y,old,rec,headers):
    dropped=old.get(branch,set())
    g={k:v for k,v in all_g.items() if k not in dropped}
    assert len(g)+len(dropped)==len(all_g)
    # Restart from all eligible records for this branch.
    chosen={k:ordering(lib,k,v)[:2] for k,v in g.items()}
    r={n:rec[n] for v in chosen.values() for n in v}
    within,across,edges,counts=graph(chosen,r,branch)
    bg0={k for k,v in g.items() if len(v)==1}
    mult=set(g)-bg0
    assert within<=mult
    bg=order(bg0-across,lib,'base')
    pairs,odd=match(lib,mult-within-across,y)
    paired={k for _,a,b in pairs for k in (a,b)}
    assert len(paired)==len(pairs)*2
    assert set(g)==set(bg)|paired|odd|within|across
    audit2=audit(lib,branch,g,r,bg,pairs,y)
    assert audit2 and audit2['alarm_edges']==len(edges) and audit2['within_case_clear']==len(mult-within)
    assert audit2['image_comparisons']==counts['comparisons'] and audit2['excluded_cases']==len(within|across)
    assert audit2['within_case_pairs']==len(mult) and audit2['unmatched_cases']==len(odd)
    tok={k:token(lib,k) for k in all_g}
    ids={n:name_token(lib,n) for n in r}
    prefix=lib+'_'+branch
    def state(k):
        if k in dropped:return 'prior_exclusion'
        if k in within:return 'within_alarm'
        if k in across:return 'other_across_alarm'
        if k in odd:return 'unmatched'
        if k in bg0:return 'background'
        assert k in paired
        return 'paired'
    def line(k):
        t=chosen.get(k,[])
        return [tok[k],y[k],len(all_g[k]),state(k),int(k in within),int(k in across),
                ids[t[0]] if t else '',ids[t[1]] if len(t)>1 else '']
    csv_out(out,prefix+'_cleaning_log','case_token y original_images decision within_flag across_flag first_selected second_selected',
            [line(k) for k in sorted(all_g,key=tok.get)])
    csv_out(out,prefix+'_edges','left right same_case flags dh ph cdh',
            ([ids[a],ids[b],*vals] for a,b,*vals in edges))
    csv_out(out,prefix+'_background','index case_token y image_token',
            ([i,tok[k],y[k],ids[chosen[k][0]]] for i,k in enumerate(bg)))
    csv_out(out,prefix+'_pairs','index y a b ta sa tb sb',
            ([i,h,tok[a],tok[b],*[ids[n] for k in (a,b) for n in chosen[k]]] for i,(h,a,b) in enumerate(pairs)))
    strata=[]
    for h in (0,1):
        field={k for k in all_g if y[k]==h}
        def cnt(x):return len(field&set(x))
        nr=cnt(paired)
        assert nr%2==0
        n0=cnt(bg0);n1=cnt(mult)
        z=dict(y=h,source_linked=len(field),prior_dropped=cnt(dropped),prior_dropped_images=sum(len(all_g[k]) for k in field&dropped),
            original_images_remaining=sum(len(g[k]) for k in sorted(field&set(g))),single=n0,multi=n1,
            selected_images=n0+n1*2,technical_failure=0,within=cnt(within),within_clear=n1-cnt(within),
            cross_all=cnt(across),both=cnt(within&across),cross_only_multi=cnt(across-within-bg0),
            cross_only_single=cnt(across&bg0),cross_only=cnt(across-within),unpaired=cnt(odd),background=cnt(bg),
            pairs=nr//2,paired_cases=nr,retained_images=cnt(bg)+nr*2)
        assert n0==z['background']+z['cross_only_single']
        assert n1==z['within']+z['cross_only_multi']+z['unpaired']+nr
        assert z['source_linked']==z['prior_dropped']+n0+n1
        assert z['retained_images']+z['cross_only_single']+2*(z['within']+z['cross_only_multi']+z['unpaired'])==z['selected_images']
        strata.append(z)
    total={k:sum(d[k] for d in strata) for k in strata[0] if k!='y'}
    status=threshold([d['pairs'] for d in strata],[d['background'] for d in strata])
    if lib==BUS and branch=='primary':assert status=='eligible'
    result=dict(strata=strata,total=total,graph=counts,second_implementation=audit2,gate=status)
    if lib==LIV:
        result['geometry_T']=geometry({k:[chosen[k][0]] for _,a,b in pairs for k in (a,b)},y,headers)
    if branch=='primary':
        result['auxiliary']=schedule(out,lib,tok,bg,pairs,y,chosen,rec)
        if lib==BUS:
            result['prior_overlap_retained']={b:dict(background=len(set(bg)&u),paired_cases=len(paired&u)) for b,u in old.items()}
    return result
