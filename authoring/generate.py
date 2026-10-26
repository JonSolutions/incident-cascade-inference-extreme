#!/usr/bin/env python3
import json, math, os, random, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def dump_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,separators=(',',':'),sort_keys=True)+'\n')

def simulate(seed,D,T,decays):
    rng=np.random.default_rng(seed)
    # sparse stable branching matrix across basis components
    R=len(decays)
    B=np.zeros((D,D,R))
    for k in range(D):
        # strong local + two directed cascade links, sparse background
        B[k,k,0]=rng.uniform(.035,.075)
        for off in (1,3):
            j=(k+off)%D
            r=(k+off)%R
            B[j,k,r]=rng.uniform(.025,.065)
        if k%4==0:
            B[(k+5)%D,k,0]=rng.uniform(.015,.035)
    # scale to keep total branching stable
    A=np.sum(B,axis=2)
    rho=max(abs(np.linalg.eigvals(A)))
    if rho>.42: B*=.42/rho
    mu=rng.uniform(.012,.024,size=D)
    # branching-process Hawkes simulation; B is expected offspring mass by basis
    events=[]
    queue=[]
    for k in range(D):
        n=rng.poisson(mu[k]*T)
        ts=np.sort(rng.uniform(0,T,size=n))
        for t in ts:
            ev=(float(t),k)
            events.append(ev); queue.append(ev)
    qi=0
    while qi<len(queue):
        t,k=queue[qi]; qi+=1
        for j in range(D):
            for r,beta in enumerate(decays):
                mean=B[j,k,r]
                if mean<=0: continue
                n=rng.poisson(mean)
                if n:
                    ds=rng.exponential(1.0/beta,size=n)
                    for d in ds:
                        tt=t+float(d)
                        if tt<T:
                            ev=(tt,j); events.append(ev); queue.append(ev)
        if len(events)>100000: break
    by=[[] for _ in range(D)]
    for t,k in events: by[k].append(t)
    for arr in by: arr.sort()
    return mu,B,by

def make_case(case,seed,D,T,decays,n_windows):
    rng=np.random.default_rng(seed)
    mu,Btrue,by=simulate(seed,D,T,decays)
    out=ROOT/('environment/data/public' if case=='public' else 'tests/hidden')
    out.mkdir(parents=True,exist_ok=True)
    (out/'events').mkdir(exist_ok=True); (out/'sync').mkdir(exist_ok=True); (out/'windows').mkdir(exist_ok=True)
    service_ids=[f'svc_{i:02d}' for i in range(D)]
    teams=['core','edge','data','control']
    fleet=[]
    total_obs=0
    for i,sid in enumerate(service_ids):
        # windows with gaps, nonoverlap, cover 74-88% horizon
        gaps=rng.uniform(60,180,size=n_windows-1)
        usable=T-gaps.sum()
        lens=rng.dirichlet(np.ones(n_windows))*usable
        starts=[]; ends=[]; cur=0.0
        for w in range(n_windows):
            starts.append(cur); ends.append(cur+lens[w]); cur=ends[-1]+(gaps[w] if w<n_windows-1 else 0)
        # clock transform local_seconds = offset + rate * true
        offset=float(rng.uniform(-2.0,2.0)); rate=float(1.0+rng.uniform(-3e-4,3e-4))
        # raw encoding
        enc=i%3
        if enc==0: scale=1.0; origin=float(rng.uniform(100,500)); kind='seconds'
        elif enc==1: scale=.001; origin=float(rng.integers(100000,900000)); kind='milliseconds'
        else: scale=1/128.0; origin=float(rng.integers(10000,50000)); kind='ticks128'
        def raw_from_true(t):
            local=offset+rate*t
            return origin+local/scale
        # sync anchors with several large outliers
        refs=np.linspace(0,T,42)
        sync=[]
        outlier_idx=set(rng.choice(len(refs),size=3,replace=False).tolist())
        for q,t in enumerate(refs):
            local=offset+rate*t+rng.normal(0,0.003)
            if q in outlier_idx: local+=rng.choice([-1,1])*rng.uniform(.12,.25)
            raw=origin+local/scale
            sync.append({'reference_time':float(t),'raw_time':float(raw),'beacon':f'b{q:03d}'})
        rng.shuffle(sync)
        dump_json(out/'sync'/f'{sid}.json',sync)
        # windows in raw time, deliberately shuffled
        wr=[]
        for a,b in zip(starts,ends): wr.append({'raw_start':float(raw_from_true(a)),'raw_end':float(raw_from_true(b))})
        rng.shuffle(wr); dump_json(out/'windows'/f'{sid}.json',wr)
        # observed events only inside service's own observation windows
        obs=[]
        for t in by[i]:
            if any(a<=t<b for a,b in zip(starts,ends)):
                obs.append({'ts':float(raw_from_true(t)),'code':f'E{(i+int(t))%5}','seq':len(obs),'payload':float(rng.normal())})
        rng.shuffle(obs)
        with open(out/'events'/f'{sid}.jsonl','w') as f:
            for row in obs: f.write(json.dumps(row,separators=(',',':'))+'\n')
        total_obs+=len(obs)
        fleet.append({
          'service_id':sid,'team':teams[i%len(teams)],
          'timestamp':{'wire':'ts','raw_origin':origin,'scale_to_seconds':scale,'encoding':kind},
          'sync_file':f'sync/{sid}.json','event_file':f'events/{sid}.jsonl','windows_file':f'windows/{sid}.json'
        })
    # sensitivity direction across source channels
    sens=rng.normal(0,1,size=D); sens/=np.linalg.norm(sens)
    # mitigation parameters
    costs=[int(x) for x in rng.integers(1,5,size=D)]
    harden=[float(x) for x in rng.uniform(.28,.62,size=D)]
    failover=[]
    for k in range(D):
        failover.append({'source':service_ids[k],'to':service_ids[(k+2+(k%3))%D], 'baseline_add':float(rng.uniform(.0015,.0065))})
    scenarios=[]
    for s in range(4 if case=='public' else 5):
        bs=rng.uniform(.9,1.35,size=D)
        es=rng.uniform(.85,1.22,size=(D,D))
        # structured bursts
        for k in range(D): es[(k+s+1)%D,k]*=rng.uniform(1.05,1.25)
        scenarios.append({'id':f'scenario_{s}','baseline_scale':[float(x) for x in bs], 'edge_scale':[[float(x) for x in row] for row in es]})
    budget=int(round(sum(sorted(costs)[:max(3,D//2)] )*.92))
    # avoid too tiny budget
    budget=max(budget,8 if case=='public' else 10)
    team_max={'core':2 if D<=12 else 3,'edge':2 if D<=12 else 3,'data':2 if D<=12 else 3,'control':2 if D<=12 else 3}
    cfg={
      'service_order':service_ids,
      'decays':[float(x) for x in decays],
      'clock_huber_delta':0.025,
      'ridge':0.085 if case=='public' else 0.075,
      'active_tolerance':2e-7,
      'sensitivity_direction':[float(x) for x in sens],
      'mitigation':{
        'budget':budget,'min_selected':3 if case=='public' else 4,'team_max':team_max,
        'costs':{sid:c for sid,c in zip(service_ids,costs)},
        'harden_factor':{sid:h for sid,h in zip(service_ids,harden)},
        'failover_rules':failover,'scenarios':scenarios,'stability_limit':0.985,
        'tie_tolerance':1e-10
      },
      'tolerances':{'clock':3e-5,'coef_abs':5e-4,'coef_rel':5e-5,'scalar_abs':5e-5,'scalar_rel':5e-6,'jvp_abs':2e-3,'mitigation_abs':8e-5}
    }
    dump_json(out/'fleet.json',fleet); dump_json(out/'config.json',cfg)
    return {'case':case,'services':D,'events':total_obs,'decays':len(decays),'budget':budget}

def main():
    a=make_case('public',81137,12,24000.0,[0.035,0.11],13)
    b=make_case('hidden',91241,15,27000.0,[0.028,0.075,0.19],15)
    dump_json(ROOT/'authoring/provenance/generation.json',{'seed_public':81137,'seed_hidden':91241,'public':a,'hidden':b})
    print(a); print(b)
if __name__=='__main__': main()
