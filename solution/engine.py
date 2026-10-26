#!/usr/bin/env python3
import sys,json,math,os,hashlib
from pathlib import Path
import numpy as np

EPS=1e-12

def load_json(p):
    with open(p) as f: return json.load(f)

def read_jsonl(p):
    out=[]
    with open(p) as f:
        for line in f:
            line=line.strip()
            if line: out.append(json.loads(line))
    return out

def huber_affine(ref,loc,delta):
    ref=np.asarray(ref,float); loc=np.asarray(loc,float)
    X=np.column_stack([np.ones(len(ref)),ref])
    b=np.linalg.lstsq(X,loc,rcond=None)[0]
    for _ in range(100):
        r=loc-X@b; ar=np.abs(r)
        w=np.ones_like(r); m=ar>delta; w[m]=delta/ar[m]
        sw=np.sqrt(w); nb=np.linalg.lstsq(X*sw[:,None],loc*sw,rcond=None)[0]
        if np.max(np.abs(nb-b))<1e-13: b=nb; break
        b=nb
    r=loc-X@b
    rmse=float(np.sqrt(np.mean(r*r)))
    return float(b[0]),float(b[1]),rmse

def decode_case(root):
    root=Path(root)
    cfg=load_json(root/'config.json'); fleet=load_json(root/'fleet.json')
    # canonical service order comes from config and is independent of fleet file order
    byid={x['service_id']:x for x in fleet}
    order=list(cfg['service_order'])
    clocks=[]; events={}; windows={}; teams={}
    for sid in order:
        ent=byid[sid]; teams[sid]=ent['team']; ts=ent['timestamp']
        origin=float(ts['raw_origin']); scl=float(ts['scale_to_seconds'])
        sync=load_json(root/ent['sync_file'])
        ref=np.array([float(x['reference_time']) for x in sync])
        loc=np.array([(float(x['raw_time'])-origin)*scl for x in sync])
        off,rate,rmse=huber_affine(ref,loc,float(cfg['clock_huber_delta']))
        clocks.append({'service_id':sid,'offset':off,'rate':rate,'sync_rmse':rmse,'n_sync':len(sync)})
        rows=read_jsonl(root/ent['event_file'])
        et=np.array([(((float(x[ts['wire']])-origin)*scl)-off)/rate for x in rows],float)
        et=np.sort(et[np.isfinite(et)])
        wr=load_json(root/ent['windows_file']); ww=[]
        for w in wr:
            a=(((float(w['raw_start'])-origin)*scl)-off)/rate
            b=(((float(w['raw_end'])-origin)*scl)-off)/rate
            if b>a: ww.append((a,b))
        ww.sort(); events[sid]=et; windows[sid]=ww
    return cfg,order,teams,clocks,events,windows

def build_target(order,events,windows,target,decays):
    D=len(order); R=len(decays); sid=order[target]
    q_all=events[sid]
    rows=[]; total_time=0.0; expo=np.zeros((D,R),float); kept=[]
    # map each target event to a target observation interval; intervals reset history
    for a,b in windows[sid]:
        total_time+=b-a
        iq0=np.searchsorted(q_all,a,'left'); iq1=np.searchsorted(q_all,b,'left')
        qs=q_all[iq0:iq1]
        if len(qs)==0:
            # exposures still matter
            for k,sk in enumerate(order):
                ss=events[sk]; i0=np.searchsorted(ss,a,'left'); i1=np.searchsorted(ss,b,'left'); sseg=ss[i0:i1]
                if len(sseg):
                    for r,beta in enumerate(decays): expo[k,r]+=np.sum((1.0-np.exp(-beta*(b-sseg)))/beta)
            continue
        feat=np.zeros((len(qs),D,R),float)
        for k,sk in enumerate(order):
            ss=events[sk]; i0=np.searchsorted(ss,a,'left'); i1=np.searchsorted(ss,b,'left'); sseg=ss[i0:i1]
            if len(sseg):
                for r,beta in enumerate(decays): expo[k,r]+=np.sum((1.0-np.exp(-beta*(b-sseg)))/beta)
            # recurrence for history at target event times
            state=np.zeros(R,float); prev=a; pos=0
            for qi,t in enumerate(qs):
                state*=np.exp(-np.asarray(decays)*(t-prev))
                p2=np.searchsorted(sseg,t,'left')
                if p2>pos:
                    news=sseg[pos:p2]
                    # contributions at current t
                    state += np.exp(-np.outer(t-news,np.asarray(decays))).sum(axis=0)
                feat[qi,k,:]=state
                prev=t; pos=p2
        rows.append(feat.reshape(len(qs),D*R)); kept.append(qs)
    X=np.vstack(rows) if rows else np.zeros((0,D*R))
    q=np.concatenate(kept) if kept else np.zeros(0)
    Z=np.column_stack([np.ones(len(X)),X])
    exposure=np.concatenate([[total_time],expo.reshape(-1)])
    return Z,exposure,q

def obj_grad_hess(theta,Z,exposure,ridge):
    lam=Z@theta
    if np.any(lam<=0): return float('inf'),np.full_like(theta,np.nan),np.eye(len(theta))
    reg=np.zeros_like(theta); reg[1:]=ridge*theta[1:]
    loss=float(exposure@theta - np.log(lam).sum() + .5*ridge*np.dot(theta[1:],theta[1:]))
    grad=exposure - Z.T@(1.0/lam) + reg
    H=(Z.T*(1.0/(lam*lam)))@Z
    H.flat[::len(theta)+1]+=np.r_[0.0,np.full(len(theta)-1,ridge)]
    return loss,grad,H

def fit_target(Z,exposure,ridge,active_tol):
    p=Z.shape[1]
    mu=max(Z.shape[0]/max(exposure[0],1.0),1e-5)
    th=np.zeros(p,float); th[0]=mu; th[1:]=1e-4
    loss,grad,H=obj_grad_hess(th,Z,exposure,ridge)
    for _ in range(180):
        # baseline free; alpha free if positive or KKT gradient wants to increase it
        free=np.ones(p,bool); free[1:]=(th[1:]>active_tol)|(grad[1:]<0)
        pg=grad.copy(); pg[1:][(th[1:]<=active_tol)&(grad[1:]>=0)]=0
        if np.max(np.abs(pg))<2e-9: break
        idx=np.where(free)[0]
        try: step=np.linalg.solve(H[np.ix_(idx,idx)],grad[idx])
        except np.linalg.LinAlgError: step=np.linalg.lstsq(H[np.ix_(idx,idx)],grad[idx],rcond=None)[0]
        d=np.zeros(p); d[idx]=-step
        # prevent pathological no-descent due to active changes
        gd=float(grad@d)
        if gd>=0: d=-pg; gd=float(grad@d)
        t=1.0; accepted=False
        for _ls in range(60):
            cand=th+t*d; cand[0]=max(cand[0],1e-10); cand[1:]=np.maximum(cand[1:],0.0)
            nl,ng,nH=obj_grad_hess(cand,Z,exposure,ridge)
            if np.isfinite(nl) and nl<=loss+1e-4*t*gd:
                th,loss,grad,H=cand,nl,ng,nH; accepted=True; break
            t*=.5
        if not accepted: break
    loss,grad,H=obj_grad_hess(th,Z,exposure,ridge)
    return th,loss,grad,H

def fit_cascade(cfg,order,events,windows):
    dec=np.asarray(cfg['decays'],float); D=len(order); R=len(dec); ridge=float(cfg['ridge']); at=float(cfg['active_tolerance'])
    bas=np.zeros(D); ker=np.zeros((D,D,R)); losses=[]; grads=[]; hess=[]; mats=[]
    for j in range(D):
        Z,e,_=build_target(order,events,windows,j,dec)
        th,loss,g,H=fit_target(Z,e,ridge,at)
        bas[j]=th[0]; ker[j]=th[1:].reshape(D,R); losses.append(loss); grads.append(g); hess.append(H); mats.append((Z,e))
    B=np.sum(ker/dec[None,None,:],axis=2)
    rho=float(max(abs(np.linalg.eigvals(B))))
    active=int(np.sum(ker<=at))
    return {'baselines':bas,'kernels':ker,'loss':float(sum(losses)),'branching':B,'spectral_radius':rho,'active_zero_count':active},grads,hess,mats

def sensitivity(cfg,order,fit,grads,hess,mats):
    D=len(order); dec=np.asarray(cfg['decays'],float); R=len(dec); d=np.asarray(cfg['sensitivity_direction'],float); at=float(cfg['active_tolerance']); ridge=float(cfg['ridge'])
    bj=np.zeros(D); kj=np.zeros((D,D,R)); residual=0.0; free_total=0
    for j in range(D):
        Z,e=mats[j]; th=np.r_[fit['baselines'][j],fit['kernels'][j].reshape(-1)]
        H=hess[j]; lam=Z@th
        mult=np.repeat(d,R)
        zp=np.zeros_like(Z); zp[:,1:]=Z[:,1:]*mult[None,:]
        ep=np.zeros_like(e); ep[1:]=e[1:]*mult
        lp=zp@th
        ge=ep - np.sum(zp/lam[:,None] - Z*(lp/(lam*lam))[:,None],axis=0)
        active=np.zeros(len(th),bool); active[1:]=th[1:]<=at
        free=~active; idx=np.where(free)[0]; free_total+=len(idx)
        v=np.zeros(len(th))
        if len(idx):
            try: v[idx]=-np.linalg.solve(H[np.ix_(idx,idx)],ge[idx])
            except np.linalg.LinAlgError: v[idx]=-np.linalg.lstsq(H[np.ix_(idx,idx)],ge[idx],rcond=None)[0]
            residual=max(residual,float(np.max(np.abs(H[np.ix_(idx,idx)]@v[idx]+ge[idx]))))
        bj[j]=v[0]; kj[j]=v[1:].reshape(D,R)
    return {'direction':[float(x) for x in d],'baselines_jvp':bj,'kernels_jvp':kj,'free_parameters':int(free_total),'residual_max':residual}

def mitigation(cfg,order,teams,fit):
    mc=cfg['mitigation']; D=len(order); B=np.asarray(fit['branching'],float); mu=np.asarray(fit['baselines'],float)
    costs=np.array([mc['costs'][s] for s in order],int); hard=np.array([mc['harden_factor'][s] for s in order],float)
    rules={r['source']:r for r in mc['failover_rules']}; scenarios=sorted(mc['scenarios'],key=lambda x:x['id'])
    budget=int(mc['budget']); minsel=int(mc['min_selected']); teammax=mc['team_max']; stab=float(mc['stability_limit']); tie=float(mc['tie_tolerance'])
    best=None; evaluated=0; feasible=0
    for mask in range(1<<D):
        n=mask.bit_count()
        if n<minsel: continue
        sel=[i for i in range(D) if mask>>i&1]
        cost=int(costs[sel].sum())
        if cost>budget: continue
        counts={}
        ok=True
        for i in sel:
            tm=teams[order[i]]; counts[tm]=counts.get(tm,0)+1
            if counts[tm]>int(teammax[tm]): ok=False; break
        if not ok: continue
        evaluated+=1
        vals=[]; stable=True
        for sc in scenarios:
            M=B*np.asarray(sc['edge_scale'],float)
            if sel: M[:,sel]*=hard[sel][None,:]
            b=mu*np.asarray(sc['baseline_scale'],float)
            b=b.copy()
            for i in sel:
                rr=rules[order[i]]; b[order.index(rr['to'])]+=float(rr['baseline_add'])
            rho=float(max(abs(np.linalg.eigvals(M))))
            if rho>=stab: stable=False; break
            try: x=np.linalg.solve(np.eye(D)-M,b)
            except np.linalg.LinAlgError: stable=False; break
            if np.any(x<0) or not np.all(np.isfinite(x)): stable=False; break
            vals.append(float(np.sum(x)))
        if not stable: continue
        feasible+=1; obj=max(vals); ids=[order[i] for i in sel]
        key=tuple(ids)
        cand=(obj,key,mask,cost,vals)
        if best is None or obj<best[0]-tie or (abs(obj-best[0])<=tie and key<best[1]): best=cand
    if best is None: raise RuntimeError('no feasible mitigation set')
    obj,key,mask,cost,vals=best
    return {'selected':list(key),'cost':int(cost),'worst_case_cascade':float(obj),
            'scenario_values':[{'id':s['id'],'cascade':float(v)} for s,v in zip(scenarios,vals)],
            'evaluated_sets':int(evaluated),'feasible_sets':int(feasible)}

def run(root,workers=1):
    cfg,order,teams,clocks,events,windows=decode_case(root)
    fit,grads,hess,mats=fit_cascade(cfg,order,events,windows)
    sens=sensitivity(cfg,order,fit,grads,hess,mats)
    mit=mitigation(cfg,order,teams,fit)
    cascade={'service_ids':order,'decays':[float(x) for x in cfg['decays']],
             'baselines':[float(x) for x in fit['baselines']],
             'kernels':fit['kernels'].tolist(),'loss':float(fit['loss']),
             'branching_matrix':fit['branching'].tolist(),'spectral_radius':float(fit['spectral_radius']),
             'active_zero_count':int(fit['active_zero_count'])}
    se=[]; wc=[]
    for sid in order:
        se.append(int(len(events[sid]))); wc.append(int(len(windows[sid])))
    audit={'service_ids':order,'event_counts':se,'window_counts':wc,'services':len(order),
           'decay_components':len(cfg['decays']),'parameters':len(order)*(1+len(order)*len(cfg['decays'])),
           'active_zero_count':int(fit['active_zero_count'])}
    clock={'services':clocks}
    sout={'direction':sens['direction'],'baselines_jvp':[float(x) for x in sens['baselines_jvp']],
          'kernels_jvp':sens['kernels_jvp'].tolist(),'free_parameters':sens['free_parameters'],'residual_max':float(sens['residual_max'])}
    return {'clock':clock,'cascade':cascade,'influence':sout,'mitigation':mit,'audit':audit}

def main():
    req=json.load(sys.stdin); op=req.get('op','run'); root=req['root']; workers=int(req.get('workers',1))
    if workers<1 or workers>4: raise ValueError('workers must be 1..4')
    ans=run(root,workers)
    if op=='run': out=ans
    elif op in ans: out=ans[op]
    else: raise ValueError('unknown op')
    sys.stdout.write(json.dumps(out,separators=(',',':'),sort_keys=False)+'\n')
if __name__=='__main__': main()
