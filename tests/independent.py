#!/usr/bin/env python3
import json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize

def load_json(p):
    with open(p) as f:return json.load(f)

def read_jsonl(p):
    with open(p) as f:return [json.loads(x) for x in f if x.strip()]

def huber_fit(ref,loc,delta):
    ref=np.asarray(ref,float);loc=np.asarray(loc,float);X=np.column_stack([np.ones(len(ref)),ref])
    b0=np.linalg.lstsq(X,loc,rcond=None)[0]
    res=least_squares(lambda b:X@b-loc,b0,loss='huber',f_scale=delta,xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=5000)
    r=loc-X@res.x
    return float(res.x[0]),float(res.x[1]),float(np.sqrt(np.mean(r*r)))

def decode(root):
    root=Path(root); cfg=load_json(root/'config.json'); fleet=load_json(root/'fleet.json'); by={x['service_id']:x for x in fleet}; order=list(cfg['service_order'])
    clocks=[];events={};windows={};teams={}
    for sid in order:
        e=by[sid];teams[sid]=e['team'];t=e['timestamp'];o=float(t['raw_origin']);s=float(t['scale_to_seconds'])
        sy=load_json(root/e['sync_file']);ref=np.array([x['reference_time'] for x in sy],float);loc=np.array([(x['raw_time']-o)*s for x in sy])
        a,b,rm=huber_fit(ref,loc,float(cfg['clock_huber_delta']));clocks.append({'service_id':sid,'offset':a,'rate':b,'sync_rmse':rm,'n_sync':len(sy)})
        rr=read_jsonl(root/e['event_file']); times=np.sort(np.array([(((x[t['wire']]-o)*s)-a)/b for x in rr],float));events[sid]=times
        ww=[]
        for w in load_json(root/e['windows_file']):
            x=(((w['raw_start']-o)*s)-a)/b;y=(((w['raw_end']-o)*s)-a)/b
            if y>x:ww.append((x,y))
        windows[sid]=sorted(ww)
    return cfg,order,teams,clocks,events,windows

def design(order,events,windows,j,dec):
    sid=order[j];q=events[sid];D=len(order);R=len(dec); blocks=[];exp=np.zeros((D,R));T=0.0
    for a,b in windows[sid]:
        T+=b-a;qs=q[(q>=a)&(q<b)];X=np.zeros((len(qs),D,R))
        for k,sk in enumerate(order):
            ss=events[sk]; ss=ss[(ss>=a)&(ss<b)]
            for r,be in enumerate(dec):
                if len(ss):exp[k,r]+=np.sum((1-np.exp(-be*(b-ss)))/be)
                # independent direct clamped-history computation, not recurrence
                for ii,t in enumerate(qs):
                    prev=ss[ss<t]
                    if len(prev):X[ii,k,r]=np.exp(-be*(t-prev)).sum()
        if len(qs):blocks.append(X.reshape(len(qs),D*R))
    X=np.vstack(blocks) if blocks else np.zeros((0,D*R)); Z=np.column_stack([np.ones(len(X)),X]); E=np.r_[T,exp.reshape(-1)]
    return Z,E

def fit_one(Z,E,ridge):
    p=Z.shape[1];x0=np.r_[max(len(Z)/max(E[0],1),1e-5),np.full(p-1,1e-4)]
    def fg(th):
        lam=Z@th
        if np.any(lam<=0):return 1e100,np.ones_like(th)*1e50
        loss=E@th-np.log(lam).sum()+.5*ridge*np.dot(th[1:],th[1:])
        g=E-Z.T@(1/lam);g[1:]+=ridge*th[1:]
        return float(loss),g
    res=minimize(lambda x:fg(x)[0],x0,jac=lambda x:fg(x)[1],method='L-BFGS-B',bounds=[(1e-10,None)]+[(0,None)]*(p-1),options={'ftol':1e-14,'gtol':1e-10,'maxiter':4000,'maxls':60})
    th=res.x;lam=Z@th;g=E-Z.T@(1/lam);g[1:]+=ridge*th[1:]
    H=(Z.T*(1/(lam*lam)))@Z;H.flat[::p+1]+=np.r_[0,np.full(p-1,ridge)]
    return th,float(fg(th)[0]),g,H

def recompute(root):
    cfg,order,teams,clocks,events,windows=decode(root);dec=np.array(cfg['decays'],float);D=len(order);R=len(dec);ridge=float(cfg['ridge']);at=float(cfg['active_tolerance'])
    bas=np.zeros(D);ker=np.zeros((D,D,R));loss=0;gr=[];hs=[];mats=[]
    for j in range(D):
        Z,E=design(order,events,windows,j,dec);th,ll,g,H=fit_one(Z,E,ridge);bas[j]=th[0];ker[j]=th[1:].reshape(D,R);loss+=ll;gr.append(g);hs.append(H);mats.append((Z,E))
    B=np.sum(ker/dec[None,None,:],axis=2);rho=float(max(abs(np.linalg.eigvals(B))))
    cascade={'service_ids':order,'decays':cfg['decays'],'baselines':bas.tolist(),'kernels':ker.tolist(),'loss':float(loss),'branching_matrix':B.tolist(),'spectral_radius':rho,'active_zero_count':int(np.sum(ker<=at))}
    d=np.array(cfg['sensitivity_direction']);bj=np.zeros(D);kj=np.zeros_like(ker);resid=0;freeN=0
    for j in range(D):
        Z,E=mats[j];th=np.r_[bas[j],ker[j].reshape(-1)];H=hs[j];lam=Z@th;m=np.repeat(d,R);Zp=np.zeros_like(Z);Zp[:,1:]=Z[:,1:]*m;Ep=np.zeros_like(E);Ep[1:]=E[1:]*m;lp=Zp@th
        ge=Ep-np.sum(Zp/lam[:,None]-Z*(lp/(lam*lam))[:,None],axis=0);active=np.zeros(len(th),bool);active[1:]=th[1:]<=at;idx=np.where(~active)[0];freeN+=len(idx);v=np.zeros(len(th))
        if len(idx):v[idx]=-np.linalg.solve(H[np.ix_(idx,idx)],ge[idx]);resid=max(resid,float(np.max(np.abs(H[np.ix_(idx,idx)]@v[idx]+ge[idx]))))
        bj[j]=v[0];kj[j]=v[1:].reshape(D,R)
    influence={'direction':cfg['sensitivity_direction'],'baselines_jvp':bj.tolist(),'kernels_jvp':kj.tolist(),'free_parameters':int(freeN),'residual_max':resid}
    mc=cfg['mitigation'];cost=np.array([mc['costs'][s] for s in order]);hard=np.array([mc['harden_factor'][s] for s in order]);rules={r['source']:r for r in mc['failover_rules']};scs=sorted(mc['scenarios'],key=lambda x:x['id']);best=None;evaln=0;feas=0
    for mask in range(1<<D):
        sel=[i for i in range(D) if mask>>i&1]
        if len(sel)<mc['min_selected'] or cost[sel].sum()>mc['budget']:continue
        cnt={};ok=True
        for i in sel:
            z=teams[order[i]];cnt[z]=cnt.get(z,0)+1
            if cnt[z]>mc['team_max'][z]:ok=False;break
        if not ok:continue
        evaln+=1;vals=[];ok=True
        for sc in scs:
            M=B*np.array(sc['edge_scale']);M=M.copy();
            if sel:M[:,sel]*=hard[sel][None,:]
            bb=bas*np.array(sc['baseline_scale']);bb=bb.copy()
            for i in sel:
                rr=rules[order[i]];bb[order.index(rr['to'])]+=rr['baseline_add']
            if max(abs(np.linalg.eigvals(M)))>=mc['stability_limit']:ok=False;break
            try:x=np.linalg.solve(np.eye(D)-M,bb)
            except np.linalg.LinAlgError:ok=False;break
            if np.any(x<0) or not np.all(np.isfinite(x)):ok=False;break
            vals.append(float(x.sum()))
        if not ok:continue
        feas+=1;obj=max(vals);ids=tuple(order[i] for i in sel)
        if best is None or obj<best[0]-mc['tie_tolerance'] or (abs(obj-best[0])<=mc['tie_tolerance'] and ids<best[1]):best=(obj,ids,int(cost[sel].sum()),vals)
    mitigation={'selected':list(best[1]),'cost':best[2],'worst_case_cascade':best[0],'scenario_values':[{'id':s['id'],'cascade':v} for s,v in zip(scs,best[3])],'evaluated_sets':evaln,'feasible_sets':feas}
    audit={'service_ids':order,'event_counts':[len(events[s]) for s in order],'window_counts':[len(windows[s]) for s in order],'services':D,'decay_components':R,'parameters':D*(1+D*R),'active_zero_count':cascade['active_zero_count']}
    return {'clock':{'services':clocks},'cascade':cascade,'influence':influence,'mitigation':mitigation,'audit':audit}
