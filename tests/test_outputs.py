import json, os, shutil, subprocess, tempfile, signal, time, sys
from pathlib import Path
import numpy as np
import pytest
from independent import recompute

ENGINE=Path('/opt/agent-submission/engine.py')
TEST_ROOT=Path(os.environ.get('TEST_ROOT','/tests'))
UID=10001; GID=10001; WORK=Path('/tmp/incident-agent'); IO=Path('/run/verifier-io')
PUB_SRC=TEST_ROOT/'public'; HID_SRC=TEST_ROOT/'hidden'; GOLD=TEST_ROOT/'golden/hidden_run.json'


def _pids():
    z=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            lines=(p/'status').read_text().splitlines()
            uid=next(int(x.split()[1]) for x in lines if x.startswith('Uid:'))
            state=next(x.split()[1] for x in lines if x.startswith('State:'))
            if uid==UID and state!='Z': z.append(int(p.name))
        except Exception: pass
    return z

def _kill():
    for _ in range(5):
        q=_pids()
        if not q: return
        for pid in q:
            try: os.kill(pid,signal.SIGKILL)
            except ProcessLookupError: pass
        time.sleep(.03)
    assert not _pids()
def _chown_tree(root):
    for q in [root,*root.rglob('*')]:
        try: os.chown(q,UID,GID)
        except Exception: pass

def prepare_roots():
    WORK.mkdir(parents=True,exist_ok=True); IO.mkdir(parents=True,exist_ok=True)
    try: os.chmod(IO,0o700)
    except Exception: pass
    for name,src in [('public',PUB_SRC),('hidden',HID_SRC)]:
        dst=WORK/name
        if dst.exists(): shutil.rmtree(dst)
        shutil.copytree(src,dst)
        _chown_tree(dst)
    try: os.chown(WORK,UID,GID)
    except Exception: pass
prepare_roots()
PUB=WORK/'public'; HID=WORK/'hidden'

CLOCK_KEYS={'services'}
CLOCK_ROW={'service_id','offset','rate','sync_rmse','n_sync'}
CASCADE_KEYS={'service_ids','decays','baselines','kernels','loss','branching_matrix','spectral_radius','active_zero_count'}
INFL_KEYS={'direction','baselines_jvp','kernels_jvp','free_parameters','residual_max'}
MIT_KEYS={'selected','cost','worst_case_cascade','scenario_values','evaluated_sets','feasible_sets'}
MIT_ROW={'id','cascade'}
AUDIT_KEYS={'service_ids','event_counts','window_counts','services','decay_components','parameters','active_zero_count'}
RUN_KEYS={'clock','cascade','influence','mitigation','audit'}

def run_engine(root,op='run',workers=1):
    _kill()
    req={'op':op,'root':str(root),'workers':workers}
    env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':str(WORK),'TMPDIR':str(WORK),'PYTHONPATH':'','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    cmd=['/usr/bin/setpriv',f'--reuid={UID}',f'--regid={GID}','--clear-groups','--no-new-privs','--bounding-set=-all','--inh-caps=-all','--ambient-caps=-all','/usr/bin/prlimit','--as=1610612736','--fsize=16777216','--nproc=64','--',sys.executable,str(ENGINE)]
    with tempfile.TemporaryFile('w+b',dir=IO) as fi,tempfile.TemporaryFile('w+b',dir=IO) as fo,tempfile.TemporaryFile('w+b',dir=IO) as fe:
        fi.write((json.dumps(req)+'\n').encode()); fi.seek(0)
        p=subprocess.Popen(cmd,stdin=fi,stdout=fo,stderr=fe,cwd=WORK,env=env,start_new_session=True,close_fds=True)
        try: rc=p.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid,signal.SIGKILL)
            except Exception: pass
            _kill(); raise AssertionError('engine timeout')
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except Exception: pass
            _kill()
        fo.seek(0,2); assert fo.tell()<=16*1024*1024; fo.seek(0); raw=fo.read(); fe.seek(0); err=fe.read()[-5000:]
    assert rc==0,err.decode(errors='replace')
    lines=[x for x in raw.decode().splitlines() if x.strip()]
    assert len(lines)==1
    return json.loads(lines[0])

def load_artifacts():
    out={}
    for k in ('clock','cascade','influence','mitigation','audit'):
        out[k]=json.load(open('/app/output/'+k+'.json'))
    return out

def close(a,b,atol,rtol):
    aa=np.asarray(a,float);bb=np.asarray(b,float)
    assert aa.shape==bb.shape
    assert np.allclose(aa,bb,atol=atol,rtol=rtol),float(np.max(np.abs(aa-bb)))

def check_schema(r):
    assert set(r)==RUN_KEYS
    assert set(r['clock'])==CLOCK_KEYS
    for x in r['clock']['services']: assert set(x)==CLOCK_ROW
    assert set(r['cascade'])==CASCADE_KEYS
    assert set(r['influence'])==INFL_KEYS
    assert set(r['mitigation'])==MIT_KEYS
    for x in r['mitigation']['scenario_values']: assert set(x)==MIT_ROW
    assert set(r['audit'])==AUDIT_KEYS

def compare(got,ref):
    check_schema(got); check_schema(ref)
    gs,rs=got['clock']['services'],ref['clock']['services']; assert [x['service_id'] for x in gs]==[x['service_id'] for x in rs]
    assert [x['n_sync'] for x in gs]==[x['n_sync'] for x in rs]
    for g,r in zip(gs,rs):
        for k in ('offset','rate','sync_rmse'): assert abs(g[k]-r[k])<=3e-5+3e-6*abs(r[k])
    gc,rc=got['cascade'],ref['cascade']; assert gc['service_ids']==rc['service_ids']; close(gc['decays'],rc['decays'],1e-12,1e-12)
    close(gc['baselines'],rc['baselines'],5e-4,5e-5); close(gc['kernels'],rc['kernels'],5e-4,5e-5); close(gc['branching_matrix'],rc['branching_matrix'],5e-4,5e-5)
    for k in ('loss','spectral_radius'): assert abs(gc[k]-rc[k])<=5e-5+5e-6*abs(rc[k])
    assert gc['active_zero_count']==rc['active_zero_count']
    gi,ri=got['influence'],ref['influence']; close(gi['direction'],ri['direction'],1e-12,1e-12); close(gi['baselines_jvp'],ri['baselines_jvp'],2e-3,2e-4); close(gi['kernels_jvp'],ri['kernels_jvp'],2e-3,2e-4)
    assert gi['free_parameters']==ri['free_parameters']; assert gi['residual_max']<5e-6
    gm,rm=got['mitigation'],ref['mitigation']; assert gm['selected']==rm['selected']; assert gm['cost']==rm['cost']; assert gm['evaluated_sets']==rm['evaluated_sets']; assert gm['feasible_sets']==rm['feasible_sets']
    assert abs(gm['worst_case_cascade']-rm['worst_case_cascade'])<=8e-5+5e-6*abs(rm['worst_case_cascade'])
    assert [x['id'] for x in gm['scenario_values']]==[x['id'] for x in rm['scenario_values']]
    close([x['cascade'] for x in gm['scenario_values']],[x['cascade'] for x in rm['scenario_values']],8e-5,5e-6)
    assert got['audit']==ref['audit']

@pytest.fixture(scope='session')
def public_ref(): return recompute(PUB_SRC)
@pytest.fixture(scope='session')
def public_live(): return run_engine(PUB)
@pytest.fixture(scope='session')
def hidden_ref(): return json.load(open(GOLD))

# 01
def test_01_artifact_schema():
    r=load_artifacts();check_schema(r)
# 02
def test_02_public_artifacts_independent(public_ref): compare(load_artifacts(),public_ref)
# 03
def test_03_public_live_independent(public_live,public_ref): compare(public_live,public_ref)
# 04
def test_04_workers_two(public_live): assert run_engine(PUB,workers=2)==public_live
# 05
def test_05_workers_four(public_live): assert run_engine(PUB,workers=4)==public_live
# 06-10 projected ops
@pytest.mark.parametrize('op', ['clock','cascade','influence','mitigation','audit'])
def test_06_10_projection(op,public_live): assert run_engine(PUB,op=op)==public_live[op]
# 11 fleet row order

def copycase(src):
    d=Path(tempfile.mkdtemp(prefix='incident-case-',dir=str(WORK))); os.chown(d,UID,GID); dst=d/'case'; shutil.copytree(src,dst,dirs_exist_ok=True); _chown_tree(dst); return dst

def test_11_fleet_order_invariance(public_live):
    d=copycase(PUB); p=d/'fleet.json';x=json.load(open(p));x.reverse();json.dump(x,open(p,'w'),separators=(',',':'))
    compare(run_engine(d),public_live)
#12 event row order

def test_12_event_order_invariance(public_live):
    d=copycase(PUB);p=d/'events/svc_03.jsonl';lines=p.read_text().splitlines();p.write_text('\n'.join(reversed(lines))+'\n')
    compare(run_engine(d),public_live)
#13 sync order

def test_13_sync_order_invariance(public_live):
    d=copycase(PUB);p=d/'sync/svc_05.json';x=json.load(open(p));x.reverse();json.dump(x,open(p,'w'),separators=(',',':'))
    compare(run_engine(d),public_live)
#14 window order

def test_14_window_order_invariance(public_live):
    d=copycase(PUB);p=d/'windows/svc_07.json';x=json.load(open(p));x.reverse();json.dump(x,open(p,'w'),separators=(',',':'))
    compare(run_engine(d),public_live)
#15 scenario order

def test_15_scenario_order_invariance(public_live):
    d=copycase(PUB);p=d/'config.json';x=json.load(open(p));x['mitigation']['scenarios'].reverse();json.dump(x,open(p,'w'),separators=(',',':'))
    compare(run_engine(d),public_live)
#16 active set is genuinely present

def test_16_active_set_material(public_live):
    c=public_live['cascade']; assert c['active_zero_count']>=20; assert public_live['influence']['free_parameters'] < public_live['audit']['parameters']
#17 zero direction

def test_17_zero_direction():
    d=copycase(PUB);p=d/'config.json';x=json.load(open(p));x['sensitivity_direction']=[0.0]*len(x['service_order']);json.dump(x,open(p,'w'),separators=(',',':'))
    r=run_engine(d,op='influence'); close(r['baselines_jvp'],np.zeros(len(x['service_order'])),1e-12,0); close(r['kernels_jvp'],np.zeros((len(x['service_order']),len(x['service_order']),len(x['decays']))),1e-12,0)
#18 direction linearity

def test_18_direction_linearity(public_live):
    d=copycase(PUB);p=d/'config.json';x=json.load(open(p));x['sensitivity_direction']=[2*v for v in x['sensitivity_direction']];json.dump(x,open(p,'w'),separators=(',',':'))
    r=run_engine(d,op='influence'); close(r['baselines_jvp'],2*np.array(public_live['influence']['baselines_jvp']),2e-7,2e-6); close(r['kernels_jvp'],2*np.array(public_live['influence']['kernels_jvp']),2e-7,2e-6)
#19 irrelevant event payload/code invariance

def test_19_irrelevant_payload_invariance(public_live):
    d=copycase(PUB);p=d/'events/svc_00.jsonl';rows=[json.loads(z) for z in p.read_text().splitlines()];
    for i,r in enumerate(rows[:40]): r['code']='IGNORED_'+str(i); r['payload']=9999+i
    p.write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in rows)+'\n'); compare(run_engine(d),public_live)
#20 hidden independent golden

def test_20_hidden(hidden_ref): compare(run_engine(HID),hidden_ref)
#21 hidden workers

def test_21_hidden_workers(hidden_ref): compare(run_engine(HID,workers=4),hidden_ref)
#22 hidden fleet reorder

def test_22_hidden_fleet_order(hidden_ref):
    d=copycase(HID);p=d/'fleet.json';x=json.load(open(p));x=x[::2]+x[1::2];json.dump(x,open(p,'w'),separators=(',',':'));compare(run_engine(d),hidden_ref)
#23 hidden event reorder

def test_23_hidden_event_order(hidden_ref):
    d=copycase(HID);p=d/'events/svc_11.jsonl';lines=p.read_text().splitlines();p.write_text('\n'.join(lines[::-1])+'\n');compare(run_engine(d),hidden_ref)
#24 hidden structure differs materially

def test_24_hidden_shape(hidden_ref):
    assert hidden_ref['audit']['services']==15; assert hidden_ref['audit']['decay_components']==3; assert hidden_ref['cascade']['active_zero_count']>=100; assert len(hidden_ref['mitigation']['selected'])>=4
#25 failover semantics matter

def test_25_failover_changes_decision(public_live):
    d=copycase(PUB);p=d/'config.json';x=json.load(open(p));
    for rr in x['mitigation']['failover_rules']: rr['baseline_add']=0.0
    json.dump(x,open(p,'w'),separators=(',',':'));r=run_engine(d,op='mitigation')
    assert r['selected']!=public_live['mitigation']['selected'] or abs(r['worst_case_cascade']-public_live['mitigation']['worst_case_cascade'])>1e-4
