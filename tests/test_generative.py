import numpy as np
from fastapi.testclient import TestClient
from findecision.app import app
from findecision.generative_api import models
from findecision.fraud import FEATURES
from findecision import foundation

def test_generative_metrics():
    c=TestClient(app);r=c.get('/api/generative/metrics');assert r.status_code==200;m=r.json();assert m['data']=='synthetic';assert m['fraud']['augmentation']['generated_rows']==600
    for k in ['vae_anomaly','gan_augmented_logistic','classical_champion']:assert 0<=m['fraud'][k]['test_pr_auc']<=1
    assert m['forecast']['inflow']['test_days']==150

def test_vae_cases_and_gan():
    c=TestClient(app);a=c.get('/api/generative/fraud').json();assert a and a[0]['vae_score']>=a[-1]['vae_score'];r=c.get('/api/generative/fraud/'+a[0]['transaction_id']).json();assert r['human_approval_required'];assert c.get('/api/generative/fraud/TXN-999999').status_code==404
    s=c.get('/api/generative/samples?n=10').json();assert len(s)==10 and set(s[0])==set(FEATURES+['fraud']);assert all(x['fraud']==1 and x['new_payee'] in (0,1) for x in s)
    assert c.get('/api/generative/samples?n=101').status_code==422

def test_generative_scenarios():
    c=TestClient(app);a=c.post('/api/generative/forecast',json={'horizon':7}).json();b=c.post('/api/generative/forecast',json={'horizon':7,'receipts':.8,'expenses':1.2}).json();assert len(a['rows'])==7 and a['scenario_paths']==256;assert b['closing_balance']<a['closing_balance'];assert all(x['p10']<=x['balance']<=x['p90'] for x in a['rows']);assert c.post('/api/generative/forecast',json={'horizon':31}).status_code==422
    f=models()[1];p=f.paths(len(f.values),5,20,99);assert p.shape==(20,5,2) and np.all(p>=0);assert np.array_equal(p,f.paths(len(f.values),5,20,99));assert not np.allclose(p[0],p[1])

def test_integrated_gen_brief(monkeypatch,tmp_path):
    monkeypatch.setenv('KNOWLEDGE_DB',str(tmp_path/'test.sqlite3'));from findecision.knowledge_api import knowledge;knowledge.cache_clear();c=TestClient(app);txn=c.get('/api/generative/fraud').json()[0]['transaction_id'];r=c.post('/api/generative/brief',json={'transaction_id':txn,'horizon':3}).json();assert r['status']=='answered' and len(r['result']['forecast']['rows'])==3;assert r['result']['sources'];assert r['result']['investigation']['human_approval_required'];knowledge.cache_clear()

def test_foundation_disabled(monkeypatch):
    monkeypatch.delenv('ENABLE_FOUNDATION_MODELS',raising=False);c=TestClient(app);assert c.post('/api/generative/foundation',json={'model':'chronos'}).status_code==503

def test_foundation_shapes(monkeypatch):
    import torch
    class FakeChronos:
        def predict_quantiles(self,x,**kwargs):return torch.ones((2,3,3)),None
    class FakeTimesFM:
        def forecast(self,**kwargs):return None,np.tile(np.arange(10),(2,3,1))
    monkeypatch.setattr(foundation,'load_model',lambda name:FakeChronos() if name=='chronos' else FakeTimesFM());assert foundation.forecast_quantiles('chronos',[[1,2],[2,3]],3).shape==(2,3,3);assert foundation.forecast_quantiles('timesfm',[[1,2],[2,3]],3)[0,0].tolist()==[1,5,9]
