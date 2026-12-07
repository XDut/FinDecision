"""CPU-friendly trained generative challengers; all bundled training data are synthetic."""
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score
from .fraud import FEATURES


def tensor(x): return torch.as_tensor(np.asarray(x), dtype=torch.float32)

def setup(seed=42):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)

class VAE(nn.Module):
    def __init__(self,d):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU()); self.mu=nn.Linear(24,4); self.logvar=nn.Linear(24,4); self.dec=nn.Sequential(nn.Linear(4,24),nn.SiLU(),nn.Linear(24,32),nn.SiLU(),nn.Linear(32,d))
    def encode(self,x):
        h=self.enc(x);return self.mu(h),self.logvar(h).clamp(-8,5)
    def forward(self,x):
        m,v=self.encode(x);return self.dec(m+torch.randn_like(m)*torch.exp(v/2)),m,v
    def loss(self,x,stochastic=True):
        if stochastic:r,m,v=self(x)
        else:m,v=self.encode(x);r=self.dec(m)
        return (r-x).square().mean(-1)+.1*(-.5*(1+v-m.square()-v.exp()).mean(-1))

class ConditionalGAN:
    """Small class-conditioned GAN, NOT the SDV CTGAN architecture."""
    def __init__(self,d):
        self.g=nn.Sequential(nn.Linear(17,48),nn.LeakyReLU(.2),nn.Linear(48,48),nn.LeakyReLU(.2),nn.Linear(48,d)); self.d=nn.Sequential(nn.Linear(d+1,48),nn.LeakyReLU(.2),nn.Linear(48,32),nn.LeakyReLU(.2),nn.Linear(32,1))
    def fit(self,x,y,steps=800):
        rng=np.random.default_rng(43); a=[x[y==k] for k in (0,1)]; og=torch.optim.Adam(self.g.parameters(),lr=.001); od=torch.optim.Adam(self.d.parameters(),lr=.001)
        for _ in range(steps):
            labels=rng.integers(0,2,128); c=tensor(labels[:,None]); real=tensor(np.stack([a[k][rng.integers(len(a[k]))] for k in labels])); fake=self.g(torch.cat([torch.randn(128,16),c],1)); od.zero_grad(); loss=F.softplus(-self.d(torch.cat([real,c],1))).mean()+F.softplus(self.d(torch.cat([fake.detach(),c],1))).mean();loss.backward();od.step();og.zero_grad(); loss=F.softplus(-self.d(torch.cat([fake,c],1))).mean();loss.backward();og.step()
    @torch.no_grad()
    def sample(self,n,label=1,seed=73):
        z=torch.randn(n,16,generator=torch.Generator().manual_seed(seed)); return self.g(torch.cat([z,torch.full((n,1),float(label))],1)).numpy()

class FraudGenerative:
    def __init__(self,base):
        setup(); self.base=base; data=base.data; n=len(data); train=data.iloc[:int(.6*n)]; val=data.iloc[int(.6*n):int(.8*n)]; test=data.iloc[int(.8*n):]; self.test=test
        self.scale=StandardScaler().fit(train[FEATURES]); x=self.scale.transform(train[FEATURES]); xv=self.scale.transform(val[FEATURES]); xt=self.scale.transform(test[FEATURES]); y=train.fraud.to_numpy(); yv=val.fraud.to_numpy(); yt=test.fraud.to_numpy(); self.vae=VAE(len(FEATURES)); opt=torch.optim.Adam(self.vae.parameters(),lr=.002); normal=tensor(x[y==0]); self.epochs=22
        for epoch in range(self.epochs):
            for ix in torch.randperm(len(normal)).split(256):
                opt.zero_grad();loss=self.vae.loss(normal[ix]).mean();loss.backward();opt.step()
        self.vae.eval(); self.gan=ConditionalGAN(len(FEATURES));self.gan.fit(x,y)
        self.train_bounds=(train[FEATURES].min().to_numpy(),train[FEATURES].max().to_numpy()); self.synthetic=self.sample(600)
        xaug=np.concatenate([x,self.scale.transform(self.synthetic[FEATURES])]); yaug=np.r_[y,np.ones(len(self.synthetic),dtype=int)];self.augmented=LogisticRegression(max_iter=1000).fit(xaug,yaug)
        self.vscores=self.score(xv); self.tscores=self.score(xt); self.threshold=float(np.quantile(self.vscores,.95)); self.aug_scores=self.augmented.predict_proba(xt)[:,1]
        # Select supervised augmentation on validation, not test. VAE score is not a probability.
        self.metrics={}; scores={'vae_anomaly':(self.vscores,self.tscores),'gan_augmented_logistic':(self.augmented.predict_proba(xv)[:,1],self.aug_scores),'classical_champion':(base.model.predict_proba(val[FEATURES])[:,1],base.model.predict_proba(test[FEATURES])[:,1])}
        for key,(v,t) in scores.items():
            cut=float(np.quantile(v,.95)); pred=t>=cut; self.metrics[key]={'validation_pr_auc':float(average_precision_score(yv,v)),'test_pr_auc':float(average_precision_score(yt,t)),'test_roc_auc':float(roc_auc_score(yt,t)),'precision':float(precision_score(yt,pred,zero_division=0)),'recall':float(recall_score(yt,pred,zero_division=0)),'threshold':cut,'review_rate':float(pred.mean())}
        self.metrics['augmentation']={'generated_rows':len(self.synthetic),'training_rows':len(train),'training_fraud_rows':int(y.sum()),'mean_standardized_feature_gap':float(np.abs(self.scale.transform(self.synthetic[FEATURES]).mean(0)-x[y==1].mean(0)).mean()),'note':'Class-conditioned GAN, not CTGAN; projection into observed training ranges does not ensure realistic joint distributions or privacy.'}
    @torch.no_grad()
    def score(self,x):return self.vae.loss(tensor(x),False).numpy()
    def sample(self,n=10,seed=73):
        a=self.scale.inverse_transform(self.gan.sample(n,seed=seed));a=np.clip(a,*self.train_bounds)
        for col in ['hour','new_payee','prior_payments_24h','cross_border','device_change','prior_payee_senders']:a[:,FEATURES.index(col)]=np.rint(a[:,FEATURES.index(col)])
        return pd.DataFrame(a,columns=FEATURES).assign(fraud=1)
    def alerts(self,limit=20):
        # Same held-out queue as classical dashboard, plus anomaly-ranked cases.
        p=self.base.test.score.to_numpy(); ids=np.unique(np.r_[np.argsort(-self.tscores)[:limit],np.argsort(-p)[:limit]])
        return [self.investigate(self.test.iloc[i].transaction_id) for i in sorted(ids,key=lambda i:-self.tscores[i])]
    def investigate(self,txn):
        idx=np.flatnonzero(self.test.transaction_id.to_numpy()==txn)
        if not len(idx):raise KeyError('Transaction not in held-out demo data')
        i=int(idx[0]); r=self.test.iloc[i]; v=float(self.tscores[i]); percentile=float(np.mean(self.vscores<=v)); return {'transaction_id':txn,'amount':float(r.amount),'vae_score':v,'vae_threshold':self.threshold,'validation_percentile':percentile,'vae_flag':v>=self.threshold,'classical_score':float(self.base.test.iloc[i].score),'augmented_score':float(self.aug_scores[i]),'human_approval_required':True,'note':'VAE score is a reconstruction + KL anomaly score, not a fraud probability. GAN-augmented probability is not calibrated.'}

class GaussianGRU(nn.Module):
    """Joint conditional Gaussian autoregressive generator with learned correlation."""
    def __init__(self):
        super().__init__();self.gru=nn.GRU(2,24,batch_first=True);self.head=nn.Sequential(nn.Linear(24+2+4,40),nn.SiLU(),nn.Linear(40,5))
    def forward(self,x,calendar):
        h=self.gru(x)[0][:,-1];raw=self.head(torch.cat([h,x[:,-7],calendar],-1));mu=x[:,-7]+raw[:,:2];sd=F.softplus(raw[:,2:4])+.03;rho=.95*raw[:,4].tanh();return mu,sd,rho
    def nll(self,x,c,y):
        mu,sd,rho=self(x,c);z=(y-mu)/sd;den=1-rho.square();return (sd.log().sum(-1)+.5*den.log()+.5*(z[:,0].square()+z[:,1].square()-2*rho*z[:,0]*z[:,1])/den).mean()

def calendar(dates):
    t=pd.DatetimeIndex(dates);w=2*np.pi*t.dayofweek.to_numpy()/7;return np.stack([np.sin(w),np.cos(w),(t.day>=26).astype(float),t.day.to_numpy()/31],1)

class ForecastGenerative:
    def __init__(self,base):
        setup(44);self.base=base; self.values=np.stack([base.inflow,base.outflow],1);self.scale=StandardScaler().fit(self.values[:650]);self.normal=self.scale.transform(self.values);self.model=GaussianGRU();opt=torch.optim.Adam(self.model.parameters(),lr=.004);indices=np.arange(28,650);x=tensor(np.stack([self.normal[i-28:i] for i in indices]));c=tensor(calendar(base.dates[indices]));y=tensor(self.normal[indices]);self.epochs=38
        for _ in range(self.epochs):
            for ix in torch.randperm(len(x)).split(64):
                opt.zero_grad();loss=self.model.nll(x[ix],c[ix],y[ix]);loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),2.);opt.step()
        self.model.eval();self.metrics={};actual=[];med=[];lo=[];hi=[];basepred=[];naive=[]
        for origin in range(830,971,30):
            p=self.paths(origin,30,160,origin);q=np.quantile(p,[.1,.5,.9],axis=0);actual.extend(self.values[origin:origin+30]);lo.extend(q[0]);med.extend(q[1]);hi.extend(q[2]);basepred.extend(np.stack([base.predict(base.models[k],base.series[k][:origin],origin,30) for k in ['inflow','outflow']],1));naive.extend(np.resize(self.values[origin-7:origin],(30,2)))
        a,m,l,h,b,s=map(np.array,(actual,med,lo,hi,basepred,naive))
        for j,k in enumerate(['inflow','outflow']):
            self.metrics[k]={'mae':float(np.abs(a[:,j]-m[:,j]).mean()),'classical_mae':float(np.abs(a[:,j]-b[:,j]).mean()),'seasonal_naive_mae':float(np.abs(a[:,j]-s[:,j]).mean()),'coverage_80':float(((a[:,j]>=l[:,j])&(a[:,j]<=h[:,j])).mean()),'pinball_p10':float(np.maximum(.1*(a[:,j]-l[:,j]),-.9*(a[:,j]-l[:,j])).mean()),'pinball_p90':float(np.maximum(.9*(a[:,j]-h[:,j]),-.1*(a[:,j]-h[:,j])).mean()),'test_days':len(a)}
    @torch.no_grad()
    def paths(self,origin,horizon,n=256,seed=87):
        history=tensor(self.normal[origin-28:origin]).unsqueeze(0).repeat(n,1,1);g=torch.Generator().manual_seed(seed);out=[];dates=pd.date_range(self.base.dates[0]+pd.Timedelta(days=origin),periods=horizon);cal=tensor(calendar(dates))
        for i in range(horizon):
            mu,sd,rho=self.model(history,cal[i].repeat(n,1));z=torch.randn(n,2,generator=g);z2=torch.stack([z[:,0],rho*z[:,0]+torch.sqrt(1-rho.square())*z[:,1]],1);v=mu+sd*z2;raw=np.maximum(0,self.scale.inverse_transform(v.numpy()));out.append(raw);v=tensor(self.scale.transform(raw));history=torch.cat([history[:,1:],v[:,None,:]],1)
        return np.stack(out,1)
    def scenario(self,horizon=30,opening=5e6,receipts=1.,expenses=1.,reserve=2e6):
        paths=self.paths(len(self.values),horizon);return summarize(paths,self.base.dates[-1],opening,receipts,expenses,reserve)

def summarize(paths,last_date,opening,receipts,expenses,reserve):
    flows=paths*np.array([receipts,expenses]); balance=opening+np.cumsum(flows[:,:,0]-flows[:,:,1],1);q=np.quantile(balance,[.1,.5,.9],axis=0);f=np.median(flows,axis=0)
    return {'model':'Joint Gaussian GRU','horizon':len(f),'opening':opening,'reserve':reserve,'closing_balance':float(q[1,-1]),'minimum_balance':float(min(opening,q[1].min())),'scenario_paths':len(paths),'empirical_shortfall_fraction':float(np.mean(np.minimum(opening,balance.min(1))<reserve)),'rows':[{'date':str((last_date+pd.Timedelta(days=i+1)).date()),'inflow':float(f[i,0]),'outflow':float(f[i,1]),'balance':float(q[1,i]),'p10':float(q[0,i]),'p90':float(q[2,i])} for i in range(len(f))],'warning':'Simulated model distribution; not a calibrated real-bank risk probability. Marginal medians need not add to median balance.'}
