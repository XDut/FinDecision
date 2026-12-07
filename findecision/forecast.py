import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

class ForecastEngine:
    def __init__(self, seed=42):
        rng=np.random.default_rng(seed); n=1000
        self.dates=pd.date_range('2024-01-01',periods=n,freq='D')
        t=np.arange(n); weekday=self.dates.dayofweek.to_numpy(); monthend=(self.dates.day>=26).astype(int)
        self.inflow=np.maximum(10000, 410000+100*t+85000*np.sin(2*np.pi*t/7)+110000*monthend+rng.normal(0,42000,n))
        self.outflow=np.maximum(10000, 435000+80*t+65000*np.cos(2*np.pi*t/7)+125000*monthend+rng.normal(0,46000,n))
        self.series={'inflow':self.inflow,'outflow':self.outflow}; self.models={}; self.metrics={}; self.residuals={}
        # Non-overlapping rolling origins for each split, 30-day recursive forecasts.
        for name, y in self.series.items():
            initial=650; calib_end=830
            model=self.fit(y[:initial]); cal=[]; actual=[]; predictions=[]; baseline=[]
            for origin in range(initial,calib_end,30):
                pred=self.predict(model,y[:origin],origin,30); cal.append(y[origin:origin+30]-pred)
            self.residuals[name]=np.array(cal)
            lo,hi=np.quantile(self.residuals[name],[.1,.9],axis=0)
            cov=[]
            for origin in range(calib_end,n-29,30):
                p=self.predict(model,y[:origin],origin,30); a=y[origin:origin+30]
                predictions.extend(p); actual.extend(a); baseline.extend(np.resize(y[origin-7:origin],30)); cov.extend((a>=p+lo)&(a<=p+hi))
            a=np.array(actual); p=np.array(predictions); b=np.array(baseline)
            self.metrics[name]={'mae':float(mean_absolute_error(a,p)), 'rmse':float(np.sqrt(mean_squared_error(a,p))), 'seasonal_naive_mae':float(mean_absolute_error(a,b)), 'wape':float(np.abs(a-p).sum()/np.abs(a).sum()),'empirical_80pct_coverage':float(np.mean(cov)), 'test_days':len(a), 'calibration_windows':len(cal)}
            # Keep the fitted model fixed so residual calibration matches deployed model.
            self.models[name]=model
    @staticmethod
    def features(y, index, date):
        return [y[-1],y[-7],y[-14],np.mean(y[-7:]),np.mean(y[-28:]),date.dayofweek,date.day,int(date.day>=26),index]
    def fit(self,y):
        x=[self.features(y[:i],i,self.dates[i]) for i in range(28,len(y))]
        return HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=15,learning_rate=.07,random_state=42).fit(x,y[28:])
    def predict(self,model,history,origin,horizon):
        y=list(history); out=[]
        for i in range(origin,origin+horizon):
            d=self.dates[0]+pd.Timedelta(days=i); p=max(0.,float(model.predict([self.features(y,i,d)])[0])); y.append(p); out.append(p)
        return np.array(out)
    def forecast(self,horizon=30,opening=5000000,receipts=1.,expenses=1.,reserve=2000000):
        if not 1<=horizon<=30: raise ValueError('Horizon must be between 1 and 30')
        if opening<0 or reserve<0 or not 0<=receipts<=2 or not 0<=expenses<=2: raise ValueError('Invalid scenario parameters')
        n=len(self.dates); inc=self.predict(self.models['inflow'],self.inflow,n,horizon)*receipts; out=self.predict(self.models['outflow'],self.outflow,n,horizon)*expenses
        balance=opening+np.cumsum(inc-out)
        # Paired rolling residual blocks preserve serial and inflow/outflow dependence.
        residual=(self.residuals['inflow'][:,:horizon]*receipts-self.residuals['outflow'][:,:horizon]*expenses)
        paths=balance[None,:]+np.cumsum(residual,axis=1); lo,hi=np.quantile(paths,[.1,.9],axis=0)
        low=float(min(opening,balance.min())); shortfall=float(np.mean(np.minimum(opening,paths.min(axis=1))<reserve))
        return {'horizon':horizon,'opening':opening,'reserve':reserve,'closing_balance':float(balance[-1]),'minimum_balance':low,'empirical_shortfall_fraction':shortfall,'scenario_paths':len(paths),'warning':'Only six calibration paths; intervals and shortfall fraction are illustrative, not calibrated risk probabilities.','rows':[{'date':str((self.dates[-1]+pd.Timedelta(days=i+1)).date()),'inflow':float(inc[i]),'outflow':float(out[i]),'balance':float(balance[i]),'p10':float(lo[i]),'p90':float(hi[i])} for i in range(horizon)],'history':[{'date':str(d.date()),'net':float(a-b)} for d,a,b in zip(self.dates[-30:],self.inflow[-30:],self.outflow[-30:])]}
