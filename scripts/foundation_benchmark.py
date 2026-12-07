"""Optional zero-shot rolling-origin comparison; downloads model weights when invoked."""
import argparse,json
import numpy as np
from findecision.forecast import ForecastEngine
from findecision.foundation import forecast_quantiles

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['chronos','timesfm'],required=True);a=p.parse_args();f=ForecastEngine();actual=[];q=[]
    for o in range(830,971,30):
        actual.append(np.stack([f.inflow[o:o+30],f.outflow[o:o+30]],0));q.append(forecast_quantiles(a.model,[f.inflow[:o],f.outflow[:o]],30))
    y=np.concatenate(actual,axis=1);pred=np.concatenate(q,axis=1);result={}
    for j,k in enumerate(['inflow','outflow']):result[k]={'mae':float(np.abs(y[j]-pred[j,:,1]).mean()),'coverage_80':float(((y[j]>=pred[j,:,0])&(y[j]<=pred[j,:,2])).mean()),'classical_mae':f.metrics[k]['mae']}
    print(json.dumps({'model':a.model,'data':'synthetic','metrics':result},indent=2))
if __name__=='__main__':main()
