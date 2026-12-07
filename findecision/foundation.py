"""Optional model adapters. No silent substitution for unavailable foundation models."""
from functools import lru_cache
import numpy as np
import os

@lru_cache(maxsize=2)
def load_model(name):
    if name=='chronos':
        from chronos import ChronosPipeline
        return ChronosPipeline.from_pretrained(os.getenv('CHRONOS_MODEL','amazon/chronos-t5-tiny'),device_map='cpu')
    if name=='timesfm':
        import timesfm
        m=timesfm.TimesFM_2p5_200M_torch.from_pretrained(os.getenv('TIMESFM_MODEL','google/timesfm-2.5-200m-pytorch'),force_download=False)
        m.compile(timesfm.ForecastConfig(max_context=1024,max_horizon=128,normalize_inputs=True,use_continuous_quantile_head=True,fix_quantile_crossing=True));return m
    raise ValueError('Unsupported model')

def forecast_quantiles(name,series,horizon):
    """Return [series, horizon, 3], marginal quantiles, not a joint cash balance distribution."""
    m=load_model(name)
    if name=='chronos':
        import torch
        x=torch.tensor(np.asarray(series),dtype=torch.float32)
        q,_=m.predict_quantiles(x,prediction_length=horizon,quantile_levels=[.1,.5,.9],num_samples=100)
        q=q.detach().cpu().numpy()
    else:
        _,q=m.forecast(horizon=horizon,inputs=[np.asarray(s,dtype=np.float32) for s in series]);q=np.asarray(q)[:,:horizon,[1,5,9]]
    q=np.asarray(q,dtype=float)
    if q.shape!=(len(series),horizon,3) or not np.isfinite(q).all():raise ValueError('Unexpected model output shape or nonfinite forecasts.')
    return np.maximum(0,np.sort(q,axis=-1))
