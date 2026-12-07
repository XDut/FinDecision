"""Optional true SDV CTGAN experiment, separate from the built-in conditional GAN."""
import argparse,json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from findecision.fraud import make_transactions, FEATURES

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=50);p.add_argument('--samples',type=int,default=600);a=p.parse_args()
    from ctgan import CTGAN
    d=make_transactions();n=len(d);train=d.iloc[:int(.6*n)][FEATURES+['fraud']].copy();val=d.iloc[int(.6*n):int(.8*n)];test=d.iloc[int(.8*n):];disc=['hour','new_payee','prior_payments_24h','cross_border','device_change','prior_payee_senders','fraud'];model=CTGAN(epochs=a.epochs,cuda=False);model.set_random_state(42);model.fit(train,disc)
    # Conditional sampling increases class probability, not guarantees it.
    generated=model.sample(a.samples*4,condition_column='fraud',condition_value=1);generated=generated[generated.fraud==1].head(a.samples).copy()
    if generated.empty:raise RuntimeError('No minority samples generated; inspect model and training.')
    for col in FEATURES:generated[col]=generated[col].clip(train[col].min(),train[col].max())
    results={}
    for name,frame in [('baseline',train),('ctgan_augmented',pd.concat([train,generated],ignore_index=True))]:
        m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(frame[FEATURES],frame.fraud);results[name]={'validation_pr_auc':float(average_precision_score(val.fraud,m.predict_proba(val[FEATURES])[:,1])),'test_pr_auc':float(average_precision_score(test.fraud,m.predict_proba(test[FEATURES])[:,1]))}
    print(json.dumps({'synthetic_source':True,'generated_fraud_rows':len(generated),'results':results},indent=2))
if __name__=='__main__':main()
