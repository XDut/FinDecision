import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, brier_score_loss

FEATURES = ['log_amount', 'hour', 'new_payee', 'prior_payments_24h', 'amount_ratio', 'cross_border', 'device_change', 'prior_payee_senders']

def make_transactions(n=14000, seed=42):
    rng = np.random.default_rng(seed)
    account = rng.integers(0, 1200, n)
    payee = rng.integers(0, 1600, n)
    amount = np.round(rng.lognormal(6.1, 1.1, n), 2)
    hour = rng.integers(0, 24, n)
    cross = rng.binomial(1, .14, n)
    device = rng.binomial(1, .09, n)
    history, payees, recent, prior_senders = {}, {}, {}, {}
    rows = []
    for i in range(n):
        a, p = int(account[i]), int(payee[i]); t = i * 8
        h = history.setdefault(a, [0., 0]); seen = payees.setdefault(a, set()); r = recent.setdefault(a, [])
        r[:] = [x for x in r if x > t - 1440]
        prior = prior_senders.setdefault(p, set())
        ratio = float(amount[i] / max(h[0] / h[1], 1)) if h[1] else 1.
        new = int(p not in seen)
        # Simulation labels are generated from a noisy relationship, never used as features.
        logit = -6.5 + .85*new + .65*cross[i] + 1.8*device[i] + .7*(hour[i]<5) + .85*np.log1p(min(ratio, 20)) + .55*len(r) + .10*min(len(prior), 10)
        prob = 1/(1+np.exp(-logit))
        rows.append([f'TXN-{i:06}', f'A-{a:04}', f'P-{p:04}', t, float(amount[i]), float(np.log1p(amount[i])), int(hour[i]), new, len(r), ratio, int(cross[i]), int(device[i]), len(prior), int(rng.random()<prob)])
        h[0] += amount[i]; h[1] += 1; seen.add(p); r.append(t); prior.add(a)
    return pd.DataFrame(rows, columns=['transaction_id','account_id','payee_id','minute','amount']+FEATURES+['fraud'])

class FraudEngine:
    def __init__(self):
        self.data = make_transactions()
        train, validation, test = np.split(np.arange(len(self.data)), [int(.6*len(self.data)), int(.8*len(self.data))])
        x, y = self.data[FEATURES], self.data.fraud
        self.baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x.iloc[train],y.iloc[train])
        self.boosting = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=15, learning_rate=.08, random_state=42).fit(x.iloc[train], y.iloc[train])
        self.anomaly = IsolationForest(n_estimators=80, random_state=42, n_jobs=1).fit(x.iloc[train])
        candidates={'logistic_regression':self.baseline,'gradient_boosting':self.boosting}
        validation_ap={name:float(average_precision_score(y.iloc[validation],model.predict_proba(x.iloc[validation])[:,1])) for name,model in candidates.items()}
        self.selected_model=max(validation_ap,key=validation_ap.get); self.model=candidates[self.selected_model]
        # Review capacity chosen on validation, never the test split.
        self.threshold = float(np.quantile(self.model.predict_proba(x.iloc[validation])[:,1], .95))
        self.test = self.data.iloc[test].copy()
        self.test['score'] = self.model.predict_proba(x.iloc[test])[:,1]
        self.test['anomaly_score'] = -self.anomaly.decision_function(x.iloc[test])
        self.metrics = {'test_transactions':len(test), 'test_prevalence':float(y.iloc[test].mean()), 'threshold':self.threshold, 'selected_model':self.selected_model, 'validation_pr_auc':validation_ap, 'models':{}}
        for name, model in [('logistic_regression', self.baseline), ('gradient_boosting', self.boosting)]:
            p = model.predict_proba(x.iloc[test])[:,1]; cut = float(np.quantile(model.predict_proba(x.iloc[validation])[:,1], .95)); pred = p >= cut
            self.metrics['models'][name] = {'pr_auc':float(average_precision_score(y.iloc[test],p)), 'roc_auc':float(roc_auc_score(y.iloc[test],p)), 'precision':float(precision_score(y.iloc[test],pred,zero_division=0)), 'recall':float(recall_score(y.iloc[test],pred,zero_division=0)), 'review_rate':float(pred.mean()), 'brier':float(brier_score_loss(y.iloc[test],p))}
    def alerts(self, limit=20):
        cols = ['transaction_id','account_id','payee_id','amount','score','anomaly_score']
        return self.test.nlargest(limit,'score')[cols].to_dict('records')
    def investigate(self, txn):
        match = self.test[self.test.transaction_id == txn]
        if match.empty: raise KeyError('Transaction not in held-out demo data')
        r = match.iloc[0]; x = match[FEATURES]; score = float(r.score)
        # Local sensitivity: replace one feature with training reference; not SHAP or causal explanation.
        refs = self.data.iloc[:int(.6*len(self.data))][FEATURES].median()
        impacts=[]
        for f in FEATURES:
            changed = x.copy(); changed.loc[:,f] = refs[f]
            impacts.append({'feature':f,'value':float(r[f]),'score_delta':score-float(self.model.predict_proba(changed)[0,1])})
        prior = self.data[(self.data.minute<r.minute)&(self.data.payee_id==r.payee_id)]
        return {'transaction_id':txn,'account_id':str(r.account_id),'payee_id':str(r.payee_id),'amount':float(r.amount),'risk_score':score,'anomaly_score':float(r.anomaly_score),'review_threshold':self.threshold,'recommendation':'Manual review' if score>=self.threshold else 'No priority escalation; analyst discretion','feature_sensitivity':sorted(impacts,key=lambda x:abs(x['score_delta']),reverse=True),'graph_evidence':{'prior_unique_senders':int(prior.account_id.nunique()),'prior_payments':len(prior)},'explanation_method':'One-feature replacement with training median; not causal or SHAP.','human_approval_required':True}
