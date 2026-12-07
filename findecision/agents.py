from typing import TypedDict
from .rag import blocked

class State(TypedDict, total=False):
    question:str; route:str; params:dict; result:dict; trace:list; status:str

class DecisionAgent:
    """Bounded, read-only tool routing. Optional LangGraph runs the identical state graph."""
    def __init__(self,fraud,forecast,rag):
        self.fraud=fraud; self.forecast=forecast; self.rag=rag; self.graph=None
        try:
            from langgraph.graph import StateGraph, START, END
            graph=StateGraph(State)
            graph.add_node('guard',self.guard); graph.add_node('tool',self.tool); graph.add_node('verify',self.verify)
            graph.add_edge(START,'guard'); graph.add_conditional_edges('guard',lambda s:'verify' if s.get('status')=='blocked' else 'tool',{'verify':'verify','tool':'tool'}); graph.add_edge('tool','verify'); graph.add_edge('verify',END)
            self.graph=graph.compile()
        except ImportError:pass
    def guard(self,s):
        s=dict(s); s['trace']=['guard: input checked']; q=s.get('question','')
        if blocked(q):s.update(status='blocked',result={'answer':'Request blocked by demo safety rules.'}); return s
        if s.get('route')=='auto':
            q=q.lower(); s['route']='fraud' if 'txn-' in q else 'forecast' if any(w in q for w in ('forecast','cash flow','liquidity scenario','cash balance')) and not any(w in q for w in ('policy','procedure','rule')) else 'rag'
        s['trace'].append('supervisor: '+s['route']); return s
    def tool(self,s):
        s=dict(s); route=s['route']; p=s.get('params',{}); q=s.get('question',''); trace=list(s['trace'])
        try:
            if route=='fraud':
                import re
                m=re.search(r'TXN-\d{6}',q,re.I); txn=p.get('transaction_id') or (m.group().upper() if m else None)
                if not txn: raise ValueError('Provide a transaction ID from the fraud dashboard.')
                result=self.fraud.investigate(txn); result['policy']=self.rag.search('fraud alert review human analyst transaction evidence',k=2); result['answer']=f"{txn}: model score {result['risk_score']:.1%}. {result['recommendation']}. Supporting history and sensitivity are included. Human approval is required. [POL-01]"
                trace+=['transaction agent: model inference and sensitivity','graph agent: historical payee relationships','policy agent: retrieved review evidence']
            elif route=='forecast':
                # No extraction of arbitrary numeric values from natural language: structured input is authoritative.
                result=self.forecast.forecast(**{k:v for k,v in p.items() if k in {'horizon','opening','receipts','expenses','reserve'}})
                result['policy']=self.rag.search('liquidity reserve escalation forecast validation',k=2); result['answer']=f"{result['horizon']}-day scenario: projected closing balance ${result['closing_balance']:,.0f}; minimum ${result['minimum_balance']:,.0f}. {'Escalate for treasury review.' if result['minimum_balance']<result['reserve'] else 'Central path remains above reserve.'} Scenario settings come from the structured inputs. [POL-03]"
                trace+=['forecast agent: recursive model inference','scenario agent: paired residual paths','policy agent: liquidity review evidence']
            elif route=='brief':
                txn=p.get('transaction_id') or self.fraud.alerts(1)[0]['transaction_id']
                investigation=self.fraud.investigate(txn)
                scenario=self.forecast.forecast(**{k:v for k,v in p.items() if k in {'horizon','opening','receipts','expenses','reserve'}})
                result={'investigation':investigation,'forecast':scenario,'policy':[d for d in self.rag.docs if d['id'] in {'POL-01','POL-03','POL-06'}], 'answer':f"Integrated review: {txn} has a model risk score of {investigation['risk_score']:.1%}; {investigation['recommendation']}. [POL-01] The {scenario['horizon']}-day scenario has projected closing cash of ${scenario['closing_balance']:,.0f} and minimum cash of ${scenario['minimum_balance']:,.0f}. {'Escalate reserve breach for review.' if scenario['minimum_balance']<scenario['reserve'] else 'Central path remains above the reserve.'} [POL-03] These are separate analytical signals, not evidence that fraud causes liquidity changes. Human review required. [POL-06]"}
                trace+=['fraud agent: held-out transaction investigation','forecast agent: liquidity scenario','policy agent: combined decision controls','report agent: grounded integrated brief']
            elif route=='rag':
                result=self.rag.answer(q); trace+=result['trace']
            else: raise ValueError('Unsupported route')
            s.update(result=result,status=result.get('status','answered'),trace=trace)
        except (ValueError,KeyError,TypeError) as exc:s.update(result={'answer':str(exc)},status='abstained',trace=trace+['tool: invalid or missing input'])
        return s
    def verify(self,s):
        s=dict(s); s['trace']=list(s['trace'])+['review: read-only result; no banking action executed']; return s
    def run(self,question,route='auto',params=None):
        s={'question':question,'route':route,'params':params or {}}
        if self.graph:return self.graph.invoke(s)
        s=self.guard(s)
        if s.get('status')!='blocked':s=self.tool(s)
        return self.verify(s)
