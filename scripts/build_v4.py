"""Rebuild standalone from the v3 template and actual trained generative outputs."""
import json
from pathlib import Path
import numpy as np
from findecision.generative_api import models
ROOT=Path(__file__).resolve().parents[1]
def main():
    f,c=models();data={'fraud':f.metrics,'forecast':c.metrics,'cases':f.alerts(),'samples':f.sample(10).round(4).to_dict('records'),'paths':np.rint(c.paths(len(c.values),30)).astype(int).tolist(),'last_date':str(c.base.dates[-1].date())}
    (ROOT/'reports/generative-benchmark.json').write_text(json.dumps({k:data[k] for k in ['fraud','forecast']},indent=2))
    html=(ROOT/'static/v3-template.html').read_text();html=html.replace('FinDecision AI 3.0','FinDecision AI 4.0').replace('FinDecision AI · v3.0','FinDecision AI · v4.0').replace('Knowledge Intelligence</title>','Generative Decision Intelligence</title>')
    html=html.replace('<button data-tab="knowledge">','<button data-tab="generative">GenAI Model Lab</button><button data-tab="knowledge">',1)
    html=html.replace("knowledge:'BankGPT / Knowledge Studio'", "generative:'Generative AI / Model Lab',knowledge:'BankGPT / Knowledge Studio'")
    html=html.replace('<section id="knowledge"', (ROOT/'static/generative-panel.html').read_text()+'\n<section id="knowledge"',1)
    html=html.replace('</script></body></html>', '\nconst genSnapshot='+json.dumps(data,separators=(',',':'),allow_nan=False).replace('</','<\\/')+';\n'+(ROOT/'static/generative-lab.js').read_text()+'\n</script></body></html>')
    (ROOT/'FinDecision-AI-v4.html').write_text(html)
if __name__=='__main__':main()
