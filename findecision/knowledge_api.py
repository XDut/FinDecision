import os, re, hmac, threading, asyncio, json
from functools import lru_cache
from pathlib import Path
from fastapi import APIRouter, Depends, Header, HTTPException, UploadFile, File
from pydantic import BaseModel, Field, ValidationError
from typing import Literal
from .knowledge import Knowledge, answer, parse_bytes, MAX_BYTES, EXTS, llm
from .rag import blocked

@lru_cache(maxsize=1)
def knowledge():return Knowledge()

def authorized(authorization:str|None=Header(default=None)):
    key=os.getenv('KNOWLEDGE_TOKEN')
    if key and not hmac.compare_digest(authorization or '', 'Bearer '+key):raise HTTPException(401,'Knowledge gateway token required.')

router=APIRouter(prefix='/api/knowledge',dependencies=[Depends(authorized)],tags=['Knowledge studio'])
class TextIn(BaseModel):
    title:str=Field(min_length=1,max_length=300)
    text:str=Field(min_length=20,max_length=600000)
class UrlIn(BaseModel):
    url:str=Field(min_length=8,max_length=2000)
    discover:bool=False
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    allow_llm:bool=False
    live:bool=False
    route:Literal['rag','auto','fraud','forecast','brief']='rag'
    scenario:dict|None=None

def fail(exc):
    # Do not expose secrets, traceback, local filesystem paths or provider responses.
    if isinstance(exc,ValueError):return HTTPException(400,str(exc)[:300])
    return HTTPException(502,'Ingestion or provider request failed. Check server logs/configuration and permissions.')

@router.get('/status')
def status():return knowledge().stats()
@router.get('/documents')
def documents():return knowledge().list_docs()
@router.post('/text')
def text(x:TextIn):
    try:return knowledge().ingest(x.title,'upload://'+x.title,'uploaded-text',[(None,x.text)])
    except Exception as exc:raise fail(exc) from exc
@router.post('/upload')
async def upload(file:UploadFile=File(...)):
    name=Path(file.filename or 'document').name
    try:
        if Path(name).suffix.lower() not in EXTS:raise ValueError('Unsupported file extension.')
        data=await file.read(MAX_BYTES+1)
        return await asyncio.to_thread(lambda:knowledge().ingest(name,'upload://'+name,'uploaded-file',parse_bytes(data,name)))
    except Exception as exc:raise fail(exc) from exc
    finally:await file.close()
@router.post('/sync')
def sync(x:UrlIn):
    try:return knowledge().sync(x.url,x.discover)
    except Exception as exc:raise fail(exc) from exc
@router.post('/sync-all')
def sync_all():return knowledge().sync_all()
@router.post('/lake')
def lake():
    try:return knowledge().sync_lake()
    except Exception as exc:raise fail(exc) from exc
@router.delete('/documents/{doc}')
def delete(doc:str):
    if not knowledge().delete(doc):raise HTTPException(404,'Document not found.')
    return {'status':'deleted'}

@router.post('/ask')
def ask(x:Question):
    q=x.question;route=x.route;trace=[]
    if blocked(q):return {'status':'blocked','result':{'answer':'Request blocked by prototype guardrails.','sources':[]},'trace':['guard: blocked']}
    if route=='auto':
        # Fixed allowlist, LLM only chooses route (never builds SQL/URLs or performs writes).
        route='brief' if re.search(r'\b(integrated|comprehensive)\b.*\b(brief|report|risk)\b',q,re.I) else 'fraud' if re.search(r'TXN-\d{6}',q,re.I) else 'forecast' if re.search(r'forecast|cash balance|cash flow|liquidity scenario',q,re.I) and not re.search(r'policy|guidance|regulation|procedure',q,re.I) else 'rag'
        if x.allow_llm and os.getenv('LLM_BASE_URL') and os.getenv('LLM_MODEL'):
            try:
                candidate=llm([{'role':'system','content':'Return exactly one route word: rag, fraud, forecast, brief. rag for policy or documents, fraud for transaction investigation with ID, forecast for requested numeric projection, brief for combined fraud and forecast. No other text.'},{'role':'user','content':q}],16).strip().lower()
                if candidate in {'rag','fraud','forecast','brief'}:route=candidate;trace.append('supervisor: LLM selected allowlisted route')
                else:trace.append('supervisor: invalid LLM route; rule fallback')
            except Exception:trace.append('supervisor: LLM unavailable; rule fallback')
        else:trace.append('supervisor: bounded rule routing')
    trace.append('route: '+route)
    if route=='rag':
        r=answer(knowledge(),q,x.allow_llm,x.live);return {'status':r['status'],'result':r,'trace':trace+r['trace']}
    from .app import engines,Scenario
    try:params=Scenario.model_validate(x.scenario or {}).model_dump()
    except ValidationError:raise HTTPException(422,'Invalid scenario values.')
    m=re.search(r'TXN-\d{6}',q,re.I)
    if m:params['transaction_id']=m.group().upper()
    state=engines()[3].run(q,route,params)
    state['trace']=trace+state['trace']+['tool data: synthetic demo model; no live banking transaction data']
    if state['status']=='answered':
        rq={'fraud':'fraud investigation controls transaction monitoring','forecast':'liquidity cash flow projections stress testing','brief':'liquidity risk funding cash flow fraud governance'}[route]
        evidence=knowledge().search(rq);state['result']['sources']=evidence
        state['result']['answer']+='\n\nModel outputs and POL references above use the synthetic demo. Public or uploaded knowledge evidence is separate; see sources.'
        state['trace'].append('knowledge: retrieved contextual evidence; no automatic banking action')
    return state

# Optional periodic sync, running only within the launched application.
stop=threading.Event()
def start_sync():
    seconds=int(os.getenv('KNOWLEDGE_SYNC_SECONDS','0'))
    if seconds<=0:return
    stop.clear()
    def worker():
        while not stop.wait(max(seconds,300)):
            try:
                kb=knowledge();kb.sync_all()
                if os.getenv('KNOWLEDGE_LAKE_DIR') or os.getenv('KNOWLEDGE_S3_BUCKET'):kb.sync_lake()
            except Exception:pass
    threading.Thread(target=worker,daemon=True,name='knowledge-sync').start()
