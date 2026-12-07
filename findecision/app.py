import os
from pathlib import Path
from functools import lru_cache
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from .fraud import FraudEngine
from .forecast import ForecastEngine
from .rag import Retrieval
from .agents import DecisionAgent

ROOT=Path(__file__).resolve().parents[1]
@asynccontextmanager
async def lifespan(app):
    start_sync()
    try:yield
    finally:stop.set()
app=FastAPI(title='FinDecision AI',version='0.4.0',description='Banking AI portfolio: synthetic analytics and configurable public-document knowledge',lifespan=lifespan)
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
@lru_cache(maxsize=1)
def engines():
    f=FraudEngine(); c=ForecastEngine(); r=Retrieval(); return f,c,r,DecisionAgent(f,c,r)
class Scenario(BaseModel):
    model_config=ConfigDict(extra='forbid')
    horizon:int=Field(30,ge=1,le=30)
    opening:float=Field(5000000,ge=0,le=1e10,allow_inf_nan=False)
    receipts:float=Field(1,ge=0,le=2,allow_inf_nan=False)
    expenses:float=Field(1,ge=0,le=2,allow_inf_nan=False)
    reserve:float=Field(2000000,ge=0,le=1e10,allow_inf_nan=False)
class Query(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    route:Literal['auto','fraud','forecast','rag','brief']='auto'
    transaction_id:str|None=Field(None,pattern=r'^TXN-\d{6}$')
    scenario:Scenario|None=None
@app.get('/')
def home():return FileResponse(ROOT/'FinDecision-AI-v4.html',media_type='text/html')
@app.get('/legacy')
def legacy():return FileResponse(ROOT/'static/index.html')
@app.get('/api/health')
def health():return {'status':'ok','mode':'synthetic data; read-only'}
@app.get('/api/metrics')
def metrics():
    f,c,r,a=engines(); return {'fraud':f.metrics,'forecast':c.metrics,'orchestration':'LangGraph' if a.graph else 'bounded Python state machine','rag_documents':len(r.docs),'limitations':'Synthetic data; no production validation.'}
@app.get('/api/fraud/alerts')
def alerts():return engines()[0].alerts()
@app.get('/api/fraud/{transaction_id}')
def investigation(transaction_id:str):
    s=engines()[3].run('Investigate '+transaction_id,'fraud',{'transaction_id':transaction_id})
    if s['status']!='answered':raise HTTPException(404,s['result']['answer'])
    return s
@app.post('/api/forecast')
def forecast(s:Scenario):return engines()[3].run('Run liquidity scenario','forecast',s.model_dump())
@app.post('/api/ask')
def ask(q:Query):
    p=q.scenario.model_dump() if q.scenario else {}
    if q.transaction_id:p['transaction_id']=q.transaction_id
    return engines()[3].run(q.question,q.route,p)

# The original APIs stay backward compatible. The knowledge workspace uses a separate API.
from .knowledge_api import router as knowledge_router, start_sync, stop
app.include_router(knowledge_router)
from fastapi.middleware.cors import CORSMiddleware
if os.getenv('KNOWLEDGE_ALLOW_FILE_ORIGIN')=='1':
    if not os.getenv('KNOWLEDGE_TOKEN'):raise RuntimeError('Set KNOWLEDGE_TOKEN before enabling file-origin CORS.')
    app.add_middleware(CORSMiddleware,allow_origins=['null'],allow_methods=['GET','POST','DELETE'],allow_headers=['Authorization','Content-Type'])
from .generative_api import router as generative_router
app.include_router(generative_router)
