from playwright.sync_api import sync_playwright
from pathlib import Path
from fastapi.testclient import TestClient
import os,tempfile,json
from findecision.app import app
from findecision.knowledge_api import knowledge
p=Path.cwd()/'FinDecision-AI-v3.html'
os.environ['KNOWLEDGE_DB']=tempfile.mkdtemp()+'/test.sqlite3'
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
 c=b.new_context(viewport={'width':1440,'height':1000});page=c.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 # Render standalone content directly to avoid environment restrictions on file navigation.
 try:page.set_content(p.read_text(),wait_until='domcontentloaded',timeout=10000);method='set_content'
 except Exception:raise
 page.wait_for_selector('#kpis .kpi');assert page.locator('html').get_attribute('data-theme')=='dark';page.click('#theme-toggle');assert page.locator('html').get_attribute('data-theme')=='light';page.click('#theme-toggle')
 page.click('[data-tab=knowledge]');page.wait_for_selector('#kb-library .kb-doc');assert page.locator('#kb-library .kb-doc').count()==3
 page.fill('#kb-title','Browser Quartz');page.fill('#kb-text','Browser Quartz settlement control requires independent treasury verification.');page.click('#kb-paste button');page.wait_for_function("document.querySelector('#kb-state').textContent.includes('indexed')")
 page.fill('#kb-question','Quartz settlement control');page.click('#kb-query button');page.wait_for_selector('#kb-answer .source');assert 'independent treasury verification' in page.locator('#kb-answer').inner_text()
 page.click('[data-tab=rag]');page.fill('#ask textarea','Quartz settlement control');page.select_option('#ask select[name=route]','rag');page.click('#ask .primary');page.wait_for_selector('#answerbody .source');assert 'Quartz' in page.locator('#answerbody').inner_text()
 page.click('[data-tab=fraud]');page.wait_for_selector('#alerts tr');page.click('#alerts tr:first-child button');page.wait_for_selector('#case:not([hidden])')
 page.click('[data-tab=forecast]');page.wait_for_selector('#forecastresult:not([hidden])');page.click('[data-tab=knowledge]');page.wait_for_selector('#kb-library .kb-doc');page.screenshot(path=str(Path(tempfile.gettempdir())/'fd3-knowledge.png'),full_page=True)
 print('Standalone browser workflow PASS:',method)
 # Route browser HTTP through actual FastAPI TestClient (browser network restrictions).
 tc=TestClient(app)
 def handle(r):
  req=r.request;path=req.url.split('http://127.0.0.1:8000',1)[1];headers=req.headers.copy();headers.pop('host',None)
  out=tc.request(req.method,path,headers=headers,content=req.post_data_buffer or b'');r.fulfill(status=out.status_code,body=out.content,headers={'Content-Type':out.headers.get('content-type','application/json'),'Access-Control-Allow-Origin':'*'})
 page.route('http://127.0.0.1:8000/**',handle)
 page.select_option('#kb-location','server');page.wait_for_function("document.querySelector('#kb-state').textContent.includes('Server connected')")
 page.fill('#kb-title','Gateway Quartz');page.fill('#kb-text','Gateway Quartz liquidity contingency planning needs independent treasury review.');page.click('#kb-paste button');page.wait_for_function("document.querySelector('#kb-state').textContent.includes('indexed')")
 page.fill('#kb-question','Gateway Quartz liquidity contingency');page.click('#kb-query button');page.wait_for_function("document.querySelector('#kb-answer').textContent.includes('Gateway Quartz')")
 assert 'Gateway Quartz' in page.locator('#kb-answer').inner_text();assert not errors,errors
 print('Connected browser workflow PASS (actual FastAPI TestClient via browser request interception)');b.close()
