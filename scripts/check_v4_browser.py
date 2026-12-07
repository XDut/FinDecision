"""Rendered browser smoke test. Run with playwright and a Chromium installation."""
import os, json
from pathlib import Path
from playwright.sync_api import sync_playwright
from fastapi.testclient import TestClient
from findecision.app import app
ROOT=Path(__file__).resolve().parents[1]
def main():
    errors=[];result={};client=TestClient(app)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1440,'height':950});page.on('pageerror',lambda e:errors.append(str(e)))
        def request(url,method,body):
            from urllib.parse import urlsplit
            from concurrent.futures import ThreadPoolExecutor
            u=urlsplit(url);path=u.path+('?' +u.query if u.query else '')
            if u.hostname not in ('127.0.0.1','localhost'):raise ValueError('External request forbidden during test')
            with ThreadPoolExecutor(max_workers=1) as pool:
                response=pool.submit(client.request,method,path,content=body or None,headers={'Content-Type':'application/json'} if body else {}).result()
            return {'status':response.status_code,'body':response.text,'type':response.headers.get('content-type','text/plain')}
        page.expose_function('fdTestRequest',request)
        page.evaluate("() => { window.fetch=async (url,opts={})=>{const r=await window.fdTestRequest(url,opts.method||'GET',opts.body||null);return new Response(r.body,{status:r.status,headers:{'Content-Type':r.type}})}; }")
        page.set_content((ROOT/'FinDecision-AI-v4.html').read_text());page.locator('[data-tab=generative]').click();assert page.locator('#gen-fraud-metrics tr').count()==3;assert page.locator('#gen-forecast-rows tr').count()==30
        page.locator('#gen-scenario input[name=horizon]').fill('7');page.locator('#gen-scenario button').click();assert page.locator('#gen-forecast-rows tr').count()==7;page.locator('#gen-samples').click();assert page.locator('#gen-sample-table tbody tr').count()==10;page.locator('#gen-brief').click();assert 'Human review required' in page.locator('#gen-brief-result').inner_text();page.locator('#theme-toggle').click();assert page.locator('html').get_attribute('data-theme')=='light';page.locator('#theme-toggle').click();result['offline']='passed';page.screenshot(path='/tmp/findecision-v4.png',full_page=True)
        page.locator('#gen-mode').select_option('server');page.locator('#gen-load').click();page.wait_for_function("document.getElementById('gen-status').textContent.includes('Connected result')",timeout=180000);assert page.locator('#gen-fraud-metrics tr').count()==3;page.locator('#gen-brief').click();page.wait_for_function("document.getElementById('gen-brief-result').textContent.includes('Human review required')",timeout=30000);result['connected_testclient']='passed';page.locator('#gen-foundation-run').click();page.wait_for_function("document.getElementById('gen-status').textContent.includes('disabled')",timeout=30000);result['foundation_disabled_message']='passed';assert not errors,errors;browser.close()
    print(json.dumps(result,indent=2));return result
if __name__=='__main__':main()
