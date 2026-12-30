"""Capture review playback using archived Validation RGB, app scripts and session ticks. No live inference."""
import base64,sys
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
from scripts.ae708_visibility.server import page as classroom_html
from .base import *
shared=Path('scripts/classroom_live')
sq=Path('scripts/squared_live')
viewer=Path('scripts/ae708_visibility')
def capture(pg,sid):
    p=session(sid)
    meta=read(verify(p/'summary.json'))
    ticks=read(verify(p/'timeline.json'))
    assert sid==meta['sid'] and len(ticks)==int(clips[sid]['samples'])
    stream=[{'kind':'ready',**meta}]
    for f in ticks:
        img=verify(p/'frames'/f"{f['i']:05d}.jpg").read_bytes()
        stream.append({'kind':'frame',**f,'jpg':base64.b64encode(img).decode('ascii')})
    stream.append({'kind':'done',**meta,'events':len(meta['events'])})
    def handle(r):
        addr=urlsplit(r.request.url)
        assert addr.netloc=='playback.invalid'
        path=addr.path
        if path=='/':r.fulfill(body=classroom_html(list(clips)),content_type='text/html; charset=UTF-8')
        elif path=='/run/'+sid:r.fulfill(content_type='application/x-ndjson',body=''.join(json.dumps(s)+'\n' for s in stream))
        elif path.startswith('/preview/'):r.fulfill(content_type='image/jpeg',body=verify(session(path.split('/')[-1])/'frames/00000.jpg').read_bytes())
        elif path=='/style.css':r.fulfill(content_type='text/css',body=(shared/'style.css').read_bytes()+b'\n'+(sq/'style.css').read_bytes())
        elif path in ('/notice.js','/notice.css','/app.js'):
            r.fulfill(body=((sq if path=='/app.js' else viewer)/path[1:]).read_bytes(),content_type='text/css' if path.endswith('css') else 'text/javascript; charset=UTF-8')
        else:raise RuntimeError(path)
    pg.route('**/*',handle)
    pg.goto('http://playback.invalid/')
    pg.click('#zh')
    pg.select_option('#source',sid)
    pg.click('#start')
    pg.wait_for_selector('body.done, #error:not([hidden])',timeout=20000)
    assert pg.is_hidden('#error'),pg.inner_text('#error')
    pg.evaluate("async () => { await document.fonts.ready; pause();mode='reviewing';controls() }")
    dest=WORK/'replay'/sid
    dest.mkdir(parents=True,exist_ok=True)
    for i in range(len(ticks)):
        f=dest/f'{i:03}.jpg'
        if f.exists(): continue
        t=pg.evaluate("async i=>{await show(i);return [idx,ticks[idx].ms,ticks[idx].visible.length]}",i)
        assert t==[i,ticks[i]['ms'],len(ticks[i]['visible'])]
        pg.screenshot(path=str(f),type='jpeg',quality=94,animations='disabled')
    print('captured',sid,len(ticks),flush=True)
    pg.close()
if __name__=='__main__':
    with sync_playwright() as pw:
        b=browser(pw)
        for sid in (sys.argv[1:] or ['fall-19','fall-30','fall-18','fall-09','fall-02','adl-16','adl-35']):
            capture(b.new_page(viewport={'width':1366,'height':768},locale='zh-TW'),sid)
        b.close()
