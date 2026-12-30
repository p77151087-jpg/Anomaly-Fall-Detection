"""Paths and integrity checks for the local 708-D course submission."""
from pathlib import Path
import hashlib, csv, json
ROOT = Path(__file__).resolve().parents[2]
assert Path.cwd() == ROOT
OUT = Path('outputs/ae708-submission-20261222-001')
WORK = OUT/'production'
BOOK = OUT/'Term_project'
A,B,C='ur-squared-descent-ae-20261222-001','ur-squared-descent-test-20261222-001','ae708-visibility-20261222-001'
VAL,TEST,LIVE=Path('outputs')/A,Path('outputs')/B,Path('outputs')/C/'raw-01'
FIT=Path('runs')/A/'fit'
DOC=Path('docs/validation')
CLIPS=DOC/C/'clips.csv'
PDF='Team project report(accuracy  F1 score).pdf'
MOV='UR_Fall_Demo_zh-TW.mp4'
NB='Accuracy and F1 score calculation.ipynb'
DATA='UR_Fall_dataset.zip'
SRC='Team project source code.zip'
FINAL='AD_project_UR_Fall_708AE.zip'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(p,x):
    with p.open('x',encoding='utf-8',newline='\n') as f:f.write(x)
def save(p,d):store(p,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def check(p,v):
    assert sha(p)==v, str(p)
locks={DOC/A/'delivery.json':'8ce66e24ce2da0972a52084951c8b0c295b3569b4e0c534a558704e383d04437',
       DOC/B/'delivery.json':'0c0cba0eb74e29494c288e1e9e787d6312278f09259787b0084df5efbf8fabca',
       DOC/C/'delivery.json':'6f13deab3ec8061ce4d3542ef2d8bc03b1309fc37a89e44c1c3c001086b0dba3',
       LIVE/'complete.json':'722a8abd824e35c42cd19a43db3b77f109c9dffb4768e2f012267f21efc45434'}
for key,v in locks.items():check(key,v)
pins={}
for key in locks:pins.update(read(key))
def verify(p):
    check(p,pins[p.as_posix()])
    return p
for key in (VAL,TEST):
    p=key/'result-hashes.json'
    verify(p)
    pins.update(read(p))
clips={d['id']:d for d in rows(verify(CLIPS))}
def session(k): return LIVE/'sessions'/clips[k]['run']
def browser(pw):return pw.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu','--no-first-run'])
def webfile(p):return p.resolve().as_uri()
if __name__=='__main__':
    for p in (VAL/'new-windows.csv',TEST/'events.csv',FIT/'training-history.csv',FIT/'training.json'):verify(p)
    print('pinned',len(pins),len(clips))
