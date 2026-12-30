"""Decode entire submitted movie. Inspect layout at representative timestamps, and verify audio length."""
from .base import *
import subprocess,sys
import imageio_ffmpeg
import numpy as np
import cv2
dest=BOOK/MOV
exe=imageio_ffmpeg.get_ffmpeg_exe()
pr=subprocess.run([exe,'-hide_banner','-i',str(dest),'-f','null','-'],capture_output=True)
info=pr.stderr.decode('utf-8',errors='replace')
assert pr.returncode==0
print('\n'.join(l for l in info.splitlines() if 'Duration:' in l or 'Stream #0:' in l or 'frame= 9000' in l)[:570])
assert all(k in info for k in ['00:05:00.00','1920x1080','30 fps','h264','aac','yuv420p'])
cap=cv2.VideoCapture(str(dest.resolve()))
assert cap.isOpened() and int(cap.get(7))==9000 and cap.get(5)==30
times=[11,21,39,62,83,105,124,143,161,178,197,217,232,254,276,291]
qa=WORK/'frames'
qa.mkdir(exist_ok=True)
for i,t in enumerate(times):
    cap.set(1,t*30)
    ok,m=cap.read()
    assert ok
    # Emit decoded presentation frames for review.
    p=qa/f'{i+1:02}.jpg'
    if not p.exists():cv2.imencode('.jpg',cv2.resize(m,(800,450),interpolation=cv2.INTER_AREA))[1].tofile(str(p))
cap.release()
a=subprocess.check_output([exe,'-loglevel','error','-i',str(dest),'-vn','-ar','16000','-ac','1','-f','f32le','-'])
pcm=np.frombuffer(a,dtype='f')
levels=[]
assert 300<=len(pcm)/16000<300.1
for a,b,s in read(WORK/'captions.json'):
    w=pcm[round(a*16000):round(b*16000)]
    levels.append(float(np.mean(np.square(w))**.5))
assert len(levels)==64 and min(levels)>.009
print('audio',len(pcm)/16000,'min cue rms',min(levels),'peak',np.abs(pcm).max(),'bytes',dest.stat().st_size)
if not (WORK/'media_check.json').exists():
    save(WORK/'media_check.json',dict(duration_s=300,frames=9000,size=[1920,1080],video='H.264 yuv420p',audio='AAC',fps=30,cues=64,min_cue_rms=min(levels),sha256=sha(dest)))
