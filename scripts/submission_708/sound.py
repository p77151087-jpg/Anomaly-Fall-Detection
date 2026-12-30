"""Build 300 s PCM and synchronize 64 Traditional Chinese captions to individual narration takes."""
from .base import *
import subprocess, imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
HERE=Path(__file__).resolve().parent
DUR=[17,17,19,18,19,18,20,18,20,19,18,19,19,20,19,20]
assert sum(DUR)==300
HZ=24000
def clock(t):
    t=int(round(t*1000))
    return f'{t//3600000:02}:{t//60000%60:02}:{t//1000%60:02},{t%1000:03}'
def take(file):
    hz,data=wavfile.read(file)
    assert hz==HZ
    x=data.astype(float)/32768
    active=np.where(np.abs(x)>0.011)[0]
    x=x[max(0,active[0]-1440):active[-1]+2600].copy()
    x[:200]*=np.linspace(0,1,200)
    x[-500:]*=np.linspace(1,0,500)
    return x
def speed(x,rate):
    if abs(1-rate)<.003:return x
    f=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','f32le','-ar',str(HZ),'-ac','1','-i','-','-af',f'atempo={rate:.6f}','-f','f32le','-']
    return np.frombuffer(subprocess.check_output(f,input=x.astype('f').tobytes()),dtype='f').astype(float)
def render():
    folder=WORK/'zh/narration'
    full=np.zeros(HZ*300)
    script=[s.split('|') for s in (HERE/'zh.txt').read_text(encoding='utf8').strip().splitlines()]
    caps=[]
    for j,(dur,cues) in enumerate(zip(DUR,script)):
        t0=sum(DUR[:j])
        pair=[take(folder/f'{j+1:02}{letter}.wav') for letter in 'ab']
        rate=max(.935,sum(map(len,pair))/HZ/(dur-2.18))
        pair=[speed(w,rate) for w in pair]
        rest=dur-sum(map(len,pair))/HZ
        start=t0+min(1.25,rest*.28)
        for q,w in enumerate(pair):
            if q:start+=min(1.65,rest*.36)
            w*=min(.9/np.abs(w).max(),.121/np.mean(w*w)**.5)
            offset=round(start*HZ)
            full[offset:offset+len(w)]=w
            y1,y2=cues[q*2:q*2+2]
            # Find an inter-clause pause close to the expected punctuation.
            s=uniform_filter1d(w**2,size=2800)
            target=len(y1)/(len(y1)+len(y2))
            target=.13+.74*target
            d=np.arange(len(s))/len(s)-target
            ix=np.argmin(np.log10(np.maximum(s,1e-7))+45*d**2)
            ix=max(int(.23*len(w)),min(int(.77*len(w)),ix))
            mid=start+ix/HZ
            end=start+len(w)/HZ
            caps.extend([(start-.14,mid-.026,y1),(mid,end+.24,y2)])
            start=end
        print(j+1,'rate',round(rate,2),'end gap',round(t0+dur-start,2))
        assert start<t0+dur-.27
    assert len(caps)==64 and all(0<=a<b<=300 for a,b,t in caps)
    assert all(b<=d for (a,b,_),(d,e,__) in zip(caps,caps[1:]))
    snd=WORK/'narration.wav'
    assert not snd.exists()
    wavfile.write(snd,HZ,(full*32767).astype('int16'))
    save(WORK/'captions.json',caps)
    (BOOK/'Subtitles').mkdir(parents=True,exist_ok=True)
    store(BOOK/'Subtitles'/MOV.replace('.mp4','.srt'),'\n'.join(f'{n}\n{clock(a)} --> {clock(b)}\n{t}\n' for n,(a,b,t) in enumerate(caps,1)))
if __name__=='__main__':render()
