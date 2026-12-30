"""CPU smoke test of the frozen 708-D AE on two Validation examples. No Test input."""
from pathlib import Path
import json,hashlib,sys
from collections import defaultdict,deque
import numpy as np
import torch
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'src'))
from fall_detect.models.autoencoder import Autoencoder

def reproduce():
    cfg=json.loads((base/'examples/expected.json').read_text(encoding='utf8'))
    for name,sha in cfg['hashes'].items():
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,name
    torch.set_num_threads(1)
    ck=torch.load(base/'model/model.pt',map_location='cpu',weights_only=True)
    assert ck['best_epoch']==31 and ck['shape']==[708,256,64,256,708]
    assert ck['recipe']==cfg['recipe'] and ck['method']==cfg['method']
    net=Autoencoder(708,256,64)
    net.load_state_dict(ck['state_dict'],strict=True)
    net.eval()
    with np.load(base/'model/scaler.npz',allow_pickle=False) as z:
        mu,sigma=z['mean'],z['scale']
        assert mu.shape==sigma.shape==(708,) and np.all(sigma>0)
    with torch.inference_mode():
        for sid in ('adl-16','fall-19'):
            with np.load(base/f'examples/{sid}.npz',allow_pickle=False) as z:
                x,mask=z['features'],z['observed']
                assert mask.dtype==np.bool_ and np.array_equal(mask,np.isfinite(x))
                assert x.shape==(len(cfg['examples'][sid]['windows']),708)
                raw=torch.from_numpy(((np.where(mask,x,mu)-mu)/sigma).astype('float32'))
                ok=torch.from_numpy(mask)
                reconstructed=torch.cat([net(v) for v in raw.split(1)])
                error=(raw-reconstructed).square().masked_fill(~ok,0).sum(1)/ok.sum(1)
                values=error.numpy()
            sample=cfg['examples'][sid]
            windows=sample['windows']
            ref=np.array([w[3] for w in windows])
            np.testing.assert_allclose(values,ref,atol=4e-6,rtol=4e-6)
            histories=defaultdict(lambda:deque(maxlen=3))
            last={}
            alarms=[]
            for (track,tick,ms,saved),v in sorted(zip(windows,values),key=lambda pair:pair[0][1]):
                q=histories[track]
                if last.get(track)!=tick-1:q.clear()
                last[track]=tick
                q.append(float(v))
                if len(q)==3 and min(q)>cfg['threshold']:alarms.append(ms)
            first=min(alarms,default=None)
            assert first==sample['first_ms']
            result='normal' if first is None else 'event at %.3f s'%(first/1000)
            print(f"{sid}: {len(values)} valid windows, max abs error {np.max(np.abs(values-ref)):.3g}, {result}")
if __name__=='__main__':reproduce()
