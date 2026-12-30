"""Offline review of archived UR-FALL scores. Run python score.py <UR_Fall_dataset.zip>."""
from pathlib import Path
import csv, hashlib, io, json, math, re, sys, zipfile
from collections import Counter, defaultdict, deque

def load_results(path):
    with zipfile.ZipFile(path) as z:
        root='UR_Fall_dataset/'
        manifest=z.read(root+'SHA256SUMS.txt').decode().splitlines()
        assert len(z.namelist())==len(manifest)+1
        for line in manifest:
            sha,fn=line.split('  ',1)
            assert hashlib.sha256(z.read(root+fn)).hexdigest()==sha,fn
        def unpack(name):
            text=z.read(root+name).decode('utf-8-sig')
            return json.loads(text) if name.endswith('.json') else list(csv.DictReader(io.StringIO(text)))
        model,fit=unpack('model.json'),unpack('train/fit.json')
        full={s:{k:unpack(f'{s}/{k}.csv') for k in ('sequences','events','windows','display','comparison')} for s in ('validation','test')}
        history,live=unpack('train/loss.csv'),unpack('validation/live.csv')
    train=set(fit['train'])
    val,test=({row['sequence_id'] for row in full[s]['sequences']} for s in ('validation','test'))
    assert len(train)==24 and len(val)==len(test)==23 and len(train|val|test)==70
    assert all(i.startswith('adl-') for i in train)
    assert set(fit['validation_adl'])=={i for i in val if i.startswith('adl-')}
    assert model['k']==3 and model['stride']==1 and model['calibration_source']=='Validation'
    assert model['prior_test_seen'] and len(history)==fit['epochs']==41
    best=min(history,key=lambda r:float(r['val_normal_loss']))
    assert int(best['epoch'])==fit['best_epoch']==31 and float(best['val_normal_loss'])==fit['best_loss']
    print(f"Train ADL {len(train)} / Validation {len(val)} / Test {len(test)}   |   70 distinct IDs")
    print("Best epoch",best['epoch'],"   Train MSE %.6f   Validation ADL MSE %.6f"%(float(best['train_loss']),fit['best_loss']))
    print("Frozen K3 threshold",repr(model['threshold']))
    return model,fit,history,full,live

def number(value):
    if value=='':return None
    x=float(value)
    assert math.isfinite(x)
    return x

def tracks(s):
    return set(re.findall(r'\d+',s))

def replay(tables,threshold):
    """Rebuild K3 and event starts from raw scores, independently for every track."""
    seq={r['sequence_id']:r for r in tables['sequences']}
    assert len(seq)==len(tables['sequences'])==23
    scores=defaultdict(list)
    for w in tables['windows']:scores[w['sequence_id']].append(w)
    assert set(scores)==set(seq)
    events=[]
    flags=defaultdict(set)
    out={}
    for sid,row in sorted(seq.items()):
        last,active,history={}, {}, defaultdict(lambda:deque(maxlen=3))
        times,valid,k3,raw=set(),set(),{},[]
        seen=set()
        for w in sorted(scores[sid],key=lambda v:int(v['sample_index'])):
            k,i=w['track_id'],int(w['sample_index'])
            assert (k,i) not in seen
            seen.add((k,i))
            times.add(i)
            t=number(w['available_at_ms'])
            value=number(w['raw_score'])
            if last.get(k)!=i-1 or value is None:
                history[k].clear()
                active.pop(k,None)
            last[k]=i
            if value is not None:
                assert k and value>=0
                valid.add(i)
                raw.append(value)
                history[k].append(value)
            score=min(history[k]) if len(history[k])==3 else None
            assert score==number(w['event_score']),(sid,k,i,score)
            if score is not None:k3[i]=max(score,k3.get(i,-math.inf))
            alarm=score is not None and score>threshold
            state='unknown' if value is None else 'warming_up' if score is None else 'suspected_fall' if alarm else 'normal'
            assert state==w['state'],(sid,i,state)
            if alarm:
                flags[sid,i].add(k)
                if k not in active:
                    active[k]=[sid,k,t,t,value]
                    events.append(active[k])
                active[k][3]=t
                active[k][4]=max(active[k][4],value)
            else:active.pop(k,None)
        assert [len(times),len(valid),len(k3)]==[int(row[n]) for n in ('n_scheduled_endpoints','n_valid_endpoints','n_k3_endpoints')]
        peak=max(k3.values(),default=None)
        assert peak==number(row['sequence_score'])
        pred=None if peak is None else int(peak>threshold)
        label=int(row['label'])
        assert label==int(sid.startswith('fall-'))
        outcome='unknown' if pred is None else ('TP' if pred else 'FN') if label else ('FP' if pred else 'TN')
        assert pred==number(row['prediction']) and outcome==row['outcome']
        starts=sorted(e[2] for e in events if e[0]==sid)
        assert len(starts)==int(row.get('events',row.get('event_count')))
        assert (starts[0] if starts else None)==number(row['first_alarm_ms'])
        out[sid]=dict(label=label,outcome=outcome,first=starts[0] if starts else None,
                      n=len(times),valid=len(valid),raw=max(raw,default=None),peak=peak,events=len(starts))
    archive=[[e['sequence_id'], e['track_id'],float(e['confirmed_start_ms']),float(e['last_active_ms']),float(e['peak_score'])] for e in tables['events']]
    assert sorted(events)==sorted(archive)
    visible=defaultdict(list)
    grid=set()
    for d in tables['display']:
        sid,i=d['sequence_id'],int(d['sample_index'])
        assert (sid,i) not in grid and sid in seq
        grid.add((sid,i))
        a,v=tracks(d['active_tracks']),tracks(d['visible_tracks'])
        assert v<=a and a==flags.get((sid,i),set()),(sid,i,a,v)
        if 'good_tracks' in d:assert v==a.intersection(tracks(d['good_tracks']))
        if v:visible[sid].append(float(d.get('ms',d.get('timestamp_ms'))))
    assert set(flags)<=grid
    for sid,row in seq.items():
        first=min(visible[sid],default=None)
        assert first==number(row['first_visible_ms']) and len(visible[sid])==int(row['visible_ticks'])
        out[sid].update(visible=first,red=len(visible[sid]))
    return out

def measures(rows):
    c=Counter(v['outcome'] for v in rows)
    n=len(rows)
    tp,tn,fp,fn,u=(c[k] for k in ('TP','TN','FP','FN','unknown'))
    assert tp+tn+fp+fn+u==n
    div=lambda a,b:a/b if b else float('nan')
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,unknown=u,N=n,
        accuracy=div(tp+tn,n),binary_accuracy=div(tp+tn,n-u),precision=div(tp,tp+fp),
        recall=div(tp,tp+fn),overall_recall=div(tp,sum(v['label'] for v in rows)),
        f1=div(2*tp,2*tp+fp+fn))

def report(name,results):
    rows=list(results.values())
    m=measures(rows)
    print(f"\n{name}  |  TP {m['TP']}   TN {m['TN']}   FP {m['FP']}   FN {m['FN']}   unknown {m['unknown']}")
    print("Accuracy %.2f%% (%d/%d)   binary %.2f%% (%d/%d)"%(100*m['accuracy'],m['TP']+m['TN'],m['N'],100*m['binary_accuracy'],m['TP']+m['TN'],m['N']-m['unknown']))
    print("Fall Precision %.4f   Recall %.4f   F1 %.4f"%(m['precision'],m['recall'],m['f1']))
    n=sum(v['n'] for v in rows)
    valid=sum(v['valid'] for v in rows)
    print("Valid endpoints %d/%d (%.2f%%)   Events %d   Falls with red overlay %d/15"%
          (valid,n,valid/n*100,sum(v['events'] for v in rows),sum(v['label'] and v['red']>0 for v in rows)))
    for sid,v in results.items():
        if v['outcome'] in ('FP','FN','unknown'):
            print(sid,v['outcome'],'single max',v['raw'],'K3 max',v['peak'])
    return m

def verify_live(validation,live):
    assert len(live)==len(validation)==23
    assert set(validation)=={item['id'] for item in live}
    for item in live:
        v=validation[item['id']]
        assert item['outcome']==v['outcome']
        assert int(item['events'])==v['events'] and int(item['red_before'])==int(item['red_now'])==v['red']
        assert (int(item['record_ticks'])>0)==(v['events']>0)
        if v['first'] is not None:assert abs(float(item['first_s'])-v['first']/1000)<.00051
        else:assert not item['first_s']
    print('Validation replay agrees on all 23 clips. Aggregate FPS %.2f'%(sum(int(v['rgb']) for v in live)/sum(float(v['seconds']) for v in live)))

def historical(tables,test):
    data=tables['comparison']
    assert len(data)==len(test) and {r['sequence_id'] for r in data}==set(test)
    assert all(r['squared']==test[r['sequence_id']]['outcome'] for r in data)
    for method in ('wide','ae612','squared','combo'):
        m=measures([dict(outcome=r[method],label=int(r['label'])) for r in data])
        print(f"{method:9}  {m['accuracy']:.2%}   F1 {m['f1']:.4f}   FP {m['FP']}   FN {m['FN']}   ", ' '.join(r['sequence_id'] for r in data if r[method] in ['FP','FN']))

def main(p):
    model,fit,history,full,live=load_results(p)
    predictions={s:replay(t,model['threshold']) for s,t in full.items()}
    for name,result in predictions.items():report(name,result)
    verify_live(predictions['validation'],live)
    historical(full['test'],predictions['test'])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('UR_Fall_dataset.zip'))
