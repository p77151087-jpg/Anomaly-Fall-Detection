"""Compile a compact table-only scoring archive with a separate Validation gallery."""
from .base import *
import io,zipfile
def blob(o):return (json.dumps(o,ensure_ascii=False,indent=2)+'\n').encode('utf8')
def bundle(p,root,files):
    assert not p.exists()
    entries={name:(f.read_bytes() if isinstance(f,Path) else f) for name,f in files.items()}
    manifest=''.join(hashlib.sha256(data).hexdigest()+'  '+name+'\n' for name,data in sorted(entries.items()))
    entries['SHA256SUMS.txt']=manifest.encode('utf8')
    with zipfile.ZipFile(p,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for k,d in sorted(entries.items()):
            if k.lower().endswith(('.mp4','.zip','.png','.jpg','.pdf')):
                z.writestr(root+'/'+k,d,compress_type=zipfile.ZIP_STORED)
            else:z.writestr(root+'/'+k,d)
    with zipfile.ZipFile(p) as z:assert not z.testzip()
    print(p.name,len(entries),p.stat().st_size)
def main():
    original=read(verify(FIT.parent/'lock.json'))
    cal=read(verify(VAL/'calibration.json'))
    meta=read(verify(TEST/'metrics.json'))
    hist=read(verify(FIT/'training.json'))
    header=read(verify(session('fall-19')/'summary.json'))
    assert cal['chosen']['threshold']==meta['threshold']==header['threshold']
    assert all(d['strict'] for d in header['loads'].values())
    assert meta['prior_test_seen'] and meta['test_passes']==1 and not meta['training_epochs'] and not meta['calibrations']
    assert meta['split_hash']==original['split']
    for key in ['model.pt','scaler.npz']:verify(FIT/key)
    info={'version':'UR-FALL / cam0 / 708-D squared descent / pure AE',
          'fit_run':A,'test_run':B,'display_run':C,'threshold':meta['threshold'],
          'calibration_source':'Validation','comparison':'strictly greater than','k':3,
          'sample_rate_hz':30,'stride':1,'window_length':30,
          'prior_test_seen':True,'split_sha256':original['split'],
          'fit_settings':original['config'],'weights':header['loads'],
          'fit_artifacts_sha256':{k:pins[(FIT/k).as_posix()] for k in ['model.pt','scaler.npz']},
          'source_pins':{p.as_posix():v for p,v in locks.items()}}
    files={'README.txt':("""UR-FALL | 708 維平方純 AE | Camera 0
這是重算指標用的封存輸出。Test 僅含表格，所有展示圖均來自 Validation。
train/ 包含每支正常訓練片的視窗數、正常驗證片清單與各輪 Loss。
validation/、test/ 各自包含逐窗分數、事件、影片判定及可見警示。空白分數代表該窗不可用。
原始 CSV 依版本保留欄名與精度。時間以毫秒為主，欄名帶 _s 表示秒。
windows.csv 的 raw_score 是有效維度的平方重建誤差平均，event_score 為同軌連續三窗最低值。
分數嚴格高於 threshold 才觸發。覆蓋率按影片內不重複的時間端點計算，多人同格不重複算。
comparison.csv 中的 signed、directional、new 對應原版、方向版、平方版 708 維。
Test 對照表的 wide、ae612、squared、combo 分別為 Wide、612、純 708 平方版、Wide 加雙肩規則。
validation/live.csv 來自原始影片實跑。紅框是可見性指標。事件紀錄可保留至片尾。
validation/gallery/ 收錄實跑回看截圖，僅供核對，不以圖片檔名或紅框推算分類。
這份資料沒有原始影片、特徵快取或上游模型。請保留壓縮檔，以同層 Notebook 重算。
""").encode('utf8'),'model.json':blob(info),'train/fit.json':verify(FIT/'training.json'),
           'train/loss.csv':verify(FIT/'training-history.csv'),'validation/live.csv':verify(CLIPS)}
    for fold,folder,keys in [('validation',VAL,['new-windows','new-events','new-sequences','new-display','comparison']),('test',TEST,['window-results','events','sequence-results','display-grid','comparison'])]:
        for name,key in zip(['windows','events','sequences','display','comparison'],keys):
            files[fold+'/'+name+'.csv']=verify(folder/(key+'.csv'))
    for k in sorted(clips):
        p=verify(LIVE/'browser'/(k+'.png'))
        files['validation/gallery/'+p.name]=p
    files['source_hashes.json']=blob({k:{'archived_as':p.as_posix(),'sha256':sha(p)} for k,p in files.items() if isinstance(p,Path)})
    bundle(BOOK/DATA,'UR_Fall_dataset',files)
if __name__=='__main__':main()
