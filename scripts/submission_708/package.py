"""Hand-in package with separate evidence, source, and SHA-256 integrity checks."""
from .base import *
from .files import paths
from .evidence import bundle,blob
import io,re,zipfile,subprocess,sys
import numpy as np
HERE=Path(__file__).parent
OLD=Path('outputs/ur-course-practical-20261220-003')
HTML='FallScope_708AE.html'
def source():
    selected=paths()
    files={k:Path(k) for k in selected}
    for key in files:
        if key in pins:verify(files[key])
    for k in ['score.py','verify_model.py']:
        files[k]=HERE/k
    original=read(verify(FIT.parent/'lock.json'))
    files['model/config_train.json']=blob({k:original[k] for k in ('id','recipe','method','definition','config','split')})
    files['model/training-history.csv']=verify(FIT/'training-history.csv')
    meta={k:original[k] for k in ['recipe','method']}
    meta['threshold']=read(verify(VAL/'calibration.json'))['chosen']['threshold']
    meta['examples']={}
    for k in ['model.pt','scaler.npz']:files['model/'+k]=verify(FIT/k)
    for sid in ['adl-16','fall-19']:
        obs=verify(Path('data/cache')/A/(sid+'.npz'))
        b=io.BytesIO()
        with np.load(obs,allow_pickle=False) as z:
            np.savez_compressed(b,features=z['observations'],observed=z['observed'])
        files['examples/'+sid+'.npz']=b.getvalue()
        byrow=sorted([d for d in rows(verify(VAL/'residuals.csv')) if d['sequence_id']==sid],key=lambda d:int(d['row']))
        assert [int(d['row']) for d in byrow]==list(range(len(byrow)))
        windows=[[int(k['track_id']),int(k['sample_index']),float(k['available_at_ms']),float(k['raw_score'])] for k in byrow]
        first=next(r['first_alarm_ms'] for r in rows(verify(VAL/'new-sequences.csv')) if r['sequence_id']==sid)
        meta['examples'][sid]=dict(source_sha256=sha(obs),split='validation',windows=windows,first_ms=float(first) if first else None)
    meta['hashes']={k:(sha(v) if isinstance(v,Path) else hashlib.sha256(v).hexdigest()) for k,v in files.items() if k.startswith(('examples/','model/'))}
    files['examples/expected.json']=blob(meta)
    up=read(Path('weights/sample-human-manifest.json'))
    resources=[{n:item.get(n) for n in ['role','repository_url','commit','size_bytes','sha256','license']} for item in up['resources']]
    strict=read(verify(session('fall-19')/'summary.json'))['loads']
    for r in resources:
        if r['role'] in strict:assert strict[r['role']]['sha256']==r['sha256'] and strict[r['role']]['strict']
    files['upstream.json']=blob(dict(resources=resources,provenance=up['provenance_limit'],included=False))
    files['README.txt']=("""FallScope   /   708 維平方純 AE   /   唐懷毅、蔡宜倫

解壓縮後進入 source 目錄。本組提供兩種可離線驗證的方式。

1　從封存分數重算全部指標
使用 Python 3.11 標準函式庫。若把 source 放在 Term_project 下，執行
    python score.py ../UR_Fall_dataset.zip
也可將最後一項改成資料包的實際路徑。程式只讀檔，從逐窗分數重建事件與影片分類。
會檢查 SHA-256、切分、K3、事件起始與最後活動格、可見紅框、Precision、Recall、F1 和 Accuracy。
Notebook 使用同一份獨立計算邏輯，不需要解壓縮原始碼即可使用。

2　執行凍結的自編碼器
使用 Python 3.11、NumPy 1.26 至 2.x、PyTorch 2.6 至 2.x，可用 CPU。
    python verify_model.py
本組的 model/model.pt 是第 31 輪權重，scaler.npz 為 24 支 Train ADL 的標準化參數。
examples/ 含兩支 Validation 的衍生 708 維觀測與有效遮罩。以嚴格模式載入模型，對照每個合法窗的 MSE。
預期 adl-16 有 124 個合法窗，無警示。fall-19 有 23 個合法窗，於 1.633 秒觸發。
expected.json 的每列依序為 track、零起算時序格、可判定毫秒與封存 MSE。
跨裝置有小量浮點誤差，數值核對容差只供測試，判斷事件照用原始門檻。
這項核對從模型輸入開始，完整課堂展示則從原始影片開始。

實作導讀
    src/fall_detect/pose、skeleton            人物偵測、姿態與因果時間窗
    src/fall_detect/models/autoencoder.py     編碼器與解碼器
    src/fall_detect/detection/events.py       事件與影片級計分
    scripts/kinematic_ae、shoulder_input_ae、directional_ae   動態特徵與共用方法
    scripts/squared_descent_ae/              共同下降平方、建特徵、訓練與驗證
    scripts/assess_frozen_squared.py          封存評估流程原始碼，重算分數無須執行
    scripts/squared_live、ae708_visibility    原始 RGB 推論及事件紀錄界面
    model/config_train.json                  708 維實驗的訓練設定與特徵定義
    configs/ur-isotropic-wide-20261012-001.yaml  歷史 512 維前段設定
    upstream.json                            上游版本與真實權重雜湊

完整研究程式以原環境的原始影片、時間檔、上游套件、權重、切分清單及各實驗的來源鎖為輸入。
交付包不散布 UR-FALL 原始資料集、他人模型、第三方 checkout、完整快取或本機虛擬環境。
課堂使用原專案的 Classroom-AE708-Alerts.cmd 啟動現場展示。單獨解壓這份原始碼無法直接開啟完整現場系統。
保留研究程式的來源檢查與防覆寫機制，勿直接在舊成果目錄執行訓練或測試流程。
預訓練網路參考 GajuuzZ/Human-Falling-Detect-Tracks，社群鏡像權重經嚴格載入與實際雜湊核對。
這無法證明與其他同學使用的權重逐位元相同。資料與上游程式各受其原使用條件約束。
""").encode('utf8')
    bundle(BOOK/SRC,'source',files)
def handin():
    assert sha(BOOK/MOV)==read(WORK/'media_check.json')['sha256']
    store(BOOK/'README.txt',"""人工智慧在異常偵測的應用   /   期末專題
從日常動作辨識跌倒   ·   708 維純自編碼器
唐懷毅、蔡宜倫   /   UR Fall Detection Dataset   /   Camera 0 RGB

建議先播放 UR_Fall_Demo_zh-TW.mp4。影片長 05:00，1080p，含中文合成旁白及繁體中文字幕。
00:00　研究問題與資料分組        00:34　原始影格、人物追蹤與品質
01:11　輸入特徵與 Loss           01:48　正常低姿態與起身
02:26　重複警示與跌倒片段        03:23　有事件但無紅框的 fall-30
03:42　Validation 成績           04:01　Test 漏報、方法比較及限制
字幕已嵌入畫面。Subtitles 中的 SRT 供需要文字稿時另用。

報告
    Team project report(accuracy  F1 score).pdf
    FallScope_708AE.html 為離線可讀版，圖表均已內嵌。
    第 4 頁為訓練 Loss，第 7–8 頁為測試與漏報分析，第 9–10 頁為全部影片結果。

重算指標
    將 Accuracy and F1 score calculation.ipynb 與 UR_Fall_dataset.zip 保留在同一層。
    在該目錄使用 Python 3.11 和 Jupyter 執行全部儲存格，無須解壓內層資料包或使用 GPU。
    已附執行輸出。資料包收錄分數、事件、訓練紀錄和驗證畫面，沒有原始研究資料集。

原始碼與本組模型
    解壓 Team project source code.zip，閱讀 source/README.txt。
    score.py 只需 Python 標準函式庫。verify_model.py 可在 CPU 使用 NumPy 與 PyTorch 執行兩段驗證範例。
    現場原片展示需要原環境和另外取得的資料及上游權重。本影片的展示段為 Validation 實跑紀錄的回放與慢放。

結果摘要
    Train 僅正常 24 支。Validation 23 / 23，曾參與選模與校準。
    原 Test 22 / 23，Accuracy 95.65%，Fall F1 0.9655，TP 14、TN 8、FP 0、FN 1、unknown 0。
    唯一漏報為 fall-20。舊版獨立雙肩規則把 adl-14 下蹲誤判為跌倒，兩版的結果分列於報告。
    原 Test 曾由不同方法評估，不視為全新的盲測。
""")
    expected={'README.txt',NB,DATA,MOV,SRC,PDF,HTML,'Subtitles/'+MOV.replace('.mp4','.srt')}
    files={p.relative_to(BOOK).as_posix():p for p in BOOK.rglob('*') if p.is_file()}
    assert expected==set(files)
    bundle(OUT/FINAL,'Term_project',files)
    with zipfile.ZipFile(OUT/FINAL) as z:
        store(BOOK/'SHA256SUMS.txt',z.read('Term_project/SHA256SUMS.txt').decode('utf8'))
    store(OUT/'SHA256SUMS.txt',sha(OUT/FINAL)+'  '+FINAL+'\n')
if __name__=='__main__':
    if sys.argv[1]=='source':source()
    if sys.argv[1]=='handin':handin()
