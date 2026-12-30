"""Produce the same editable offline HTML report and print-ready PDF from the verified records."""
from .base import *
from .score import load_results,replay,verify_live,report
from playwright.sync_api import sync_playwright
import base64,sys,math,statistics
from html import escape
from collections import Counter
docname='FallScope_708AE.html'
model,fit,history,full,live=load_results(BOOK/DATA)
res={s:replay(t,model['threshold']) for s,t in full.items()}
verify_live(res['validation'],live)
V,T=res.values()
def picture(s,w=100):
    p=verify(LIVE/'browser'/(s+'.png'))
    return f'<img style="width:{w}%" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
def tbl(head,data,high=(),cls=''):
    out='<table class="'+cls+'"><thead><tr>'+''.join(f'<th>{s}</th>' for s in head)+'</tr></thead><tbody>'
    for n,r in enumerate(data):
        out+=('<tr class="hi">' if n in high else '<tr>')+''.join(f'<td>{s}</td>' for s in r)+'</tr>'
    return out+'</tbody></table>'
def note(title,s):return f'<aside><b>{title}</b><div>{s}</div></aside>'
def grid(*v):return '<div class="grid">'+''.join(f'<div><strong>{a}</strong><small>{b}</small></div>' for a,b in v)+'</div>'
def plot(training):
    if training:
        series=[('Train ADL','#1364ad',[(int(i['epoch']),float(i['train_loss'])) for i in history]), ('Validation ADL','#c86417',[(int(i['epoch']),float(i['val_normal_loss'])) for i in history])]
        left,right,h,xt,yt=1,41,.4,[1,6,11,16,21,26,31,36,41],[0,.1,.2,.3,.4]
    else:
        rs=[r for r in full['test']['windows'] if r['sequence_id']=='fall-20']
        series=[('單窗分數','#1569b1',[(int(r['sample_index']),float(r['raw_score'])) for r in rs if r['raw_score']]),('K3','#008477',[(int(r['sample_index']),float(r['event_score'])) for r in rs if r['event_score']])]
        left,right,h,xt,yt=29,109,.8,[29,39,49,59,69,79,89,99,109],[0,.2,.4,.6,.8]
    x=lambda a:67+(a-left)*635/(right-left)
    y=lambda v:237-183*v/h
    z=['<svg viewBox="0 0 736 291" xmlns="http://www.w3.org/2000/svg" class="plot">']
    def text(x,y,t,c='#254260',an='middle',size=14):
        z.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{an}" fill="{c}" font-weight="600">{t}</text>')
    def line(a,b,c,d,col,dash=0):
        z.append(f'<path d="M{a} {b} L{c} {d}" stroke="{col}" stroke-width="{1.7 if dash else 1}" stroke-dasharray="{dash or "none"}"/>')
    for r in xt:text(x(r),259,r)
    for v in yt:
        line(67,y(v),702,y(v),'#cfdae2')
        text(50,y(v)+5,f'{v:.1f}',an='end')
    text(380,283,'Epoch' if training else '30 Hz 時序格（從 0 起算）')
    text(30,25,'MSE',an='start')
    if training:
        line(x(31),49,x(31),237,'#078170',6)
        text(x(31),26,'第 31 輪  /  0.144612','#006555')
    else:
        line(67,y(model['threshold']),702,y(model['threshold']),'#bc5215',6)
        text(610,26,'門檻  0.641787','#b14b0c')
    for j,(label,col,d) in enumerate(series):
        text(117+j*155,26,'●  '+label,col,an='start')
        pts=' '.join(f'{x(a)},{y(b)}' for a,b in d)
        z.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.65" stroke-linejoin="round"/>')
        k=min(d,key=lambda p:p[1]) if training and j else max(d,key=lambda p:p[1])
        if not training or j:z.append(f'<circle cx="{x(k[0])}" cy="{y(k[1])}" r="5" fill="{col}" stroke="white" stroke-width="1.5"/>')
    return ''.join(z)+'</svg>'
css="""
@page{size:A4;margin:0}
*{box-sizing:border-box}body{background:#d4dee4;color:#122e43;margin:0;font:15px/1.7 "Segoe UI","Microsoft JhengHei",sans-serif;font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section{position:relative;width:210mm;height:296.7mm;margin:22px auto;padding:13mm 15mm 13mm;background:white;break-after:page}
section:last-child{break-after:auto}header,footer{display:flex;justify-content:space-between;align-items:center;color:#3b6070;letter-spacing:1px;font-weight:650;font-size:12px}
header{padding-bottom:10px;border-bottom:1px solid #cad8df}header span:first-child{display:flex;align-items:center;gap:8px}
header span:first-child:before{content:"";width:12px;height:12px;background:#008575;transform:rotate(45deg)}
footer{position:absolute;bottom:10mm;left:15mm;right:15mm;padding-top:9px;border-top:1px solid #ccdde2;font-size:11px}
h1{font-size:32px;line-height:1.32;margin:24px 0 10px;letter-spacing:.2px}h2{font-size:20px;color:#046e69;margin:20px 0 6px}
p{margin:6px 0 10px;text-align:justify}p.intro{font-size:17px;color:#3d596e;margin-bottom:18px}
strong,b{color:#006e64}small,.cap{display:block;font-size:13px;line-height:1.6;color:#446075;margin:6px 0 10px}
.grid{display:flex;gap:0;border-radius:4px;margin:18px 0;background:#102d43;padding:19px 0}
.grid div{flex:1;border-left:1px solid #426078;padding:0 18px;text-align:center}.grid div:first-child{border:0}
.grid strong{display:block;color:#7de9cf;font-size:29px;line-height:1.12}.grid small{color:#f6fbff;line-height:1.3;margin:6px 0 0}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.4;margin:12px 0}
th{background:#14354c;color:#fff;text-align:left}td,th{padding:8px 9px;border-bottom:1px solid #ccdbe1}
tr:nth-child(even){background:#f3f7f8}tr.hi{background:#dcf6f0;color:#005950;font-weight:700}
td:first-child{font-weight:600}td{vertical-align:top}aside{background:#eaf6f3;border-left:4px solid #097e73;padding:13px 18px;margin-top:18px}
aside b{font-size:16px}aside div{margin-top:4px;line-height:1.6}img{display:block;margin:14px auto 5px}
.plot{display:block;width:100%;margin:10px auto;border:1px solid #cbdce4;background:#fbfdfe;padding:5px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:22px}.cols p{margin:0}h3{color:#284d64;font-size:16px;margin:10px 0 4px}
.cover h1{font-size:43px;margin:12px 0 3px}.kicker{color:#006d63;font-weight:700;letter-spacing:1.9px;margin-top:24px;font-size:15px}
.cover .intro{font-size:18px;margin:4px 0 22px}.cover .authors{font-weight:700;letter-spacing:1px;font-size:16px;color:#214c65;margin-top:20px}
.detail th,.detail td{padding:5px 5px;white-space:nowrap;font-size:13.3px;text-align:right}.detail th:first-child,.detail td:first-child{text-align:left}
.detail tr.fail{background:#ffeadf;color:#972f09;font-weight:700}.detail tr.amber{background:#fff0cc}
.eq{padding:12px 18px;background:#f1f6f9;font:600 16px/1.6 "Segoe UI","Microsoft JhengHei";color:#173e54;margin:12px 0}
.hint{color:#aa4c0f;font-weight:700}code{font-size:13px;color:#0a4d62;font-family:Consolas}a{color:#046e69}
section:nth-child(2) table:nth-of-type(2) td:first-child{width:147px}
section:nth-child(2) td,section:nth-child(7) td{padding:6px 9px}
section:nth-child(2) aside,section:nth-child(7) aside{margin-top:14px;padding:11px 16px}
section:nth-child(11) table td:first-child{width:116px}
@media print{body{background:#fff}section{margin:0}}
"""
def contents():
    pages=[]
    def page(label,body,cl=''):
        n=len(pages)+1
        pages.append(f'<section class="{cl}"><header><span>FallScope　 /　UR-FALL　 ·　 CAM 0</span><span>{label}</span></header><main>{body}</main><footer><span>唐懷毅　/　蔡宜倫　　 ·　　 人工智慧在異常偵測的應用</span><span>708-D AE　　 /　　 {n:02d}</span></footer></section>')
    page('期末專題　 /　 PROJECT REPORT',f"""
    <div class="kicker">ANOMALY DETECTION　 /　 NORMAL-ONLY TRAINING</div>
    <h1>從日常動作辨識跌倒</h1>
    <p class="intro">把身體下降的線索交給 708 維自編碼器學習</p>
    {picture('fall-09')}
    <small>圖 1　Validation 的 fall-09。左側是原始畫面，右側在 4.767 秒出現第一次警示。全片共觸發兩次。</small>
    {grid(('22 / 23','Test 判對影片'),('95.65%','Test Accuracy'),('0.9655','Test Fall F1'))}
    <h2>正常下蹲和跌倒，模型分得出來嗎？</h2>
    <p>我們只用 24 支正常活動影片訓練自編碼器，再用重建誤差找出異常動作。加入全身位移與雙肩下降資訊後，模型在 23 支測試片中檢出 14 支跌倒，8 支日常活動均判對。<b>唯一漏報是 fall-20。</b></p>
    <p>舊版額外使用雙肩警示規則，同樣判對 22 支，卻把 adl-14 的下蹲判成跌倒。兩種方法在相同準確率下，對漏報和誤報做出了不同取捨。</p>
    <div class="authors">唐懷毅　 ·　 蔡宜倫　　/　　人工智慧在異常偵測的應用</div>
    """,'cover')
    page('01　 /　 DATA & PIPELINE',f"""
    <h1>如何讓模型只從正常活動學習？</h1>
    <p class="intro">我們使用 UR Fall Detection Dataset 的 Camera 0 彩色影格與同步時間。先切分 70 支原始序列，再建立視窗，避免同一支影片的重疊動作流入其他組。</p>
    {tbl(['分組','正常 ADL','跌倒 Fall','用途'],[['Train','24','0','擬合標準化參數，更新 AE 權重'],['Validation','8','15','正常片選權重，全組選方法與門檻'],['Test','8','15','凍結後評估，沿用原切分']])}
    <h2>從原片到影片級判定</h2>
    {tbl(['步驟','實作與品質控制'],[
    ['01　人物與骨架','逐格偵測人物，以 AlphaPose 估計關節，追蹤同一個人的位置。人物偵測、Pose 與 ST-GCN 都嚴格載入既有預訓練權重。'],
    ['02　時間對齊','依影片時間以 30 Hz 因果取樣。每個視窗只取同一軌跡的當下及過去共 30 格，每格前進一步，不用未來資料補缺。'],
    ['03　品質檢查','每格的 13 個關節中，至少 9 個信心值達 0.20 才合格。每窗至少 24 格合格，並通過原追蹤連續性要求。'],
    ['04　特徵與重建','每格等比例正規化，以固定的 ST-GCN 提取 512 維。另保留 196 維動態資訊，送入同一個自編碼器。'],
    ['05　確認與顯示','同一軌跡連續三窗超過固定門檻才確認事件。當下骨架也達品質要求才顯示紅框。事件會另行保留。']])}
    <h2>兩個分母回答不同問題</h2>
    <p>每支影片計分一次。有事件便判為跌倒，有合法三窗分數但無事件則判為正常。全片都無合法三窗分數才列為無法判定（unknown）。</p>
    <p>視窗覆蓋率以不重複的排程時間點為分母。若同一時刻有多條軌跡，只要有一個合法窗就算一個合法端點。這項指標衡量可用資料量。</p>
    {note('評估限制','影片分組不保證人物彼此獨立。Validation 曾多次用於診斷與校準。原 Test 也曾供其他模型評估，因此本次保留既有結果，不宣稱是全新的盲測。')}
    """)
    page('02　 /　 FEATURE DESIGN',f"""
    <h1>為什麼保留肩膀下降的方向？</h1>
    <p class="intro">身體姿勢相近時，人物可能站在不同高度。每格都縮放和置中有助於比較姿勢，也可能削弱整體位移的資訊。我們因此把位移當作額外輸入。</p>
    {tbl(['輸入','維度','模型能取得的訊息'],[
    ['ST-GCN','512','時空骨架特徵。保留身體比例，固定特徵網路。'],
    ['全身動態','100','人體位移、速度和姿態隨時間的變化。'],
    ['肩部軌跡','96','24 個時間點各四欄，分別記錄左肩、右肩、雙肩中點與共同下降。'],
    ['合計','708','同一個網路重建所有可用觀測。沒有額外的雙肩判定分支。']],[3])}
    <h2>把「兩肩一起下降」變成連續數值</h2>
    <p>以畫面向下為正。左右肩分別計算跨六格的垂直位移，除以較早時間的人物框高度，得到 L 和 R。兩側都往下時，取移動較少一側的幅度。若有一側未下降，共同下降為零。</p>
    <div class="eq">d = max(0, min(L, R))　　　　共同下降輸入 = d²</div>
    <p>將 24 個共同下降欄位平方後才做標準化。其餘 684 維沿用方向版。平方讓較大的共同下降相對突出，也可能放大骨架錯點。只在有效端點、可靠雙肩與相異遞增來源幀成立時使用觀測，缺值另存遮罩。</p>
    <h2>逐次改動在同一組 Validation 的結果</h2>
    {tbl(['相同 23 支影片','判對','Fall F1','誤報','漏報'],[['原版 708 維','22 / 23','0.9677','adl-16 起身','無'],['方向版 708 維','22 / 23','0.9655','無','fall-19'],['平方版 708 維','23 / 23','1.0000','無','無']],[2])}
    {note('可支持的結論','三版各自用 Train 學習並用 Validation 校準。平方版在這批影片同時保留 fall-19 與 adl-16 的正確判定，adl-35 也維持正常。這項比較無法證明所有快速下降都會被正確辨識。')}
    """)
    page('03　 /　 TRAINING',f"""
    <h1>第 31 輪的正常驗證誤差最低</h1>
    <p class="intro">以 24 支正常訓練片的 3,638 窗學習，以 8 支正常驗證片的 1,427 窗選擇權重。訓練上限 100 輪，連續十輪未改善後，在第 41 輪停止。</p>
    {plot(True)}
    <small>圖 2　實際 41 輪訓練紀錄。藍線為訓練 MSE，橘線為正常驗證 MSE。虛線標記保留的權重。</small>
    {grid(('0.073980','第 31 輪訓練 MSE'),('0.144612','正常驗證 MSE'),('396,548','可訓練參數'))}
    {tbl(['設定','實作'],[
    ['網路','708 → 256 → 64 → 256 → 708。隱藏層使用 ReLU，輸出層為線性。'],
    ['最佳化','Adam，學習率 0.001，weight decay 0.001，batch 32，seed 42。'],
    ['抽樣','每支影片的期望抽樣權重相同。有放回抽樣，每輪 3,638 窗。'],
    ['標準化與缺值','每一維只用 Train 可觀測值計算平均值和母體標準差。標準化後缺值填零，並從 Loss 分子及分母排除。']])}
    <h2>異常分數如何產生？</h2>
    <p>每窗計算有效維度的平均平方重建誤差（MSE）。分數越高，表示自編碼器越難重建這段動作。它不代表跌倒機率。權重選定後才由完整 Validation 校準異常門檻。Test 不參與訓練、早停或校準。</p>
    """)
    page('04　 /　 VALIDATION',f"""
    <h1>fall-19 在下降時越過門檻</h1>
    <p class="intro">舊 Wide AE 漏掉了這支影片。它仍有 23 / 71 個合法端點。新版在 1.633 秒確認事件，落在人工標記的下降階段。紅框只維持 3 格。</p>
    {picture('fall-19',89)}
    <small>圖 3　紅框顯示當下骨架通過品質檢查。琥珀色事件列可在紅框消失後繼續查閱。</small>
    {tbl(['時序格（0 起算）','時間','單窗誤差','K3','狀態'],[[str(i),f"{float(v['available_at_ms'])/1000:.3f} s",f"{float(v['raw_score']):.6f}",f"{float(v['event_score']):.6f}",'首次觸發' if i==49 else '未觸發'] for i in (47,48,49) for v in full['validation']['windows'] if v['sequence_id']=='fall-19' and v['track_id']=='1' and int(v['sample_index'])==i],[2])}
    <h2>三窗判定如何避免單次尖峰？</h2>
    <p>以同軌連續三個合法視窗的最低分作為 K3。第 49 格的 K3 是 0.654558，高於門檻 0.641787。前兩格的單窗分數雖已越線，但尚未連續三窗達標。斷軌或缺窗會重新累積。</p>
    {note('門檻如何選定','以 23 支驗證片各自的峰值和低於最小值一個浮點單位的數值建立 24 個候選。最大化跌倒檢出率與正常正確率的平均，同分先選較少誤報，再選較高門檻。凍結值為 0.6417872905731201，只有嚴格超過才觸發。')}
    """)
    page('05　 /　 LIVE DEMO',f"""
    <h1>有警示紀錄，為何沒有紅框？</h1>
    <p class="intro">fall-30 在 1.700 秒確認事件。該時間窗的歷史品質足以評分，但當下只有 6 個可靠關節，未達顯示所需的 9 個。介面保留事件時間並隱藏紅框。</p>
    {picture('fall-30',89)}
    <small>圖 4　Validation 實跑畫面。分數欄在當下骨架不可靠時顯示破折號，可回查事件及封存的逐窗分數。</small>
    {tbl(['影片','首次事件','當下紅框格數','紀錄可見格數','回看重點'],[[k,f"{float(clips[k]['first_s']):.3f} s",clips[k]['red_now'],clips[k]['record_ticks'],desc] for k,desc in [('fall-09','4.767 與 5.900 秒各一次'),('fall-18','僅一格可見，慢放後停格'),('fall-19','在人工標記下降階段觸發'),('fall-30','全片只見事件列')]])}
    <h2>原始影片實跑與剪輯回看</h2>
    <p>23 支 Validation 從 RGB 影格開始辨識，3,373 張原始影格共耗時 140.93 秒，整體處理速度 23.93 FPS。30 Hz 是時間取樣頻率，現場速度會隨硬體與負載改變。影片採用本次紀錄重播，慢放與暫停不改動原始事件時間。</p>
    <p>15 支跌倒皆有事件列，其中 14 支曾出現紅框，8 支正常片均無警示。人工覆核只涵蓋少數片段，支持估計階段，無法據此計算整組相對落地時間的警示延遲。</p>
    """)
    page('06　 /　 TEST RESULTS',f"""
    <h1>測試片判對 22 支，漏掉一次跌倒</h1>
    <p class="intro">先鎖定 708 維平方版的特徵、標準化參數、權重與門檻，再對原 Test 執行一次評估。以下數字來自該次封存結果。</p>
    {grid(('95.65%','Accuracy  ·  22 / 23'),('0.9655','Fall F1  ·  28 / 29'),('93.33%','Fall Recall  ·  14 / 15'))}
    <h2>混淆矩陣　／　每支影片只計一次</h2>
    {tbl(['Test 真實類別','預測跌倒','預測正常','無法判定','合計'],[['跌倒','14　TP','<span class="hint">1　FN</span>','0','15'],['正常','0　FP','8　TN','0','8'],['合計','14','9','0','23']])}
    <p>Precision 為 14 / 14。Fall F1 = 2TP / (2TP + FP + FN) = 28 / 29。無法判定的影片為 0 / 23，因此可判定 Accuracy 與含 unknown 的整體 Accuracy 均為 22 / 23。</p>
    <h2>同一測試切分的四種方法</h2>
    {tbl(['方法','判對','Fall F1','Recall','誤報','漏報'],[['Wide AE','18 / 23','0.8000','10 / 15','0','5'],['612 維純 AE','20 / 23','0.8889','12 / 15','0','3'],['708 維平方純 AE','22 / 23','0.9655','14 / 15','0','1'],['Wide AE ＋ 雙肩規則','22 / 23','0.9677','15 / 15','1','0']],[2])}
    <p>相較 Wide AE，平方版多檢出 fall-03、fall-21、fall-23 和 fall-27。相較 612 維，新增檢出 fall-21 與 fall-23。舊雙肩規則版在 adl-14 下蹲時於 5.567 秒誤報，但檢出了全部 15 支跌倒。</p>
    {note('同樣的準確率，不同的風險','若最在意漏報，這批測試影片中舊雙肩規則版的 Recall 較高。若要檢驗自編碼器本身，本報告的 708 維版本沒有獨立規則。兩版不能合併挑選各自判對的影片。')}
    """)
    page('07　 /　 ERROR ANALYSIS',f"""
    <h1>fall-20 的單窗分數也沒有越線</h1>
    <p class="intro">原測試片 fall-20 有 79 / 81 個合法端點。第 31 至 109 格連續可用，可計算 77 個 K3。分數連單窗都低於門檻，無法把漏報直接歸因於骨架消失。</p>
    {plot(False)}
    <small>圖 5　Test 封存 CSV。單窗最高 0.630457，三窗最低分的峰值 0.581483，均未達 0.641787。</small>
    {tbl(['測試片','可核對的事實','解讀'],[
    ['fall-20','單窗峰值比門檻低 0.011331。','維持門檻時，即使改為單窗也不會觸發。'],
    ['fall-21','1.533 秒有事件，當下僅 7 個可靠點，下一格斷軌。','影片判對，卻從未顯示紅框。'],
    ['fall-03','4.700、6.267 秒觸發。','兩次事件仍只算一支檢出。']])}
    <h2>能證實的範圍</h2>
    <p>現有結果能定位到測試片的重建分數偏低。影片有合法骨架，仍可能有關節定位誤差；也可能因動作接近平常活動而易於重建。這些解釋需要獨立資料或控制實驗才能區分。不能依這一支 Test 反向調整門檻。</p>
    {note('下一步','保留本次設定，另蒐集獨立人物與場景，特別納入快速下蹲、由低處起身與不同方向的跌倒。先訂定人工時間標註流程，分別評估每片辨識和每次警示的時機。')}
    """)
    for split,items in [('Validation',V),('Test',T)]:
        order=sorted(items)
        sec=lambda v:'—' if v is None else f'{v/1000:.3f}'
        table=tbl(['影片','判定','合法 / 排程','K3 峰值','事件數','首次事件 (s)','首次紅框 (s)','紅框格數'],
           [[k,v['outcome'],f"{v['valid']} / {v['n']}",f"{v['peak']:.6f}",v['events'],sec(v['first']),sec(v['visible']),v['red']] for k in order for v in [items[k]]],cls='detail')
        for k in order:
            if items[k]['outcome']=='FN':table=table.replace(f'<tr><td>{k}</td>',f'<tr class="fail"><td>{k}</td>')
            if items[k]['events'] and items[k]['red']==0:table=table.replace(f'<tr><td>{k}</td>',f'<tr class="amber"><td>{k}</td>')
        valid=split=='Validation'
        sentence='23 / 23 支判對，Fall F1 1.0000，無法判定 0 支。17 次事件涵蓋 15 支跌倒，14 支有紅框。合法端點共 2,287 / 2,710（84.39%）。' if valid else '22 / 23 支判對，Fall F1 0.9655，無法判定 0 支。15 次事件涵蓋 14 支跌倒，13 支有紅框。合法端點共 2,133 / 2,631（81.07%）。'
        tag='adl-35 在封存評估的峰值恰等於門檻。原片重播峰值 0.64178723 略低於門檻。兩者均未觸發。' if valid else '淡紅色為漏報的 fall-20。每支影片以其原片起點計時，數字不代表距離實際跌倒起點的延遲。'
        page(('A' if valid else 'B')+'　 /　 PER-VIDEO RESULTS',f"""
        <h1>{split} 的 23 支影片逐片核對</h1>
        <p class="intro">{sentence}</p>{table}
        <small>ADL 為日常活動，Fall 為跌倒。「—」表示全片未發生。淡黃色為有事件卻未顯示紅框的影片。表中數字僅供閱讀，判定使用完整精度。{tag}</small>""")
    page('C　 /　 REPRODUCIBILITY',f"""
    <h1>如何核對分數與重現圖表</h1>
    <p class="intro">解開外層 ZIP，進入 Term_project。保留內層資料壓縮檔，在同一目錄開啟 Notebook 並執行全部儲存格。全程可離線使用。</p>
    {tbl(['交付物','內容與使用方式'],[
    ['五分鐘影片','UR_Fall_Demo_zh-TW.mp4　／　1080p，繁中字幕與合成中文旁白。00:34 原片流程、01:30 Loss、02:46 fall-19、03:23 fall-30、04:01 Test。'],
    ['指標 Notebook','Accuracy and F1 score calculation.ipynb　／　Python 3.11、Jupyter。從單窗分數重建事件，核對兩組的 46 支影片和可見警示。'],
    ['結果資料','UR_Fall_dataset.zip　／　訓練紀錄、模型設定、Validation 與 Test 表格、Validation 截圖及雜湊。原始資料請依資料集規定另行取得。'],
    ['原始碼','Team project source code.zip　／　特徵、訓練、事件、推論介面和獨立計分程式。完整原片推論另需資料、對應權重、上游套件及研究紀錄。']])}
    <h2>團隊分工</h2>
    <p>依期中提案，唐懷毅負責資料整理與分組（10%）、骨架與追蹤（15%）、動作特徵（15%）、前處理測試及文件（10%）。蔡宜倫負責正常模型訓練（15%）、警示判斷（15%）、評估分析（10%）與整合呈現（10%）。</p>
    <h2>資料與實驗來源</h2>
    <p>本組使用 UR Fall Detection Dataset 的 Camera 0 RGB。課程簡報列出 Accuracy 90% 與 F1 0.87 作為參考。資料切分與評估單位可能不同。交付目錄參考課程的 AD_project_Sample。骨架流程參考 GajuuzZ 的 Human-Falling-Detect-Tracks。</p>
    <p>訓練、分類與展示分屬三組紀錄。資料包內的 model.json 保存權重與來源雜湊，source_hashes.json 對應原始輸出，SHA256SUMS.txt 可核對檔案。</p>
    <div class="eq"><code>{A}</code>　 訓練與驗證<br><code>{B}</code>　 測試<br><code>{C}</code>　 原片回放與顯示</div>
    <small>示範畫面為本組在 UR-FALL Validation 的實跑重播。影片以 Qwen3-TTS 內建聲音 Serena 合成旁白。呈現的警示為研究用異常偵測結果。</small>
    """)
    return '<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>從日常動作辨識跌倒 | FallScope | 唐懷毅、蔡宜倫</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
def render():
    test=WORK/'proof'
    test.mkdir(exist_ok=True)
    n=sum(1 for p in test.glob('v*'))+1
    d=test/f'v{n}'
    d.mkdir()
    html=contents()
    store(d/docname,html)
    with sync_playwright() as pw:
        b=browser(pw)
        p=b.new_page()
        p.goto(webfile(d/docname))
        p.emulate_media(media='print')
        p.evaluate("async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()))}")
        gaps=p.evaluate("Array.from(document.querySelectorAll('section'),s=>Math.round(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))")
        print('clearance',gaps)
        p.pdf(path=str(d/PDF),print_background=True,prefer_css_page_size=True,tagged=True)
        b.close()
    sys.path.append(str(WORK/'pdf_lib'))
    import pymupdf
    doc=pymupdf.open(d/PDF)
    print('pages',len(doc),d, 'pdf', (d/PDF).stat().st_size)
    for i,page in enumerate(doc):
        page.get_pixmap(matrix=pymupdf.Matrix(.75,.75)).save(d/f'p{i+1}.png')
    alltext='\n'.join(page.get_text() for page in doc)
    assert len(doc)==11 and all(x in alltext for x in ['唐懷毅','蔡宜倫','95.65%','0.9655','fall-20','0.144612','fall-30'])
    assert min(gaps)>=11
    if 'publish' in sys.argv:
        for k in [docname,PDF]:
            with (BOOK/k).open('xb') as f:f.write((d/k).read_bytes())
if __name__=='__main__':render()
