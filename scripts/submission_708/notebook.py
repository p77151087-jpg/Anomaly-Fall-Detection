"""Run the offline calculation notebook in an isolated kernel from .venv."""
from .base import *
import tempfile,sys
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
here=Path(__file__).parent
def execute(doc,where):
    with tempfile.TemporaryDirectory(prefix='ae708-') as temp:
        d=Path(temp)/'kernels'/'course'
        d.mkdir(parents=True)
        save(d/'kernel.json',dict(argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}'],display_name='Local verification',language='python'))
        km=KernelManager(kernel_name='course',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(d.parent)]))
        try:
            NotebookClient(doc,km=km,timeout=90,allow_errors=False,resources={'metadata':{'path':str(where.resolve())}}).execute()
        finally:
            if km.has_kernel:km.shutdown_kernel(now=True)
    for cell in doc.cells:
        cell.metadata.pop('execution',None)
        if cell.cell_type=='code':
            assert cell.execution_count and not any(o.output_type=='error' for o in cell.outputs)
            for o in cell.outputs:
                if o.output_type=='stream':assert o.name=='stdout',o.text
    return doc
def create():
    need=sha(BOOK/DATA)
    text=(here/'score.py').read_text(encoding='utf8')
    doc=nb.v4.new_notebook(metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info={'name':'python'}))
    def md(s):doc.cells.append(nb.v4.new_markdown_cell(s.strip()))
    def code(s):doc.cells.append(nb.v4.new_code_cell(s.strip()))
    md("""# 從正常動作辨識跌倒　｜　Accuracy 與 Fall F1

**人工智慧在異常偵測的應用　·　期末專題　·　唐懷毅、蔡宜倫**  
UR Fall Detection Dataset　·　Camera 0 RGB　·　708 維平方純自編碼器

**Test 判對 22 / 23 支（95.65%），Fall F1 為 0.9655。** 唯一漏報為 fall-20。Validation 的 23 / 23 曾用於方法設計與門檻選擇。原 Test 切分已有其他版本的歷史結果，解讀時應保留此限制。

[五分鐘示範影片](UR_Fall_Demo_zh-TW.mp4)　·　[期末報告](Team%20project%20report%28accuracy%20%20F1%20score%29.pdf)

### 執行方式
保留本檔及同層的 **UR_Fall_dataset.zip**，不用解開內層 ZIP。以 Python 3.11 和 IPython 在此目錄執行全部儲存格。可離線使用，無須 GPU。本檔從封存的單窗分數重新推算事件和影片分類，不做訓練、推論或門檻搜尋。

### 1　檢查資料來源與分組
以影片分配訓練、驗證與測試。訓練資料只含正常活動（ADL），用來擬合標準化參數與 AE。驗證組中 8 支正常影片用來選擇權重。""")
    code(text[:text.index('def number(')]+'\nfrom IPython.display import display, HTML, SVG, Image\nfrom html import escape\narchive = Path("UR_Fall_dataset.zip")\nassert hashlib.sha256(archive.read_bytes()).hexdigest() == "'+need+'"\nmodel, fit, history, full, live = load_results(archive)\nprint("Train ADL", ", ".join(sorted(fit["train"])))')
    md("""### 2　檢查 Loss 和已凍結的權重
每輪隨機抽取 3,638 個訓練窗，各影片的期望抽樣權重相同。每窗對可觀測的特徵計算平均平方重建誤差。藍線為訓練，橘線為正常驗證。第 31 輪的正常驗證 Loss 最低。圖中沒有 Test 學習曲線。""")
    code('''def curves(rows):
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="290" viewBox="0 0 780 290" style="max-width:100%;background:white;font:14px sans-serif">']
    X = lambda e: 66 + (e-1)*16.7
    Y = lambda v: 240 - 490*v
    def label(x,y,s,c="#233949"):
        body.append(f'<text x="{x}" y="{y}" fill="{c}">{s}</text>')
    for n in [0,.1,.2,.3,.4]:
        y = Y(n)
        body.append(f'<path d="M65 {y} H750" stroke="#dae4eb"/>')
        label(23,y+5,f"{n:.1f}")
    for name,color,x,tag in [("train_loss","#1267b7",65,"Train MSE"),("val_normal_loss","#bb5d00",233,"Validation ADL MSE")]:
        pts = " ".join(f"{X(int(r['epoch']))},{Y(float(r[name]))}" for r in rows)
        body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>')
        label(x,24,tag,color)
    for e in (1,11,21,31,41):
        label(X(e)-6,264,e)
    body.append(f'<path d="M{X(31)} 42 V240" stroke="#0a7a70" stroke-dasharray="5,4"/>')
    label(X(31)-54,25,"Selected epoch 31","#00796e")
    label(368,281,"Epoch")
    display(SVG("".join(body)+"</svg>"))
curves(history)
print("Network"," → ".join(map(str,model["fit_settings"]["shape"])), " | ",fit["parameters"],"parameters")''')
    md("""### 3　從逐窗誤差建立警示事件
每支影片、每條軌跡各自維護最近三個合法視窗。缺窗、斷軌和無效分數會使累積中斷。K3 為三窗最低分，需**嚴格大於**凍結門檻才發出警示。分數表示重建誤差，不代表跌倒機率。

依實際可用時間記錄事件。核對單窗狀態、事件起始與最後活動格、峰值以及紅框。若整支片無合法 K3，列入 unknown。""")
    code(text[text.index('def number('):text.index('def measures(')]+'\nresults = {s:replay(t,model["threshold"]) for s,t in full.items()}\nfor s,data in full.items():\n    print(s, len(data["windows"]), "track-window rows,", len(data["events"]), "events verified")')
    md("""### 4　以影片為單位計算 Accuracy 與 Fall F1

- 同一支影片可有多筆事件，計分只算一次。跌倒為正類。TP、TN、FP、FN 分別代表檢出跌倒、正確辨識正常、誤報及漏報。
- 整體 Accuracy = (TP + TN) / 全部影片數。可判定 Accuracy 的分母排除 unknown。
- Precision = TP / (TP + FP)，Recall = TP / (TP + FN)，Fall F1 = 2TP / (2TP + FP + FN)。
- 下列兩組 unknown 都為零，兩種 Accuracy 相同。合法端點覆蓋率按每支影片各時刻去重，與軌跡視窗數不同。""")
    code(text[text.index('def measures('):text.index('def historical(')]+'''
metrics = {s:report(s,rows) for s,rows in results.items()}
verify_live(results["validation"], live)
assert metrics["test"]["accuracy"] == 22/23 and metrics["test"]["f1"] == 28/29
assert metrics["validation"]["accuracy"] == 1
assert results["validation"]["adl-35"]["peak"] == model["threshold"]''')
    md("""### 5　檢查全部 46 支影片
時間從原片起點算到事件或紅框出現，單位為秒。無紅框不代表沒有事件。fall-21 是 Test 中有事件、但沒有當下紅框的例子。fall-20 則確實漏報。""")
    code('''def detailed(split):
    h = '<table style="border-collapse:collapse;font-size:14px;background:white;color:#12354a"><tr>'
    for s in ("影片","類別","判定","合法端點","K3 峰值","事件數","首次事件 (s)","首次紅框 (s)","紅框格數"):
        h += f'<th style="background:#113249;color:white;padding:8px">{s}</th>'
    h += '</tr>'
    sec = lambda v: "—" if v is None else f"{v/1000:.3f}"
    for sid,v in sorted(results[split].items()):
        fill = "#ffe6d9" if v["outcome"] in {"FN","FP"} else "#fff1d4" if v["events"] and not v["red"] else "#f4f8fa"
        h += f'<tr style="background:{fill}">'
        for item in [sid, "Fall" if v["label"] else "ADL", v["outcome"],f"{v['valid']}/{v['n']}",f"{v['peak']:.6f}",v["events"],sec(v["first"]),sec(v["visible"]),v["red"]]:
            h += f'<td style="padding:5px 11px;border-bottom:1px solid #dce7e9;color:#12354a">{escape(str(item))}</td>'
        h += '</tr>'
    display(HTML(f"<h4>{split.title()}　/　23</h4>"+h+"</table>"))
detailed("test")
detailed("validation")''')
    md("""### 6　相同測試切分上的歷史比較
wide 使用 512 維，ae612 加入全身動態，squared 是本次 708 維純 AE，combo 是有獨立雙肩規則的舊版。各版本沿用自己的既有輸出。""")
    code(text[text.index('def historical('):text.index('def main(')]+'''
historical(full["test"], results["test"])
miss = results["test"]["fall-20"]
assert miss["peak"] <= miss["raw"] < model["threshold"]
print("fall-20  /  Highest single-window score below the decision threshold.")''')
    md("""### 7　判定與展示分開檢查

以下取自 Validation 原始 RGB 實跑。fall-19 在 1.633 秒有紅框，fall-30 在 1.700 秒有事件紀錄，當下只有 6 個可靠關節，未畫紅框。此處不以畫面或檔名推算分類。""")
    code('''with zipfile.ZipFile(archive) as z:
    for key in ["fall-19","fall-30"]:
        print("Validation",key)
        display(Image(data=z.read(f"UR_Fall_dataset/validation/gallery/{key}.png"),format="png",width=840))''')
    md("""### 結論與分工
純 AE 和舊雙肩規則版在 Test 均判對 22 支。純 AE 避免了 adl-14 的下蹲誤報，卻漏掉 fall-20。這組 Test 的 15 筆事件實際涵蓋 14 支跌倒片，其中 fall-03 觸發兩次。測試樣本有限，不能據此推論新場域零誤報。

依期中提案規劃，唐懷毅負責資料整理、骨架追蹤、動作特徵與前處理測試（50%）。蔡宜倫負責正常資料訓練、警示、評估與成果整合（50%）。實作及重算程式見同層 **Team project source code.zip**。""")
    return doc
if __name__=='__main__':
    doc=execute(create(),BOOK)
    store(BOOK/NB,nb.writes(doc))
    print(len(doc.cells),'cells',sum(c.cell_type=='code' for c in doc.cells),'executed',sha(BOOK/NB))
