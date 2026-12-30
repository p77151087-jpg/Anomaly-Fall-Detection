"""Edit a narrated 1080p classroom film from the actual seven archived viewer replays."""
from .sound import DUR
from .base import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from io import BytesIO
import subprocess,sys,math
import imageio_ffmpeg
import cv2
import numpy as np
W,H,FPS=1920,1080,30
BG='#091525';CARD='#11243A';TINT='#153148';FG='#F4F8FC';MUT='#B4C9DF';TEAL='#65E6CE';AMB='#FFBE67';BLUE='#66B6FF';RED='#FF907A';LINE='#314961'
@lru_cache(None)
def f(size,bold=True,latin=False):
    ff=('segoeuib.ttf' if bold else 'segoeui.ttf') if latin else ('msjhbd.ttc' if bold else 'msjh.ttc')
    return ImageFont.truetype('C:/Windows/Fonts/'+ff,size)
def txt(x,y,s,size=38,c=FG,bold=True,align='l',limit=1780):
    latin=s.isascii()
    while draw.textlength(s,font=f(size,bold,latin))>limit:size-=1
    assert size>=17,(s,size)
    font=f(size,bold,latin)
    bb=draw.textbbox((x,y),s,font=font,anchor=align+'m')
    assert 0<=bb[0] and bb[2]<=W and bb[3]<=H,(s,bb)
    draw.text((x,y),s,font=font,fill=c,anchor=align+'m')
def box(x,y,w,h,c=CARD,r=22):
    draw.rounded_rectangle((x,y,x+w,y+h),r,fill=c)
def line(x,y,xx,yy,col=LINE,w=2):
    draw.line((x,y,xx,yy),col,w)
def dot(x,y,rad,col):
    draw.ellipse((x-rad,y-rad,x+rad,y+rad),col)
def tag(x,y,s,col=TEAL,limit=410):
    txt(x,y,s,28,col,True,limit=limit)
def strip(y,label,sub,accent=TEAL):
    box(70,y,1780,104,TINT)
    txt(104,y+50,label,37,accent,limit=465)
    txt(610,y+50,sub,35,FG,limit=1200)
def headline(a,b):
    txt(70,169,a,66)
    txt(72,260,b,36,MUT,False)
def cards(sets,top=337,height=374):
    w=(1780-28*(len(sets)-1))//len(sets)
    for i,(cue,value,desc,note,col) in enumerate(sets):
        x=70+i*(w+28)
        box(x,top,w,height)
        box(x+35,top+33,60,7,col,3)
        txt(x+35,top+83,cue,34,MUT,limit=w-60)
        txt(x+35,top+168,value,76,col,limit=w-75)
        txt(x+35,top+256,desc,39,limit=w-68)
        txt(x+35,top+317,note,31,MUT,False,limit=w-66)
# The events below are AGGREGATE validation labels. Read the stored timelines for playback.
demos={
1:('fall-19','跌倒的瞬間','模型看得出來嗎？','正常活動訓練','708 維純 AE','期末專題','唐懷毅   蔡宜倫',49),
3:('fall-02','從原片開始','找出同一個人','RGB 原始影格','人物偵測','AlphaPose 骨架','追蹤 → ST-GCN',65),
7:('adl-35','低姿態','仍是正常活動','0.64178729','封存 K3 峰值','0 次警示','同分不觸發',105),
8:('adl-16','從低處起身','方向改變判定','原版 708','誤報一次','平方版 708','全片無警示',227),
9:('fall-09','兩筆事件','一支跌倒片','4.767 s','第一次確認','5.900 s','第二次確認',143),
10:('fall-19','下降途中','出現警示','1.633 s','首次確認','3 格紅框','23 / 71 合法端點',49),
11:('fall-18','僅有一格','看得到紅框','1.400 s','9 / 13 可靠關節','1 格紅框','23 格事件紀錄',42),
12:('fall-30','有事件紀錄','沒有紅框','1.700 s','6 / 13 可靠關節','0 格紅框','19 格事件紀錄',51)
}
group=['研究問題','資料切分','原始影片推論','品質與事件','特徵設計','模型訓練','正常活動','正常活動','跌倒事件','跌倒事件','警示可見性','警示可見性','驗證結果','測試結果','方法比較','研究結論']
hist=rows(verify(FIT/'training-history.csv'))
def chart(n=41):
    box(70,303,1230,578)
    txt(125,360,'MSE',30,MUT)
    for j,(s,col) in enumerate([('訓練集',BLUE),('正常驗證集',AMB)]):
        x=613+j*260
        line(x,360,x+45,360,col,7)
        txt(x+60,360,s,29,col)
    def px(k):return 220+(k-1)*25
    def py(v):return int(783-v*965)
    for h in [0,.1,.2,.3]:
        yy=py(h)
        line(220,yy,1220,yy)
        txt(182,yy,f'{h:.1f}',27,MUT,True,'r')
    for k in [1,11,21,31,41]:
        txt(px(k),826,str(k),29,TEAL if k==31 else MUT,True,'m')
    for key,col in [('train_loss',BLUE),('val_normal_loss',AMB)]:
        pts=[(px(i+1),py(float(t[key]))) for i,t in enumerate(hist[:n])]
        if n>1:draw.line(pts,col,7,joint='curve')
        dot(*pts[-1],7,col)
    if n>=31:
        yy=py(float(hist[30]['val_normal_loss']))
        line(px(31),438,px(31),787,TEAL)
        dot(px(31),yy,12,TEAL)
        txt(px(31),428,'第 31 輪',28,TEAL,True,'m')
def table(head,lines,selected):
    box(70,322,1780,490)
    widths=[567,348,280,278,240]
    for j,row in enumerate([head]+lines):
        y=371+j*96
        if j==selected:box(85,y-44,1747,88,TINT,10)
        for i,item in enumerate(row):
            color=MUT if j==0 else (TEAL if j==selected else FG)
            if item.startswith('漏') or item.startswith('誤'):color=AMB
            txt(112+sum(widths[:i]),y,item,32 if not j else 40,color,limit=widths[i]-25)
        if j<len(lines):line(107,y+47,1812,y+47)
def layout(num):
    global img,draw
    img=Image.new('RGB',(W,H),BG);draw=ImageDraw.Draw(img)
    box(70,37,20,34,TEAL,5)
    txt(110,52,'FallScope',38)
    txt(335,55,'UR-FALL    /    708-D AUTOENCODER',26,TEAL)
    txt(1615,52,group[num-1],30,MUT,True,'r')
    txt(1850,52,f'{num:02}   /   16',29,FG,True,'r')
    line(70,95,1850,95)
    if num in demos:
        k,t1,t2,v1,n1,v2,n2,focus=demos[num]
        tag(71,168,'VALIDATION    /    '+k)
        txt(67,267,t1,60,limit=388)
        txt(67,347,t2,56,limit=389)
        line(70,420,428,420)
        txt(70,500,v1,52,TEAL,limit=383)
        txt(70,567,n1,34,MUT,limit=385)
        txt(70,687,v2,51,AMB if num in [9,11,12] else FG,limit=380)
        txt(70,754,n2,34,MUT,limit=380)
        box(482,121,1370,772,LINE,4)
    if num==2:
        headline('先分影片，再切時間窗','UR Fall Detection Dataset   /   Camera 0   /   70 支 RGB 影片')
        cards([('TRAIN     訓練','24','全部為正常活動','3,638 個合法視窗',TEAL),('VALIDATION     驗證','23','15 跌倒  +  8 正常','選擇權重、特徵與門檻',BLUE),('TEST     測試','23','15 跌倒  +  8 正常','模型凍結後評估',AMB)])
        strip(775,'分組以整支影片為單位','同一支影片的所有視窗都留在同一組，只有正常訓練片更新權重。')
    if num==4:
        headline('何時確認跌倒事件？','沿著同一條軌跡，取當下及過去共 30 格，每新增一格就再判斷一次。')
        cards([('01    單格品質','9 / 13','至少九個可靠關節','關節信心值 ≥ 0.20',BLUE),('02    視窗品質','24 / 30','至少二十四格合格','斷軌或缺失不跨接',TEAL),('03    連續確認','K = 3','三個合法窗都高於門檻','取三窗分數的最小值',AMB)])
        strip(775,'K3 > 0.64178729…','超過門檻才記錄事件。現在這格也通過骨架品質檢查，才顯示紅框。',AMB)
    if num==5:
        headline('模型同時看到姿態和移動方向','每格等比例縮放保留肢體比例，但可能削弱整個人往下移動的線索。')
        cards([('ST-GCN','512','骨架動作特徵','由固定的預訓練網路提取',BLUE),('DYNAMICS','+ 100','全身位移與速度','保留隨時間變化的訊息',TEAL),('SHOULDERS','+ 96','雙肩軌跡','24 個共同下降量先平方',AMB)])
        strip(775,'708 → 256 → 64 → 256 → 708','單一自編碼器重建所有觀測值，雙肩沒有獨立觸發條件。')
    if num==6:
        headline('正常驗證誤差在第 31 輪最低','每一輪的損失來自實際訓練紀錄。橫軸為訓練輪次，縱軸為平均平方誤差。')
        chart()
        for ii,(v,k,c) in enumerate([('0.073980','第 31 輪訓練誤差',BLUE),('0.144612','第 31 輪正常驗證誤差',AMB),('41 / 100','連續十輪未改善，提早停止',TEAL)]):
            y=378+ii*193
            txt(1360,y,v,61,c)
            txt(1362,y+74,k,32,MUT,limit=480)
    if num==13:
        headline('驗證組判對 23 支，紅框出現在 14 支跌倒片','VALIDATION   /   這批影片曾用來設計特徵和選擇門檻。')
        cards([('影片判對','23 / 23','15 支跌倒，8 支正常','Fall F1   1.0000',TEAL),('有事件紀錄','15 / 15','共 17 筆事件','正常片均無事件',BLUE),('有當下紅框','14 / 15','fall-30 未出現紅框','呈現品質與影片分類分開計算',AMB)])
        strip(775,'實測平均 23.93 FPS','由 3,373 張原始影格和 140.93 秒處理時間計算。影片中的慢放供回看。')
    if num==14:
        headline('測試組漏掉 fall-20','TEST   /   22 支判對，8 支正常皆正確，15 支跌倒中檢出 14 支。')
        box(70,325,805,554)
        txt(110,390,'預測結果',34,TEAL)
        for j,(label,a,b) in enumerate([('真實類別','報警','未報警'),('跌倒','14','1'),('正常','0','8')]):
            y=486+105*j
            for k,(x,s) in enumerate(zip([110,463,655],[label,a,b])):
                txt(x,y,s,34 if not j or not k else 62,RED if j==1 and k==2 else MUT if j*k==0 else FG)
            line(110,y+53,833,y+53)
        txt(110,815,'Accuracy   95.65%      Fall F1   0.9655',35,TEAL)
        box(905,325,945,554)
        txt(947,390,'fall-20    /    79 個合法端點，共 81 個',36)
        for i,(s,v,col) in enumerate([('門檻',.64178729,AMB),('單窗最高',.63045663,BLUE),('K3 最高',.58148342,TEAL)]):
            yy=493+i*99
            txt(948,yy,s,32,MUT)
            box(1147,yy-14,round(v*683),28,col,5)
            txt(1801,yy,f'{v:.6f}',32,col,True,'r')
        txt(946,815,'單窗沒有越線，放寬連續窗數也救不回這支片。',31,AMB,limit=865)
    if num==15:
        headline('同樣判對 22 支，漏報與誤報的代價不同','TEST   /   所有方法皆使用同一組 23 支測試影片，無法判定的影片均為零。')
        table(['方法','Accuracy','Fall F1','漏報','誤報'],[
            ['Wide AE','18 / 23','0.8000','5 支','0 支'],['612 維純 AE','20 / 23','0.8889','3 支','0 支'],['708 維平方純 AE','22 / 23','0.9655','fall-20','0 支'],['Wide AE ＋ 雙肩規則','22 / 23','0.9677','0 支','adl-14']],3)
        txt(71,861,'雙肩規則版在 adl-14 下蹲時誤報。純 AE 仍有一次漏報，不能只看準確率。',33,AMB)
    if num==16:
        headline('讓自編碼器學習下降動作','以正常資料學習，將姿勢與位移合併為一個異常分數。')
        cards([('測試集準確率','95.65%','22 / 23 支判對','Fall F1   0.9655',TEAL),('跌倒檢出率','93.33%','14 / 15 支檢出','仍漏報 fall-20',AMB),('正常活動','0 / 8','沒有誤報','僅限這組測試影片',BLUE)])
        strip(775,'下一步','同一組測試片曾供其他版本評估，仍需用獨立場景檢驗泛化能力。',AMB)
    line(70,919,1850,919)
    return np.asarray(img).copy()
@lru_cache(maxsize=250)
def caption(s):
    global img,draw
    img=Image.new('RGB',(W,134),BG);draw=ImageDraw.Draw(img)
    txt(W//2,63,s,47,FG,True,'m',1770)
    return np.asarray(img)
@lru_cache(None)
def label(s):
    global img,draw
    img=Image.new('RGB',(390,70),BG);draw=ImageDraw.Draw(img)
    box(0,0,382,66,TINT,13)
    txt(191,32,s,30,TEAL,True,'m',366)
    return np.asarray(img)
@lru_cache(maxsize=150)
def footage(k,i):
    path=WORK/'replay'/k/f'{i:03}.jpg'
    a=cv2.imdecode(np.frombuffer(path.read_bytes(),'uint8'),1)
    assert a.shape==(768,1366,3)
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)
def timecode(num,t,k,focus):
    n=int(clips[k]['samples'])
    if t<n/FPS:return int(t*FPS),'回看   /   原速 1×'
    if t<n/FPS+.75:return n-1,'片尾   /   定格'
    elapsed=t-n/FPS-.75
    a=max(0,focus-34)
    if num==9 and t>=13.6:
        focus=177
        a=153
        elapsed=t-13.6
    i=a+int(elapsed*FPS*.25)
    if i<=focus:return i,'剪輯慢放   /   0.25×'
    if num==3 and t>=12 and t<15:
        return min(n-1,focus+int((t-12)*FPS*.5)),'剪輯慢放   /   0.5×'
    return (n-1 if num==3 and t>=15 else focus),('片尾定格' if num==3 and t>=15 else '動作定格' if k.startswith('adl') else '觸發格   /   定格')
def render():
    caps=read(WORK/'captions.json')
    filename=BOOK/MOV
    assert not filename.exists()
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-n','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-i',str(WORK/'narration.wav'),'-c:v','libx264','-threads','8','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','144k','-ar','48000','-movflags','+faststart','-metadata','title=FallScope | UR-FALL | 708-D Autoencoder',str(filename)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        count=0
        for j,d in enumerate(DUR,1):
            canvas=layout(j)
            print(j,sum(DUR[:j-1]),flush=True)
            for frame in range(d*FPS):
                t=frame/FPS
                now=count/FPS
                if j in demos:
                    k,*_,focus=demos[j]
                    i,title=timecode(j,t,k,focus)
                    canvas[123:891,484:1850,:]=footage(k,i)
                    canvas[819:889,69:459,:]=label(title)
                if j==6 and frame%7==0 and t<10.5:
                    global img,draw
                    img=Image.fromarray(canvas)
                    draw=ImageDraw.Draw(img)
                    chart(min(41,1+int(t*4.1)))
                    canvas=np.asarray(img).copy()
                cap=next((s for a,b,s in caps if a<=now<b),'')
                canvas[923:1057]=caption(cap)
                canvas[1069:1075,70:1850]=[38,60,86]
                canvas[1069:1075,70:70+int(1780*(frame+1)/(d*FPS))]=[101,230,206]
                proc.stdin.write(memoryview(canvas))
                count+=1
        assert count==9000
    finally:
        proc.stdin.close()
        assert proc.wait()==0
if __name__=='__main__':
    if 'layout' in sys.argv:
        for n in range(1,17):layout(n)
        for a,b,s in read(WORK/'captions.json'):caption(s)
        print('16 scenes / 64 captions')
    else: render()
