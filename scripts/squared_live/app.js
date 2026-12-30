'use strict';
const $ = id => document.getElementById(id);
const dict = {
  title:['純 AE 跌倒偵測','Pure AE fall detection'],private:['本機推論','Local inference'],
  source:['選擇原始影片','Select source'],input:['原始畫面','Raw video'],
  fall:['跌倒','Falls'],adl:['日常活動','Daily activities'],
  output:['骨架與警示','Pose & alerts'],raw:['單窗分數','Single window'],limit:['門檻','Limit'],
  ae:['AE 重建誤差','AE reconstruction error'],model:['708 維純 AE','708-D pure AE'],
  joints:['可靠關節','Reliable joints'],minJoints:['至少 9 點','Minimum 9'],
  qualityReady:['骨架通過顯示條件','Pose meets display criteria'],
  qualityLow:['信心不足，隱藏骨架與警示','Low confidence · overlay hidden'],
  hidden:['已記錄，未顯示','Logged only'],reviewHidden:['辨識完成 · 事件已記錄，骨架品質不足','Complete · Event logged, low pose confidence'],
  actual:['實測處理速度','Processing rate'],record:['警示紀錄','Alert history'],details:['方法與執行資訊','Method & run info'],
  pipeline:['原始 RGB → 人物偵測 → AlphaPose → 追蹤 → ST-GCN ＋ 動態特徵 → AE','RGB → Detection → AlphaPose → Tracking → ST-GCN + motion → AE'],
  start:['開始辨識','Start detection'],stop:['停止辨識','Stop detection'],again:['重新辨識','Run again'],
  ready:['準備就緒','Ready'],loading:['正在載入模型','Loading models'],running:['辨識中','Detecting'],
  finishing:['正在儲存','Saving'],done:['辨識完成','Complete'],failed:['執行失敗','Run failed'],
  reviewAlert:['辨識完成 · 回看首個可見警示','Complete · First visible alert'],
  reviewPeak:['辨識完成 · 回看最高相對分數','Complete · Peak score review'],
  canceled:['已停止','Stopped'],
  waiting:['開始辨識後，這裡會顯示骨架','Start detection to see the tracked pose'],
  loadingHint:['正在核對權重，首次載入需要一些時間','Checking weights. The first start takes longer.'],
  no_person:['未偵測到人物','No person'],unknown:['無法判定','Unknown'],low_confidence:['骨架信心不足','Low pose confidence'],
  warming_up:['累積視窗中','Collecting frames'],normal:['未警示','No alert'],suspected_fall:['跌倒警示','Fall alert'],
  frame:['來源幀','Source'],track:['追蹤','Track'],frameUnit:['幀','frames'],elapsed:['秒','s'],
  missing:['無來源幀','Missing frame'],empty:['尚無警示','No alerts yet'],none:['全片無警示','No alerts in clip'],
  noScore:['沒有可判定的連續窗','No valid score sequence'],first:['跳至警示','Go to alert'],play:['回放本次辨識','Replay this run'],
  pause:['暫停回放','Pause replay'],prev:['上一格','Previous sample'],next:['下一格','Next sample'],
  seek:['回看時間軸','Review timeline'],speed:['回放速度','Replay speed'],avg:['本次平均','Run average'],
  clock:['依實際處理時間計算','Measured during detection'],explain:['辨識方式與操作','How detection works'],
  reviewing:['已完成 · 回看中','Complete · Replay'],loadTime:['載入與準備','Setup'],
  close:['關閉','Close'],full:['切換全螢幕','Toggle fullscreen'],conflict:['已有一段影片正在辨識。','A detection is already running.'],
  failedMsg:['無法完成辨識，請檢查影片及本機服務。','Detection failed. Check the video and local server.'],
  noPreview:['瀏覽器無法預覽此格式，仍可嘗試辨識','Preview unavailable. You can still try detection.'],
  note1:['每次從原始彩色影格與時間戳重新偵測、追蹤並提取特徵。23 支 Validation 影片包含 15 支跌倒、8 支日常活動。','Each run detects, tracks and extracts features from the raw RGB frames and timestamps. The menu contains 15 fall clips and 8 daily activities from Validation.'],
  note2:['同一人物連續三個有效窗口的最低 AE 重建誤差為 K3。只有 K3 嚴格超過門檻才觸發事件。直線標示門檻，數值不代表機率。','K3 is the lowest AE reconstruction error across three consecutive valid windows on one track. An event starts only when K3 exceeds the marked threshold. Scores are not probabilities.'],
  note3:['當下骨架信心不足時，畫面隱藏警示，事件仍留在紀錄。辨識完成後可點警示跳轉，或拖曳時間軸、用方向鍵逐格回看。空白鍵切換回放。','Low pose confidence hides the current warning. Recorded events remain in the history. After detection, select an alert, scrub or step with the arrow keys. Space toggles replay.'],
  note4:['實測 FPS 以解碼的原始幀數除以處理時間，包含推論、配對及畫面輸出，不含模型載入。回放沿用該次平均值。30 Hz 是取樣頻率。','FPS is decoded source frames divided by processing time, including inference and frame output. It excludes model loading. Replay shows that run’s average. The scoring grid is 30 Hz.'],
  note5:['每窗 30 格，至少 24 格通過品質檢查。512 維 ST-GCN、100 維全身動態與 96 維肩部特徵共同輸入一個 AE。共同下降幅度在標準化前平方，沒有額外警示分支。關節數只代表目前這格的品質。','At least 24 of 30 samples must pass the quality check. A single AE receives 512 ST-GCN, 100 body motion and 96 shoulder features. Shared descent is squared before scaling. Only the AE triggers alerts. The joint count describes the current sample.']
};
let lang=localStorage.getItem('fs_language')==='en'?1:0;
let ticks=[],records=[],info=null,summary=null,idx=-1,mode='ready',controller=null,version=0;
let playing=false,playTimer=0,previewImage=null,revision=0,busy=false,invalid=false;
let errorCode='',errorText='',lastAlertCount=-1,setup=0,started=0;
const t=k=>dict[k][lang];
const fixed=v=>v===null||v===undefined?'—':v.toFixed(7);
const icon=(id,name)=>$(id).querySelector('use').setAttribute('href','#'+name);
function tune(){
  document.documentElement.lang=lang?'en':'zh-Hant';
  for(const group of $('source').querySelectorAll('optgroup')){
    group.label=t(group.dataset.kind)+' ('+group.children.length+')';
  }
  document.title='FallScope · '+t('title');
  for (const el of document.querySelectorAll('[data-msg]')) el.textContent=t(el.dataset.msg);
  for (const el of document.querySelectorAll('[data-tip]')) el.title=el.ariaLabel=t(el.dataset.tip);
  $('zh').setAttribute('aria-pressed',String(!lang));$('en').setAttribute('aria-pressed',String(!!lang));
  $('notes').replaceChildren(...[1,2,3,4,5].map(i=>{const p=document.createElement('p');p.textContent=t('note'+i);return p}));
  lastAlertCount=-1;
  controls();numbers();
}
function controls(){
  document.body.classList.toggle('busy',busy);
  document.body.classList.toggle('done',!!summary);
  for(const k of ['source']) $(k).disabled=busy;
  $('start').disabled=invalid;
  for(const k of ['back','ahead','toggle','seek','speed']) $(k).disabled=!summary;
  $('start').querySelector('span').textContent=t(busy?'stop':summary?'again':'start');
  icon('start',busy?'stop':summary?'repeat':'play');
  icon('toggle',playing?'pause':'play');
  $('toggle').ariaLabel=$('toggle').title=t(playing?'pause':'play');
  $('phase').textContent=t(mode);
  $('error').hidden=!errorCode;
  $('error').textContent=errorCode?t(errorCode)+' '+errorText:'';
  $('wait').hidden=idx>=0;
  $('wait').querySelector('span').textContent=t(mode==='loading'?'loadingHint':busy?mode:'waiting');
  $('receipt').textContent=info?[info.output,info.device.toUpperCase()+'  ·  '+info.sid+'  ·  '+t('loadTime')+' '+setup.toFixed(2)+' s','RGB SHA-256  '+info.source_hash].join('\n'):'';
}
function history(){
  if(records.length===lastAlertCount)return;
  lastAlertCount=records.length;
  $('history').classList.toggle('has',!!records.length);
  $('total').textContent=records.length;
  $('entries').replaceChildren();
  if(!records.length){
    const text=document.createElement('div');text.className='empty';
    text.textContent=t(summary?ticks.some(r=>r.k3!=null)?'none':'noScore':'empty');
    $('entries').append(text);
  }
  for(const e of records){
    const b=document.createElement('button');b.className='entry';b.title=t('first');b.disabled=!summary;
    b.innerHTML='<b></b><span></span><svg><use href="#arrow"/></svg>';
    b.querySelector('b').textContent=(ticks[e.i].ms/1000).toFixed(3)+' s';
    const hidden=!ticks[e.i].visible.includes(e.track);
    b.classList.toggle('masked',hidden);
    b.querySelector('span').textContent=(hidden?t('hidden'):'AE')+' · #'+e.track;
    b.onclick=()=>seek(e.i);$('entries').append(b);
  }
  $('marks').replaceChildren();
  for(const e of records){
    const marker=document.createElement('i');
    marker.style.left=(100*e.i/Math.max(1,(info.expected||ticks.length)-1))+'%';
    $('marks').append(marker);
  }
}
function numbers(){
  const f=idx>=0?ticks[idx]:null;
  $('right').dataset.state=f?.state||'';
  $('active').hidden=!f;
  $('alert').hidden=f?.state!=='suspected_fall';
  $('alert').querySelector('strong').textContent=t('suspected_fall');
  $('active').querySelector('span').textContent=f?t(f.state==='unknown'&&['no_person','low_confidence'].includes(f.reason)?f.reason:f.state):'';
  $('frameNo').textContent=f?f.source==null?t('missing'):t('frame')+'  #'+f.source:'';
  $('trackNo').textContent=f?.track!=null?t('track')+'  #'+f.track:'';
  $('time').textContent=((f?.ms||0)/1000).toFixed(3)+' s';
  const n=summary?.samples||info?.expected||ticks.length;
  $('position').textContent=n?(idx+1)+' / '+(summary||info?.expected?n:'…'):'— / —';
  $('seek').max=Math.max(1,n-1);
  $('seek').value=Math.max(0,idx);
  $('seek').style.setProperty('--p',Math.max(0,idx)/Math.max(1,n-1)*100+'%');
  const a=$('ae'),threshold=info?.threshold,v=f?.k3;
  a.querySelector('strong').textContent=fixed(v);
  a.querySelector('.meter b').textContent=fixed(threshold);
  a.querySelector('.meta b').textContent=fixed(f?.raw);
  a.querySelector('.gauge div').style.width=(v!=null?Math.min(100,v/threshold*100/1.5):0)+'%';
  a.classList.toggle('hot',v!=null&&v>threshold);
  const joints=f?.joints,low=joints!=null&&joints<9;
  $('quality').classList.toggle('low',low);
  $('quality').querySelector('strong').textContent=joints==null?'—':joints+' / 13';
  $('qualityNote').textContent=!f?'—':t(joints==null?'no_person':low?'qualityLow':'qualityReady');
  for(let j=0;j<13;j++)$('jointBar').children[j].classList.toggle('ok',j<joints);
  const p=summary||f;
  $('rate').textContent=p&&(summary||p.decoded>=3)?p.fps.toFixed(2):'—';
  $('perfNote').textContent=p?(summary?t('avg')+' · ':'')+p.decoded+' '+t('frameUnit')+' / '+(summary?.seconds??f.elapsed).toFixed(2)+'\u00a0'+t('elapsed'):t('clock');
  history();
}
function drawImage(canvas,image){
  canvas.width=image.width;canvas.height=image.height;
  const g=canvas.getContext('2d',{alpha:false});
  g.drawImage(image,0,0);
  return g;
}
function paint(f,img){
  drawImage($('raw'),img);
  const g=drawImage($('pose'),img),w=img.width,h=img.height,r=Math.max(1,w/600);
  const point=p=>[p[0]*w,p[1]*h];
  g.lineJoin=g.lineCap='round';
  for(const p of f.poses){
    const color=p.alert?'#ff6847':'#54f7d3';
    for(const [stroke,size] of [['#04101b',6],[color,3]]){
      g.strokeStyle=stroke;g.lineWidth=size*r;g.beginPath();
      for(const [a,b] of info.edges){
        if(p.points[a]&&p.points[b]){g.moveTo(...point(p.points[a]));g.lineTo(...point(p.points[b]))}
      }
      g.stroke();
    }
    p.points.forEach((v,i)=>{
      if(!v)return;
      g.beginPath();g.arc(...point(v),3.8*r,0,2*Math.PI);
      g.lineWidth=1.8*r;g.strokeStyle='#06101e';g.fillStyle='#f9fdff';g.fill();g.stroke();
    });
  }
  idx=f.i;$('wait').hidden=true;numbers();
}
async function show(i){
  const ticket=++revision,f=ticks[i];if(!f)return;
  const img=new Image();img.src='data:image/jpeg;base64,'+f.jpg;
  await img.decode();
  if(ticket!==revision)return;
  paint(f,img);
}
function pause(){
  playing=false;clearTimeout(playTimer);controls();
}
function seek(i){
  if(!summary)return;
  pause();mode='reviewing';controls();
  show(Math.max(0,Math.min(i,ticks.length-1)));
}
async function replay(){
  if(!playing)return;
  const now=performance.now();
  await show(idx+1);
  if(!playing)return;
  if(idx>=ticks.length-1){pause();return}
  playTimer=setTimeout(replay,Math.max(0,1000/(30*Number($('speed').value))-(performance.now()-now)));
}
function toggle(){
  if(!summary)return;
  if(playing){pause();return}
  playing=true;mode='reviewing';controls();
  if(idx===ticks.length-1)idx=-1;
  replay();
}
function error(code,msg=''){errorCode=code;errorText=msg;controls()}
function blank(){
  pause();version++;revision++;ticks=[];records=[];info=null;summary=null;idx=-1;lastAlertCount=-1;invalid=false;
  mode='ready';errorCode='';errorText='';busy=false;controls();numbers();
  $('pose').width=640;
}
async function preview(){
  blank();
  $('speed').value='1';
  const ticket=version;
  $('raw').width=640;
  try{
    const img=new Image();img.src='/preview/'+$('source').value;await img.decode();
    if(ticket===version){drawImage($('raw'),img);previewImage=img}
  }catch{if(ticket===version)error('noPreview')}
}
async function consume(data,session){
  if(session!==version)return;
  if(data.kind==='error')throw Error(data.message+'  ·  '+data.run);
  if(data.kind==='ready'){
    info=data;setup=(performance.now()-started)/1000;mode='running';controls();numbers();return
  }
  if(data.kind==='frame'){
    if(data.i!==ticks.length)throw Error('Frame order');
    ticks.push(data);records.push(...data.events);
    await show(data.i);
    if(session!==version)return;
    if(ticks.length===info.expected){mode='finishing';controls()}
  }
  if(data.kind==='done'){
    if(data.samples!==ticks.length||data.events!==records.length)throw Error('Incomplete stream');
    summary=data;lastAlertCount=-1;mode='done';
    // Review the first visible alert, or the strongest valid sample when no alert was raised.
    let at=ticks.findIndex(x=>x.visible.length);
    if(at>=0)mode='reviewAlert';
    if(at<0&&records.length){at=records[0].i;mode='reviewHidden'}
    if(at<0){
      let peak=-1;at=ticks.length-1;
      for(const f of ticks){
        if(f.k3==null)continue;
        const val=f.k3;
        if(val>peak){peak=val;at=f.i;mode='reviewPeak'}
      }
    }
    busy=false;
    document.body.classList.remove('busy');
    await show(at);
    if(session!==version)return;
    controls();
    if(session===version&&document.activeElement===$('start'))$('start').blur();
  }
}
async function start(){
  if(busy){
    controller?.abort();blank();mode='canceled';controls();
    if(previewImage)drawImage($('raw'),previewImage);
    return;
  }
  if(invalid)return;
  started=performance.now();
  blank();busy=true;mode='loading';controls();
  if(previewImage)drawImage($('raw'),previewImage);
  controller=new AbortController();
  const ticket=version,source=$('source').value;
  const headers={'X-Classroom':'1'};
  try{
    const res=await fetch('/run/'+source,{method:'POST',headers,signal:controller.signal});
    if(ticket!==version)return;
    if(res.status===409){busy=false;mode='failed';error('conflict');return}
    if(!res.ok)throw Error('HTTP '+res.status);
    const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer='';
    while(true){
      const {value,done}=await reader.read();
      if(ticket!==version)return;
      if(done)break;
      buffer+=value;
      let n;
      while((n=buffer.indexOf('\n'))>=0){
        const item=buffer.slice(0,n);buffer=buffer.slice(n+1);
        if(item)await consume(JSON.parse(item),ticket);
      }
    }
    if(ticket===version&&!summary)throw Error('Stream interrupted');
  }catch(e){
    if(ticket!==version||e.name==='AbortError')return;
    controller.abort();busy=false;mode='failed';summary=null;error('failedMsg',e.message);
  }
}
$('source').onchange=()=>{previewImage=null;preview()};
for(let j=0;j<13;j++)$('jointBar').append(document.createElement('i'));
$('start').onclick=start;
$('back').onclick=()=>seek(idx-1);
$('ahead').onclick=()=>seek(idx+1);
$('toggle').onclick=toggle;
$('seek').oninput=()=>seek(Number($('seek').value));
for(const [i,k] of ['zh','en'].entries())$(k).onclick=()=>{lang=i;localStorage.setItem('fs_language',k);tune()};
$('help').onclick=$('details').onclick=()=>$('modal').showModal();
$('close').onclick=()=>$('modal').close();
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
window.addEventListener('keydown',e=>{
  if($('modal').open||!summary||e.altKey||e.metaKey||e.ctrlKey||e.target.matches('select,input'))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(idx+(e.key==='ArrowLeft'?-1:1))}
  if(e.code==='Space'&&(!e.target.matches('button')||['start','back','ahead','toggle'].includes(e.target.id))){
    e.preventDefault();
    if(!e.repeat)toggle();
  }
});
tune();preview();
