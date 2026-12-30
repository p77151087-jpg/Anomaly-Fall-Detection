'use strict';

// The original viewer owns all scores, event starts, video ticks and red overlays.
// This module only reads those records and uses the viewer's existing replay controls.
(() => {
  const copy = {
    idle: ['事件紀錄', 'Event record'],
    ready: ['開始辨識後，在這裡保留 AE 觸發時間', 'AE event times will appear here during detection'],
    waiting: ['截至目前尚無事件', 'No event up to this point'],
    clear: ['全片無警示事件', 'No alert events in this clip'],
    unknown: ['全片無可判定的連續窗', 'No scoreable sequence in this clip'],
    logged: ['已記錄疑似跌倒', 'Possible fall recorded'],
    review: ['疑似跌倒紀錄', 'Recorded possible fall'],
    track: ['追蹤', 'Track'],
    at: ['觸發時', 'At onset'],
    joints: ['點可靠', 'reliable joints'],
    shown: ['已顯示紅框', 'Overlay shown'],
    masked: ['骨架品質不足，未畫紅框', 'Low confidence · no overlay'],
    slow: ['慢放至觸發點', 'Review to onset'],
    stop: ['結束慢放', 'End review'],
    lead: ['事件前慢放', 'Reviewing lead-in'],
    freeze: ['到達觸發點自動暫停', 'Pauses at the event'],
    tip: ['從前 0.8 秒開始，以 0.25 倍速回放並停在觸發格', 'Replay the preceding 0.8 s at 0.25× and pause at onset'],
  };
  const tr = key => copy[key][lang];
  const bar = $('notice'), button = $('slowReview');
  const eventTime = $('eventTime'), eventTrack = $('eventTrack');
  const put = (el, s) => { if (el.textContent !== s) el.textContent = s; };
  let review = null, selected = null, timer = 0, session = version;

  // Select the latest onset reached by this playhead, never one in a future frame.
  function latest() {
    if (idx < 0 || errorCode) return null;
    if (selected && selected.i === idx && records.includes(selected)) return selected;
    for (let n = records.length - 1; n >= 0; n--) {
      if (records[n].i <= idx) return records[n];
    }
    return null;
  }

  function update() {
    if (session !== version) {
      clearTimeout(timer);
      review = selected = null;
      session = version;
    }
    const e = latest();
    const during = review !== null;
    const status = during ? 'lead' : e ? 'recorded' : 'idle';
    if (bar.dataset.status !== status) bar.dataset.status = status;
    let title = tr('idle'), detail = tr('ready');
    let stamp = '', track = '';
    if (during) {
      title = tr('lead') + ' · 0.25×';
      detail = tr('freeze');
    } else if (e) {
      const start = ticks[e.i];
      const joints = start.counts.find(p => p.id === e.track)?.count;
      const shown = start.visible.includes(e.track);
      title = tr(summary ? 'review' : 'logged');
      stamp = (start.ms / 1000).toFixed(3) + ' s';
      track = tr('track') + ' #' + e.track;
      const count = joints == null ? '' : tr('at') + ' ' + joints + '/13 ' + tr('joints') + ' · ';
      detail = count + tr(shown ? 'shown' : 'masked');
      bar.dataset.onset = String(e.i);
      bar.dataset.track = String(e.track);
      bar.dataset.overlayAtOnset = String(shown);
    } else if (summary && !records.length) {
      detail = tr(ticks.some(f => f.k3 != null) ? 'clear' : 'unknown');
    } else if (busy || summary) {
      detail = tr('waiting');
    }
    if (status !== 'recorded') {
      delete bar.dataset.onset;
      delete bar.dataset.track;
      delete bar.dataset.overlayAtOnset;
    }
    put($('noticeTitle'), title);
    eventTime.hidden = !stamp;
    eventTrack.hidden = !track;
    put(eventTime, stamp);
    put(eventTrack, track);
    put($('eventDetail'), detail);
    button.hidden = !during && !(e && summary);
    button.title = tr(during ? 'stop' : 'tip');
    put(button.querySelector('span'), during ? tr('stop') : tr('slow') + ' · 0.25×');
    // Each entry describes only the onset frame. Later frames can have different quality.
    for (const n of $('entries').querySelectorAll('.masked span')) {
      const id = n.textContent.split('#').pop();
      put(n, (lang ? 'No overlay' : '觸發時無紅框') + ' · #' + id);
    }
  }

  function finishReview() {
    if (!review) return;
    if (session === version) $('speed').value = review.speed;
    review = null;
  }

  function cancel() {
    if (!review) return;
    clearTimeout(timer);
    finishReview();
    revision++;  // invalidate a pending image decode, never write to detection data
    update();
  }

  async function step(job, i) {
    if (review !== job || version !== job.session || !summary) return;
    const began = performance.now();
    try {
      await show(i);
    } catch {
      if (review === job) cancel();
      return;
    }
    if (job !== review || version !== job.session) return;
    if (i === job.event.i) {
      selected = job.event;
      finishReview();
      mode = 'reviewing';
      controls();
      update();
      return;
    }
    const wait = (ticks[i + 1].ms - ticks[i].ms) / 0.25 - (performance.now() - began);
    timer = setTimeout(() => step(job, i + 1), Math.max(0, wait));
  }

  button.addEventListener('click', () => {
    if (review) { cancel(); return; }
    const event = latest();
    if (!summary || !event || busy) return;
    pause();
    mode = 'reviewing';
    controls();
    let first = event.i;
    while (first > 0 && ticks[event.i].ms - ticks[first - 1].ms <= 800.000001) first--;
    review = {event, session: version, speed: $('speed').value};
    $('speed').value = '0.25';
    update();
    step(review, first);
  });

  // Let any normal navigation take precedence, including re-running or changing clips.
  document.addEventListener('click', ev => {
    const entry = ev.target.closest('#entries button');
    if (entry) {
      cancel();
      selected = records[Array.from($('entries').children).indexOf(entry)] || null;
    } else if (ev.target.closest('#start,#source,.transport')) {
      cancel();
      selected = null;
    }
  }, true);
  for (const key of ['source', 'seek', 'speed']) {
    $(key).addEventListener('input', () => {
      if (key === 'speed' && review) review.speed = $('speed').value;
      cancel();
      selected = null;
    }, true);
  }
  window.addEventListener('keydown', ev => {
    if (['ArrowLeft','ArrowRight','Space'].includes(ev.code) && !ev.target.closest('#slowReview')) {
      cancel();
      selected = null;
    }
  }, true);
  const viewer = new MutationObserver(update);
  viewer.observe($('position'), {childList:true});
  viewer.observe($('phase'), {childList:true});
  const language = new MutationObserver(() => {
    const notes = $('notes').children;
    if (notes[2]) notes[2].textContent = lang
      ? 'The amber record keeps the most recent AE event at or before the playhead. Only a reliable current pose can show a red overlay. Select an event to jump to it, then review the preceding 0.8 seconds at quarter speed. Playback pauses at onset.'
      : '琥珀色事件列保留播放位置之前最近一次 AE 事件和觸發時的品質。紅框只標示當下通過品質檢查的警示。點選事件可跳轉，慢放會從事件前 0.8 秒開始，以四分之一倍速播放並停在觸發點。';
  });
  language.observe($('notes'), {childList:true});
  // Keep current-frame quality labels distinct from the historical event notice.
  dict.qualityLow = ['信心不足，隱藏骨架與紅框', 'Low confidence · overlay hidden'];
  dict.reviewHidden = ['辨識完成 · 回看事件紀錄', 'Complete · Event review'];
  dict.suspected_fall = ['當下跌倒警示', 'Current fall alert'];
  tune();
  update();
})();
