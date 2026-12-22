const $ = id => document.getElementById(id);
const icons={
camera:'M4 6h11v12H4q-2 0-2-2V8q0-2 2-2zM15 10l7-4v12l-7-4',
grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
down:'m6 9 6 6 6-6',x:'M6 6l12 12M6 18 18 6',check:'m4 12 5 5 11-11',
volume:'M11 4 6 9H3v6h3l5 5zM15 8q4 4 0 8M18 5q7 7 0 14',
mute:'M11 4 6 9H3v6h3l5 5zM16 10l5 5M16 15l5-5',
shield:'M12 2Q7 5 4 5v6q0 7 8 11 8-4 8-11V5q-3 0-8-3zM8.6 11.9l2.3 2.4 4.9-5.1',
timer:'M9 2h6M12 2v3M19 7l1.5-1.5M12 9v5l3 1M20.5 13.5A8.5 8.5 0 1 1 3.5 13.5a8.5 8.5 0 1 1 17 0',
bell:'M6 10a6 6 0 0 1 12 0c0 4 1 5 2 7H4c1-2 2-3 2-7M10 20q2 2 4 0M12 2v2',
car:'M3 12l2.4-6Q6 5 7.5 5h9Q18 5 18.6 6l2.4 6v6H3zM3 11h18M2 9h2M20 9h2M6 14.5h2m8 0h2M5 18v2M19 18v2',
face:'M3 8V5q0-2 2-2h3M16 3h3q2 0 2 2v3M21 16v3q0 2-2 2h-3M8 21H5q-2 0-2-2v-3M8 9v1M16 9v1M12 9v4h-1M8.5 15.5q3.5 3 7 0',
history:'M3 4v5h5M3.4 9a9 9 0 1 1 .5 7M12 7v5l3.5 2.5',
gear:'M10 2h4l.6 2.4 2.1 1.2 2.4-.6 2 3.5-1.8 1.8v3.4l1.8 1.8-2 3.5-2.4-.6-2.1 1.2L14 22h-4l-.6-2.4-2.1-1.2-2.4.6-2-3.5 1.8-1.8v-3.4L2.9 8.5l2-3.5 2.4.6 2.1-1.2zM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
pause:'M8 5v14M16 5v14',play:'M6 4v16l13-8z',
eye:'M2 12Q12-3 22 12 12 27 2 12zM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
closed:'M3 8q9 13 18 0M5 11l-2 3M9 14l-1 3M15 14l1 3M19 11l2 3',
mouth:'M2 12q6-7 10-4 4-3 10 4-10 12-20 0zM3 12q9 2 18 0',
wheel:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 11h20M4 12q6 1 7 10M20 12q-6 1-7 10',
moon:'M20.5 14A9 9 0 0 1 10 3a9.3 9.3 0 1 0 10.5 11z',
focus:'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
phone:'M7 2h10q2 0 2 2v16q0 2-2 2H7q-2 0-2-2V4q0-2 2-2zM11 18h2M10 5h4',
off:'M2 2l20 20M9 5h7v6l5-3v9l-3-2M4 5Q2 5 2 7v10q0 2 2 2h11l1-1'
};
const icon=k=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="'+(k==='pause'?3.8:1.75)+'" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
const ico=k=>'<i>'+icon(k)+'</i>';
document.querySelectorAll('[data-icon]').forEach(e=>e.innerHTML=icon(e.dataset.icon));

const demos = {
  normal: { icon:'shield', color:'#57f5d1', title:'駕駛專注', hint:'留意前方路況' },
  eyes: { icon:'closed', color:'#ff7a80', title:'持續閉眼', hint:'請在安全處停車休息' },
  yawn: { icon:'moon', color:'#ffbe68', title:'偵測到打哈欠', hint:'請安排時間休息' },
  phone: { icon:'phone', color:'#ffae55', title:'使用手機', hint:'請將視線移回前方' },
  distraction: { icon:'wheel', color:'#ffae55', title:'駕駛分心', hint:'請將視線移回前方' },
  lost: { icon:'off', color:'#bdcaff', title:'臉部遮擋', hint:'停車後請確認鏡頭位置' },
};
const preview = { icon:'camera', color:'#79d4ff', title:'鏡頭預覽', hint:'僅顯示影像，無警示' };
const pause = { icon:'pause', color:'#bdccde', title:'已暫停', hint:'繼續後恢復示範' };
let mode = 'normal', paused = false, sound = true, boxes = true, dim = false;
let start = performance.now(), elapsed = 0;
let audio, noticeTimer;
const events = [];
const video = $('preview');
let pendingCamera = null, capture = null, result = null;
let active = [], finished = null;
const monitoring = {icon:'face',color:'#79d4ff',title:'辨識中',hint:'點駕駛狀態查看詳情'};

const extraAlerts = {
  perclos:{...demos.eyes,title:'閉眼率偏高'},
  frequent:{...demos.distraction,title:'分心占比偏高'},
  lost:{...demos.lost,title:'正面眼睛無法判讀'},
  sideLost:{...demos.lost,title:'側面駕駛無法判讀'}
};
function alertMessage(id,data) {
  const a=Object.values(data?.active_warnings||{}).find(item=>item.id===id);
  const item=extraAlerts[id] || demos[id];
  if (a?.recovery_ms!=null) return {...item,title:'恢復確認中',hint:a.reason+' · 等待狀態穩定'};
  if (a?.held) return {...item,title:'等待有效畫面',hint:a.reason+' · 尚未解除'};
  if (extraAlerts[id]) return item;
  return id === 'phone' && data?.behavior === '講電話' ? {...demos.phone,title:'講電話'} : demos[id];
}

function alerts(ids,source,time) {
  const added = ids.filter(id => !active.some(item => item.id === id));
  active = active.filter(item => ids.includes(item.id));
  for (const id of added) {
    const event = {id,source,time,item:alertMessage(id,result)};
    events.unshift(event);
    active.push(event);
  }
  if (added.length && sound) beep(document.body.dataset.level === "3" ? 3 : 2);
}

function alertState(data) {
  return Object.values(data.active_warnings||{}).map(a=>[a.id,a.held,a.recovery_ms!=null].join()).join('|');
}
function startReading() {
  resetDrive();
  capture.run((data,ms) => {
    const time = capture.files ? new Date(ms).toISOString().slice(11,19) : new Date().toTimeString().slice(0,8);
    const changed = !result || ['eye','mouth','behavior'].some(k => result[k] !== data[k])
      || result.alerts.join() !== data.alerts.join() || alertState(result)!==alertState(data);
    result = data;
    updateDrive(data);
    alerts(data.alerts,capture.name,time);
    if (changed) render();
    else showDetails();
  },message => {
    stopCamera();
    render();
    notice(message);
  });
}

function openInputs() {
  if (capture || video.srcObject || pendingCamera) {
    stopCamera();
    render();
    return;
  }
  $('recognition').hidden = location.protocol !== 'http:' ||
    !['127.0.0.1','localhost'].includes(location.hostname);
  $('offline').hidden = !$('recognition').hidden;
  $('problem').textContent = '';
  if (!$('recognition').hidden) listDevices(false);
  $('inputs').showModal();
}

$('refresh').onclick = () => listDevices(true);
$('files').onclick = () => selectSource(true);
$('cameras').onclick = () => selectSource(false);
$('clearFiles').onclick = () => views.forEach(key => $(key+'File').value = '');
$('peek').onclick = () => {
  $('inputs').close();
  if (!$('check').hidden) go('detect');
  toggleCamera();
};
$('begin').onclick = async () => {
  const files = !$('recordings').hidden;
  const inputs = views.map(key => [key,files ? $(key+'File').files[0] : $(key).value])
    .filter(([,input]) => input);
  if (!inputs.length || inputs.length === 2 && (files ?
      inputs[0][1].name === inputs[1][1].name && inputs[0][1].size === inputs[1][1].size :
      inputs[0][1] === inputs[1][1])) {
    $('problem').textContent = '請選擇至少一個來源，正面和側面需使用不同影像。';
    return;
  }
  $('inputs').close();
  if (paused) togglePause();
  mode = 'normal';
  active = [];
  finished = null;
  trialResult = null;
  trialError = false;
  const current = capture = new Capture(files,inputs);
  render();
  try {
    await current.open();
    if (capture !== current) return;
    elapsed = 0;
    start = performance.now();
    render();
    startReading();
  } catch {
    if (capture !== current) return;
    stopCamera();
    render();
    notice(files ? '影片無法播放，請更換檔案。' : '鏡頭無法開啟，請確認權限或只選一支鏡頭。');
  }
};

function reading() {
  if (!result) return {...monitoring,title:'準備中',hint:'正在讀取影像'};
  const messages = result.alerts.map(id => alertMessage(id,result));
  if (messages.length) {
    return messages.length === 1 ? messages[0] : {
      ...messages[0], hint:messages.slice(1).map(item => item.title).join(' · ')
    };
  }
  const details = [];
  if (result.eye !== '未啟用') details.push(result.eye === '無法判讀' ? '眼睛不清楚' : result.eye);
  if (result.mouth === '打哈欠' || result.mouth === '疑似') details.push(result.mouth === '疑似' ? '疑似打哈欠' : '打哈欠');
  if (result.behavior !== '未啟用') details.push(result.behavior === '無法判讀' ? '動作不清楚' : result.behavior);
  return {...monitoring, hint:details.join(' · ')};
}

function homeMessage(state) {
  const title = '偵測到分心行為';
  if (capture && !paused && result) {
    if (result.alerts.some(id=>extraAlerts[id]) || Object.values(result.active_warnings||{}).some(a=>a.held)) return state;
    if (result.mouth === '打哈欠' && !result.alerts.includes('eyes') && !result.alerts.includes('yawn')) {
      return {...demos.yawn, title:'偵測到打哈欠', hint:'請留意精神狀態'};
    }
    const action = result.behavior;
    if (action && !['未啟用','無法判讀','正常駕駛'].includes(action)) {
      const other = result.alerts.filter(id => id !== 'phone' && id !== 'distraction');
      if (other.length) return {...state, hint:[...other.slice(1).map(id => demos[id].title), title].join(' · ')};
      return {...(result.alerts.includes('phone') ? demos.phone : demos.distraction), title, hint:action};
    }
  }
  if (!capture && (state === demos.phone || state === demos.distraction)) {
    return {...state, title, hint:state === demos.phone ? state.title : state.hint};
  }
  return state;
}

function tick() {
  $('now').textContent = new Date().toTimeString().slice(0,5);
  const duration = capture?.files ? capture.position : elapsed + (paused || finished ? 0 : performance.now() - start);
  const seconds = Math.floor(duration/1000);
  $('duration').textContent = [Math.floor(seconds/3600), Math.floor(seconds/60)%60, seconds%60]
    .map(n => String(n).padStart(2,'0')).join(':');
}

function notice(text) {
  clearTimeout(noticeTimer);
  $('notice').textContent = text;
  $('notice').hidden = false;
  noticeTimer = setTimeout(() => $('notice').hidden = true, 4200);
}

let selectedSpeaker='default';
try { selectedSpeaker=localStorage.getItem('drive-output') || 'default'; } catch {}
function rememberSpeaker(value) {
  selectedSpeaker=value;
  try { localStorage.setItem('drive-output',value); } catch {}
}
$('speaker').onchange = () => {
  rememberSpeaker($('speaker').value);
  $('speakerNote').textContent='已選取輸出，請按「試聽」確認。';
};
async function refreshSpeakers() {
  const menu=$('speaker');
  let devices=[];
  if (location.protocol==='http:') {
    try { devices=await getRows('/outputs'); } catch {}
  }
  const options=[new Option('瀏覽器','browser')];
  if (devices.length) {
    options.unshift(new Option('系統預設喇叭','default'));
    for (const d of devices) options.push(new Option(d.label+(d.muted?'（已靜音）':''),d.id));
  }
  menu.replaceChildren(...options);
  const available=options.some(o=>o.value===selectedSpeaker);
  menu.value=available ? selectedSpeaker : options[0].value;
  $('speakerNote').textContent=available ?
    '接上喇叭後按「重新偵測」。橙色兩短聲、紅色一長聲。' :
    '找不到原輸出，暫用瀏覽器。請確認音訊裝置。';
  if (!available) selectedSpeaker='browser';
}
async function beep(level=2,preview=false) {
  if (!sound && !preview) return;
  if (selectedSpeaker!=='browser' && location.protocol==='http:') {
    try {
      const reply=await fetch('/sound',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({sink:selectedSpeaker==='default'?'':selectedSpeaker,level}),
        signal:AbortSignal.timeout(5500)});
      const {status}=await reply.json();
      if (status==='played') {
        if (preview) $('speakerNote').textContent='已送出試聽音，請確認喇叭有聲音。';
        return;
      }
      if (status==='busy') return;
    } catch {}
    if (!sound && !preview) return;
    $('speakerNote').textContent='喇叭輸出失敗，已切換到瀏覽器。請重新偵測。';
    selectedSpeaker='browser';
    $('speaker').value='browser';
    notice('已改用瀏覽器提示音');
  }
  browserTone(level);
}
function browserTone(level) {
  try {
    audio ??= new AudioContext();
    audio.resume().catch(() => notice('無法播放警示音'));
    const red = level === 3;
    const start = audio.currentTime;
    for (const [i, frequency] of (red ? [880] : [590,740]).entries()) {
      const at = start + i * .23, end = at + (red ? 1.2 : .2);
      const tone = audio.createOscillator(), gain = audio.createGain();
      tone.frequency.setValueAtTime(frequency,at);
      if (red) tone.frequency.linearRampToValueAtTime(1240,end);
      gain.gain.setValueAtTime(.001,at);
      gain.gain.exponentialRampToValueAtTime(.1,at+.012);
      if (red) gain.gain.setValueAtTime(.1,end-.05);
      gain.gain.exponentialRampToValueAtTime(.001,end);
      tone.connect(gain).connect(audio.destination);
      tone.start(at);
      tone.stop(end);
    }
  } catch { notice('無法播放警示音'); }
}

function renderHistory() {
  $('total').textContent = events.filter(event => event.source ===
    (capture?.name || finished || (video.srcObject ? '預覽' : '示範'))).length;
  $('count').textContent = '含示範共 ' + events.length + ' 次';
  $('events').innerHTML = events.map(event => {
    const {id, time, source} = event;
    const item = event.item;
    const state = active.includes(event) ? (paused ? '已暫停' : '持續中') : '已結束';
    return '<div class="row event" style="--color:' + item.color + '">' +
      ico(item.icon) + item.title + '<span>' + source + ' · ' + state + '</span><time>' + time + '</time></div>';
  }).join('') || '<div class="empty">' + ico('history') + '目前沒有警示</div>';
}

function showDetails() {
  if (!$('check').hidden) updateCheck();
  if (capture) {
    $('info').textContent = capture.name + ' · ' + labels[capture.selected] +
      (result?.runtime ? ' · '+result.runtime : '') +
      (result ? ' · 辨識耗時 ' + Math.round(result.latency_ms) + ' 毫秒' : '');
    for (const key of ['eye','mouth','behavior']) $(key).textContent = result?.[key] || '—';
  }
}

function render() {
  const live = !!video.srcObject;
  const state = finished ? {icon:'off',color:'#bdccde',title:'已停止',hint:finished + '已結束'} :
    capture ? paused ? {...pause,hint:'繼續後重新計時'} :
    reading() :
    paused ? pause : live ? preview : demos[mode];
  $('simulate').innerHTML = (capture?.name || (live ? '鏡頭預覽' : '警示示範')) + ico('down');
  capture?.show($('detect').hidden ? $('scene') : $('portrait'), !$('check').hidden);
  document.querySelectorAll('.flip').forEach(b => {
    b.hidden = !capture?.ready || capture.inputs.length < 2;
    if (!b.hidden) b.textContent = labels[capture.selected] + ' ⇄ ' + labels[views.find(k => k !== capture.selected)];
  });
  $('pause').disabled = !!finished || !!capture && !capture.ready;
  $('frameSwitch').disabled = live;
  const normal = state === demos.normal;
  const home = homeMessage(state);
  document.documentElement.style.setProperty('--accent', $('home').hidden ? state.color : home.color);
  document.body.classList.toggle('low', dim);
  $('symbol').innerHTML = icon(home.icon);
  $('headline').textContent = home.title;
  $('headline').classList.toggle('long',home.title.length > 5);
  $('advice').textContent = home.hint;
  $('backdrop').hidden = !normal;
  $('road').hidden = !!capture || live || normal;
  video.hidden = !live;

  $('state').innerHTML = ico(state.icon) + state.title;
  $('boxes').hidden = !boxes || !normal;
  $('box').hidden = !normal;
  $('box').setAttribute('aria-pressed', boxes);
  $('cover').hidden = !!capture || live || normal;
  $('cover').innerHTML = ico(state.icon) + state.hint;
  $('info').textContent = live ? '鏡頭只供預覽，不會錄影或上傳。' : '畫面與警示僅供示範。';
  if (finished) $('info').textContent = '請從影像來源重新開始。';
  const missing = finished || paused || live || mode === 'lost';
  $('eye').textContent = missing ? '—' : mode === 'eyes' ? '持續閉眼' : '睜眼';
  $('mouth').textContent = missing ? '—' : mode === 'yawn' ? '打哈欠' : '無';
  $('behavior').textContent = missing ? '—' : mode === 'phone' ? '使用手機' : mode === 'distraction' ? '駕駛分心' : '雙手握方向盤';

  showDetails();
  drawDrive();
  const actions = {
    camera: capture ? ico('off') + (capture.ready ? '停止' + capture.name.slice(2) : '取消開啟') : ico(live ? 'off' : 'camera') + (pendingCamera ? '取消開啟' : live ? '關閉鏡頭' : '影像來源'),
    sound: ico(sound ? 'volume' : 'mute') + (sound ? '靜音' : '開啟聲音'),
    dim: ico('moon') + (dim ? '恢復亮度' : '降低亮度'),
    pause: finished ? '已停止' : ico(paused ? 'play' : 'pause') + (capture ? paused ? '繼續' : '暫停' : paused ? '繼續示範' : live ? '暫停' : '暫停示範'),
  };
  document.querySelectorAll('[data-action]').forEach(b => b.innerHTML = actions[b.dataset.action]);
  document.querySelector('[data-action="pause"]').disabled = $('pause').disabled;
  document.querySelectorAll('.camera').forEach(b => b.innerHTML = actions.camera);
  $('pause').innerHTML = actions.pause;
  $('pause').hidden = !$('check').hidden && !capture;
  $('simulate').hidden = !$('check').hidden;
  $('sound').innerHTML = ico(sound ? 'volume' : 'mute');
  $('sound').setAttribute('aria-pressed', sound);
  for (const [id, value] of Object.entries({audioSwitch:sound, frameSwitch:boxes, dim})) {
    $(id).setAttribute('aria-checked', value);
  }
  renderHistory();
  tick();
}

function stopCamera() {
  resetDrive();
  if (capture) {
    finished = capture.name;
    elapsed = capture.files ? capture.position : elapsed + (paused ? 0 : performance.now() - start);
    capture.close();
    capture = result = null;
    active = [];
    if (paused) togglePause();
  }
  pendingCamera = null;
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
}

async function toggleCamera() {
  if (video.srcObject || pendingCamera) {
    stopCamera();
    render();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    notice('無法開啟鏡頭，請使用支援鏡頭的瀏覽器與安全連線。');
    return;
  }
  $('notice').hidden = true;
  const request = pendingCamera = Symbol();
  render();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'}, audio:false});
    // Permission may arrive after leaving the preview or cancelling.
    if (request !== pendingCamera) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    active = [];
    if (finished) { finished = null; elapsed = 0; start = performance.now(); }
    video.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => {
      if (video.srcObject === stream) {
        stopCamera();
        render();
        notice('鏡頭已中斷');
      }
    };
    if (paused) togglePause();
    mode = 'normal';
    render();
    await video.play();
    if (request !== pendingCamera) return;
  } catch (error) {
    if (request !== pendingCamera) return;
    stopCamera();
    notice(error.name === 'NotAllowedError' ? '未取得鏡頭權限，請在瀏覽器允許使用鏡頭。' : '無法開啟鏡頭，請確認連線或是否有其他程式正在使用。');
    render();
    return;
  }
  pendingCamera = null;
  render();
}

function go(id) {
  if(id==='history') loadTrips();
  if(id==='settings') refreshSpeakers();
  if (id === 'check' && !capture) stopCamera();
  if (!capture && (id === 'history' || id === 'settings')) stopCamera();
  document.querySelectorAll('section').forEach(section => {
    section.hidden = section.id !== id;
    section.scrollTop = 0;
  });
  document.querySelectorAll('nav button').forEach(b => {
    if (b.dataset.page === id) b.setAttribute('aria-current','page');
    else b.removeAttribute('aria-current');
  });
  const parent = id === 'detect' ? $('portrait') : $('scene');
  if (video.parentNode !== parent) parent.append(video);
  render();
}

function togglePause() {
  if (paused) start = performance.now();
  else elapsed += performance.now() - start;
  paused = !paused;
}

function choose(id) {
  stopCamera();
  if (paused) togglePause();
  if (finished) { finished = null; elapsed = 0; start = performance.now(); }
  alerts(id === 'normal' ? [] : [id],'示範',new Date().toTimeString().slice(0,8));
  mode = id;
  $('chooser').close();
  go('home');
}

$('simulate').onclick = () => {
  $('choices').replaceChildren();
  for (const [id, item] of Object.entries(demos)) {
    const b = document.createElement('button');
    const selected = !finished && !capture && !video.srcObject && mode === id;
    b.innerHTML = ico(item.icon) + item.title + (selected ? ico('check') : '');
    b.style.setProperty('--color',item.color);
    b.setAttribute('aria-pressed',selected);
    b.onclick = () => choose(id);
    $('choices').append(b);
  }
  $('choiceNote').textContent = capture || video.srcObject || pendingCamera ? '選擇示範後會關閉目前影像。' : '選擇要看的提醒。請在停車時操作。';
  $('chooser').showModal();
};
$('dial').onclick = () => $('shortcuts').showModal();
$('sound').onclick = $('audioSwitch').onclick = () => { sound = !sound; render(); };
$('box').onclick = $('frameSwitch').onclick = () => { boxes = !boxes; render(); };
$('dim').onclick = () => { dim = !dim; render(); };
$('test').onclick = () => beep(2,true);
$('testRed').onclick = () => beep(3,true);
$('recheck').onclick = refreshSpeakers;
$('pause').onclick = () => {
  togglePause();
  if (capture) {
    if (paused) {
      resetDrive();
      capture.request.abort();
      result = null;
      active = [];
    } else startReading();
  } else stopCamera();
  render();
};
document.querySelectorAll('.camera').forEach(b => b.onclick = openInputs);
document.querySelectorAll('.flip').forEach(b => b.onclick = () => {
  capture.selected = views.find(k => k !== capture.selected);
  render();
});
document.querySelectorAll('[data-page]').forEach(b => b.onclick = () => go(b.dataset.page));
document.querySelectorAll('[data-action]').forEach(b => b.onclick = () => {
  $('shortcuts').close();
  if (b.dataset.action === 'camera') openInputs();
  else $(b.dataset.action).click();
});
function leave() {
  stopCamera();
  render();
}
window.addEventListener('pagehide', leave);
document.addEventListener('visibilitychange', () => { if (document.hidden) leave(); });
document.addEventListener('click', () => {
  if (sound && !audio && window.AudioContext) {
    audio = new AudioContext();
    audio.resume().catch(() => {});
  }
});
if (location.hash === '#check') go('check');
else render();
setInterval(tick,500);
