// A single isolated request exercises the same two predictors without starting a drive.
let trialResult = null, trialBusy = false, trialError = false;

async function runCheck() {
  if (capture || trialBusy) return;
  trialResult = null;
  trialBusy = true;
  trialError = false;
  updateCheck();
  try {
    const body = {session:crypto.randomUUID()};
    for (const view of views) {
      const img = document.querySelector('#'+view+'Feed img');
      await img.decode();
      const canvas = document.createElement('canvas');
      canvas.width = 960;
      canvas.height = Math.round(960 * img.naturalHeight / img.naturalWidth);
      canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height);
      body[view] = {ms:0,jpeg:canvas.toDataURL('image/jpeg',.85).split(',')[1]};
    }
    const response = await fetch('/frame', {
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body),signal:AbortSignal.timeout(30000)
    });
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (!data.checks?.front || !data.checks?.side) throw new Error();
    trialResult = data;
  } catch {
    trialError = true;
  } finally {
    trialBusy = false;
    updateCheck();
  }
}

function meter(name, value, limit) {
  const bar = $(name+'Bar');
  bar.max = limit || 1;
  bar.value = value ?? 0;
  $(name+'Time').textContent = value == null ? '—' :
    (value/1000).toFixed(1)+' / '+limit/1000+' 秒';
}

function updateCheck() {
  const data = capture ? result : trialResult;
  const front = capture?.videos.get('front');
  $('aim').hidden = !front || !capture.ready;
  $('faceGuide').hidden = $('resetAim').hidden = !capture?.faceArea;
  const sideCheck = data?.checks?.side;
  $('sideGuide').hidden = !capture?.videos.has('side');
  $('sideGuide').dataset.unconfirmed = sideCheck?.phone_seen === false;
  $('sideGuide').textContent = sideCheck?.phone_seen === false ?
    '未確認手機，已中斷計時。請讓雙手和上半身入鏡。' :
    sideCheck?.phone_check === false ? '未啟用手機核對，請讓雙手和上半身入鏡。' :
    '請讓雙手和上半身入鏡，避免鏡頭離人太近。';
  const local = ['localhost','127.0.0.1'].includes(location.hostname) && location.protocol === 'http:';
  const waiting = capture ? (paused ? '已暫停' : '讀取中') :
    trialBusy ? '檢查中' : trialError ? '檢查失敗' : '待檢查';
  $('trial').hidden = !!capture || !local;
  $('check').querySelector('.camera').disabled = trialBusy && !capture;
  $('trial').disabled = trialBusy;
  $('trial').querySelector('span').textContent = trialBusy ? '檢查中…' : data || trialError ? '重新測試' : '測試兩路';
  let received = 0;
  for (const view of views) {
    const channel = data?.checks?.[view];
    const enabled = !capture || capture.inputs.some(([key]) => view === key);
    const feed = $(view+'Feed');
    const status = $(view+'Status');
    feed.querySelector('img').hidden = !!capture;
    feed.querySelector('span').hidden = !capture || (enabled && capture.ready);
    feed.querySelector('span').textContent = enabled ? '等待'+labels[view]+'影像' : '未選擇'+labels[view]+'影像';
    feed.querySelector('small').textContent = !capture ? '測試圖片' : !enabled ? '未啟用' : capture.name;
    if (channel?.valid) received++;
    status.textContent = !enabled ? '未啟用' : !channel ? waiting :
      channel.valid ? '已回應 · '+channel.ms+' 毫秒' : '無有效畫面';
    status.dataset.state = channel?.valid ? 'ok' : channel && !channel.valid ? 'missing' : '';
  }
  const display = text => !text || text === '未啟用' ? '—' : text;
  $('eyeResult').textContent = display(data?.eye);
  $('mouthResult').textContent = display(data?.mouth);
  $('actionResult').textContent = display(data?.behavior);
  const progress = data?.progress;
  const side = progress?.distraction_ms;
  const warning = data?.alerts.some(id => id === 'phone' || id === 'distraction');
  $('sideAlert').textContent = !capture || side == null ? '—' : warning ? '已觸發' :
    data.behavior === '正常駕駛' ? '未觸發' : '計時中';
  meter('eye',capture && progress?.eye_ms,progress?.limits.eye_ms);
  meter('side',capture && side,progress?.limits.distraction_ms);
  $('totalTime').textContent = data ? '整體耗時 '+data.latency_ms+' 毫秒' : '';
  $('summary').textContent = data ? ['未收到有效畫面','一路已回應','兩路皆已回應'][received] :
    capture ? waiting : !local ? '請從本機服務開啟' : trialBusy ? '正在檢查兩路辨識' :
    trialError ? '未取得檢查結果' : '先用測試圖片檢查兩路辨識';
  $('explanation').textContent = capture ?
    (paused ? '已暫停辨識，繼續後重新計時。' :
      (data?.alerts.length ? data.alerts.map(id => demos[id].title).join('、')+'。' : '') +
      (progress?.yawns != null ? '近 '+progress.limits.window_ms/1000+' 秒打哈欠 '+progress.yawns+' 次。' : '') +
      '無法判讀表示目前沒有足夠線索。') :
    !local || trialError ? '請確認行車守護已啟動並重新整理頁面。' :
    data ? '測試圖片只檢查單張辨識，不累計時間或觸發警示。' :
    '不需鏡頭。要查看自己的畫面，請從「影像來源」選擇鏡頭或影片。';
}

document.getElementById('trial').onclick = runCheck;

// Map a tap through the black margins of the object-fit:contain preview.
document.getElementById('frontFeed').onclick = event => {
  const v = capture?.videos.get('front');
  if (!v?.videoWidth || !capture.ready) return;
  const rect = v.getBoundingClientRect();
  const w = v.videoWidth, h = v.videoHeight;
  const scale = Math.min(rect.width/w,rect.height/h);
  const x = (event.clientX-rect.left-rect.width/2)/scale+w/2;
  const y = (event.clientY-rect.top-rect.height/2)/scale+h/2;
  if (x < 0 || x >= w || y < 0 || y >= h) return;
  const size = Math.floor(Math.min(w,h)/2);
  const startAt = (center,max) => Math.max(0,Math.min(max-size,Math.round(center-size/2)));
  capture.faceArea = [startAt(x,w),startAt(y,h),size,size];
  const canvas = $('faceGuide');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.strokeStyle = '#57f5d1';
  ctx.lineWidth = Math.max(2,h/180);
  ctx.strokeRect(...capture.faceArea);
  resetReading();
};

function resetReading() {
  result = null;
  active = [];
  render();
}

document.getElementById('resetAim').onclick = () => {
  if (!capture) return;
  capture.faceArea = null;
  resetReading();
};
