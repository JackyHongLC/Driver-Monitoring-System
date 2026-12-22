// Local video sources. One request in flight, with a shared clock for both views.
const views = ['front', 'side'];
const labels = {front:'正面', side:'側面'};
const release = stream => stream?.getTracks().forEach(track => track.stop());

async function listDevices(ask) {
  try {
    if (ask) release(await navigator.mediaDevices.getUserMedia({video:true}));
    const devices = (await navigator.mediaDevices.enumerateDevices())
      .filter(d => d.kind === 'videoinput' && d.deviceId);
    for (const view of views) {
      const select = $(view);
      const previous = select.value;
      select.replaceChildren(new Option('不使用',''));
      if (!devices.length) select.add(new Option('預設鏡頭','auto'));
      devices.forEach((d,i) => select.add(new Option(d.label || '鏡頭 ' + (i+1), d.deviceId)));
      if (devices.some(d => d.deviceId === previous)) select.value = previous;
      else if (view === 'front') select.selectedIndex = 1;
    }
    if (ask) $('problem').textContent = '';
  } catch {
    $('problem').textContent = '無法取得鏡頭清單，請確認權限或改用影片回放。';
  }
}

function selectSource(files) {
  $('recordings').hidden = !files;
  $('devices').hidden = files;
  $('files').setAttribute('aria-pressed',files);
  $('cameras').setAttribute('aria-pressed',!files);
  $('begin').textContent = files ? '開始回放' : '開始辨識';
  $('problem').textContent = '';
}

function mediaReady(v, event, signal) {
  return new Promise((resolve,reject) => {
    const finish = error => {
      clearTimeout(timer);
      signal.removeEventListener('abort',cancel);
      v.onerror = v['on'+event] = null;
      if (error) reject(error);
      else resolve();
    };
    const cancel = () => finish(new Error('影像讀取失敗'));
    const timer = setTimeout(cancel,10000);
    signal.addEventListener('abort',cancel);
    v.onerror = cancel;
    v['on'+event] = () => finish();
  });
}

class Capture {
  constructor(files, selections) {
    this.files = files;
    this.inputs = selections;
    this.selected = selections[0][0];
    this.name = files ? '影片回放' : '即時辨識';
    this.canvases = new WeakMap();
    this.controller = new AbortController();
    this.videos = new Map();
    this.position = 0;
    this.previousFrames = new Map();
    this.faceArea = null;
  }

  async open() {
    const {signal} = this.controller;
    for (const [view, input] of this.inputs) {
      const v = document.createElement('video');
      this.videos.set(view,v);
      v.className = 'capture';
      v.playsInline = v.muted = v.hidden = true;
      v.setAttribute('aria-label',labels[view] + this.name);
      $('scene').append(v);
      if (this.files) {
        const ready = mediaReady(v,'loadeddata',signal);
        v.src = URL.createObjectURL(input);
        await ready;
        if (!Number.isFinite(v.duration) || !v.duration) throw new Error();
      } else {
        // Two uncompressed C270 streams share the Orin's USB 2.0 hub.
        const video = input === 'auto' ? {} : {deviceId:{exact:input}};
        if (this.inputs.length === 2) {
          Object.assign(video,{width:{ideal:640},height:{ideal:480},frameRate:{ideal:20,max:20}});
        }
        const stream = await navigator.mediaDevices.getUserMedia({video,audio:false});
        if (signal.aborted) return release(stream);
        v.autoplay = true;
        v.srcObject = stream;
        const track = stream.getVideoTracks()[0];
        track.onended = () => {
          if (!signal.aborted) notice(labels[view] + '鏡頭已中斷');
        };
        await v.play();
      }
      if (signal.aborted) return;
    }
    this.ready = true;
  }

  show(parent, split=false) {
    for (const [view,v] of this.videos) {
      const target = split ? $(view+'Feed') : parent;
      v.hidden = !this.ready || (!split && view !== this.selected);
      if (v.parentNode !== target) target.append(v);
    }
  }

  close() {
    this.controller.abort();
    this.request?.abort();
    for (const v of this.videos.values()) {
      release(v.srcObject);
      v.srcObject = null;
      if (v.src) URL.revokeObjectURL(v.src);
      v.removeAttribute('src');
      v.load();
      v.remove();
    }
  }

  frameId(v) {
    return v.getVideoPlaybackQuality?.().totalVideoFrames || v.currentTime;
  }

  waitingForFrame() {
    for (const v of this.videos.values()) {
      const last = this.previousFrames.get(v);
      if (last && this.frameId(v) === last.frame && performance.now()-last.at < 100) return true;
    }
    return false;
  }

  image(v, area) {
    const track = v.srcObject?.getVideoTracks()[0];
    if (v.readyState < 2 || track?.muted || track?.readyState === 'ended') return null;
    if (track) {
      const frame = this.frameId(v);
      if (this.previousFrames.get(v)?.frame === frame) return null;
      this.previousFrames.set(v,{frame,at:performance.now()});
    }
    let c = this.canvases.get(v);
    if (!c) {
      c = document.createElement('canvas');
      this.canvases.set(v,c);
    }
    const [x,y,width,height] = area || [0,0,v.videoWidth,v.videoHeight];
    const scale = Math.min(1,640/Math.max(width,height));
    if (c.width !== Math.round(width*scale)) c.width = Math.round(width*scale);
    if (c.height !== Math.round(height*scale)) c.height = Math.round(height*scale);
    c.getContext('2d',{willReadFrequently:true}).drawImage(v,x,y,width,height,0,0,c.width,c.height);
    return c.toDataURL('image/jpeg',.72).split(',')[1];
  }

  snapshot(session, area, origin) {
    const time = performance.now();
    const ms = this.files ? this.position : Math.floor(time-origin);
    const body = {session};
    for (const [view,v] of this.videos) {
      body[view] = {ms,jpeg:this.image(v,view === 'front' ? area : null)};
    }
    return {time,ms,body:JSON.stringify(body),encodeMs:performance.now()-time};
  }

  async run(onResult,onStop) {
    const {signal} = this.request = new AbortController();
    let session = crypto.randomUUID(), selectedArea = this.faceArea;
    const origin = performance.now();
    let next = null, timer, delay = 24;
    try {
      while (!signal.aborted) {
        if (this.files) {
          const seconds = this.position/1000;
          const videos = [...this.videos.values()];
          if (videos.some(v => seconds >= v.duration)) return onStop('影片回放結束');
          await Promise.all(videos.map(v => {
            const ready = mediaReady(v,'seeked',signal);
            v.currentTime = seconds;
            return ready;
          }));
        }
        if (signal.aborted) return;
        if (selectedArea !== this.faceArea) {
          selectedArea = this.faceArea;
          session = crypto.randomUUID();
          next = null;
        }
        if (next && performance.now()-next.time >= 100) next = null;
        if (!this.files && !next && this.waitingForFrame()) {
          await new Promise(resolve => setTimeout(resolve,5));
          continue;
        }
        const frame = next || this.snapshot(session,selectedArea,origin);
        next = null;
        const {time,ms,body} = frame;
        const sent = performance.now();
        const pending = fetch(this.files ? '/video' : '/camera', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body, signal:AbortSignal.any([signal,AbortSignal.timeout(30000)])
        });
        // While the GPU runs, encode at most one future pair. No concurrent
        // requests or out-of-order updates to timers, snapshots or the journal.
        if (!this.files) {
          timer = setTimeout(() => {
            if (signal.aborted || selectedArea !== this.faceArea || this.waitingForFrame()) return;
            try { next = this.snapshot(session,selectedArea,origin); }
            catch { next = null; } // Retry synchronously so capture errors surface.
          },Math.max(12,Math.min(55,delay)));
        }
        const response = await pending;
        if (!response.ok) throw new Error();
        const result = await response.json();
        clearTimeout(timer);
        if (next) {
          const cost = performance.now()-sent;
          delay = .65*delay + .35*(cost - next.encodeMs - 10);
        } else delay = 15;
        if (signal.aborted) return;
        if (selectedArea === this.faceArea) onResult(result,ms);
        this.position += 100;
        const wait = (this.files ? 100 : 15) - (performance.now()-time);
        if (wait > 0) await new Promise(resolve => setTimeout(resolve,wait));
      }
    } catch {
      if (!signal.aborted) onStop('辨識中斷，請檢查影像與本機服務。');
    } finally {
      clearTimeout(timer);
    }
  }
}
