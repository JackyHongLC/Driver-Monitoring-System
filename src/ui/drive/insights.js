// UI values come from the latest completed inference, never the preview frame rate.
const severityNames = ['','注意','警告','強化警示'];
const eventNames = {eyes:'閉眼',yawn:'哈欠',side:'分心',lost:'正面遺失',sideLost:'側面遺失'};
const frameTimes = [];
let redAt = null, lastDrive = null;

const metricRows = Array.from(document.querySelectorAll('[data-metric]'));
function updateMetrics(data) {
  const metrics=data?.metrics, activeAlerts=data?.active_warnings||{};
  for (const row of metricRows) {
    const view=row.dataset.metric, front=view==='front', m=metrics?.[view];
    row.hidden=!m;
    if (!m) continue;
    const warning=(front ? [activeAlerts.lost,activeAlerts.eyes,activeAlerts.yawn] :
      [activeAlerts.sideLost,activeAlerts.side]).find(a=>a?.recovery_ms!=null);
    const ratio=m.ratio==null ? '—' : (m.ratio*100).toFixed(1)+'%';
    const limit=Math.round(m.threshold*100)+'%';
    const label=(front?'閉眼率 PERCLOS':'分心占比')+' · '+metrics.window_ms/1000+' 秒';
    const progress=m.ready ? '有效 '+(m.valid_ms/1000).toFixed(1)+' 秒' :
      m.valid_ms<metrics.minimum_ms ? '累積 '+(m.valid_ms/1000).toFixed(1)+' / '+metrics.minimum_ms/1000+' 秒' :
        '有效觀測不足 60%';
    const status=m.missing_count ? '未判讀 '+m.missing_count+' 幀 · '+(m.missing_ms/1000).toFixed(1)+' 秒' :
      warning ? '恢復確認 '+(warning.recovery_ms/1000).toFixed(1)+' / '+metrics.recovery_ms/1000+' 秒' : progress;
    row.dataset.warn=m.missing_count>0 || (m.ready && m.ratio>=m.threshold);
    row.children[0].textContent=label;
    row.children[1].textContent=ratio+' / '+limit;
    row.children[2].textContent=status;
  }
}

function resetDrive() {
  updateMetrics(null);
  frameTimes.length=0;
  redAt=null;
  lastDrive=null;
  document.querySelectorAll('.tracking').forEach(node=>node.remove());
  $('fps').hidden=$('severity').hidden=true;
  delete document.body.dataset.level;
}
function updateDrive(data) {
  if (lastDrive!==data.drive) resetDrive();
  lastDrive=data.drive;
  updateMetrics(data);
  const t=performance.now();
  const checks=Object.values(data.checks||{});
  frameTimes.push({t,valid:checks.length>0 && checks.every(c=>c.valid)});
  while (frameTimes.length>2 && frameTimes[0].t<t-2000) frameTimes.shift();
  const elapsed=t-frameTimes[0].t;
  const valid=frameTimes.slice(1).filter(f=>f.valid).length;
  $('fps').hidden=false;
  const runtime=data.runtime==='TensorRT FP16'?'TRT · ':data.runtime==='PyTorch'?'PT · ':'';
  $('fps').title=(data.runtime||'')+' · 所選鏡頭皆有效的每秒完成組數';
  $('fps').textContent=runtime+(elapsed<=0?'—':(valid*1000/elapsed).toFixed(1))+' FPS';
  const levels=data.levels||{};
  const level=Math.max(0,...Object.values(levels));
  document.body.dataset.level=level;
  $('severity').hidden=!level && !data.storage_error;
  $('severity').textContent=data.storage_error?'儲存失敗':level?
    'L'+level+' '+severityNames[level]+' · '+Object.keys(levels).filter(k=>levels[k]===level).map(k=>{
      const a=data.active_warnings?.[k];
      if (a?.recovery_ms!=null) return eventNames[k]+'恢復確認';
      if (a?.held) return eventNames[k]+'待確認';
      return a?.id==='perclos' || a?.id==='frequent' ? a.reason : eventNames[k];
    }).join(' / '):'';
  if (level===3) {
    if ((redAt===null || t-redAt>=1800)) {
      if (sound && data.alerts.every(id=>active.some(e=>e.id===id))) beep(3);
      redAt=t;
    }
  } else redAt=null;
  drawDrive();
}

function drawDrive() {
  const stale=new Set(document.querySelectorAll('.tracking'));
  if (!capture || paused || !result?.boxes || !boxes) {
    stale.forEach(n=>n.remove());
    return;
  }
  for (const [view,v] of capture.videos) {
    if (v.hidden || !v.videoWidth || !v.clientWidth) continue;
    const w=v.videoWidth,h=v.videoHeight;
    const [x,y,rw,rh]=view==='front' && capture.faceArea || [0,0,w,h];
    const scale=Math.min(v.clientWidth/w,v.clientHeight/h);
    let canvas=v.parentNode.querySelector('canvas.tracking');
    if (!canvas) {
      canvas=document.createElement('canvas');
      canvas.className='tracking';
      v.parentNode.append(canvas);
    }
    stale.delete(canvas);
    if (canvas.width!==v.clientWidth) canvas.width=v.clientWidth;
    if (canvas.height!==v.clientHeight) canvas.height=v.clientHeight;
    const ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.lineWidth=2; ctx.font='bold 15px sans-serif';
    for (const {label,rect:[l,t,r,b]} of result.boxes[view]||[]) {
      const left=(canvas.width-w*scale)/2+(x+l*rw)*scale;
      const top=(canvas.height-h*scale)/2+(y+t*rh)*scale;
      const caption=({open_eye:'睜眼',closed_eye:'閉眼',yawning:'哈欠'})[label]||
        (label==='駕駛'?result.behavior:label);
      ctx.fillStyle=ctx.strokeStyle=['closed_eye','yawning','手機'].includes(label)?'#ffbb64':'#57f5d1';
      ctx.strokeRect(left,top,(r-l)*rw*scale,(b-t)*rh*scale);
      const width=ctx.measureText(caption).width+10;
      const tx=Math.min(left,canvas.width-width),ty=Math.max(0,top-21);
      ctx.fillRect(tx,ty,width,20);
      ctx.fillStyle='#06111e'; ctx.fillText(caption,tx+5,ty+15);
    }
  }
  stale.forEach(n=>n.remove());
}
window.addEventListener('resize',()=>drawDrive());

const seconds=ms=>(ms/1000).toFixed(2)+' 秒';
const stamp=ms=>String(Math.floor(ms/3600000)).padStart(2,'0')+new Date(ms).toISOString().slice(13,23);
const escapeText=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
async function getRows(url) {
  const res=await fetch(url);
  if (!res.ok) throw Error();
  return res.json();
}
async function loadTrips(keep=false) {
  const select=$('trip'), old=select.value;
  try {
    const trips=await getRows('/drives');
    select.replaceChildren(...trips.map(t=>new Option(
      t.started.replace('T',' ').slice(0,19)+' · '+(t.source==='video'?'影片回放':'即時辨識'),t.id)));
    if (keep && trips.some(t=>t.id===old)) select.value=old;
    select.onchange=()=>showReport(trips.find(t=>t.id===select.value))
      .catch(()=>{ $('analysis').textContent='讀取本段事件失敗，請按更新。'; });
    $('reloadTrips').onclick=()=>loadTrips(true);
    await select.onchange();
  } catch { $('analysis').textContent='無法讀取本機報告，請檢查服務。'; }
}
async function showReport(trip) {
  $('csv').disabled=$('printTrip').disabled=true;
  if (!trip) { $('analysis').textContent='尚無監測紀錄。開始辨識後，報告會自動建立。'; return; }
  const rows=await getRows('/events/'+trip.id);
  if ($('trip').value!==trip.id) return;
  $('csv').disabled=$('printTrip').disabled=false;
  const total=rows.reduce((max,e)=>Math.max(max,e.last),Math.max(1,trip.duration));
  const pct=ms=>100*ms/total;
  const bars=Object.entries(eventNames).map(([kind,name])=>{
    const items=rows.filter(e=>e.kind===kind);
    if (!items.length && ['lost','sideLost'].includes(kind)) return '';
    const duration=items.reduce((s,e)=>s+e.last-e.start,0);
    return '<div class="metric">'+name+' · '+items.length+' 次 <strong>'+seconds(duration)+'</strong>'+
      '<div class="track">'+items.map(e=>'<span data-grade="'+e.level+'" style="--start:'+pct(e.start)+'%;width:'+pct(e.last-e.start)+'%"></span>').join('')+'</div></div>';
  }).join('');
  const grades=severityNames.slice(1).map((n,i)=>{
    const count=rows.filter(e=>e.level===i+1).length;
    return '<div data-grade="'+(i+1)+'">L'+(i+1)+' '+n+' · '+count+' 次<div class="bar"><span style="width:'+100*count/Math.max(1,rows.length)+'%"></span></div></div>';
  }).join('');
  const headers=['起點','終點','事件','持續時間','最高等級','首次警告','升級時間'];
  const values=rows.map(e=>[stamp(e.start),stamp(e.last),escapeText(e.reason),seconds(e.last-e.start),'L'+e.level,
    e.warned==null?'—':stamp(e.warned),e.escalated==null?'—':stamp(e.escalated)]);
  const warningCount=rows.filter(e=>e.level>=2).length;
  const top=rows.slice().sort((a,b)=>b.level-a.level||(b.last-b.start)-(a.last-a.start))[0];
  $('analysis').innerHTML='<h2>駕駛行為分析 · '+escapeText($('trip').selectedOptions[0].text)+'</h2>'+
    '<div class="facts"><div>監測時長<b>'+seconds(trip.duration)+'</b></div><div>有效影格組<b>'+
    (100*trip.valid/trip.frames).toFixed(1)+'%</b></div><div>聲光警示門檻達標<b>'+warningCount+' 次</b></div></div>'+
    '<p>已選鏡頭均有有效影像 '+trip.valid+' / '+trip.frames+' 組，不代表辨識正確率。'+
    (top?'最高等級事件為 L'+top.level+' '+escapeText(top.reason)+'，持續 '+seconds(top.last-top.start)+'。':'未記錄異常。')+'</p>'+
    '<div class="charts"><div><h3>事件時間軸與累積時長</h3>'+bars+'<small>0 秒 → '+seconds(trip.duration)+'</small></div>'+
    '<div><h3>最高警示等級分布</h3>'+grades+'</div></div><h3>事件明細</h3>'+
    '<p>日期依主機時鐘，請先核對系統時間。表中時間從本段開始算起，終點為最後觀測到異常的時間。暫停後重啟或改選範圍會另起一段。</p>'+
    '<div class="scrollTable"><table><thead><tr>'+headers.concat('照片').map(s=>'<th>'+s+'</th>').join('')+
    '</tr></thead><tbody>'+values.map((row,i)=>'<tr>'+row.map(s=>'<td>'+s+'</td>').join('')+
    '<td>'+(rows[i].saved?'<button data-photo="'+rows[i].id+'">檢視</button>':'—')+'</td></tr>').join('')+'</tbody></table></div>';
  $('analysis').querySelectorAll('[data-photo]').forEach(b=>b.onclick=()=>{
    $('snapshot').src='/photo/'+b.dataset.photo; $('photoView').showModal();
  });
  $('csv').onclick=()=>{
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob(['\uFEFF'+[headers,...values].map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
    link.download='drive-'+trip.id+'.csv'; link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),2000);
  };
  $('printTrip').onclick=()=>window.print();
}
