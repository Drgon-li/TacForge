(() => {
  'use strict';
  const EN = document.documentElement.lang.toLowerCase().startsWith('en');
  const T = EN ? {
    pauseLoops: 'Pause clips',
    playLoops: 'Play clips',
    yawPrefix: 'Yaw ',
    miss: 'Miss',
    play: 'Play',
    pause: 'Pause',
    replay: 'Replay',
    fallbackPlay: 'Open "Full video" to watch this recording.',
    fallbackDecode: 'Unable to decode interactive data in this browser; open Full video instead.',
    fig5Title: 'Fig. 5 · Normal Indentation Experiment',
    phases: {
      '靠近前': 'Pre-contact',
      '压入': 'Indentation',
      '建立预载': 'Preload',
      '横向滑动': 'Lateral Slide',
      '转向与扭转': 'Turn & Twist',
      '反向扫回': 'Reverse Sweep',
      '卸载': 'Unload',
      '抬离': 'Lift-off'
    }
  } : {
    pauseLoops: '暂停短片',
    playLoops: '播放短片',
    yawPrefix: '偏航 ',
    miss: '未命中',
    play: '播放',
    pause: '暂停',
    replay: '重播动作',
    fallbackPlay: '请通过“完整视频”播放本段回放。',
    fallbackDecode: '当前浏览器无法读取交互数据，可打开完整视频查看同步回放。',
    fig5Title: 'Fig. 5　法向压入实验',
    phases: null
  };
  const byId=id=>document.getElementById(id);
  const scene=byId('scene'),data=window.singleReplay,slider=byId('timeline'),button=byId('play');
  const clips=[...document.querySelectorAll('.clip video')];
  let looping=false;
  async function setLoops(on){
    looping=on;
    if(on){const result=await Promise.allSettled(clips.map(v=>v.play()));looping=result.some(x=>x.status==='fulfilled');}
    else clips.forEach(v=>v.pause());
    byId('loops').textContent=looping?T.pauseLoops:T.playLoops;
  }
  setLoops(!matchMedia('(prefers-reduced-motion: reduce)').matches);
  byId('loops').onclick=()=>setLoops(!looping);
  const mix=(a,b,f)=>'rgb('+a.map((v,k)=>Math.round(v+(b[k]-v)*Math.min(1,Math.max(0,f)))).join(',')+')';
  let record,frame=data.start,site=data.site,first=true;
  function paint(id){
    const c=byId(id),d=c.getContext('2d'),r=Math.min(devicePixelRatio||1,2),w=c.clientWidth,h=c.clientHeight;
    if(!w||!h)return;
    const W=Math.round(w*r),H=Math.round(h*r);
    if(c.width!==W||c.height!==H){c.width=W;c.height=H;}
    d.setTransform(r,0,0,r,0,0);d.clearRect(0,0,w,h);
    const sw=w/8,sh=h/10,force=id==='forceMap',rec=record;
    for(let j=0;j<80;j++){
      const n=frame*80+j,x=j%8*sw,y=(9-Math.floor(j/8))*sh,q=rec.gap[n];
      const u=rec.force[n*3]*1000,v=rec.force[n*3+1]*1000,fn=rec.force[n*3+2]*1000;
      d.fillStyle=force?mix([42,62,70],[251,145,78],-fn/65):Number.isFinite(q)?mix([24,72,82],[110,245,219],1-q/.0006):'#465961';
      d.fillRect(x+1.2,y+1.2,sw-2.4,sh-2.4);
      if(force&&Math.hypot(u,v)>.05){
        const mag=Math.hypot(u,v),length=sw*.84*Math.min(1,mag/32),ux=u/mag,uy=-v/mag;
        const ax=x+sw/2-ux*length*.4,ay=y+sh/2-uy*length*.4,bx=ax+ux*length,by=ay+uy*length,wing=Math.min(2,length*.25);
        d.beginPath();d.moveTo(ax,ay);d.lineTo(bx,by);d.strokeStyle='#fff';d.lineWidth=1.5;d.stroke();
        d.beginPath();d.moveTo(bx,by);d.lineTo(bx-ux*wing*2-uy*wing,by-uy*wing*2+ux*wing);d.lineTo(bx-ux*wing*2+uy*wing,by-uy*wing*2-ux*wing);d.fillStyle='#fff';d.fill();
      }
      if(j===site){d.strokeStyle='#fff';d.lineWidth=2;d.strokeRect(x+1.8,y+1.8,sw-3.6,sh-3.6);}
    }
  }
  function show(i){
    if(!record)return;
    frame=Math.max(0,Math.min(data.t.length-1,i));
    slider.value=frame;byId('clock').textContent=data.t[frame].toFixed(3)+' s';
    const rawPhase=data.phase[frame];
    byId('phase').textContent=T.phases?(T.phases[rawPhase]||rawPhase):rawPhase;
    byId('angle').textContent=T.yawPrefix+(data.yaw[frame]>0?'+':'')+data.yaw[frame].toFixed(1)+'°';
    const n=frame*80+site,rec=record,q=rec.gap[n];
    byId('dist').textContent=Number.isFinite(q)?(q*1000).toFixed(3):T.miss;
    ['fu','fv','fn'].forEach((id,j)=>{const x=rec.force[n*3+j]*1000;byId(id).textContent=(x>0?'+':'')+x.toFixed(1);});
    paint('gap');paint('forceMap');markSurface();
  }
  function seek(i){scene.pause();first=false;show(i);scene.currentTime=(frame+.05)/data.fps;button.textContent=T.play;}
  const indexAt=s=>Math.min(data.t.length-1,Math.floor(s*data.fps+1e-5));
  let callbackId;
  function next(){
    if(!scene.requestVideoFrameCallback)return;
    callbackId=scene.requestVideoFrameCallback((_,info)=>{if(!scene.paused){show(indexAt(info.mediaTime));next();}});
  }
  scene.addEventListener('play',()=>{button.textContent=T.pause;next();});
  scene.addEventListener('pause',()=>{if(callbackId!==undefined)scene.cancelVideoFrameCallback?.(callbackId);button.textContent=T.play;});
  scene.addEventListener('ended',()=>{show(data.t.length-1);button.textContent=T.replay;});
  scene.addEventListener('timeupdate',()=>{if(!scene.requestVideoFrameCallback&&!scene.paused)show(indexAt(scene.currentTime));});
  button.onclick=async()=>{if(!record)return;if(!scene.paused){scene.pause();return;}if(first||scene.ended){seek(0);}first=false;try{await scene.play();}catch{byId('status').textContent=T.fallbackPlay;}};
  slider.oninput=()=>seek(+slider.value);
  for(const b of document.querySelectorAll('[data-sec]'))b.onclick=()=>seek(data.t.findIndex(v=>v>=Number(b.dataset.sec)-1e-8));
  byId('site').oninput=e=>{if(e.target.value!==''&&e.target.validity.valid){site=+e.target.value;show(frame);}};
  for(const id of ['gap','forceMap']){
    const c=byId(id);
    c.onclick=e=>{const b=c.getBoundingClientRect();const col=Math.min(7,Math.max(0,Math.floor((e.clientX-b.left)/b.width*8)));const row=Math.min(9,Math.max(0,Math.floor((e.clientY-b.top)/b.height*10)));site=(9-row)*8+col;byId('site').value=site;show(frame);};
    new ResizeObserver(()=>show(frame)).observe(c);
  }
  const overlay=byId('surface-pick');
  function markSurface(){
    const w=overlay.clientWidth,h=overlay.clientHeight;if(!w||!h)return;
    const r=Math.min(devicePixelRatio||1,2),W=Math.round(w*r),H=Math.round(h*r);
    if(overlay.width!==W||overlay.height!==H){overlay.width=W;overlay.height=H;}
    const c=overlay.getContext('2d');c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,w,h);
    const [x,y]=data.xy[site].map((v,j)=>v*(j?h:w));c.beginPath();c.arc(x,y,5,0,Math.PI*2);
    c.strokeStyle='#183c42';c.lineWidth=3.5;c.stroke();c.strokeStyle='#a1f3de';c.lineWidth=1.6;c.stroke();
  }
  overlay.onclick=e=>{
    const b=overlay.getBoundingClientRect(),u=e.clientX-b.left,v=e.clientY-b.top;
    const d=data.xy.map(([x,y])=>Math.hypot(x*b.width-u,y*b.height-v));
    const near=Math.min(...d);if(near>Math.max(10,b.width*.038))return;
    site=d.indexOf(near);byId('site').value=site;show(frame);
  };
  new ResizeObserver(()=>show(frame)).observe(overlay);
  async function unpack(s){const bytes=Uint8Array.from(atob(s),x=>x.charCodeAt(0));return new Float64Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());}
  async function initialize(){
    const [gap,force]=await Promise.all([unpack(data.gap),unpack(data.force)]);
    if(scene.readyState<1)await new Promise((ok,fail)=>{scene.addEventListener('loadedmetadata',ok,{once:true});scene.addEventListener('error',fail,{once:true});});
    record={gap,force};byId('site').value=site;slider.max=data.t.length-1;
    show(frame);scene.currentTime=(frame+.05)/data.fps;
  }
  initialize().catch(()=>{byId('status').textContent=T.fallbackDecode;});
})();

(() => {
  const EN = document.documentElement.lang.toLowerCase().startsWith('en');
  const dialog = document.getElementById('media-dialog');
  const film = dialog.querySelector('video');
  const figure = dialog.querySelector('figure');
  let segment = null;
  film.addEventListener('loadedmetadata', () => {
    if (segment) film.currentTime = segment.start;
  });
  film.addEventListener('timeupdate', () => {
    if (segment && !film.paused && film.currentTime >= segment.end) film.pause();
  });
  film.addEventListener('play', () => {
    if (segment && film.readyState && (film.currentTime < segment.start || film.currentTime >= segment.end)) {
      film.currentTime = segment.start;
    }
  });
  for (const link of document.querySelectorAll('[data-view]')) {
    link.addEventListener('click', event => {
      event.preventDefault();
      const isFilm = link.dataset.view === 'video';
      document.getElementById('dialog-title').textContent = isFilm
        ? (link.dataset.title || link.querySelector('video').getAttribute('aria-label'))
        : (EN ? 'Fig. 5 · Normal Indentation Experiment' : 'Fig. 5　法向压入实验');
      film.hidden = !isFilm;
      figure.hidden = isFilm;
      segment = null;
      if (isFilm) {
        const source = new URL(link.href);
        if (link.hasAttribute('data-chapter')) {
          const [start, end] = source.hash.slice(3).split(',').map(Number);
          segment = {start, end};
          source.hash = '';
        }
        film.src = source.href;
      }
      else figure.querySelector('img').src = link.href;
      dialog.showModal();
      if (isFilm) film.play().catch(() => {});
    });
  }
  document.getElementById('close-dialog').onclick = () => dialog.close();
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    segment = null;
    film.pause(); film.removeAttribute('src'); film.load();
  });
})();
