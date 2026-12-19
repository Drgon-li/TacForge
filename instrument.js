/* Each recording contains the original timestamps, Float64 samples and validity mask. */
(() => {
  'use strict';
  const EN = document.documentElement.lang.toLowerCase().startsWith('en');
  const L = EN ? {
    play: 'Play',
    pause: 'Pause',
    invalid: 'N/A',
    loading: 'Loading recording...',
    estimated: 'One-way readout · Estimated force',
    native: 'Solver contact force',
    decodeErr: 'Unable to decode array in this browser; please watch the video clips above.',
    topView: 'Top view',
    isoView: 'Perspective view',
    miss: 'Miss',
    rangeStages: ['Init', 'Approach', 'Hold', 'Sweep', 'Hold', 'Retract', 'End'],
    rangeDecodeErr: 'Unable to decode proximity array in this browser.'
  } : {
    play: '播放',
    pause: '暂停',
    invalid: '无效',
    loading: '正在读取回放…',
    estimated: '单向观测 · 估计力',
    native: '求解器接触力',
    decodeErr: '无法解码阵列，请用支持 gzip 解码的现代浏览器打开，或查看上方动作视频。',
    topView: '切换俯视',
    isoView: '切换斜视',
    miss: '未命中',
    rangeStages: ['初始', '接近', '保持', '横扫', '保持', '撤离', '末段'],
    rangeDecodeErr: '距离数组未能解码，可查看下方完整场景视频。'
  };
  const $ = id => document.getElementById(id);
  const colors = ['#53dddc','#c7a6ff','#ffae70'];
  const names = ['Fᵤ','Fᵥ','Fₙ'];
  window.tacSignals = {};
  const records = new Map();
  async function unpack(encoded, Type) {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Type(await new Response(stream).arrayBuffer());
  }
  async function load(key) {
    if (!records.has(key)) records.set(key, (async () => {
      await new Promise((ok, fail) => {
        const s = document.createElement('script');
        s.src = 'signals/' + key + '.js';
        s.onload = ok; s.onerror = fail; document.head.append(s);
      });
      const rec = window.tacSignals[key];
      if (rec.pads) {
        for (const p of rec.pads) [p.force,p.valid] = await Promise.all([unpack(p.force,Float64Array),unpack(p.valid,Uint8Array)]);
      } else {
        [rec.distance,rec.hit,rec.center] = await Promise.all([unpack(rec.distance,Float64Array),unpack(rec.hit,Uint8Array),unpack(rec.center,Float64Array)]);
        rec.nearest = rec.t.map((_,f) => {
          let m=Infinity;
          for(let j=0;j<80;j++) if(rec.hit[f*80+j]) m=Math.min(m,1000*rec.distance[f*80+j]);
          return Number.isFinite(m)?m:NaN;
        });
      }
      return rec;
    })());
    return records.get(key);
  }
  function surface(id) {
    const canvas=$(id);
    const w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(devicePixelRatio||1,2);
    if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)) {
      canvas.width=Math.round(w*r);canvas.height=Math.round(h*r);
    }
    const ctx=canvas.getContext('2d');
    ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
    return {ctx,w,h};
  }
  function line(c,x,y,u,v,color,width=1) {
    c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.strokeStyle=color;c.lineWidth=width;c.stroke();
  }
  function circle(c,x,y,r,color) {c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=color;c.fill();}
  function label(c,text,x,y,color='#a3babd') {c.fillStyle=color;c.font='11px ui-monospace, monospace';c.fillText(text,x,y);}
  function arrow(c,a,b,color,width) {
    const dx=b[0]-a[0],dy=b[1]-a[1],l=Math.hypot(dx,dy);
    if(l<1){circle(c,...b,1.3,color);return;}
    line(c,...a,...b,color,width);
    const nx=dx/l,ny=dy/l,head=Math.min(6,l*.52);
    c.beginPath();c.moveTo(...b);
    c.lineTo(b[0]-head*nx-head*.42*ny,b[1]-head*ny+head*.42*nx);
    c.lineTo(b[0]-head*nx+head*.42*ny,b[1]-head*ny-head*.42*nx);
    c.closePath();c.fillStyle=color;c.fill();
  }
  function stage(id,range,top) {
    const {ctx:c,w,h}=surface(id);
    const scale=range?Math.min(w/36,h/47):Math.min(w/32,h/(top?28:24.5));
    const xx=w*.5,yy=range?h*.78:h*.49;
    const elevation=range?.55:.71, co=Math.cos(elevation),si=Math.sin(elevation);
    const project=(u,v,n=0)=>top?[xx+u*scale,h*.52-v*scale]:
      [xx+scale*(.86*u+.51*v),yy+scale*(si*(.51*u-.86*v)-co*n)];
    const poly=(verts,fill,edge)=>{
      c.beginPath();verts.map(pt=>project(...pt)).forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
      c.closePath();c.fillStyle=fill;c.fill();c.strokeStyle=edge;c.stroke();
    };
    const outline=[[-10.5,-13],[10.5,-13],[10.5,13],[-10.5,13]];
    if(!top) poly(outline.map(([x,y])=>[x,y,-.9]),'#182f39','#41606b');
    poly(outline,'#193946','#54717a');
    for(let i=0;i<8;i++){const u=-8.75+i*2.5;line(c,...project(u,-11.25),...project(u,11.25),'#30525b');}
    for(let i=0;i<10;i++){const v=-11.25+i*2.5;line(c,...project(-8.75,v),...project(8.75,v),'#30525b');}
    const origin=project(-10.5,-13);
    for(const [vec,name,col] of [[[3,0,0],'u',colors[0]],[[0,3,0],'v',colors[1]],[[0,0,3],'n',colors[2]]]) {
      if(top&&name==='n')continue;
      const end=project(-10.5+vec[0],-13+vec[1],vec[2]);arrow(c,origin,end,col,1.4);label(c,name,end[0]+3,end[1]-3,col);
    }
    return {c,project,scale};
  }
  function chart(id,t,series,palette,at,lo,hi) {
    const {ctx:c,w,h}=surface(id),x0=43,w0=Math.max(1,w-x0-9),top=10,bottom=h-20;
    const x=i=>x0+(t[i]-t[0])/(t.at(-1)-t[0])*w0,y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
    for(const v of new Set([hi,lo,0])){line(c,x0,y(v),w-6,y(v),'#345059');label(c,String(+v.toPrecision(3)),2,y(v)+3);}
    for(const [j,arr] of series.entries()){
      c.beginPath();let last=false;
      for(let i=0;i<arr.length;i++){
        if(!Number.isFinite(arr[i])){last=false;continue;}
        if(last)c.lineTo(x(i),y(arr[i]));else c.moveTo(x(i),y(arr[i]));last=true;
      }
      c.strokeStyle=palette[j];c.lineWidth=1.6;c.stroke();
    }
    line(c,x(at),top,x(at),bottom,'#e8efeb');
    series.forEach((s,j)=>{if(Number.isFinite(s[at]))circle(c,x(at),y(s[at]),2.7,palette[j]);});
    label(c,t[0].toFixed(2)+' s',x0,h-4);label(c,t.at(-1).toFixed(2)+' s',Math.max(x0,w-55),h-4);
  }
  function controller(prefix,draw) {
    const s={rec:null,idx:0,site:prefix==='force'?35:33,points:[],playing:false};
    const slider=$(prefix+'-time'),play=$(prefix+'-play'),site=$(prefix+'-site');
    function set(i){
      if(!s.rec)return;
      s.idx=Math.max(0,Math.min(s.rec.t.length-1,Math.round(i)));slider.value=s.idx;
      $(prefix+'-clock').textContent=s.rec.t[s.idx].toFixed(3)+' s';draw(s);
    }
    function stop(){s.playing=false;cancelAnimationFrame(s.raf);play.textContent=L.play;}
    function init(rec,idx,selected){stop();s.rec=rec;slider.max=rec.t.length-1;s.site=selected;site.value=selected;set(idx);}
    play.onclick=()=>{
      if(!s.rec)return;if(s.playing){stop();return;}
      if(s.idx===s.rec.t.length-1)set(0);
      const time=s.rec.t[s.idx],origin=performance.now();
      s.playing=true;play.textContent=L.pause;
      const tick=now=>{
        if(!s.playing)return;
        const target=time+(now-origin)/1000;let next=s.idx;
        while(next+1<s.rec.t.length&&s.rec.t[next+1]<=target)next++;
        if(next!==s.idx)set(next);
        if(next===s.rec.t.length-1)stop();else s.raf=requestAnimationFrame(tick);
      };s.raf=requestAnimationFrame(tick);
    };
    slider.oninput=()=>{stop();set(+slider.value);};
    site.oninput=()=>{if(site.value!==''&&site.validity.valid){s.site=+site.value;set(s.idx);}};
    const plot=$(prefix==='force'?'field':'rays');
    plot.onclick=e=>{
      const r=plot.getBoundingClientRect();const distances=s.points.map(([x,y])=>Math.hypot(x-e.clientX+r.left,y-e.clientY+r.top));
      const d=Math.min(...distances);if(d<20){s.site=distances.indexOf(d);site.value=s.site;set(s.idx);}
    };
    new ResizeObserver(()=>set(s.idx)).observe(plot);
    return {s,set,stop,init};
  }
  let topView=false,generation=0,historyKey='',history,span;
  $('numbers').innerHTML=names.map((n,j)=>'<div style="--axis:'+colors[j]+'"><span>'+n+'</span><strong id="f'+j+'">—</strong><small>mN</small></div>').join('');
  const force=controller('force',s=>{
    const p=s.rec.pads[+$('pad-select').value],i=s.idx,site=s.site;
    const {c,project}=stage('field',false,topView);
    const mult=$('force-action').value==='grasp'?18:245;
    s.points=s.rec.uv.map(([u,v])=>project(u,v));
    s.rec.uv.forEach(([u,v],j)=>{
      const off=(i*80+j)*3,a=s.points[j],selected=j===site;
      circle(c,...a,selected?5:2.1,selected?'#fff':'#86a0a9');
      if(!p.valid.subarray(off,off+3).every(Boolean)){label(c,'×',a[0]-3,a[1]+3);return;}
      const [x,y,z]=p.force.subarray(off,off+3);
      if(Math.hypot(x,y,z)>1e-12)arrow(c,project(u-x*mult,v-y*mult,-z*mult),a,selected?'#fff2bb':'#ffaf70',selected?3:2);
    });
    const pos=s.points[site];c.beginPath();c.arc(...pos,8,0,Math.PI*2);c.strokeStyle='#fff4bc';c.stroke();label(c,'#'+site,pos[0]+10,pos[1]+10,'#fff4bc');
    for(let k=0;k<3;k++){
      const n=(i*80+site)*3+k,v=p.force[n]*1000;
      $('f'+k).textContent=p.valid[n]?(v>0?'+':'')+v.toFixed(2):L.invalid;
    }
    const key=[generation,$('pad-select').value,site].join('/');
    if(key!==historyKey){
      historyKey=key;history=names.map((_,j)=>s.rec.t.map((_,i)=>{const n=(i*80+site)*3+j;return p.valid[n]?p.force[n]*1000:NaN;}));
      span=Math.max(.01,...history.flat().filter(Number.isFinite).map(Math.abs))*1.07;
    }
    chart('trace',s.rec.t,history,colors,i,-span,span);
  });
  async function selectForce(){
    const gen=++generation,method=$('force-method'),action=$('force-action'),pad=$('pad-select');
    document.dispatchEvent(new CustomEvent('case-from-field',{detail:{method:method.value,action:action.value}}));
    force.stop();force.s.rec=null;
    $('pad-label').hidden=action.value!=='grasp';if(action.value!=='grasp')pad.value='0';
    if (inspector && !inspector.open) return;
    $('force-status').textContent=L.loading;
    try {
      const rec=await load(method.value+'-'+action.value);
      if(gen!==generation)return;
      const p=rec.pads[+pad.value];
      $('force-case').textContent=method.selectedOptions[0].text+' · '+action.selectedOptions[0].text;
      $('force-origin').textContent=method.value==='object'
        ? (EN ? 'Estimated from object loads' : '根据物体载荷估计')
        : ['sdf','elastic'].includes(method.value)?L.estimated:L.native;
      force.init(rec,p.start,p.site);$('force-status').textContent='';
    }catch{if(gen===generation)$('force-status').textContent=L.decodeErr;}
  }
  for(const id of ['force-method','force-action'])$(id).onchange=selectForce;
  $('pad-select').onchange=()=>{if(force.s.rec)force.set(force.s.idx);};
  $('view-angle').onclick=()=>{topView=!topView;$('view-angle').textContent=topView?L.isoView:L.topView;force.set(force.s.idx);};
  if ($('rays')) {
    const range=controller('range',s=>{
      const {c,project,scale}=stage('rays',true,false),a=s.rec,i=s.idx,off=i*80;
      const xyz=a.center.subarray(i*3,i*3+3),[cx,cy]=project(...xyz),r=a.radius*scale;
      s.points=a.uv.map(([u,v],j)=>project(u,v,a.height[j]));
      let hits=0;
      a.uv.forEach(([u,v],j)=>{
        const pt=s.points[j];circle(c,...pt,2.1,'#78929b');
        if(a.hit[off+j]){hits++;const end=project(u,v,a.height[j]+a.distance[off+j]*1000);line(c,...pt,...end,'#53dddc',1.8);circle(c,...end,2.5,'#adfff2');}
      });
      const zero=project(10.5,13,0),cap=project(10.5,13,a.range);
      line(c,...zero,...cap,'#598089');
      for(const mm of [0,10,20]){const [x,y]=project(10.5,13,mm);line(c,x,y,x+5,y,'#72939a');label(c,mm+' mm',x+8,y+3);}
      const gradient=c.createRadialGradient(cx-r*.34,cy-r*.4,0,cx,cy,r);
      gradient.addColorStop(0,'rgba(255,215,164,.94)');gradient.addColorStop(.63,'rgba(231,153,95,.65)');gradient.addColorStop(1,'rgba(174,100,58,.38)');
      circle(c,cx,cy,r,gradient);c.beginPath();c.arc(cx,cy,r,0,2*Math.PI);c.strokeStyle='#f8c298';c.stroke();
      const pt=s.points[s.site];c.beginPath();c.arc(...pt,5,0,2*Math.PI);c.strokeStyle='white';c.stroke();label(c,'#'+s.site,pt[0]+8,pt[1]+8,'white');
      $('distance').textContent=a.hit[off+s.site]?(a.distance[off+s.site]*1000).toFixed(3)+' mm':L.miss;
      $('nearest').textContent=hits?a.nearest[i].toFixed(3)+' mm':L.miss;
      $('hits').textContent=hits+' / 80';const t=a.t[i];
      $('range-stage').textContent=t<.4?L.rangeStages[0]:t<2?L.rangeStages[1]:t<3?L.rangeStages[2]:t<4.6?L.rangeStages[3]:t<4.95?L.rangeStages[4]:t<5.85?L.rangeStages[5]:L.rangeStages[6];
      chart('range-trace',a.t,[a.nearest],[colors[0]],i,0,20);
    });
    for(const b of document.querySelectorAll('[data-second]'))b.onclick=()=>{range.stop();range.set(+b.dataset.second*200);};
    load('proximity').then(a=>range.init(a,500,33)).catch(()=>{$('range-status').textContent=L.rangeDecodeErr;});
  }
  document.addEventListener('case-from-video',({detail})=>{
    if($('force-method').value===detail.method && $('force-action').value===detail.action)return;
    $('force-method').value=detail.method;$('force-action').value=detail.action;selectForce();
  });
  const inspector = $('method-inspect');
  inspector?.addEventListener('toggle', () => {
    if (inspector.open) selectForce();
    else force.stop();
  });
  const requested = new URLSearchParams(location.search).get('method');
  if ([...$('force-method').options].some(o=>o.value===requested)) $('force-method').value=requested;
  selectForce();
})();
