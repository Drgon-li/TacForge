(() => {
  'use strict';
  const EN = document.documentElement.lang.toLowerCase().startsWith('en');
  const T = EN ? {
    pauseLoops: 'Pause clips',
    playLoops: 'Play clips',
    yawPrefix: 'Yaw ',
    dispPrefix: 'Shift ',
    gapPrefix: 'Min gap ',
    outOfRange: 'Out of range',
    miss: 'Miss',
    play: 'Play',
    pause: 'Pause',
    replay: 'Replay',
    loading: 'Loading demo data…',
    fallbackPlay: 'Open "Full video" to watch this recording.',
    fallbackDecode: 'Unable to decode interactive data in this browser; open Full video instead.',
    fig5Title: 'Fig. 5 · Normal Indentation Experiment',
    gapContact: 'Near <i class="gap-ramp" aria-hidden="true"></i> Far (0–0.6 mm)<br>Gray = miss',
    gapWide: 'Near <i class="gap-ramp" aria-hidden="true"></i> Far (0–20 mm)<br>Gray = miss',
    forceContact: 'Orange: compression<br>White arrows: shear',
    forceNonContact: 'Non-contact sweep<br>0.0 mN force',
    phases: {
      '初始': 'Initial', '保持': 'Hold', '正向': 'Forward', '暂停': 'Pause',
      '反向': 'Reverse', '归中': 'Return', '分离': 'Released',
      '靠近前': 'Pre-contact',
      '压入': 'Indentation',
      '建立预载': 'Preload',
      '横向滑动': 'Lateral Slide',
      '转向与扭转': 'Turn & Twist',
      '反向扫回': 'Reverse Sweep',
      '卸载': 'Unload',
      '抬离': 'Lift-off',
      '正向平移': 'Forward Slide',
      '端点保持': 'Peak Hold',
      '反向回移': 'Reverse Slide',
      '正向旋转': 'Forward Twist',
      '转角保持': 'Peak Hold',
      '反向回转': 'Reverse Twist',
      '量程外待机': 'Out of Range',
      '竖直接近': 'Approach',
      '2mm 悬停': '2 mm Hold',
      '横向扫描': 'Lateral Sweep',
      '末端悬停': 'End Hold',
      '竖直撤离': 'Retract'
    }
  } : {
    pauseLoops: '暂停短片',
    playLoops: '播放短片',
    yawPrefix: '偏航 ',
    dispPrefix: '位移 ',
    gapPrefix: '最近 ',
    outOfRange: '超出量程',
    miss: '未命中',
    play: '播放',
    pause: '暂停',
    replay: '重播动作',
    loading: '正在加载演示数据…',
    fallbackPlay: '请通过“完整视频”播放本段回放。',
    fallbackDecode: '当前浏览器无法读取交互数据，可打开完整视频查看同步回放。',
    fig5Title: 'Fig. 5　法向压入实验',
    gapContact: '近 <i class="gap-ramp" aria-hidden="true"></i> 远（0–0.6 mm）<br>灰色未命中',
    gapWide: '近 <i class="gap-ramp" aria-hidden="true"></i> 远（0–20 mm）<br>灰色未命中',
    forceContact: '橙色为法向压缩<br>白箭头为切向力',
    forceNonContact: '非接触扫描<br>三维力为 0.0 mN',
    phases: null
  };

  const DEMOS = {
    'object-sponge': {
      title: EN ? 'Sponge · Press and slide reversal' : '海绵压入与滑动反向',
      sub: EN ? 'Universa80 Pad · Object-centric · 200 Hz' : 'Universa80 单垫 · 物体中心 · 200 Hz',
      video: 'media/object-sponge-scene.mp4',
      poster: 'media/object-sponge-scene.jpg',
      script: 'signals/object-sponge.js',
      fullVideo: 'media/deformable/sponge-object.mp4',
      fullTitle: EN ? 'Object-centric · Sponge' : '物体中心 · 海绵',
      aria: EN ? 'Sponge sliding on a fixed pad' : '海绵在固定指垫上往返滑动',
      markers: EN
        ? [[0.15,'Indent'],[0.48,'Slide'],[0.8,'Reverse'],[1.1,'Return'],[1.4,'Unload']]
        : [[0.15,'压入'],[0.48,'正向滑动'],[0.8,'反向滑动'],[1.1,'归中'],[1.4,'卸载']]
    },
    'single-l': {
      title: EN ? 'L-Probe Slide & Twist' : 'L 形压头的滑动与扭转',
      sub: EN ? 'Universa80 Pad · Spring Balls · 200 Hz' : 'Universa80 单垫 · 弹簧小球 · 200 Hz',
      video: 'media/single-l-scene.mp4',
      poster: 'media/single-l-scene.jpg',
      fullVideo: 'media/visual/single-l.mp4',
      fullTitle: EN ? 'L-Probe Slide & Twist' : 'L 形压头的滑动与扭转',
      aria: EN
        ? 'L-shaped probe indenting, sliding, and twisting on a textured Universa80 pad'
        : 'L 形压头在单块有纹理的 Universa80 指垫上压入、滑动并扭转',
      markers: EN
        ? [[0.52, 'Indent'], [1.3, 'Slide'], [2.0, 'Twist'], [2.74, 'Reverse'], [3.5, 'Lift-off']]
        : [[0.52, '压入'], [1.3, '横向滑动'], [2.0, '转向扭转'], [2.74, '反向'], [3.5, '抬离']]
    },
    'flat-diagonal': {
      title: EN ? 'Flat Probe Translation Reversal' : '方形压头平移反向',
      sub: EN ? 'Universa80 Pad · Spring Balls · 200 Hz' : 'Universa80 单垫 · 弹簧小球 · 200 Hz',
      script: 'signals/flat-diagonal.js',
      video: 'media/flat-diagonal-scene.mp4',
      poster: 'media/flat-diagonal-scene.jpg',
      fullVideo: 'media/visual/spring_balls-diagonal.mp4',
      fullTitle: EN ? 'Spring Balls · Translation Reversal' : '弹簧小球 · 平移反向',
      aria: EN
        ? 'Flat box probe indenting, sliding diagonally, reversing, and lifting off a Universa80 pad'
        : '方形压头在 Universa80 指垫上压入、对角平移、反向回移并抬离',
      markers: EN
        ? [[0.68, 'Indent'], [1.56, 'Forward Slide'], [2.0, 'Peak Hold'], [2.56, 'Reverse Slide'], [3.3, 'Lift-off']]
        : [[0.68, '压入'], [1.56, '正向平移'], [2.0, '端点保持'], [2.56, '反向回移'], [3.3, '抬离']]
    },
    'flat-yaw': {
      title: EN ? 'Flat Probe Rotation Reversal' : '方形压头旋转反向',
      sub: EN ? 'Universa80 Pad · Spring Balls · 200 Hz' : 'Universa80 单垫 · 弹簧小球 · 200 Hz',
      script: 'signals/flat-yaw.js',
      video: 'media/flat-yaw-scene.mp4',
      poster: 'media/flat-yaw-scene.jpg',
      fullVideo: 'media/visual/spring_balls-yaw.mp4',
      fullTitle: EN ? 'Spring Balls · Rotation Reversal' : '弹簧小球 · 旋转反向',
      aria: EN
        ? 'Flat box probe indenting, twisting to 41.5 degrees, and reversing on a Universa80 pad'
        : '方形压头在 Universa80 指垫上压入、原地旋转至 41.5 度并反向回转',
      markers: EN
        ? [[0.68, 'Indent'], [1.6, 'Twist +'], [2.0, 'Peak Hold'], [2.56, 'Reverse −'], [3.3, 'Lift-off']]
        : [[0.68, '压入'], [1.6, '正向旋转'], [2.0, '转角保持'], [2.56, '反向回转'], [3.3, '抬离']]
    },
    'proximity-sweep': {
      title: EN ? 'Sphere Proximity Sweep' : '非接触球体接近觉扫描',
      sub: EN ? 'Universa80 Pad · Newton Rays · 200 Hz · 20 mm Range' : 'Universa80 单垫 · Newton 射线 · 200 Hz · 20 mm 量程',
      script: 'signals/proximity-sweep.js',
      video: 'media/proximity-scene.mp4',
      poster: 'media/proximity-scene.jpg',
      fullVideo: 'media/visual/proximity.mp4',
      fullTitle: EN ? 'Universa80 · Non-Contact Proximity Sweep' : 'Universa80 · 非接触球体接近觉扫描',
      aria: EN
        ? 'Non-contact sphere approaching to 2 mm above a Universa80 pad, sweeping laterally, and retracting'
        : '非接触球体接近至 Universa80 指垫上方 2 mm 处悬停、横向扫描并竖直撤离',
      markers: EN
        ? [[1.4, 'Approach'], [2.5, '2 mm Hold'], [3.8, 'Sweep'], [4.8, 'End Hold'], [5.4, 'Retract']]
        : [[1.4, '竖直接近'], [2.5, '2mm 悬停'], [3.8, '横向扫描'], [4.8, '末端悬停'], [5.4, '竖直撤离']]
    }
  };

  const byId = id => document.getElementById(id);
  const consoleEl = document.querySelector('.console');
  const scene = byId('scene');
  const slider = byId('timeline');
  const button = byId('play');
  const clips = [...document.querySelectorAll('.clip video')];
  const tabs = [...document.querySelectorAll('.demo-tabs [data-demo]')];

  let looping = false;
  async function setLoops(on) {
    looping = on;
    if (on) {
      const result = await Promise.allSettled(clips.map(v => v.play()));
      looping = result.some(x => x.status === 'fulfilled');
    } else {
      clips.forEach(v => v.pause());
    }
    byId('loops').textContent = looping ? T.pauseLoops : T.playLoops;
  }
  setLoops(!matchMedia('(prefers-reduced-motion: reduce)').matches);
  byId('loops').onclick = () => setLoops(!looping);

  const mix = (a, b, f) => 'rgb(' + a.map((v, k) => Math.round(v + (b[k] - v) * Math.min(1, Math.max(0, f)))).join(',') + ')';

  const decodedCache = new Map();
  const scriptPromises = new Map();

  let activeKey = null;
  let data = window.singleReplay;
  let record = null;
  let frame = data.start;
  let site = data.site;
  let first = true;
  let switchToken = 0;
  let callbackId;

  function loadScript(src) {
    if (scriptPromises.has(src)) return scriptPromises.get(src);
    const p = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.onload = resolve;
      s.onerror = () => {
        scriptPromises.delete(src);
        reject(new Error('Failed to load ' + src));
      };
      document.head.appendChild(s);
    });
    scriptPromises.set(src, p);
    return p;
  }

  async function unpack(s) {
    const bytes = Uint8Array.from(atob(s), x => x.charCodeAt(0));
    return new Float64Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  }

  async function loadDemoRecord(key) {
    if (decodedCache.has(key)) return decodedCache.get(key);
    let raw;
    if (key === 'single-l') {
      raw = window.singleReplay;
    } else {
      await loadScript(DEMOS[key].script);
      raw = window.tacforgeDemos && window.tacforgeDemos[key];
    }
    if (!raw) throw new Error('Missing signal payload for ' + key);
    const [gap, force] = await Promise.all([raw.forceOnly ? null : unpack(raw.gap), unpack(raw.force)]);
    const entry = {raw, gap, force};
    decodedCache.set(key, entry);
    return entry;
  }

  function paint(id) {
    const c = byId(id);
    const d = c.getContext('2d');
    const r = Math.min(devicePixelRatio || 1, 2);
    const w = c.clientWidth;
    const h = c.clientHeight;
    if (!w || !h || !record) return;
    const W = Math.round(w * r);
    const H = Math.round(h * r);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    d.setTransform(r, 0, 0, r, 0, 0);
    d.clearRect(0, 0, w, h);
    const sw = w / 8;
    const sh = h / 10;
    const force = id === 'forceMap';
    const rec = record;
    const gapScale = data.gapScale || 0.0006;
    const fnScale = data.fnScale || 65;
    const ftScale = data.ftScale || 32;
    for (let j = 0; j < 80; j++) {
      const n = frame * 80 + j;
      const x = (j % 8) * sw;
      const y = (9 - Math.floor(j / 8)) * sh;
      const q = rec.gap?.[n];
      const u = rec.force[n * 3] * 1000;
      const v = rec.force[n * 3 + 1] * 1000;
      const fn = rec.force[n * 3 + 2] * 1000;
      d.fillStyle = force
        ? mix([42, 62, 70], [251, 145, 78], -fn / fnScale)
        : data.forceOnly ? mix([24, 72, 82], [110, 245, 219], Math.hypot(u,v) / ftScale)
        : Number.isFinite(q) ? mix([24, 72, 82], [110, 245, 219], 1 - q / gapScale) : '#465961';
      d.fillRect(x + 1.2, y + 1.2, sw - 2.4, sh - 2.4);
      if (force && Math.hypot(u, v) > 0.05) {
        const mag = Math.hypot(u, v);
        const length = sw * 0.84 * Math.min(1, mag / ftScale);
        const ux = u / mag;
        const uy = -v / mag;
        const ax = x + sw / 2 - ux * length * 0.4;
        const ay = y + sh / 2 - uy * length * 0.4;
        const bx = ax + ux * length;
        const by = ay + uy * length;
        const wing = Math.min(2, length * 0.25);
        d.beginPath(); d.moveTo(ax, ay); d.lineTo(bx, by); d.strokeStyle = '#fff'; d.lineWidth = 1.5; d.stroke();
        d.beginPath();
        d.moveTo(bx, by);
        d.lineTo(bx - ux * wing * 2 - uy * wing, by - uy * wing * 2 + ux * wing);
        d.lineTo(bx - ux * wing * 2 + uy * wing, by - uy * wing * 2 - ux * wing);
        d.fillStyle = '#fff'; d.fill();
      }
      if (j === site) {
        d.strokeStyle = '#fff'; d.lineWidth = 2; d.strokeRect(x + 1.8, y + 1.8, sw - 3.6, sh - 3.6);
      }
    }
  }

  const overlay = byId('surface-pick');
  function markSurface() {
    const w = overlay.clientWidth;
    const h = overlay.clientHeight;
    if (!w || !h || !data) return;
    const r = Math.min(devicePixelRatio || 1, 2);
    const W = Math.round(w * r);
    const H = Math.round(h * r);
    if (overlay.width !== W || overlay.height !== H) { overlay.width = W; overlay.height = H; }
    const c = overlay.getContext('2d');
    c.setTransform(r, 0, 0, r, 0, 0);
    c.clearRect(0, 0, w, h);
    if (!data.xy) return;
    const [x, y] = data.xy[site].map((v, j) => v * (j ? h : w));
    c.beginPath(); c.arc(x, y, 5, 0, Math.PI * 2);
    c.strokeStyle = '#183c42'; c.lineWidth = 3.5; c.stroke();
    c.strokeStyle = '#a1f3de'; c.lineWidth = 1.6; c.stroke();
  }

  function formatBadge(i) {
    if (data.badgeMode === 'disp' && data.disp) {
      return T.dispPrefix + data.disp[i].toFixed(2) + ' mm';
    }
    if (data.badgeMode === 'minGap' && data.minGap) {
      const mg = data.minGap[i];
      return mg === null ? T.outOfRange : T.gapPrefix + mg.toFixed(2) + ' mm';
    }
    if (data.forceOnly) return EN ? '0.2× speed' : '0.2 倍速';
    const yv = data.yaw[i];
    return T.yawPrefix + (yv > 0 ? '+' : '') + yv.toFixed(1) + '°';
  }

  function show(i) {
    if (!record || !data) return;
    frame = Math.max(0, Math.min(data.t.length - 1, i));
    slider.value = frame;
    byId('clock').textContent = data.t[frame].toFixed(3) + ' s';
    const rawPhase = data.phase[frame];
    byId('phase').textContent = T.phases ? (T.phases[rawPhase] || rawPhase) : rawPhase;
    byId('angle').textContent = formatBadge(frame);
    const n = frame * 80 + site;
    const q = record.gap?.[n];
    byId('dist').textContent = data.forceOnly
      ? (Math.hypot(record.force[n*3],record.force[n*3+1])*1000).toFixed(2)
      : Number.isFinite(q) ? (q * 1000).toFixed(3) : T.miss;
    ['fu', 'fv', 'fn'].forEach((id, j) => {
      const x = record.force[n * 3 + j] * 1000;
      byId(id).textContent = (x > 0 ? '+' : '') + x.toFixed(1);
    });
    paint('gap');
    paint('forceMap');
    markSurface();
  }

  function seek(i) {
    scene.pause();
    first = false;
    show(i);
    if (scene.readyState >= 1) scene.currentTime = (frame + 0.05) / data.fps;
    button.textContent = T.play;
  }

  const indexAt = s => Math.min(data.t.length - 1, Math.floor(s * data.fps + 1e-5));

  function next() {
    if (!scene.requestVideoFrameCallback) return;
    callbackId = scene.requestVideoFrameCallback((_, info) => {
      if (!scene.paused) { show(indexAt(info.mediaTime)); next(); }
    });
  }

  scene.addEventListener('play', () => { button.textContent = T.pause; next(); });
  scene.addEventListener('pause', () => {
    if (callbackId !== undefined) scene.cancelVideoFrameCallback?.(callbackId);
    button.textContent = T.play;
  });
  scene.addEventListener('ended', () => { show(data.t.length - 1); button.textContent = T.replay; });
  scene.addEventListener('timeupdate', () => {
    if (!scene.requestVideoFrameCallback && !scene.paused) show(indexAt(scene.currentTime));
  });

  button.onclick = async () => {
    if (!record) return;
    if (!scene.paused) { scene.pause(); return; }
    if (first || scene.ended) { seek(0); }
    first = false;
    try { await scene.play(); } catch { byId('status').textContent = T.fallbackPlay; }
  };

  slider.oninput = () => seek(+slider.value);

  function renderMarkers(key) {
    const meta = DEMOS[key];
    const box = byId('marker-buttons');
    box.innerHTML = '';
    for (const [sec, label] of meta.markers) {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.sec = String(sec);
      b.textContent = label;
      b.onclick = () => {
        const idx = data.t.findIndex(v => v >= sec - 1e-8);
        seek(idx < 0 ? data.t.length - 1 : idx);
      };
      box.appendChild(b);
    }
    const link = byId('full-video-link');
    link.href = meta.fullVideo;
    link.dataset.title = meta.fullTitle;
  }

  byId('site').oninput = e => {
    if (e.target.value !== '' && e.target.validity.valid) { site = +e.target.value; show(frame); }
  };

  for (const id of ['gap', 'forceMap']) {
    const c = byId(id);
    c.onclick = e => {
      const b = c.getBoundingClientRect();
      const col = Math.min(7, Math.max(0, Math.floor((e.clientX - b.left) / b.width * 8)));
      const row = Math.min(9, Math.max(0, Math.floor((e.clientY - b.top) / b.height * 10)));
      site = (9 - row) * 8 + col;
      byId('site').value = site;
      show(frame);
    };
    new ResizeObserver(() => show(frame)).observe(c);
  }

  overlay.onclick = e => {
    if (!data?.xy) return;
    const b = overlay.getBoundingClientRect();
    const u = e.clientX - b.left;
    const v = e.clientY - b.top;
    const d = data.xy.map(([x, y]) => Math.hypot(x * b.width - u, y * b.height - v));
    const near = Math.min(...d);
    if (near > Math.max(10, b.width * 0.038)) return;
    site = d.indexOf(near);
    byId('site').value = site;
    show(frame);
  };
  new ResizeObserver(() => show(frame)).observe(overlay);

  function waitVideoMeta(videoEl) {
    if (videoEl.readyState >= 1) return Promise.resolve();
    return new Promise((ok, fail) => {
      const onOk = () => { cleanup(); ok(); };
      const onFail = () => { cleanup(); fail(new Error('video load failed')); };
      const cleanup = () => {
        videoEl.removeEventListener('loadedmetadata', onOk);
        videoEl.removeEventListener('error', onFail);
      };
      videoEl.addEventListener('loadedmetadata', onOk, {once: true});
      videoEl.addEventListener('error', onFail, {once: true});
    });
  }

  const explanation = document.querySelector('#results .explain');
  const gapExplanation = explanation.textContent;
  const leftMap = byId('gap');
  const mapTitle = leftMap.previousElementSibling;
  const readLabel = byId('dist').previousElementSibling;
  const gapLabels = [mapTitle.textContent, leftMap.getAttribute('aria-label'), readLabel.textContent];
  async function selectDemo(key) {
    if (!DEMOS[key]) return;
    if (key === activeKey && record) return;
    const token = ++switchToken;
    scene.pause();
    if (callbackId !== undefined) scene.cancelVideoFrameCallback?.(callbackId);

    for (const tab of tabs) {
      tab.setAttribute('aria-selected', String(tab.dataset.demo === key));
    }

    const meta = DEMOS[key];
    byId('console-title').textContent = meta.title;
    byId('console-sub').textContent = meta.sub;
    renderMarkers(key);
    byId('status').textContent = decodedCache.has(key) ? '' : T.loading;
    consoleEl.classList.add('is-loading');

    const needSwap = scene.getAttribute('src') !== meta.video;
    if (needSwap) {
      scene.poster = meta.poster;
      scene.setAttribute('aria-label', meta.aria);
      scene.src = meta.video;
      scene.load();
    }

    try {
      const [entry] = await Promise.all([loadDemoRecord(key), waitVideoMeta(scene)]);
      if (token !== switchToken) return;
      activeKey = key;
      data = entry.raw;
      record = {gap: entry.gap, force: entry.force};
      frame = data.start;
      site = data.site;
      first = true;
      byId('site').value = site;
      slider.max = data.t.length - 1;
      const labels = data.forceOnly
        ? (EN ? ['Shear magnitude', 'Shear map, click to select a taxel', '|Ft| · mN'] : ['切向力大小', '切向力大小阵列，点击选择触元', '切向 · mN'])
        : gapLabels;
      mapTitle.textContent = labels[0];
      leftMap.setAttribute('aria-label', labels[1]);
      readLabel.textContent = labels[2];
      overlay.hidden = !data.xy;
      byId('angle').style.left = data.forceOnly ? 'auto' : '';
      byId('angle').style.right = data.forceOnly ? '8px' : '';
      explanation.textContent = data.forceOnly
        ? (EN ? 'Select a taxel on either map. This recording estimates three-axis forces from sponge loads. The left map shows shear magnitude, and negative Fn indicates compression. Proximity was not recorded.'
              : '点选任一阵列可查看对应触元。三维力由海绵受力和作用点估计，左图显示切向合力大小，受压时 Fn 为负。本段未记录接近距离。')
        : gapExplanation;
      byId('gap-caption').innerHTML = data.forceOnly
        ? (EN ? 'Shear <i class="gap-ramp"></i> 0–11 mN' : '切向力 <i class="gap-ramp"></i> 0–11 mN')
        : (data.gapScale || 0.0006) > 0.005 ? T.gapWide : T.gapContact;
      byId('force-caption').innerHTML = data.nonContact ? T.forceNonContact : T.forceContact;
      byId('status').textContent = '';
      consoleEl.classList.remove('is-loading');
      show(frame);
      scene.currentTime = (frame + 0.05) / data.fps;
      button.textContent = T.replay;
    } catch {
      if (token !== switchToken) return;
      consoleEl.classList.remove('is-loading');
      byId('status').textContent = T.fallbackDecode;
    }
  }

  for (const tab of tabs) {
    tab.onclick = () => selectDemo(tab.dataset.demo);
  }

  selectDemo('single-l');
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
      } else {
        figure.querySelector('img').src = link.href;
      }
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
