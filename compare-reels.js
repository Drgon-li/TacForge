(() => {
  const EN = document.documentElement.lang.toLowerCase().startsWith('en');
  const sensor = EN ? {
    rigid: 'Accumulates native solver contact forces per rigid collider unit across neighboring taxels.',
    spring_balls: 'Reads 3-axis solver contact forces per spring-constrained sphere as load shifts across the pad.',
    flex: 'Evolves volumetric elastomer deformation and projects material-surface contact loads onto taxels.',
    hydroelastic: 'Integrates distributed hydroelastic surface tractions to capture compression and shear fields.',
    sdf: 'Estimates local 3-axis forces from geometric penetration and tangential history.',
    elastic: 'Uses finite-thickness bottom-clamped linear compliance to estimate spatial load distribution.'
  } : {
    rigid: '按刚性单元归集求解器接触力，观察载荷如何跨过相邻触元。',
    spring_balls: '逐球读取弹簧约束下的接触力，观察承载点随运动转移。',
    flex: '将胶层材料面上的接触载荷分配到触元。',
    hydroelastic: '沿接触斑积分分布载荷，观察压缩区与剪切方向如何变化。',
    sdf: '由几何侵入与切向运动历史估计局部受力。',
    elastic: '根据有限厚度胶层与固定底面的柔度，估计载荷在相邻触元间的响应。'
  };
  const actuator = EN ? {
    spring_balls: 'Per-sphere native contact forces across M3025 pad, LEAP + uSkin palm/fingers, and XHAND1 five-finger pads.',
    hydroelastic: 'Distributed hydroelastic surface loads across M3025, LEAP + uSkin palm support, and XHAND1 lift.',
    sdf: 'Online CAD-SDF tactile readout over plain-rigid contact across grasping, palm hold, and lift.'
  } : {
    spring_balls: '逐球读取接触力。M3025 显示单侧指垫，LEAP + uSkin 显示掌心、指节与指尖，XHAND1 显示五指指垫。',
    hydroelastic: '从接触面读取分布载荷。观察 LEAP + uSkin 掌心如何承托圆柱，以及 XHAND1 抬升时哪些指垫持续承载。',
    sdf: '根据刚体接触在线估计局部载荷。对照夹持、掌内支撑与捏持抬升中的接触分布。'
  };
  const deformable = EN ? {
    sdf: 'Continuous CAD-SDF silicone surface contact over deformable meshes, showing exact contact imprint and 3-axis shear reversal.',
    hydro: 'Distributed hydroelastic pressure columns with stick-slip tangential traction coupled to each deformable object.',
    spring: 'Native Newton spring-ball contact forces across 80 taxels under indent, diagonal slide, and shear reversal.',
    fem: 'Two-body Continuum FEM where both the silicone pad and soft object deform under normal and shear loading.',
    elastic: 'Finite-thickness bottom-clamped linear elastic kernel showing lateral load spreading and 3-axis shear vectors.',
    box: 'Native Newton rigid multi-box contact forces against deformable object material nodes under shear reversal.'
  } : {
    sdf: '连续硅胶 CAD-SDF 接触读出，呈现柔性体表面压痕接触区与完整三轴切向力翻转。',
    hydro: '沿法向积分水弹性压力柱载荷，并结合粘着-滑动切向牵引与柔性体动力学耦合。',
    spring: 'Newton 原生弹簧小球逐触元三轴接触力，覆盖压入、对角斜移与反向回移全程。',
    fem: '双体连续 FEM，硅胶指垫与柔性物体同时发生三维弹性形变并输出局部三轴力。',
    elastic: '有限厚度固定背板线性弹性核，清晰呈现载荷在相邻触元间的横向扩散与三轴矢量。',
    box: 'Newton 刚性多 BOX 与柔性体材料节点的原生三轴接触反力读出。'
  };
  const labelPause = EN ? 'Pause demos' : '暂停演示';
  const labelPlay = EN ? 'Play demos' : '播放演示';

  // Clip times use the first rendered frame in each recorded phase.
  const xhandChapters = {"spring_balls": [[0.2, 1.88], [1.88, 3.08], [3.08, 4.56]], "hydroelastic": [[0.2, 1.88], [1.88, 3.76], [3.76, 5.84]], "sdf": [[0.2, 1.88], [1.88, 3.76], [3.76, 5.84]]};

  for (const section of document.querySelectorAll('[data-reels]')) {
    const kind = section.dataset.reels;
    const isSensor = kind === 'sensor';
    const isDeformable = kind === 'deformable';
    const descMap = isSensor ? sensor : (isDeformable ? deformable : actuator);
    const select = section.querySelector('select');
    const cards = [...section.querySelectorAll('.reel')];
    const videos = cards.map(card => card.querySelector('video'));
    const toggle = section.querySelector('.reel-toggle');
    let enabled = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    let visible = false;
    let generation = 0;

    function syncPlayback() {
      const current = ++generation;
      toggle.textContent = enabled ? labelPause : labelPlay;
      if (!enabled || !visible || document.hidden) {
        videos.forEach(video => video.pause());
        return;
      }
      Promise.allSettled(videos.map(video => video.play())).then(results => {
        if (generation === current && results.some(result => result.status === 'rejected')) {
          enabled = false;
          syncPlayback();
        }
      });
    }

    function showMethod(notify = true) {
      const key = select.value;
      section.querySelector('[data-description]').textContent = descMap[key];
      for (const card of cards) {
        const path = isDeformable
          ? ('media/deformable/' + card.dataset.demo + '-' + key)
          : ('media/visual/' + (isSensor ? key + '-' + card.dataset.demo : card.dataset.demo + '-' + key));
        const video = card.querySelector('video');
        const title = select.selectedOptions[0].text + ' · ' + card.querySelector('span').firstChild.textContent;
        card.dataset.title = title;
        video.setAttribute('aria-label', title);
        if (card.getAttribute('href') === path + '.mp4') continue;
        card.href = path + '.mp4';
        video.poster = path + '.jpg';
        video.src = card.href;
      }
      for (const link of section.querySelectorAll('[data-chapter]')) {
        const [start, end] = xhandChapters[key][Number(link.dataset.chapter)];
        link.href = 'media/visual/xhand1-' + key + '.mp4#t=' + start + ',' + end;
        link.dataset.title = 'XHAND1 · ' + select.selectedOptions[0].text + ' · ' + link.textContent;
      }
      syncPlayback();
      if (notify && isSensor) {
        const action = document.getElementById('force-action').value;
        document.dispatchEvent(new CustomEvent('case-from-video', {detail: {method: key, action}}));
      }
    }

    for (const button of section.querySelectorAll('[data-step]')) {
      button.onclick = () => {
        const count = select.options.length;
        select.selectedIndex = (select.selectedIndex + Number(button.dataset.step) + count) % count;
        showMethod();
      };
    }
    select.onchange = () => showMethod();
    toggle.onclick = () => { enabled = !enabled; syncPlayback(); };
    if (isSensor) document.addEventListener('case-from-field', ({detail}) => {
      if (detail.method !== select.value) {
        select.value = detail.method;
        showMethod(false);
      }
    });
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      syncPlayback();
    }).observe(section.querySelector('.reel-grid'));
    document.addEventListener('visibilitychange', syncPlayback);
    showMethod(false);
  }

  for (const gallery of document.querySelectorAll('[data-gallery]')) {
    const videos = [...gallery.querySelectorAll('.gallery-card video')];
    const toggle = gallery.querySelector('.reel-toggle');
    let enabled = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    let visible = false;
    let generation = 0;

    function syncGallery() {
      const current = ++generation;
      if (toggle) toggle.textContent = enabled ? labelPause : labelPlay;
      if (!enabled || !visible || document.hidden) {
        videos.forEach(video => video.pause());
        return;
      }
      Promise.allSettled(videos.map(video => video.play())).then(results => {
        if (generation === current && results.some(result => result.status === 'rejected')) {
          enabled = false;
          syncGallery();
        }
      });
    }

    if (toggle) toggle.onclick = () => { enabled = !enabled; syncGallery(); };
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      syncGallery();
    }, {threshold: 0.05}).observe(gallery.querySelector('.gallery-grid'));
    document.addEventListener('visibilitychange', syncGallery);
    syncGallery();
  }
})();
