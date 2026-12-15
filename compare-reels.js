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
    sdf: 'Follow the contact patch and shear reversal as the silicone surface moves across each object.',
    hydro: 'Compare the spread of normal load and how tangential forces change direction during sliding.',
    spring: 'Watch individual groups of spring-loaded caps engage as the contact patch moves.',
    fem: 'Compare surface deformation and the distribution of force across adjacent taxels.',
    elastic: 'The elastic kernel estimates how surface loads spread through a bonded layer to its backing.',
    box: 'Watch the force transfer between rigid tiles as the pad slides and reverses.'
  } : {
    sdf: '观察胶面压入及往返滑动时，接触斑和切向力方向如何变化。',
    hydro: '对比不同曲面上的法向载荷分布，以及拖动反向时的切向力变化。',
    spring: '观察接触斑移动时，各组弹簧球冠如何依次受力。',
    fem: '对照表面形变和相邻触元之间的载荷分布。',
    elastic: '弹性核估计表面载荷穿过底部固定的胶层后，在背板上的分布。',
    box: '观察指垫滑动和反向时，载荷如何在不同刚性块之间转移。'
  };
  const labelPause = EN ? 'Pause demos' : '暂停演示';
  const labelPlay = EN ? 'Play demos' : '播放演示';

  // Clip times use the first rendered frame in each recorded phase.
  const xhandChapters = {"spring_balls": [[0.2, 1.88], [1.88, 3.08], [3.08, 4.56]], "hydroelastic": [[0.2, 1.88], [1.88, 3.76], [3.76, 5.84]], "sdf": [[0.2, 1.88], [1.88, 3.76], [3.76, 5.84]]};
  const spongeChapters = [[0.13, 1.70], [1.70, 2.90], [2.90, 4.37], [4.80, 6.17], [6.67, 8.33]];

  for (const section of document.querySelectorAll('[data-reels]')) {
    const kind = section.dataset.reels;
    const isSensor = kind === 'sensor';
    const isDeformable = kind === 'deformable';
    const descMap = isSensor ? sensor : (isDeformable ? deformable : actuator);
    const select = section.querySelector('select');
    const cards = [...section.querySelectorAll('.reel')];
    const videos = [...section.querySelectorAll('.reel video, .gallery-card video')];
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
        const idx = Number(link.dataset.chapter);
        if (isDeformable) {
          const [start, end] = spongeChapters[idx];
          link.href = 'media/deformable/sponge-' + key + '.mp4#t=' + start + ',' + end;
          link.dataset.title = (EN ? 'Porous Sponge · ' : '多孔海绵 · ') + select.selectedOptions[0].text + ' · ' + link.textContent;
        } else {
          const [start, end] = xhandChapters[key][idx];
          link.href = 'media/visual/xhand1-' + key + '.mp4#t=' + start + ',' + end;
          link.dataset.title = 'XHAND1 · ' + select.selectedOptions[0].text + ' · ' + link.textContent;
        }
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
    }, {threshold: 0.02}).observe(section);
    document.addEventListener('visibilitychange', syncPlayback);
    showMethod(false);
  }
})();
