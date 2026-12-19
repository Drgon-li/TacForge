(() => {
  const EN = document.documentElement.lang.toLowerCase().startsWith('en');
  const sensor = EN ? {
    object: 'Estimate three-axis forces at 80 taxels from the forces on the object and their application points. The flat probe slides or twists on one pad. OP3 lifts a sphere with two pads.',
    rigid: 'Accumulates native solver contact forces per rigid collider unit across neighboring taxels.',
    spring_balls: 'Reads 3-axis solver contact forces per spring-constrained sphere as load shifts across the pad.',
    flex: 'Evolves volumetric elastomer deformation and projects material-surface contact loads onto taxels.',
    hydroelastic: 'Integrates distributed hydroelastic surface tractions to capture compression and shear fields.',
    sdf: 'Estimates local 3-axis forces from geometric penetration and tangential history.',
    elastic: 'Uses finite-thickness bottom-clamped linear compliance to estimate spatial load distribution.'
  } : {
    object: '由物体受力和作用点重建 80 点三维力。前两段为平头在单垫上的平移和旋转，第三段为 OP3 双指抓球。',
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
    object: 'Object-centric readout reconstructs three-axis taxel reactions from forces applied to the object during SDF contact.',
    sdf: 'Online CAD-SDF tactile readout over plain-rigid contact across grasping, palm hold, and lift.'
  } : {
    spring_balls: '逐球读取接触力。M3025 显示单侧指垫，LEAP + uSkin 显示掌心、指节与指尖，XHAND1 显示五指指垫。',
    hydroelastic: '从接触面读取分布载荷。观察 LEAP + uSkin 掌心如何承托圆柱，以及 XHAND1 抬升时哪些指垫持续承载。',
    object: '从 SDF 接触时施加给物体的力和作用点重建触元三维反力，感测区和外围壳体的载荷分开记录。',
    sdf: '根据刚体接触在线估计局部载荷。对照夹持、掌内支撑与捏持抬升中的接触分布。'
  };
  const deformable = EN ? {
    object: 'A sponge presses against a fixed pad and reverses direction. The two maps show normal load and shear on the 80 taxels.',
    sdf: 'Signed distance to the silicone surface and tangential contact history determine the force. Watch the shear reverse as the pad slides back.',
    hydro: 'Pressure columns integrate normal load and friction over the patch. Compare the spread of pressure and the reversal of shear.',
    spring: 'Watch individual groups of spring-loaded caps engage as the contact patch moves.',
    fem: 'Both meshes deform. Compare the pad and object deformation with the loads on adjacent taxels.',
    elastic: 'The elastic kernel estimates how surface loads spread through a bonded layer to its backing.',
    box: 'Watch the force transfer between rigid tiles as the pad slides and reverses.'
  } : {
    object: '海绵在固定的单指垫上受压、滑动并反向。对照 80 个触元的法向载荷和切向力，观察反向时接触斑如何变化。',
    sdf: '由硅胶表面的有符号距离和切向接触历史计算三维力。观察滑动反向时接触斑和剪切方向的变化。',
    hydro: '压力柱模型在接触区积分压力和黏滑摩擦力。观察不同曲面上的法向载荷分布和切向力反向。',
    spring: '观察接触斑移动时，各组弹簧球冠如何依次受力。',
    fem: '同时求解胶垫与物体的形变，观察载荷如何在相邻触元之间分布。',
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
      Promise.allSettled(videos.filter(video => video.closest('.reel')?.style.display !== 'none').map(video => video.play())).then(results => {
        if (generation === current && results.some(result => result.status === 'rejected')) {
          enabled = false;
          syncPlayback();
        }
      });
    }

    // Use the existing three featured clips and nine gallery slots for the two objects.
    const objectView = kind === 'actuator' ? setupObjectView() : null;
    function setupObjectView() {
      const robots = [
        ['m3025', 'M3025'], ['leap', 'LEAP + uSkin'], ['xhand1', 'XHAND1'],
        ['op3', 'OP3'], ['o10', 'O10'], ['tesollo', 'Tesollo DG-5F + DEX-01']
      ];
      const key = section.querySelector('.reel-key');
      const chapters = section.querySelector('.hand-chapters');
      const originalKey = key.textContent;
      const slots = [...cards, ...section.querySelectorAll('.gallery-card')].map((link, i) => {
        const video = link.querySelector('video');
        const label = link.querySelector('span, .gallery-meta b').firstChild;
        const sub = link.querySelector('small');
        const [id, name] = robots[i % robots.length];
        const duck = i >= robots.length;
        const path = 'media/object/' + id + (duck ? '-duck' : '-sponge') + '-object';
        const title = name + ' · ' + (duck ? (EN ? 'Hollow duck' : '空心橡皮鸭') : (EN ? 'Sponge' : '海绵'));
        const original = {
          href: link.getAttribute('href'), title: link.dataset.title, label: label.nodeValue,
          sub: sub?.textContent, poster: video.getAttribute('poster'), alt: video.getAttribute('aria-label')
        };
        return active => {
          label.nodeValue = active ? title : original.label;
          if (sub) sub.textContent = active ? (EN ? 'Object-centric · 3-axis force' : '物体中心 · 三维力') : original.sub;
          if (!active && i < cards.length) return; // Normal method selection reloads these clips.
          link.href = active ? path + '.mp4' : original.href;
          link.dataset.title = active ? select.selectedOptions[0].text + ' · ' + title : original.title;
          video.setAttribute('aria-label', active ? link.dataset.title : original.alt);
          video.poster = active ? path + '.jpg' : original.poster;
          video.src = link.href;
        };
      });
      let showing = false;
      return active => {
        if (showing === active) return;
        showing = active;
        chapters.style.display = active ? 'none' : '';
        key.textContent = active ? (EN
          ? 'Six actuators grasp the sponge and the hollow duck. Click a clip to inspect contact and support at half speed.'
          : '六款执行器分别抓放海绵与空心橡皮鸭。点击放大，以半速观察接触与承托力的变化。') : originalKey;
        slots.forEach(update => update(active));
      };
    }

    const legend = section.querySelector('.reel-key');
    const originalLegend = legend.textContent;
    const spongeTitle = isDeformable && cards[0].querySelector('span').firstChild;
    const originalSpongeTitle = spongeTitle && spongeTitle.textContent;
    function showMethod(notify = true) {
      const key = select.value;
      section.querySelector('[data-description]').textContent = descMap[key];
      if (objectView) {
        objectView(key === 'object');
        if (key === 'object') { syncPlayback(); return; }
      }
      const spongeOnly = isDeformable && key === 'object';
      if (isDeformable) {
        const grid = section.querySelector('.reel-grid');
        grid.style.gridTemplateColumns = spongeOnly ? 'minmax(0, 780px)' : '';
        grid.style.justifyContent = spongeOnly ? 'center' : '';
        section.querySelector('.hand-chapters').style.display = spongeOnly ? 'none' : '';
        spongeTitle.textContent = spongeOnly
          ? (EN ? 'Sponge · Press and slide reversal' : '海绵 · 压入与滑动反向')
          : originalSpongeTitle;
      }
      if (isSensor || isDeformable) {
        legend.textContent = key === 'object'
          ? (EN ? 'Single pad · Orange shows compression. White arrows show shear. Fixed scales of 23 mN and 11 mN per taxel. Playback at 0.2×.' : '单指画面中，橙色表示压缩，白色箭头表示切向力。每个触元的法向和切向量程分别为 23 mN 和 11 mN，按 0.2 倍速回放。')
          : originalLegend;
      }
      for (const card of cards) {
        if (spongeOnly && card.dataset.demo !== 'sponge') {
          card.style.display = 'none';
          card.querySelector('video').pause();
          continue;
        }
        card.style.display = '';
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
        if (spongeOnly) continue;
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
