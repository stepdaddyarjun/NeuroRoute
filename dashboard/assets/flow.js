// PATHWAY player. All data (order, scaled timings, texts, inspector values) comes from Python; this only plays it.
(function () {
  const D = JSON.parse(document.getElementById('nr-data').textContent);
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const svg = document.getElementById('graph');
  const dots = document.getElementById('dots');
  const term = document.getElementById('term');
  const stateEl = document.getElementById('state');
  const sel = (k) => svg.querySelector('[data-key="' + CSS.escape(k) + '"]');
  const lines = Array.from(term.children);
  let timers = [], typing = Promise.resolve(), runId = 0, flush = false, pinned = null, ambient = null;

  function later(fn, ms) { timers.push(setTimeout(fn, ms)); }
  function laneOf(el) { const m = (el.getAttribute('class') || '').match(/lane(\w)/); return m ? m[1] : 'x'; }

  // ------------------------------------------------------------------ state
  function reset() {
    timers.forEach(clearTimeout); timers = []; runId++; flush = false; stopAmbient();
    typing = Promise.resolve();
    lines.forEach((ln) => { ln.classList.add('pending'); ln.classList.remove('typing', 'hl');
      ln.querySelector('.m').textContent = ''; ln.querySelector('.r').textContent = ''; });
    term.scrollTop = 0;
    dots.innerHTML = '';
    svg.querySelectorAll('.node').forEach((g) => {
      ['st-executed', 'st-skipped', 'st-failed', 'st-warn', 'st-pending', 'fire', 'hl'].forEach((c) => g.classList.remove(c));
      g.classList.add('ghost');
      g.classList.toggle('hidden', laneOf(g) !== 'x');
    });
    svg.querySelectorAll('.edge').forEach((p) => {
      ['st-executed', 'st-skipped', 'st-failed', 'st-pending', 'hot'].forEach((c) => p.classList.remove(c));
      p.classList.toggle('hidden', laneOf(p) !== 'x');
    });
    svg.querySelectorAll('.lanebox').forEach((b) => b.classList.add('hidden'));
    setNode('s:input', true);
    inspect('s:input', false);
    stateEl.textContent = 'REPLAYING';
  }

  function showLane(i) {
    svg.querySelectorAll('.lane' + i).forEach((el) => el.classList.remove('hidden'));
  }

  function setNode(key, quiet) {
    const g = sel(key); if (!g) return;
    g.classList.remove('ghost', 'hidden');
    g.classList.add('st-' + g.dataset.final);
    if (!quiet && !reduce) { g.classList.remove('fire'); void g.getBBox(); g.classList.add('fire'); }
  }

  function setEdge(key) {
    const p = sel(key); if (!p) return;
    p.classList.remove('hidden', 'hot');
    p.classList.add('st-' + p.dataset.final);
  }

  function particle(key, ms, keepState) {
    const p = sel(key); if (!p) return;
    const len = p.getTotalLength();
    const esc = p.classList.contains('k-escalation');
    const ns = 'http://www.w3.org/2000/svg';
    const halo = document.createElementNS(ns, 'circle'), dot = document.createElementNS(ns, 'circle');
    halo.setAttribute('r', '9'); halo.setAttribute('class', 'halo' + (esc ? ' esc' : ''));
    dot.setAttribute('r', '4'); dot.setAttribute('class', 'dot' + (esc ? ' esc' : ''));
    dots.appendChild(halo); dots.appendChild(dot);
    if (!keepState) p.classList.add('hot');
    const t0 = performance.now(), me = runId;
    function step(now) {
      if (me !== runId) { halo.remove(); dot.remove(); return; }
      const k = Math.min(1, (now - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      const pt = p.getPointAtLength(len * e);
      dot.setAttribute('cx', pt.x); dot.setAttribute('cy', pt.y);
      halo.setAttribute('cx', pt.x); halo.setAttribute('cy', pt.y);
      if (k < 1) requestAnimationFrame(step);
      else { halo.remove(); dot.remove(); if (!keepState) setEdge(key); }
    }
    requestAnimationFrame(step);
  }

  // ------------------------------------------------------------------ terminal + inspector
  function printLine(i, l, instant, budgetMs) {
    const me = runId;
    typing = typing.then(() => new Promise((done) => {
      if (me !== runId) return done();
      const div = lines[i];
      div.classList.remove('pending');
      const m = div.querySelector('.m'), r = div.querySelector('.r');
      if (instant || flush) { m.textContent = l.text; r.textContent = l.right; term.scrollTop = term.scrollHeight; return done(); }
      div.classList.add('typing');
      const cap = Math.min(250, budgetMs || 250);                   // 12 ms/char, max 250 ms per line
      const per = Math.min(12, cap / Math.max(1, l.text.length));
      const t0 = performance.now();
      function tick() {   // timers, not requestAnimationFrame, so typing keeps pace with the stage timers
        if (me !== runId) return done();
        const n = flush ? l.text.length : Math.min(l.text.length, Math.floor((performance.now() - t0) / per) + 1);
        m.textContent = l.text.slice(0, n);
        term.scrollTop = term.scrollHeight;
        if (n < l.text.length) setTimeout(tick, 16); else { div.classList.remove('typing'); r.textContent = l.right; done(); }
      }
      tick();
    }));
  }

  const insp = document.getElementById('insp');
  function inspect(key, flash) {
    const d = D.inspect[key]; if (!d) return;
    document.getElementById('insp-title').textContent = d.title;
    document.getElementById('insp-sw').className = 'sw sw-' + (d.tier === 'verify' ? 'verify' : d.tier);
    const dl = document.getElementById('insp-rows'); dl.innerHTML = '';
    d.rows.forEach(([k, v]) => { const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = k; dd.textContent = v; dl.appendChild(dt); dl.appendChild(dd); });
    document.getElementById('insp-note').textContent = d.note || '';
    if (flash && !reduce) { insp.classList.remove('flash'); void insp.offsetWidth; insp.classList.add('flash'); }
  }

  function highlight(key, on) {
    svg.querySelectorAll('.node.hl').forEach((g) => g.classList.remove('hl'));
    lines.forEach((ln) => ln.classList.remove('hl'));
    if (!on || !key) return;
    const g = sel(key); if (g) g.classList.add('hl');
    lines.forEach((ln) => { if (ln.dataset.node === key) ln.classList.add('hl'); });
  }

  svg.querySelectorAll('.node').forEach((g) => {
    const k = g.dataset.key;
    g.addEventListener('mouseenter', () => { highlight(k, true); inspect(k, false); });
    g.addEventListener('mouseleave', () => { highlight(pinned, !!pinned); if (pinned) inspect(pinned, false); });
    g.addEventListener('click', () => { pinned = pinned === k ? null : k; highlight(pinned, !!pinned); inspect(k, true); });
  });
  lines.forEach((ln) => {
    const k = ln.dataset.node; if (!k) return;
    ln.addEventListener('mouseenter', () => { highlight(k, true); inspect(k, false); });
    ln.addEventListener('mouseleave', () => highlight(pinned, !!pinned));
  });

  // ------------------------------------------------------------------ replay
  function apply(s, i, instant) {
    if (s.stage === 'escalate' && !s.node) showLane(1);
    const travelMs = Math.max(160, s.dur * 0.6);
    const flowing = [];
    (s.edges || []).forEach((k) => {
      const p = sel(k); if (!p) return;
      if (instant || p.dataset.final !== 'executed') setEdge(k); else { p.classList.remove('hidden'); flowing.push(k); }
    });
    flowing.forEach((k) => particle(k, travelMs, false));
    if (s.node) {
      const go = () => {
        setNode(s.node, instant);
        if (s.stage === 'plan') showLane(0);
        if (!pinned) inspect(s.node, !instant);
      };
      if (instant) go(); else later(go, flowing.length ? travelMs : Math.min(120, s.dur * 0.3));
    }
    if (s.line) printLine(i, s.line, instant, s.dur * 0.7);
  }

  function finish() {
    flush = true;   // any line still queued is printed in full now...
    // ...and every line is written out right here too, so DONE always shows the complete terminal even if the
    // browser throttled this iframe's timers and the typing fell behind
    D.steps.forEach((s, i) => {
      if (!s.line) return;
      const div = lines[i];
      div.classList.remove('pending', 'typing');
      div.querySelector('.m').textContent = s.line.text;
      div.querySelector('.r').textContent = s.line.right;
    });
    term.scrollTop = term.scrollHeight;
    stateEl.textContent = 'DONE · ' + D.termination.toUpperCase();
    if (!pinned) inspect('s:output', false);
    if (!reduce) startAmbient();
  }

  // after the replay: particles keep flowing along the path that really ran (pauses when off screen)
  function startAmbient() {
    stopAmbient();
    if (!D.flow.length) return;
    const me = runId, gap = 150, ms = 620;
    function cycle() {
      if (me !== runId) return;
      if (onScreen()) D.flow.forEach((k, j) => setTimeout(() => { if (me === runId) particle(k, ms, true); }, j * gap));
      ambient = setTimeout(cycle, D.flow.length * gap + ms + 1400);
    }
    ambient = setTimeout(cycle, 900);
  }
  function stopAmbient() { if (ambient) clearTimeout(ambient); ambient = null; }

  function run() {
    reset();
    if (reduce) {
      showLane(0);
      if (D.steps.some((s) => s.stage === 'escalate')) showLane(1);
      D.steps.forEach((s, i) => apply(s, i, true));
      finish();
      return;
    }
    D.steps.forEach((s, i) => later(() => apply(s, i, false), s.t + 250));
    later(finish, D.total + 450);
  }

  document.getElementById('replay').addEventListener('click', () => { pinned = null; run(); });

  // Start when the block is actually on screen (browsers pause animation frames in hidden iframes, and
  // IntersectionObserver misses scrolls of Streamlit's inner scroll container). Cheap poll; stops once started.
  function onScreen() {
    try {
      const fe = window.frameElement;
      if (!fe) return true;
      const r = fe.getBoundingClientRect(), h = window.parent.innerHeight;
      return r.bottom > 80 && r.top + 120 < h * 0.9;
    } catch (e) { return true; }   // no access to the parent: just play
  }
  if (reduce) {
    run();
  } else {
    reset();
    stateEl.textContent = 'WAITING FOR YOU TO SCROLL HERE';
    const poll = setInterval(() => { if (onScreen()) { clearInterval(poll); run(); } }, 200);
  }
})();
