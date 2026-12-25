(() => {
'use strict';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const D = window.ONE, N = D.names.length, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const INK = '#0F2236', QUIET = '#3F566C', EMPTY = '#C2D4E1', TRACK = '#A9BFCF', GROUND = '#D3E2EC', BLUE = '#3A5A8C', LIGHT = '#7F99BD', MISS = '#AD3712';
const minus = s => String(s).replace('-', '\u2212'), sd = v => minus((v / 100).toFixed(2));
const day = s => new Date(s + 'T12:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

/* ---------- Figure 1: shared patterns against chance ---------- */
const rows = $$('.rows>div'), sum = a => a.reduce((x, y) => x + y, 0); let sort = 'pattern', seconds = null;
function patterns() {
  const v = D[sort], four = [v[0], v[1], v[2], sum(v.slice(3))];
  rows.forEach((r, i) => { r.style.setProperty('--v', four[i]); r.querySelector('b').textContent = four[i].toFixed(2); });
  $('.rows').setAttribute('aria-label', `Variation carried by each shared pattern, in benchmarks. The first pattern carries ${four[0].toFixed(2)}, the second ${four[1].toFixed(2)}, the third ${four[2].toFixed(2)} and the other nine together ${four[3].toFixed(2)}. Random scores reach 1.79, 1.57 and 1.41.`);
  if (seconds) $('#drawn').textContent = `Their second patterns carry ${seconds[0].toFixed(2)} to ${seconds[1].toFixed(2)}. The real one carries ${v[1].toFixed(2)}.`;
}
$$('[name=sort]').forEach(e => e.addEventListener('change', () => { sort = e.value; patterns(); }));
function eigen(A) {   // Jacobi rotations for a small symmetric matrix
  const n = A.length;
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2;
    if (off < 1e-14) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-12) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
    }
  }
  return A.map((r, i) => r[i]).sort((a, b) => b - a);
}
const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
function chance() {   // one table of random scores, as many models and benchmarks as the real one
  const X = Array.from({ length: 12 }, () => { const c = Array.from({ length: N }, normal), m = sum(c) / N, l = Math.sqrt(sum(c.map(v => (v - m) ** 2))); return c.map(v => (v - m) / l); });
  return eigen(X.map(a => X.map(b => sum(a.map((v, i) => v * b[i])))));
}
$('#draw').addEventListener('click', () => {
  $$('.rows u').forEach(e => e.remove());
  const T = Array.from({ length: 10 }, chance), s = T.map(t => t[1]);
  T.forEach((t, j) => [0, 1, 2].forEach(i => { const u = document.createElement('u'); u.style.setProperty('--x', t[i].toFixed(4)); u.style.setProperty('--j', j); u.style.animationDelay = j * 60 + 'ms'; rows[i].append(u); }));
  seconds = [Math.min(...s), Math.max(...s)]; patterns();
});

/* ---------- Figure 4: hide a benchmark ---------- */
const STOPS = [[255, 255, 255], [196, 207, 223], [127, 153, 189], [58, 90, 140], [15, 34, 54]];
const shade = z => { const t = Math.max(0, Math.min(.9999, (z / 100 + 1.9) / 3.8)) * 4, i = t | 0, f = t - i; return `rgb(${STOPS[i].map((a, k) => Math.round(a + (STOPS[i + 1][k] - a) * f))})`; };
const ORDER = [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3];   // the other eight first, the economic four last
const list = $('#list'), stage = $('#stage'), canvas = $('canvas'), g = canvas.getContext('2d');
let hid = 2, fit = 'ridge', row = 18, now = null, frame = 0, box = null;
const gain = (f, b) => D.mse[f][b][0] - D.mse[f][b][1], WITH = { ridge: 'With ridge regression', elasticnet: 'With an elastic net', rf: 'With a random forest', gbm: 'With gradient boosting' };
[['Economic', 0, 4], ['The other eight', 4, 12]].forEach(([name, a, b], k) => {
  if (k) { const p = document.createElement('p'); p.className = 'group'; p.textContent = name; list.append(p); } else list.querySelector('legend').textContent = 'Hide an economic benchmark';
  if (k) list.lastChild.textContent = 'or one of the other eight';
  for (let i = a; i < b; i++) {
    const l = document.createElement('label'); l.innerHTML = `<input type="radio" name="hid" value="${i}"${i === hid ? ' checked' : ''}><span class="nb">${D.bench[i][1]}</span><span class="g" aria-hidden="true"><b></b></span>`; list.append(l);
    l.firstChild.addEventListener('change', () => { hid = i; go(); });
  }
});
$$('[name=fit]').forEach(e => e.addEventListener('change', () => { fit = e.value; go(); }));
const target = () => ({ y: D.z[hid], a: D.guess[fit][hid][0], b: D.guess[fit][hid][1], e: D.mse[fit][hid] });
function words() {
  const v = gain(fit, hid), name = D.bench[hid][1], e = D.mse[fit][hid], ci = fit === 'ridge' && D.ci[D.bench[hid][0]], d = Math.abs(v).toFixed(3);
  $('#m0').textContent = e[0].toFixed(3); $('#m1').textContent = e[1].toFixed(3);
  $('#say').textContent = `${WITH[fit]}, ` + (d === '0.000' ? `three factor scores and one average guess ${name} equally well.` : v > 0 ? `three factor scores save ${d} of squared error on ${name}${ci ? ` (95% interval ${minus(ci[0].toFixed(3))} to ${ci[1].toFixed(3)}${ci[0] < 0 ? ', which includes zero' : ''})` : ''}.` : `three factor scores add ${d} of squared error on ${name}, and the average guesses better.`);
  $$('#list label').forEach((l, i) => { const w = Math.abs(gain(fit, i)) / .37 * 74, b = l.querySelector('b'), add = gain(fit, i) < 0; b.className = add ? 'add' : ''; b.style.left = (add ? 74 - w : 74) + '%'; b.style.width = w + '%'; l.firstChild.setAttribute('aria-label', `${D.bench[i][1]}, three factor scores ${add ? 'add' : 'save'} ${Math.abs(gain(fit, i)).toFixed(3)} ${WITH[fit].toLowerCase()}`); });
  read();
}
function read() {
  const t = target();
  $('#read').innerHTML = `<b>${D.names[row]}</b>, ${day(D.dates[row])}. Actual score ${sd(t.y[row])}, guess from one average ${sd(t.a[row])}, guess from three factors ${sd(t.b[row])}, in standard deviations from the mean.`;
  stage.setAttribute('aria-valuenow', row + 1); stage.setAttribute('aria-valuetext', `${D.names[row]}. Actual ${sd(t.y[row])}, one average ${sd(t.a[row])}, three factors ${sd(t.b[row])}`);
}
function measure() {
  const W = stage.clientWidth, small = W < 560, h = small ? 4 : 5, wide = small ? 0 : Math.min(17, W * .021), table = small ? 0 : 12 * wide + 8, lead = small ? 0 : W * .03, s = small ? 42 : Math.min(72, W * .085), x = table + lead;
  const zone = (W - x - 3 * s - 6) / 2, g1 = x + zone, act = g1 + s + 3, g3 = act + s + 3, foot = 36, dpr = Math.min(3, window.devicePixelRatio || 1);
  box = { W, small, h, H: N * h, wide, table, s, g1, act, g3, l: g1 - 4, r: g3 + s + 4, k: (zone - 6) / 270, z: zone - 6, foot };
  canvas.width = Math.round(W * dpr); canvas.height = Math.round((box.H + foot) * dpr); canvas.style.height = box.H + foot + 'px'; g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const put = (c, v) => { $(c).style.left = v + 'px'; }, far = 14;
  put('.h0', table / 2); put('.h1', small ? g1 + s - 42 : g1 + s / 2 - far); put('.h2', act + s / 2); put('.h3', small ? g3 + 42 : g3 + s / 2 + far); put('.m1', small ? g1 - 78 : g1 - 74); put('.m3', small ? g3 + s + 78 : g3 + s + 74);
  const [p, q] = $$('.sums p'); p.style.cssText = `right:${W - box.l}px;text-align:right`; q.style.cssText = `left:${box.r}px`;
}
function paint(s) {
  const b = box, th = b.h - 1; g.clearRect(0, 0, b.W, b.H + b.foot);
  if (!b.small) ORDER.forEach((j, c) => {
    const x = c * b.wide + (c > 7 ? 8 : 0);
    if (j === hid) { g.setLineDash([6, 4]); g.lineWidth = 2; g.strokeStyle = INK; g.strokeRect(x + 1, 1, b.wide - 4, b.H - 3); g.setLineDash([]); return; }
    for (let i = 0; i < N; i++) { g.fillStyle = shade(D.z[j][i]); g.fillRect(x, i * b.h, b.wide - 2, th); }
  });
  for (let i = 0; i < N; i++) {
    const y = i * b.h, p = Math.abs(s.a[i] - s.y[i]) * b.k, q = Math.abs(s.b[i] - s.y[i]) * b.k;
    [[s.a, b.g1], [s.y, b.act], [s.b, b.g3]].forEach(([v, x]) => { g.fillStyle = shade(v[i]); g.fillRect(x, y, b.s, th); });
    g.fillStyle = MISS; g.fillRect(b.l - p, y, p, th); g.fillRect(b.r, y, q, th);
  }
  const y = b.H + 13, k = b.z / .68; g.fillStyle = MISS; g.fillRect(b.l - s.e[0] * k, y, s.e[0] * k, 18); g.fillRect(b.r, y, s.e[1] * k, 18);
  g.strokeStyle = INK; g.lineWidth = 1.5; const Y = row * b.h - 2.5, p = Math.abs(s.a[row] - s.y[row]) * b.k + 4, q = Math.abs(s.b[row] - s.y[row]) * b.k + 4;
  g.strokeRect(b.l - p, Y, b.r + q - b.l + p, b.h + 4); if (!b.small) g.strokeRect(.75, Y, b.table - 1, b.h + 4);
}
const mix = (p, q, t) => ({ y: p.y.map((v, i) => v + (q.y[i] - v) * t), a: p.a.map((v, i) => v + (q.a[i] - v) * t), b: p.b.map((v, i) => v + (q.b[i] - v) * t), e: p.e.map((v, i) => v + (q.e[i] - v) * t) });
function go() {
  words(); const from = now || target(), to = target(); cancelAnimationFrame(frame);
  if (still) { now = to; return paint(now); }
  const t0 = performance.now(), step = t => { const u = Math.min(1, (t - t0) / 420), e = 1 - (1 - u) ** 3; now = u < 1 ? mix(from, to, Math.max(0, e)) : to; paint(now); if (u < 1) frame = requestAnimationFrame(step); };
  frame = requestAnimationFrame(step);
}
const pick = i => { i = Math.max(0, Math.min(N - 1, i)); if (i !== row) { row = i; read(); paint(now); } };
const at = e => pick(Math.floor((e.clientY - canvas.getBoundingClientRect().top) / box.h));
stage.addEventListener('pointermove', e => { if (e.pointerType !== 'touch') at(e); }); stage.addEventListener('click', at);
stage.addEventListener('keydown', e => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1, PageDown: 10, PageUp: -10, Home: -N, End: N }[e.key]; if (d) { e.preventDefault(); pick(row + d); } });

/* ---------- Figure 6: the leading factor against release date ---------- */
const svg = $('#dates'), ms = s => Date.parse(s + 'T12:00:00Z'); let spots = [], seen = 18;
function dates() {
  const W = svg.clientWidth, H = W < 480 ? 290 : 380, L = 34, R = 8, T = 8, B = 34, t0 = ms('2024-07-01'), t1 = ms('2026-07-01'), X = t => L + (t - t0) / (t1 - t0) * (W - L - R), Y = v => T + (210 - v) / 390 * (H - T - B);
  let s = ''; const text = (x, y, t, at = 'middle') => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${at}" font-size="17">${t}</text>`;
  [-1, 0, 1, 2].forEach(v => { s += `<path d="M${L} ${Y(v * 100).toFixed(1)}H${W - R}" stroke="${TRACK}" stroke-width="1"/>` + text(L - 10, Y(v * 100) + 5.5, minus(v), 'end'); });
  [['2024-07-01', 'July 2024', 'start'], ['2025-07-01', 'July 2025', 'middle'], ['2026-07-01', 'July 2026', 'end']].forEach(([d, l, a]) => { const x = X(ms(d)); s += `<path d="M${x.toFixed(1)} ${H - B}v6" stroke="${INK}" stroke-width="1.5"/>` + text(x, H - 8, l, a); });
  s += `<path d="M${L} ${H - B}H${W - R}" stroke="${INK}" stroke-width="1.5"/>`;
  spots = D.names.map((_, i) => [X(ms(D.dates[i])), Y(D.f1[i])]);
  s += spots.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="${BLUE}" stroke="${GROUND}" stroke-width="1"/>`).join('');
  s += `<path d="M${D.curve.map(([d, v]) => X(ms(d)).toFixed(1) + ' ' + Y(v).toFixed(1)).join('L')}" fill="none" stroke="${INK}" stroke-width="3"/><circle class="sel" r="8" fill="none" stroke="${INK}" stroke-width="2.5"/>`;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.height = H + 'px'; svg.innerHTML = s; who(seen);
}
function who(i) { seen = i; const c = svg.querySelector('.sel'); c.setAttribute('cx', spots[i][0]); c.setAttribute('cy', spots[i][1]); $('#who').innerHTML = `<b>${D.names[i]}</b>, ${day(D.dates[i])}, ${sd(D.f1[i])}`; }
const near = e => { const b = svg.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top; let k = 0, far = 1e9; spots.forEach(([a, c], i) => { const d = (a - x) ** 2 + (c - y) ** 2; if (d < far) { far = d; k = i; } }); if (far < 900 && k !== seen) who(k); };
svg.addEventListener('pointermove', e => { if (e.pointerType !== 'touch') near(e); }); svg.addEventListener('click', near);

/* ---------- start, resize, copy, loop ---------- */
function all() { measure(); if (!now) now = target(); paint(now); dates(); }
all(); words(); document.fonts && document.fonts.ready.then(all);
let w = innerWidth; addEventListener('resize', () => { if (innerWidth !== w) { w = innerWidth; all(); } });
$('.copy').addEventListener('click', async e => {
  const b = e.currentTarget, text = $('#bib').textContent; let ok = true;
  try { await navigator.clipboard.writeText(text); } catch { const r = document.createRange(); r.selectNodeContents($('#bib')); const s = getSelection(); s.removeAllRanges(); s.addRange(r); ok = document.execCommand('copy'); }
  b.textContent = ok ? 'Copied' : 'Press Ctrl+C to copy'; setTimeout(() => b.textContent = 'Copy BibTeX', 2200);
});
const v = $('#loop'), play = $('.play'), slim = matchMedia('(max-width:900px)'), say = () => play.textContent = v.paused ? 'Play' : 'Pause'; let mine = false;
const poster = () => v.poster = slim.matches ? 'media/poster-tall.jpg' : 'media/poster.jpg';
poster(); slim.addEventListener('change', () => { const go = !v.paused; poster(); v.load(); if (go) v.play().catch(() => {}); });
play.addEventListener('click', () => { mine = !v.paused; v.paused ? v.play() : v.pause(); }); v.addEventListener('play', say); v.addEventListener('pause', say);
if (still) { v.removeAttribute('autoplay'); v.pause(); mine = true; say(); }
else if ('IntersectionObserver' in window) new IntersectionObserver(([e]) => { if (e.isIntersecting) { if (!mine) v.play().catch(() => {}); } else v.pause(); }, { threshold: .15 }).observe(v);
})();
