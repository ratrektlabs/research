import * as T from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
const $ = s => document.querySelector(s), video = new URLSearchParams(location.search).has("video");
let D = JSON.parse($("#data").textContent), stamp = "";
const fmt = n => Math.round(n).toLocaleString("en-US"), dec = n => n.toLocaleString("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 }), esc = s => String(s).replace(/[&<>"]/g, c => "&#" + c.charCodeAt(0) + ";");
const HEX = { ai: 0xff6b35, random: 0x5a9bf0, local: 0x1fc0a4, start: 0xcfd1dc }, PALE = { ai: 0xffd9c2, random: 0xd3e6fc, local: 0xc8f3e9, start: 0xf3f3f8 }, NAME = { "gemma-4-e4b": "Gemma 4 E4B", "Qwen3.5-2B": "Qwen 2B", "Qwen3.5-4B": "Qwen 4B" };
const kind = r => r.mode === "random" ? "random" : r.mode === "local" ? "local" : "ai", model = m => String(m).replace(/-(it-)?(chat-)?(mlx-)?(OptiQ-)?4bit/, "");
const group = r => r.mode === "random" ? "Random changes" : r.mode === "local" ? NAME[model(r.model)] || model(r.model) : "Claude";
const last = r => r.gens.at(-1), ai = () => D.runs.find(r => kind(r) === "ai");
const groups = () => { const g = {}; for (const r of D.runs) (g[group(r)] ??= []).push(r); return g; }, median = a => { a = [...a].sort((x, y) => x - y); const m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; };

// ---------- the three stories. A lane runs its 6 s recording from second `at`, `rate` times faster.
const STORIES = [
  { tab: "Evolution", h: "An AI taught this robot to walk", len: 21, gap: 150,
    lanes: () => ai().gens.map((g, i) => ({ key: g.replay, kind: g.gen === 1 ? "start" : "ai", name: `Gen ${g.gen}`, at: i * 1.55, rate: 3 })),
    sub: (ls, t) => { const i = Math.min(ls.length - 1, Math.floor(t / 1.55)); return t > 16.5 ? "Ten generations, in simulation, with ideal motors." : `Generation ${i + 1} of ${ls.length}`; }, tag: (l, t, ls) => t > 16.5 ? l === ls[0] || l === ls.at(-1) || l === ls[4] : l === ls[Math.min(ls.length - 1, Math.floor(t / 1.55))] },
  { tab: "Reality check", h: "Give it realistic motors and the speed is gone", len: 9.5, gap: 260,
    lanes: () => [{ key: last(ai()).replay, kind: "start", name: "Ideal motors", at: .4, rate: 1 }, { key: ai().strict_replay, kind: "ai", name: "Realistic motors", at: .4, rate: 1 }],
    sub: () => "Same robot. Real motors get weaker the faster they turn.", tag: () => true, focus: 1 },
  { tab: "It learned", h: "This small AI got better by keeping its best robots", len: 9.5, gap: 210,
    lanes: () => D.learned.map(x => ({ key: x.replay, kind: x.arm === "start" ? "start" : "local", name: { start: "Starting robot", edit: "AI without saved robots", edit_lib: "AI with its saved robots" }[x.arm], at: .4, rate: 1 })),
    sub: () => "Typical runs on a new task: flat floor, 100 g load, realistic motors.", tag: () => true }];
const S = { i: 0, t: 0, play: !video, free: false };

// ---------- scene (Z up, mm, same axes as the simulator): a lit cutting mat in a dark workshop
const stage = $("#stage"), gl = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" });
gl.shadowMap.enabled = true; gl.shadowMap.type = T.PCFShadowMap; gl.toneMapping = T.NeutralToneMapping; gl.toneMappingExposure = 1.05; gl.setPixelRatio(video ? 1 : Math.min(devicePixelRatio, 2)); stage.prepend(gl.domElement);
const scene = new T.Scene(); scene.background = new T.Color(0x1a1a2e); scene.fog = new T.Fog(0x1a1a2e, 3000, 9000);
const cam = new T.PerspectiveCamera(30, 2, 10, 20000); cam.up.set(0, 0, 1);
scene.add(new T.HemisphereLight(0xf2f4ff, 0x2a2e40, .95));
const key = new T.SpotLight(0xfff0e0, 2.6, 0, .62, .75, 0); key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.camera.near = 500; key.shadow.camera.far = 9000; key.shadow.bias = -.0003; key.shadow.normalBias = 2; scene.add(key, key.target);
const rim = new T.DirectionalLight(0xffffff, .5); rim.position.set(-600, 1400, 700); scene.add(rim);
const orbit = new OrbitControls(cam, gl.domElement); orbit.enableZoom = false; orbit.enablePan = false; orbit.enabled = !video; orbit.addEventListener("start", () => { S.free = true; });
const ground = new T.Mesh(new T.PlaneGeometry(40000, 40000), new T.MeshBasicMaterial({ color: 0x1a1a2e, toneMapped: false, fog: false })); ground.position.z = -7; ground.receiveShadow = true; scene.add(ground);
function matTexture(w, h) {
  const s = 1.5, c = document.createElement("canvas"); c.width = w * s; c.height = h * s; const g = c.getContext("2d"); g.fillStyle = "#34405e"; g.fillRect(0, 0, c.width, c.height);
  for (const [n, a, lw] of [[20, .07, 1], [100, .32, 2]]) { g.strokeStyle = `rgba(214,218,255,${a})`; g.lineWidth = lw; g.beginPath(); for (let x = 0; x <= w; x += n) { g.moveTo(x * s, 0); g.lineTo(x * s, h * s); } for (let y = 0; y <= h; y += n) { g.moveTo(0, y * s); g.lineTo(w * s, y * s); } g.stroke(); }
  g.fillStyle = "#ffffff"; g.font = `650 ${58 * s}px system-ui`; g.textAlign = "center"; for (const m of [0, .5, 1, 1.5, 2]) g.fillText(m ? `${String(m)} m` : "0", (300 + m * 1000) * s, (h - 34) * s);
  g.fillRect(300 * s - 4, 40 * s, 8, (h - 150) * s); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 16; return t;
}
let mat; function setMat(half) { if (mat) { scene.remove(mat); mat.geometry.dispose(); mat.material[4].map.dispose(); } const w = 2500, h = Math.round((half * 2 + 260) / 100) * 100, top = new T.MeshStandardMaterial({ map: matTexture(w, h), roughness: .8, fog: false }), side = new T.MeshStandardMaterial({ color: 0x2b3450 }); mat = new T.Mesh(new T.BoxGeometry(w, h, 7), [side, side, side, side, top, side]); mat.position.set(w / 2 - 300, -30, -3.6); mat.receiveShadow = true; scene.add(mat); }

// ---------- robots from recorded motion
const packed = {}, qa = new T.Quaternion(), qb = new T.Quaternion(), v3 = new T.Vector3(), clamp = (x, a, b) => Math.min(b, Math.max(a, x));
function decode(k) { if (!packed[k]) { const b = atob(D.replays[k].poses), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); packed[k] = new Int16Array(u.buffer); } return packed[k]; }
let lanes = [], half = 0;
function build() {
  for (const l of lanes) { scene.remove(l.g); l.tag.remove(); l.g.traverse(o => { o.geometry?.dispose(); o.material?.dispose?.(); }); }
  const st = STORIES[S.i], list = st.lanes(); half = (list.length - 1) / 2 * st.gap; setMat(half);
  lanes = list.map((l, i) => {
    const R = D.replays[l.key], P = decode(l.key), n = R.bodies.length, g = new T.Group(); l.y = half - i * st.gap; g.position.y = l.y;
    const M = (c, r = .45) => new T.MeshStandardMaterial({ color: c, roughness: r }), main = M(l.kind === "ai" ? 0xff5f10 : HEX[l.kind], .7), dark = M(0x3a3a58, .5), pale = M(PALE[l.kind]);
    const parts = R.bodies.map((id, j) => { const [x, y, z] = R.sizes[j], m = new T.Mesh(new RoundedBoxGeometry(x, y, z, 3, id === "body" ? 6 : 2.2), id === "body" ? main : id.startsWith("thigh") ? dark : pale); m.castShadow = m.receiveShadow = true; m.position.set(...R.at[j]);
      if (id === "body") { const f = new T.Mesh(new RoundedBoxGeometry(6, y * .62, 9, 2, 2), dark); f.position.set(x / 2, 0, 1); m.add(f); for (const s of [-1, 1]) { const e = new T.Mesh(new T.SphereGeometry(3, 16, 12), new T.MeshBasicMaterial({ color: 0xffffff, toneMapped: false })); e.position.set(x / 2 + 3, s * y * .16, 1.5); m.add(e); } }
      const piv = new T.Group(); piv.add(m); g.add(piv); return piv; });
    const C = [], v = new Float32Array(R.frames * 6), ix = [];
    for (let f = 0; f < R.frames; f++) { const o = f * n * 7; qa.set(P[o + 3], P[o + 4], P[o + 5], P[o + 6]).normalize(); v3.set(...R.at[0]).applyQuaternion(qa); const a = v3.x + P[o] / 10, b = v3.y + P[o + 1] / 10; C.push([a, b]); v.set([a, b - 9, .6, a, b + 9, .6], f * 6); if (f) { const c = f * 2; ix.push(c - 2, c, c - 1, c, c + 1, c - 1); } }
    const tg = new T.BufferGeometry(); tg.setAttribute("position", new T.BufferAttribute(v, 3)); tg.setIndex(ix); const trail = new T.Mesh(tg, new T.MeshBasicMaterial({ color: HEX[l.kind], side: T.DoubleSide, toneMapped: false })); trail.frustumCulled = false; g.add(trail);
    const tag = document.createElement("div"); tag.className = "tag"; tag.style.setProperty("--c", "#" + HEX[l.kind].toString(16).padStart(6, "0")); stage.append(tag); scene.add(g); return { ...l, R, P, n, g, parts, C, trail, tag };
  });
}
const local = (l, t) => clamp((t - l.at) * l.rate, 0, 6);
function xAt(l, t) { const f = clamp(t / l.R.dt, 0, l.R.frames - 1), a = Math.floor(f), b = Math.min(a + 1, l.R.frames - 1); return l.C[a][0] + (l.C[b][0] - l.C[a][0]) * (f - a); }
const gone = (l, t) => Math.max(0, xAt(l, local(l, t)) - l.C[0][0]);
function pose(l, t) { const f = clamp(t / l.R.dt, 0, l.R.frames - 1), a = Math.floor(f), b = Math.min(a + 1, l.R.frames - 1), u = f - a, P = l.P;
  l.parts.forEach((m, j) => { const o = (a * l.n + j) * 7, p = (b * l.n + j) * 7; m.position.set(...[0, 1, 2].map(c => (P[o + c] * (1 - u) + P[p + c] * u) / 10)); qa.set(P[o + 3], P[o + 4], P[o + 5], P[o + 6]).normalize(); qb.set(P[p + 3], P[p + 4], P[p + 5], P[p + 6]).normalize(); m.quaternion.slerpQuaternions(qa, qb, u); }); l.trail.geometry.setDrawRange(0, a * 6); }
const smooth = (f, t, w) => { let s = 0; for (let k = -8; k <= 8; k++) s += f(Math.max(0, t + k * w / 8)); return s / 17; };

function renderAt(t) {
  const w = stage.clientWidth, h = stage.clientHeight, pr = gl.getPixelRatio(), st = STORIES[S.i];
  if (gl.domElement.width !== Math.floor(w * pr) || gl.domElement.height !== Math.floor(h * pr)) { gl.setSize(w, h, false); cam.aspect = w / h; cam.setViewOffset(w, h, w > h ? -w * .05 : 0, -h * (w > h ? .15 : .1), w, h); }
  for (const l of lanes) { pose(l, local(l, t)); l.g.visible = S.i !== 0 || t >= l.at - .05; }
  const reach = smooth(u => Math.max(0, ...lanes.map(l => gone(l, u))), t, 1.2), front = S.i === 0 ? smooth(u => lanes[clamp(Math.floor(u / 1.55), 0, lanes.length - 1)].y, t, 1.2) : -half, tall = cam.aspect < 1;
  if (!S.free) {                                  // closest view that keeps start line and robots clear of the headline
    const x1 = Math.max(reach, 260) + 130, pts = [[-110, half + 40], [-110, front - 60], [x1, front - 70], [Math.min(x1, 400), half + 40]], az = .42 + .05 * Math.sin(t * .22), mx = x1 / 2 - 40, my = (half + front) / 2;
    const place = d => { cam.position.set(mx + d * Math.sin(az) * .82, my - d * Math.cos(az) * .82, d * .46); cam.lookAt(mx, my, 20); cam.updateMatrixWorld(); }; let lo = 350, hi = 12000;
    for (let i = 0; i < 22; i++) { const d = (lo + hi) / 2; place(d); pts.every(([x, y]) => { v3.set(x, y, 60).project(cam); return Math.abs(v3.x) < .92 && v3.y > -.7 && v3.y < (tall ? .08 : v3.x < -.1 ? .1 : .6); }) ? hi = d : lo = d; } place(hi); orbit.target.set(mx, my, 20); scene.fog.near = hi * 1.25; scene.fog.far = hi * 3.2;
  } else orbit.update();
  key.target.position.set(orbit.target.x, orbit.target.y, 0); key.position.set(orbit.target.x - 900, orbit.target.y - 700, 4200); gl.render(scene, cam);
  const used = []; for (const l of [...lanes].reverse()) { v3.set(xAt(l, local(l, t)), l.y, 130).project(cam); const on = l.g.visible && st.tag(l, t, lanes) && Math.abs(v3.x) < 1.1 && Math.abs(v3.y) < 1; l.tag.style.display = on ? "" : "none"; if (!on) continue;
    const mm = gone(l, t), s = `${esc(l.name)}<b>${mm >= 1000 ? (mm / 1000).toFixed(2) + " m" : dec(mm / 10) + " cm"}</b>`; if (l.s !== s) l.tag.innerHTML = l.s = s; const bw = l.tag.offsetWidth, bh = l.tag.offsetHeight, X = clamp((v3.x + 1) / 2 * w - bw / 2, 8, w - bw - 8); let Y = (1 - v3.y) / 2 * h - bh; for (const u of used) if (X < u.X + u.bw && X + bw > u.X && Y + bh + 4 > u.Y && Y < u.Y + bh) Y = u.Y - bh - 4; used.push({ X, Y, bw }); l.tag.style.transform = `translate(${X}px,${Y}px)`; }
  const mm = S.i === 0 ? gone(lanes[clamp(Math.floor(t / 1.55), 0, lanes.length - 1)], t) : gone(lanes[st.focus ?? lanes.length - 1], t), big = mm >= 1000 ? `${(mm / 1000).toFixed(2)}<small>metres</small>` : `${dec(mm / 10)}<small>cm</small>`;
  if ($("#big").innerHTML !== big) $("#big").innerHTML = big; const sub = st.sub(lanes, t); if ($("#sub").textContent !== sub) $("#sub").textContent = sub;
}
function go(i) { S.i = i; S.t = 0; S.free = false; build(); $("#hero h1").textContent = STORIES[i].h; [...$("#tabs").children].forEach((b, j) => { b.setAttribute("aria-pressed", j === i); b.querySelector("i").style.width = "0"; }); }

// ---------- the model's notes: the small part of Markdown it uses, escaped first
const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\*(\S(?:.*?\S)?)\*/g, "<em>$1</em>").replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*/g, "").replace(/\b([a-z]+_[a-z]+)\b(?![^<]*<\/code>)/g, "<code>$1</code>");
function notesHtml(text) {
  let h = "", item = null; const flush = () => { if (item) h += `<div class="rule"><span>${item.n}</span><b>${inline(item.title)}</b><div>${item.body.join("")}</div></div>`; item = null; };
  for (const raw of text.split("\n")) { const s = raw.trim(); let m; if (!s) continue;
    if (m = s.match(/^(?:\*\*)?(\d+)\.\s+(.*)$/)) { flush(); let r = m[2]; if (/^\*\*\d/.test(s)) r = "**" + r; const t = r.match(/^\*\*(.+?)\*\*:?\s*(.*)$/); item = { n: m[1], title: (t ? t[1] : "").replace(/:$/, ""), body: [] }; const b = t ? t[2] : r; if (b) item.body.push(`<p>${inline(b)}</p>`); }
    else if (m = s.match(/^[-*]\s+(.*)$/)) { const p = `<p class="sub">${inline(m[1])}</p>`; item ? item.body.push(p) : h += p; }
    else if (m = s.match(/^#+\s*(.*)$/) || s.match(/^\*\*([^*]+)\*\*:?$/)) { flush(); h += `<h3>${inline(m[1].replace(/:$/, ""))}</h3>`; }
    else { const p = `<p>${inline(s)}</p>`; if (/^\*\*/.test(s)) flush(); item ? item.body.push(p) : h += p; } }
  flush(); return h;
}

// ---------- charts and tables
const ICON = { pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1.2"/><rect x="14" y="5" width="4" height="14" rx="1.2"/></svg>', play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.6v12.8c0 .8.9 1.3 1.6.9l10-6.4c.6-.4.6-1.4 0-1.8l-10-6.4C8.900 4.300 8 4.800 8 5.600z"/></svg>' };
const CSSV = { ai: "--ai", random: "--rnd", local: "--loc" }, dotc = c => `<i class="key" style="background:var(${c})"></i>`;
const toggle = (id, list) => `<div class="seg" role="group" aria-label="View">${list.map(([k, l]) => `<button data-v="${id}:${k}" aria-pressed="${view[id] === k}">${l}</button>`).join("")}</div>`;
const pills = (name, list, cur) => `<div class="pick">${list.map(([k, l]) => `<button data-${name}="${k}" aria-pressed="${String(k) === cur}">${esc(l)}</button>`).join("")}</div>`;
// one row per method, one dot per run, a bar at the median; log-like axis so 5 and 1,500 both stay readable
function dots(rows) {
  const top = Math.max(10, ...rows.flatMap(r => r.runs.map(x => x.v))), T = [0, 10, 30, 100, 300, 1000, 3000], mx = T.find(x => x >= top) || top, X = v => Math.log1p(Math.max(0, v) / 10) / Math.log1p(mx / 10) * 100, tk = T.filter(x => x <= mx);
  return `<div class="dots"><div class="ax"><span></span><div>${tk.map(x => `<em style="left:${X(x)}%">${fmt(x)}</em>`).join("")}</div><b>Median</b></div>${rows.map(r => { const m = median(r.runs.map(x => x.v)); return `<div class="row"><span>${dotc(r.c)}${named(r.name, r.tip)}</span><div>${tk.map(x => `<u style="left:${X(x)}%"></u>`).join("")}<s style="left:${X(m)}%;background:var(${r.c})"></s>${r.runs.map((x, i) => `<i tabindex="0" style="left:${X(x.v)}%;margin-top:${(i - (r.runs.length - 1) / 2) * Math.min(7, 40 / Math.max(1, r.runs.length - 1)) - 6}px;background:var(${r.c})" data-tip="${esc(`${r.name}, ${x.l}|${x.v < 1 ? `${dec(x.v)} points. Its best robot fell or barely moved.` : `${fmt(x.v)} points, or roughly ${dec(x.v / 10)} cm in 6 seconds.`} ${x.more || ""}`)}"></i>`).join("")}</div><b>${fmt(m)}</b></div>`; }).join("")}</div>`;
}
// rows: [[html label, ...numbers]]; the best value of each scored column is highlighted
function grid(head, rows, { best = [], f = {}, bar = [] } = {}) {
  const mx = head.map((_, j) => Math.max(...rows.map(r => typeof r[j] === "number" ? r[j] : -1)));
  return `<div class="tbl"><table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.map((v, j) => { if (!j) return `<td>${v}</td>`; if (typeof v !== "number") return `<td class="nil">${v ?? "–"}</td>`; const s = (f[j] || fmt)(v); return `<td class="${best.includes(j) && v === mx[j] && v > 0 ? "top" : v === 0 ? "nil" : ""}">${bar.includes(j) ? `<span class="mini"><i style="width:${mx[j] > 0 ? v / mx[j] * 100 : 0}%"></i></span>` : ""}${s}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const tip = document.createElement("div"); tip.id = "tip"; tip.hidden = true; document.body.append(tip);
const showTip = e => { const el = e.target.closest?.("[data-tip]"); if (!el) return void (tip.hidden = true); const [h, ...x] = el.dataset.tip.split("|"); tip.innerHTML = `<b>${esc(h)}</b>${x.length ? `<span>${esc(x.join("|"))}</span>` : ""}`; tip.hidden = false; const b = el.getBoundingClientRect(); tip.style.left = clamp(b.left + b.width / 2 - tip.offsetWidth / 2, 8, innerWidth - tip.offsetWidth - 8) + "px"; const up = b.top - tip.offsetHeight - 10; tip.style.top = (up > 8 ? up : b.bottom + 10) + "px"; };
addEventListener("keydown", e => { if (e.key === "Escape") tip.hidden = true; });
const info = x => `<button class="info" type="button" data-tip="${esc(x)}" aria-label="${esc(x.replace("|", ": "))}">?</button>`, named = (n, x) => x ? `<span class="has" tabindex="0" data-tip="${esc(n + "|" + x)}">${esc(n)}</span>` : esc(n);
for (const ev of ["pointerover", "focusin", "click"]) document.addEventListener(ev, showTip); addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

// ---------- how it works: two loops, every part can be picked
const PARTS = {
  ai: ["The AI", "", "A small open model, Qwen 3.5 with 4 billion parameters, running on one laptop. It studies the results so far and draws up four new robots. Each robot is 14 numbers, such as leg length, step speed and how far the joints swing."],
  sim: ["The test track", "Locked", "A physics simulator. Each robot is built five times with slightly different sizes and gets 6 seconds to walk. Distance earns points and a fall scores zero. The AI cannot change this part, so it cannot win by bending the rules."],
  notes: ["Notes", "Tested: no clear gain", "After each practice task the AI rewrites its own notebook, then takes it along to new tasks. Over five rounds the notes made no clear difference."],
  method: ["Way of working", "Tested: fewer falls", "What the AI gets to see, and how much it may change at once. It now adjusts its best robot instead of starting over. Its robots fall far less often. We made this change ourselves. Later, the AI should make changes like this on its own."],
  skills: ["Saved robots", "Tested: it helped", "The AI keeps the best robot from each practice task and tries it first on a new one. On unseen tasks this raised its scores by about half."],
  train: ["Training", "Not started", "Teaching the model with its own best attempts. This is the only step that would change the model itself. So far it is exactly as we downloaded it."] };
let part = "ai";
function arch() {
  const LOCK = (x, y) => `<path transform="translate(${x} ${y}) scale(.8)" fill="#b4b6c8" d="M7 10V8a5 5 0 0 1 10 0v2h1a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1zm2 0h6V8a3 3 0 0 0-6 0z"/>`;
  const BOT = (x, y, c) => `<g transform="translate(${x} ${y})" stroke="${c}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" fill="none"><rect x="0" y="0" width="54" height="15" rx="5" fill="${c}" stroke="none"/><path d="M8 16 4 40M20 16l4 24M34 16l-4 24M46 16l4 24"/></g>`;
  const node = (k, x, y, w, h, body, fill = "#2d2d4d") => `<g class="n" role="button" tabindex="0" data-p="${k}" aria-pressed="${part === k}" aria-label="${PARTS[k][0]}${PARTS[k][1] ? ", " + PARTS[k][1] : ""}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="14" fill="${part === k ? "#ff6b35" : fill}" stroke="${part === k ? "#fff" : "#55557a"}" stroke-width="2"/>${body}</g>`;
  const ink = k => part === k ? ' style="fill:#1a1a2e"' : "", tx = (x, y, s, z, w, k, x2 = "") => `<text x="${x}" y="${y}" font-size="${z}" font-weight="${w}" text-anchor="middle"${k ? ink(k) : ""} ${x2}>${s}</text>`;
  const slot = (k, x, y, w, h, z) => { const st = { notes: "No clear gain", method: "Fewer falls", skills: "It helped", train: "Not started" }[k]; return node(k, x, y, w, h, tx(x + w / 2, y + h / 2 - 4, PARTS[k][0], z, 700, k) + tx(x + w / 2, y + h / 2 + 18, st, 14, 500, k, part === k ? "" : `style="fill:${k === "skills" ? "#ffb394" : "#b4b6c8"}"`)); };
  const dot = (d, c, s, b = 0) => `<circle class="mv" r="5" fill="${c}"><animateMotion dur="${s}s" begin="${b}s" repeatCount="indefinite" path="${d}"/></circle>`;
  const defs = id => `<defs>${[["w", "#fff"], ["o", "#ff6b35"]].map(([n, c]) => `<marker id="${id}${n}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M1 1 9 5 1 9" fill="none" stroke="${c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></marker>`).join("")}</defs>`;
  const line = (d, c, m) => `<path d="${d}" fill="none" stroke="${c}" stroke-width="3" stroke-linecap="round" marker-end="url(#${m})"/>`;
  const W1 = "M284 100H708", W2 = "M716 164H292", WO = "M880 206V310Q880 334 856 334H144Q120 334 120 310V214";
  const wide = `<svg class="wide" viewBox="0 0 1000 408" role="group" aria-label="Diagram of the two loops">${defs("d")}${line(W1, "#fff", "dw")}${line(W2, "#fff", "dw")}${line(WO, "#ff6b35", "do")}${dot(W1, "#fff", 3)}${dot(W2, "#fff", 3, 1.5)}${dot(WO, "#ff6b35", 8)}
${tx(500, 84, "four new robots", 16, 500)}${tx(500, 139, "Loop 1: a better robot", 21, 700)}${tx(500, 192, "scores", 16, 500)}${tx(500, 262, "Loop 2: a better AI", 21, 700, "", 'style="fill:#ff8a5c"')}
${node("ai", 60, 60, 220, 144, BOT(143, 84, part === "ai" ? "#1a1a2e" : "#ff6b35") + tx(170, 164, "The AI", 23, 700, "ai") + tx(170, 187, "designs robots", 15, 500, "ai"))}
${node("sim", 720, 60, 220, 144, `<g fill="none" stroke="${part === "sim" ? "#1a1a2e" : "#8fb8ff"}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M762 124h136M762 124v-12M796 124v-8M830 124v-8M864 124v-8M898 124V82l-24 9 24 10"/></g>` + tx(830, 164, "The test track", 23, 700, "sim") + tx(830, 187, "locked for the AI", 15, 500, "sim"))}
${["notes", "method", "skills", "train"].map((k, i) => slot(k, 152 + i * 178, 292, 162, 84, 19)).join("")}</svg>`;
  const T1 = "M140 142V244", T2 = "M210 250V148", T3 = "M175 336V388", TO = "M312 470H322Q334 470 334 458V112Q334 100 322 100H284";
  const tall = `<svg class="tall" viewBox="0 0 350 592" role="group" aria-label="Diagram of the two loops">${defs("m")}${line(T1, "#fff", "mw")}${line(T2, "#fff", "mw")}${line(T3, "#ff6b35", "mo")}${line(TO, "#ff6b35", "mo")}${dot(T1, "#fff", 2.4)}${dot(T2, "#fff", 2.4, 1.2)}${dot(TO, "#ff6b35", 5)}
${tx(175, 34, "Loop 1: a better robot", 18, 700)}<text x="126" y="200" font-size="15" text-anchor="end">four robots</text><text x="224" y="200" font-size="15">scores</text><text x="158" y="368" font-size="18" font-weight="700" text-anchor="end" style="fill:#ff8a5c">Loop 2: better AI</text>
${node("ai", 70, 54, 210, 86, tx(175, 94, "The AI", 21, 700, "ai") + tx(175, 118, "designs robots", 15, 500, "ai"))}${node("sim", 70, 252, 210, 86, tx(175, 292, "The test track", 21, 700, "sim") + tx(175, 316, "locked for the AI", 15, 500, "sim"))}
${["notes", "method", "skills", "train"].map((k, i) => slot(k, 14 + i % 2 * 154, 396 + (i >> 1) * 90, 144, 78, 17)).join("")}</svg>`;
  const [n, s, d] = PARTS[part]; $("#arch").innerHTML = wide + tall + `<div class="about" aria-live="polite"><div><b>${n}</b>${s ? `<span>${s}</span>` : ""}</div><p>${d}</p></div>`;
}
const pickPart = e => { const g = e.target.closest?.("[data-p]"); if (!g || e.type === "keydown" && e.key !== "Enter" && e.key !== " ") return; e.preventDefault(); part = g.dataset.p; const c = g.closest("svg").classList[0]; arch(); $(`#arch .${c} [data-p="${part}"]`).focus({ preventScroll: true }); };
$("#arch").onclick = pickPart; $("#arch").onkeydown = pickPart;

// ---------- live experiment
const ARMS = { none: ["AI without notes", "--loc", .5, "The same small AI, starting every task with an empty page."], notes: ["AI with its notes", "--loc", 1, "The AI takes along the notebook it wrote during four practice tasks."], wrong_notes: ["AI with scrambled notes", "--loc", .5, "A control. Same notebook, but with part names swapped and advice reversed. If this does as well as real notes, their content is not what matters."], random: ["Random changes", "--rnd", 1, "No AI. Change one to four numbers of the best robot at random and keep the winner."], random_warm: ["Random changes, head start", "--rnd", .6, "No AI. Same as random changes, but it starts from the best robot that random search found during practice."] };
let who = 0, view = { live: "chart", small: "chart", way: "chart", lib: "chart" }, task = "all", wtask = "all", ltask = "all", cond = "flat", gen = 10;
const TDESC = { u1_heavy: "Flat floor, carrying 120 g.", u2_downhill: "A 5 degree slope down, normal grip.", u3_ice: "Flat floor with very little grip.", u4_weak_uphill: "A 4 degree slope up with weaker motors." };
const TASK = { u1_heavy: "120 g load", u2_downhill: "Downhill", u3_ice: "Very slippery", u4_weak_uphill: "Uphill, weak motors" };
function live() {
  const M = D.memory || [], el = $("#live"); if (!M.length) return; const L = M.filter(x => x.arm === "learn"), X = M.filter(x => x.arm !== "learn" && x.task[0] === "u"), pct = (a, n) => Math.min(100, a.reduce((s, x) => s + x.done, 0) / n * 100), pl = pct(L, 200), px = pct(X, 1000), fin = pl >= 100 && px >= 100;
  const T4 = ["u1_heavy", "u2_downhill", "u3_ice", "u4_weak_uphill"], get = (a, t, s) => X.find(x => x.arm === a && x.task === t && x.seed === s && x.done === 10), seeds = [0, 1, 2, 3, 4].filter(s => T4.every(t => Object.keys(ARMS).every(a => get(a, t, s))));
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length, runsOf = (a, t) => X.filter(x => x.arm === a && x.task === t && x.done === 10).sort((p, q) => p.seed - q.seed);
  let res = `<p class="wait">Test results appear here once the first full round is done. No conclusion yet.</p>`;
  if (seeds.length) { const ref = Object.fromEntries(T4.map(t => [t, mean(seeds.map(s => get("random", t, s).best))])), v = Object.keys(ARMS).map(a => [a, 2 ** mean(seeds.flatMap(s => T4.map(t => Math.log2((get(a, t, s).best + 10) / (ref[t] + 10)))))]), mx = Math.max(...v.map(x => x[1]));
    const bars = `<div class="bars">${v.map(([a, x]) => `<div><span>${named(ARMS[a][0], ARMS[a][3])}</span><div class="t" tabindex="0" data-tip="${esc(`${ARMS[a][0]}: ${x.toFixed(2)}x|Typical score over ${seeds.length * 4} runs (4 new tasks, ${seeds.length} rounds each). 1x is the average score of random changes, so ${x < 1 ? `this is ${Math.round((1 - x) * 100)}% lower` : `this is ${x.toFixed(1)} times as high`}.`)}"><i style="width:${x / mx * 80}%;background:var(${ARMS[a][1]});opacity:${ARMS[a][2]}"></i><em style="left:calc(${x / mx * 80}% + 10px)">${x.toFixed(2)}x</em></div></div>`).join("")}</div>`;
    const rows = Object.entries(ARMS).map(([a, [n, c, , d]]) => ({ name: n, c, tip: d, runs: task === "all" ? [] : runsOf(a, task).map(x => ({ v: x.best, l: `round ${x.seed + 1}`, more: `Best of ${x.robots + 1} robots; ${x.fell} of the ${x.robots} new ones fell every time.` })) }));
    const cap = task === "all" ? `Typical score, where 1x is the average of random changes ${info("How to read this|A robot scores one point per millimetre walked, minus half its sideways drift. We compare each run with the average of random changes on the same task, then take the geometric mean, so one lucky run cannot dominate.")}` : `${TDESC[task]} One dot per round, bar at the median ${info("How to read this|Points are roughly millimetres walked in 6 seconds. The scale is compressed on the right, so that 10 and 1,000 both fit.")}`;
    const md = (a, t) => median(runsOf(a, t).map(x => x.best)), table = () => `<p class="capt">Median score of ${seeds.length} rounds. Best in each column highlighted.</p>` + grid(["Method", ...T4.map(k => named(TASK[k], TDESC[k]))], Object.entries(ARMS).map(([a, [n, c, , x]]) => [dotc(c) + named(n, x), ...T4.map(t => md(a, t))]), { best: [1, 2, 3, 4] });
    res = `<div class="ctl">${view.live === "chart" ? pills("t", [["all", "All tasks"], ...Object.entries(TASK)], task) : "<span></span>"}${toggle("live", [["chart", "Chart"], ["table", "Table"]])}</div>${view.live === "table" ? table() : `<p class="capt">${cap}</p>${task === "all" ? bars : dots(rows)}`}${fin ? "" : `<p class="dim">${seeds.length} of 5 rounds complete, so this can still change.</p>`}`; }
  el.innerHTML = `<h2>${fin ? "So we let it take notes. It did not get better." : "Running now: can an AI get better by keeping its own notes?"}</h2><p class="lead">Five copies of the AI practised on four tasks and wrote down what they learned. Then each faced four new tasks, with and without its notes.</p>${fin ? "" : `<div class="steps"><div><i style="width:${pl}%"></i></div><div><i style="width:${px}%"></i></div><span><b>Training</b> ${Math.floor(pl)}%</span><span><b>Test</b> ${Math.floor(px)}%</span></div>`}${res}`;
  findings(fin, T4, get);
}

// ---------- experiment 2: adjust the best robot instead of drawing a new one
const WARM = { rewrite: ["AI, starting over", "--loc", .5, "The old way. The AI draws four whole new robots each time."], edit: ["AI, adjusting its best", "--loc", 1, "The new way. The AI may change one to four numbers of its best robot."], random: ["Random changes", "--rnd", 1, "No AI. Change one to four numbers of the best robot at random and keep the winner."] };
const WTASK = { v1_smooth_load: ["Smooth floor", "A smooth, flat floor, carrying 90 g."], v2_slick_downhill: ["Slick downhill", "A 3 degree slope down with little grip."], v3_loaded_uphill: ["Loaded uphill", "A 2 degree slope up, carrying 40 g."], v4_weak_load: ["Weak motors", "Flat floor with good grip and weaker motors, carrying 80 g."] };
const wsum = (a, k) => (D.way || []).filter(x => x.arm === a).reduce((s, x) => s + x[k], 0);
function way() {
  const W = D.way || [], el = $("#way"), TK = Object.keys(WTASK); if (W.length < 120) { el.innerHTML = ""; return; } const mean = a => a.reduce((x, y) => x + y, 0) / a.length, of = (a, t) => W.filter(x => x.arm === a && x.task === t).sort((p, q) => p.seed - q.seed);
  const ref = Object.fromEntries(TK.map(t => [t, mean(of("random", t).map(x => x.best))])), v = Object.keys(WARM).map(a => [a, 2 ** mean(TK.flatMap(t => of(a, t).map(x => Math.log2((x.best + 10) / (ref[t] + 10)))))]), mx = Math.max(...v.map(x => x[1]));
  const trio = (h, k, f, top, say) => `<div><h3>${h}</h3><div class="fell">${Object.entries(WARM).map(([a, [n, c, o]]) => { const n0 = wsum(a, "robots"), x = wsum(a, k) / n0; return `<div tabindex="0" data-tip="${esc(`${n}: ${f(x)}|${say(wsum(a, k), n0)}`)}"><span>${n}</span><b>${f(x)}</b><u><i style="width:${x / top * 100}%;background:var(${c});opacity:${o}"></i></u></div>`; }).join("")}</div></div>`, pc = x => Math.round(x * 100) + "%";
  const bars = `<div class="bars">${v.map(([a, x]) => `<div><span>${named(WARM[a][0], WARM[a][3])}</span><div class="t" tabindex="0" data-tip="${esc(`${WARM[a][0]}: ${x.toFixed(2)}x|Typical score over 40 runs (4 new tasks, 10 rounds each). 1x is the average score of random changes. A few lucky runs lift that average, so even random changes typically land below 1x.`)}"><i style="width:${x / mx * 80}%;background:var(${WARM[a][1]});opacity:${WARM[a][2]}"></i><em style="left:calc(${x / mx * 80}% + 10px)">${x.toFixed(2)}x</em></div></div>`).join("")}</div>`;
  const rows = () => Object.entries(WARM).map(([a, [n, c, , d]]) => ({ name: n, c, tip: d, runs: of(a, wtask).map(x => ({ v: x.best, l: `round ${x.seed + 1}`, more: `Best of ${x.robots + 1} robots; ${x.fell} of the ${x.robots} new ones fell every time.` })) }));
  const table = () => `<p class="capt">Median score of 10 rounds. Best in each column highlighted.</p>` + grid(["Method", ...TK.map(k => named(...WTASK[k]))], Object.entries(WARM).map(([a, [n, c, , x]]) => [dotc(c) + named(n, x), ...TK.map(t => median(of(a, t).map(q => q.best)))]), { best: [1, 2, 3, 4] });
  const cap = wtask === "all" ? `Typical score, where 1x is the average of random changes ${info("Why this is not proven|Across 10 rounds the new way beat random changes in 22 of 40 runs. The true gain could be anywhere from about 20% lower to 50% higher. We set the rule beforehand: no clear gap, no win.")}` : `${WTASK[wtask][1]} One dot per round, bar at the median ${info("How to read this|Points are roughly millimetres walked in 6 seconds. The scale is compressed on the right, so that 10 and 1,000 both fit.")}`;
  el.innerHTML = `<h2>A new way of working cut the falls by more than half</h2><p class="lead">The AI used to draw every robot from scratch. Now it may only adjust its best one. We tried both on four new tasks, ten rounds each.</p>
<div class="shift">${trio("Robots that always fell", "fell", pc, 1, (k, n) => `${fmt(k)} of ${fmt(n)} new robots fell in all five builds.`)}${trio("Numbers changed", "changed", dec, 14, () => "Average per new robot, compared with the best one so far. A robot has 14 numbers.")}${trio("New robots that set a record", "better", pc, 1, (k, n) => `${fmt(k)} of ${fmt(n)} new robots beat the best one so far in their run.`)}</div>
<h3>But it only drew level with luck</h3>
<div class="ctl">${view.way === "chart" ? pills("y", [["all", "All tasks"], ...TK.map(k => [k, WTASK[k][0]])], wtask) : "<span></span>"}${toggle("way", [["chart", "Chart"], ["table", "Table"]])}</div>${view.way === "table" ? table() : `<p class="capt">${cap}</p>${wtask === "all" ? bars : dots(rows())}`}`;
}

// ---------- experiment 3: keep the best robots
const LIB = { random_lib: ["Random changes, saved robots", "--rnd", 1, "No AI. It practised on the same four tasks and kept its own best robots."], edit_lib: ["AI, saved robots", "--loc", 1, "The AI starts by testing the best robots from its own practice, then adjusts the winner."], edit: ["AI, no saved robots", "--loc", .5, "The same AI without practice. It adjusts its best robot, starting from the standard one."], random: ["Random changes, no saved robots", "--rnd", .5, "No AI and no practice."] };
const LTASK = { w1_heavy_flat: ["Heavy load", "Flat floor, carrying 100 g."], w2_uphill: ["Uphill", "A 3.5 degree slope up."], w3_weak_downhill: ["Downhill, weak motors", "A 4 degree slope down with weaker motors."], w4_slick_load: ["Very smooth", "A flat floor with very little grip, carrying 30 g."] };
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
function libStats() {
  const L = D.lib, TK = Object.keys(LTASK), of = (a, t) => L.filter(x => x.arm === a && x.task === t).sort((p, q) => p.seed - q.seed), ref = Object.fromEntries(TK.map(t => [t, mean(of("random", t).map(x => x.curve[9]))])), lg = (x, g) => Math.log2((x.curve[g] + 10) / (ref[x.task] + 10));
  const curve = a => [...Array(10).keys()].map(g => 2 ** mean(TK.flatMap(t => of(a, t).map(x => lg(x, g))))), rounds = (a, b) => [...Array(10).keys()].map(s => mean(TK.map(t => lg(of(a, t)[s], 9) - lg(of(b, t)[s], 9))));
  return { of, TK, curve, rounds };
}
function lines(st) {
  const small = innerWidth < 640, W = small ? 350 : 1000, H = small ? 290 : 340, l = 38, r = small ? 50 : 62, X = g => l + g * (W - l - r) / 9, Y = v => H - 34 - v / 2.75 * (H - 50), C = Object.entries(LIB).map(([a, m]) => ({ a, m, v: st.curve(a) }));
  return `<div class="legend">${C.map(({ m }) => `<span><svg width="30" height="8" aria-hidden="true"><path d="M1 4H29" stroke="var(${m[1]})" stroke-width="3" ${m[2] < 1 ? 'stroke-dasharray="5 4"' : ""}/></svg>${named(m[0], m[3])}</span>`).join("")}</div>
<svg class="lines" viewBox="0 0 ${W} ${H}" role="group" aria-label="Typical score after each generation">${[0, 1, 2].map(v => `<path d="M${l} ${Y(v)}H${W - r}" stroke="${v === 1 ? "#c9cdd6" : "#eceef2"}"/><text x="${l - 10}" y="${Y(v) + 5}" text-anchor="end">${v}x</text>`).join("")}
${[...Array(10).keys()].map(g => `<text x="${X(g)}" y="${H - 8}" text-anchor="middle">${g + 1}</text>`).join("")}
${C.map(({ m, v }) => `<path d="M${v.map((y, g) => `${X(g).toFixed(1)} ${Y(y).toFixed(1)}`).join("L")}" fill="none" stroke="var(${m[1]})" stroke-width="3" stroke-linejoin="round" ${m[2] < 1 ? 'stroke-dasharray="7 6"' : ""}/><circle cx="${X(9)}" cy="${Y(v[9])}" r="5" fill="var(${m[1]})"/><text class="v" x="${X(9) + 11}" y="${Y(v[9]) + 5}">${v[9].toFixed(1)}x</text>`).join("")}
${[...Array(10).keys()].map(g => `<g class="col"><path d="M${X(g)} 16V${H - 34}"/><rect tabindex="0" x="${X(g) - (W - l - r) / 18}" y="10" width="${(W - l - r) / 9}" height="${H - 40}" fill="transparent" data-tip="${esc(`After generation ${g + 1}|${C.map(({ m, v }) => `${m[0]}: ${v[g].toFixed(2)}x`).join(". ")}.${g === 1 ? " Here the saved robots get their first test." : ""}`)}"/></g>`).join("")}</svg>`;
}
const updown = (adv, what) => { const mx = Math.max(...adv.map(Math.abs)); return `<div class="rd">${adv.map((v, s) => `<div tabindex="0" data-tip="${esc(`Round ${s + 1}|Over four tasks, ${what} was ${(2 ** v).toFixed(1)} times as high.`)}"><i class="${v > 0 ? "up" : "down"}" style="${v > 0 ? "bottom" : "top"}:50%;height:${Math.max(2, Math.abs(v) / mx * 38)}%"></i><span>${s + 1}</span></div>`).join("")}</div>`; };
function lib() {
  const el = $("#lib"); if (!D.lib) { el.innerHTML = ""; return; } const st = libStats(), A = st.rounds("edit_lib", "edit"), B = st.rounds("edit_lib", "random_lib"), up = a => a.filter(v => v > 0).length, x = a => (2 ** mean(a)).toFixed(1);
  const rows = () => Object.entries(LIB).map(([a, [n, c, , d]]) => ({ name: n, c, tip: d, runs: st.of(a, ltask).map(q => ({ v: q.curve[9], l: `round ${q.seed + 1}`, more: `Best of ${q.robots + 1} robots; ${q.fell} of the ${q.robots} new ones fell every time.` })) }));
  const table = () => `<p class="capt">Median score of 10 rounds. Best in each column highlighted.</p>` + grid(["Method", ...st.TK.map(k => named(...LTASK[k]))], Object.entries(LIB).map(([a, [n, c, , d]]) => [dotc(c) + named(n, d), ...st.TK.map(t => median(st.of(a, t).map(q => q.curve[9])))]), { best: [1, 2, 3, 4] });
  const cap = ltask === "all" ? `Typical score after each generation, where 1x is what random changes reach on average ${info("How to read this|Forty runs per line: four new tasks, ten rounds each. Every method gets at most 37 robots per task. Testing the saved robots counts toward that limit.")}` : `${LTASK[ltask][1]} One dot per round, bar at the median ${info("How to read this|Points are roughly millimetres walked in 6 seconds. The scale is compressed on the right, so that 10 and 1,000 both fit.")}`;
  el.innerHTML = `<h2>Then it kept its best robots. That worked.</h2><p class="lead">The AI practised on four tasks and saved its best robot from each. On four new tasks, it tried those first and built on the winner.</p>
<div class="ctl">${view.lib === "chart" ? pills("z", [["all", "All tasks"], ...st.TK.map(k => [k, LTASK[k][0]])], ltask) : "<span></span>"}${toggle("lib", [["chart", "Chart"], ["table", "Table"]])}</div>${view.lib === "table" ? table() : `<p class="capt">${cap}</p>${ltask === "all" ? lines(st) : dots(rows())}`}
<div class="verdict"><article><p class="q">Did its own past work make it better?</p><h3>Yes, ${x(A)} times the score</h3>${updown(A, "the score with saved robots")}<p class="capt">Better in ${up(A)} of 10 rounds ${info("How sure are we?|The likely range is 1.1 to 2.0 times. That passed the rule we set beforehand. One stricter test was borderline, so we would like to see it repeated.")}</p></article>
<article><p class="q">Did it beat luck?</p><h3>No, ${x(B)} times the score</h3>${updown(B, "the AI's score, compared with random changes that also saved robots,")}<p class="capt">Better in ${up(B)} of 10 rounds ${info("How sure are we?|The likely range is 0.5 to 1.3 times, so we see no clear difference. Both sides practised equally and saved their own robots.")}</p></article></div>`;
}
let narrow = innerWidth < 640; addEventListener("resize", () => { if (narrow !== innerWidth < 640) { narrow = !narrow; lib(); } });

// ---------- conclusion: three findings, each drawn from the same data
function findings(fin, T4, get) {
  const el = $("#end"); if (!fin || !D.lib || !D.way) { el.innerHTML = ""; return; } const R5 = [0, 1, 2, 3, 4], lg = (a, t, s) => Math.log2(get(a, t, s).best + 10);
  const duel = R5.flatMap(s => T4.map(t => { const a = get("notes", t, s).best, b = get("none", t, s).best; return { s, t, a, b, w: Math.sign(a - b) }; })).sort((p, q) => q.w - p.w), cnt = w => duel.filter(d => d.w === w).length, WORD = { 1: "Notes won", 0: "Tie", "-1": "Notes lost" }, CLS = { 1: "win", 0: "tie", "-1": "loss" };
  const squares = `<div class="sq">${duel.map(d => `<i tabindex="0" class="${CLS[d.w]}" data-tip="${esc(`${WORD[d.w]}|${TASK[d.t]}, round ${d.s + 1}: ${dec(d.a)} points with notes, ${dec(d.b)} without.`)}"></i>`).join("")}</div><p class="keys"><span class="win">${cnt(1)} won</span><span class="tie">${cnt(0)} tied</span><span class="loss">${cnt(-1)} lost</span></p>`;
  const fell = `<div class="fell">${Object.entries(WARM).map(([a, [n, c, o]]) => { const f = wsum(a, "fell"), k = wsum(a, "robots"), p = Math.round(f / k * 100); return `<div tabindex="0" data-tip="${esc(`${n}: ${p}% fell|${fmt(f)} of ${fmt(k)} new robots fell in all five builds.`)}"><span>${n}</span><b>${p}%</b><u><i style="width:${p}%;background:var(${c});opacity:${o}"></i></u></div>`; }).join("")}</div><p class="keys"><span>Share of new robots that fell in every build</span></p>`;
  const st = libStats(), kept = `<div class="fell">${[["edit", "AI"], ["edit_lib", "AI, saved robots"], ["random_lib", "Random, saved robots"]].map(([a, n]) => { const v = st.curve(a)[9]; return `<div tabindex="0" data-tip="${esc(`${LIB[a][0]}: ${v.toFixed(2)}x|${LIB[a][3]}`)}"><span>${n}</span><b>${v.toFixed(1)}x</b><u><i style="width:${v / 2.75 * 100}%;background:var(${LIB[a][1]});opacity:${LIB[a][2]}"></i></u></div>`; }).join("")}</div><p class="keys"><span>Typical score on new tasks</span></p>`;
  const card = (g, h, p) => `<article><div class="fig">${g}</div><h3>${h}</h3><p>${p}</p></article>`;
  el.innerHTML = `<h2>So, can it make itself smarter?</h2><p class="lead">Yes, by one step, and without any retraining. But we could not show that its own judgement made the difference.</p><div class="find">${card(squares, "Its notes did not help", "Twenty head-to-head runs, with and without notes. Neither side came out ahead.")}${card(fell, "Small changes, fewer falls", "Adjusting its best robot cut the falls from 80% to 34%. Same AI, no training.")}${card(kept, "Its best robots did help", "Starting from its own winners raised its scores. Random changes gained at least as much from theirs.")}</div>
<div class="next"><div><h3>The takeaway</h3><p>Save what worked, not advice about what worked. And always compare with luck: here, luck with a good memory was at least as strong as the AI. The next step is to train the model on its own best attempts and see if that beats luck.</p></div><p class="dim">Keep in mind: this is one small model in simulation. We set the rules for saving and changing robots ourselves. No real robot has been built yet.</p></div>`;
}
// ---------- chapters 2, 3 and 5
const GENE = { body_len: ["Body length", 60, 160, " mm"], body_w: ["Body width", 40, 100, " mm"], leg_x: ["Leg spread", .5, .95, ""], thigh: ["Upper leg", 20, 60, " mm"], shin: ["Lower leg", 20, 60, " mm"], leg_t: ["Leg thickness", 6, 12, " mm"], freq: ["Step speed", .4, 3, " per s"], hip_amp: ["Hip swing", 0, 45, "°"], hip_bias: ["Hip angle", -15, 15, "°"], knee_amp: ["Knee lift", 0, 70, "°"], knee_phase: ["Knee timing", -180, 180, "°"], ph_fr: ["Front right timing", 0, 360, "°"], ph_rl: ["Rear left timing", 0, 360, "°"], ph_rr: ["Rear right timing", 0, 360, "°"] };
const GTIP = { leg_x: "How far the legs sit toward the ends of the body.", freq: "How many full steps each leg takes per second.", hip_bias: "Where the legs point when they are at rest.", knee_phase: "When the knee lifts compared with the hip swing.", ph_fr: "When this leg steps compared with the front left leg.", ph_rl: "When this leg steps compared with the front left leg.", ph_rr: "When this leg steps compared with the front left leg." };
let team = "Claude", auto = false, shopT = 0, shopSeen = false;
const TEAM = () => ["Claude", "Qwen 4B", "Qwen 2B", "Gemma 4 E4B", "Random changes"].filter(n => groups()[n]).map(n => { const a = groups()[n], r = a.reduce((m, x) => last(x).best > last(m).best ? x : m); return { n, r, runs: a.length, k: kind(r), c: CSSV[kind(r)] }; });
const ROLE = { ai: "Big AI", local: "Small AI", random: "No AI, just luck" };
function big() {
  const L = TEAM(), q = L.find(x => x.n === team) || L[0], A = q.r.gens, cur = A.find(g => g.gen === gen) || A.at(-1), first = A[0].genes, top = Math.max(1, ...A.map(g => g.best)), num = v => +(+v).toFixed(2);
  const ch = Object.entries(GENE).filter(([k]) => Math.abs(cur.genes[k] - first[k]) > .005).map(([k, [n, lo, hi, u]]) => ({ k, n, u, a: first[k], b: cur.genes[k], p: (first[k] - lo) / (hi - lo) * 100, s: (cur.genes[k] - lo) / (hi - lo) * 100 })).sort((x, y) => Math.abs(y.s - y.p) - Math.abs(x.s - x.p));
  const say = q.k === "random" ? "No reasoning here. Numbers change at random and the best robot stays." : cur.lesson || (cur.gen === 1 ? "Nothing yet. Everyone starts with this robot." : "No readable note for this generation.");
  $("#big2").innerHTML = `<h2>Watch each AI improve its robot</h2><p class="lead">Everyone starts with the same robot, which only rocks in place. Pick a designer, then step through its generations.</p>
<div class="team">${L.map(x => `<button data-n="${esc(x.n)}" aria-pressed="${x === q}" style="--c:var(${x.c})"><span>${esc(x.n)}</span><small>${ROLE[x.k]}</small><b>${fmt(last(x.r).best)}</b></button>`).join("")}</div>
<div class="shop"><div class="view"><canvas id="side" role="img" aria-label="Side view of the robot of ${esc(q.n)}, generation ${cur.gen}"></canvas><div class="dist"><b></b><span>${esc(q.n)}, generation ${cur.gen}</span></div></div>
<div class="diff"><h3>${ch.length ? `Changed ${ch.length} of 14 numbers` : cur.gen === 1 ? "The starting robot" : "Still the starting robot"}</h3>${ch.length ? `<ul>${ch.slice(0, 6).map(x => `<li tabindex="0" data-tip="${esc(`${x.n}: ${num(x.a)}${x.u} to ${num(x.b)}${x.u}|${GTIP[x.k] || "Changed from the starting robot."} The bar shows the full range allowed.`)}"><span>${x.n}</span><b>${num(x.a)} → ${num(x.b)}${x.u}</b><u><i style="left:${Math.min(x.p, x.s)}%;width:${Math.abs(x.s - x.p)}%"></i><em style="left:${x.p}%"></em><s style="left:${x.s}%"></s></u></li>`).join("")}</ul>${ch.length > 6 ? `<p class="capt more" tabindex="0"><span class="has" data-tip="${esc(`Also changed|${ch.slice(6).map(x => `${x.n} ${num(x.a)} to ${num(x.b)}${x.u}`).join(", ")}`)}">and ${ch.length - 6} more</span></p>` : ""}` : `<p>${cur.gen === 1 ? "Fourteen numbers describe it. Step to a later generation to see which ones were changed." : "Nothing it has tried so far scored higher."}</p>`}</div></div>
<div class="gens"><button id="auto" aria-label="${auto ? "Pause" : "Play all generations"}" title="${auto ? "Pause" : "Play all generations"}">${ICON[auto ? "pause" : "play"]}</button><div>${A.map(g => `<button data-g="${g.gen}" aria-pressed="${g === cur}" aria-label="Generation ${g.gen}, best score ${fmt(g.best)}" data-tip="${esc(`Generation ${g.gen}: ${fmt(g.best)} points|Best robot so far. New robots scored ${g.scores.map(fmt).join(", ")}.`)}"><i style="height:${Math.max(3, g.best / top * 100)}%"></i><span>${g.gen}</span></button>`).join("")}</div></div>
<p class="capt">Best score after each generation${q.runs > 1 ? `, best of ${q.runs} runs` : ""} ${info("How scores work|One point per millimetre walked in 6 seconds, minus half the sideways drift. A fall scores zero. Bars are scaled to each designer's own best, so compare the numbers, not the heights.")}</p>
<blockquote><b>${q.k === "random" ? "How it works" : `What ${esc(q.n)} noted`}</b><p>${esc(say)}</p></blockquote>`;
  $("#big2").style.setProperty("--c", `var(${q.c})`); side.now = decodeSide(cur.replay); side.old = decodeSide(A[0].replay); side.c = "#" + HEX[q.k].toString(16).padStart(6, "0"); drawSide(shopT);
  const sr = D.replays[ai().strict_replay]; $("#twist").innerHTML = `<div class="twist"><b>${dec(sr.dx / 10)} cm</b><div><h3>Then came the catch</h3><p>Our simulated motors stayed strong at any speed. Real ones do not. With realistic motors, Claude's robot gets this far instead of ${dec(D.replays[ai().gens.at(-1).replay].dx / 1000)} m. The notes test below uses realistic motors.</p></div></div>`;
}
// side view of the recorded motion: every box projected onto the walking direction
const side = {}, decodeSide = k => ({ R: D.replays[k], P: decode(k) }), hull = p => { p.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const f = q => { const h = []; for (const x of q) { while (h.length > 1 && (h.at(-1)[0] - h.at(-2)[0]) * (x[1] - h.at(-2)[1]) - (h.at(-1)[1] - h.at(-2)[1]) * (x[0] - h.at(-2)[0]) <= 0) h.pop(); h.push(x); } h.pop(); return h; }; return [...f(p), ...f([...p].reverse())]; };
function sideShapes({ R, P }, t) {
  const f = Math.min(R.frames - 1, Math.floor(t / R.dt)), n = R.bodies.length;
  return R.bodies.map((id, j) => { const o = (f * n + j) * 7, pts = []; qa.set(P[o + 3], P[o + 4], P[o + 5], P[o + 6]).normalize(); for (const a of [-1, 1]) for (const b of [-1, 1]) for (const c of [-1, 1]) { v3.set(R.at[j][0] + a * R.sizes[j][0] / 2, R.at[j][1] + b * R.sizes[j][1] / 2, R.at[j][2] + c * R.sizes[j][2] / 2).applyQuaternion(qa); pts.push([v3.x + P[o] / 10, v3.z + P[o + 2] / 10]); } return { id, far: R.at[j][1] > 0, h: hull(pts), x: pts.reduce((s, p) => s + p[0], 0) / 8 }; });
}
function drawSide(t) {
  const c = $("#side"); if (!c || !side.now) return; const w = c.clientWidth, h = c.clientHeight, k = Math.min(devicePixelRatio, 2); if (!w) return; if (c.width !== Math.round(w * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k); } const g = c.getContext("2d"); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
  const now = sideShapes(side.now, t), old = sideShapes(side.old, t), z = w / 430, floor = h - 44, bx = now.find(s => s.id === "body").x, cx = Math.max(60, bx + 20), X = x => w / 2 + (x - cx) * z, Y = y => floor - y * z;
  g.strokeStyle = "#55557a"; g.lineWidth = 2; g.beginPath(); g.moveTo(0, floor); g.lineTo(w, floor); g.stroke(); g.fillStyle = "#b4b6c8"; g.font = "14px system-ui"; g.textAlign = "center";
  for (let m = Math.ceil((cx - 240) / 50) * 50; m < cx + 240; m += 50) { g.beginPath(); g.moveTo(X(m), floor); g.lineTo(X(m), floor + (m % 100 ? 6 : 11)); g.stroke(); if (m % 100 === 0) g.fillText(m === 0 ? "start" : `${m / 10} cm`, X(m), floor + 29); }
  const paint = (S, col, ghost) => { const box = s => { g.beginPath(); s.h.forEach((p, i) => i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))); g.closePath(); g.lineJoin = "round"; if (ghost) { g.strokeStyle = "rgba(207,209,220,.55)"; g.lineWidth = 1.5; g.setLineDash([4, 4]); g.stroke(); g.setLineDash([]); } else { g.fillStyle = g.strokeStyle = s.id === "body" ? col : s.id.startsWith("thigh") ? (s.far ? "#4a4a6b" : "#8a8cab") : s.far ? "#77799a" : "#e8e9f2"; g.lineWidth = 2; g.fill(); g.stroke(); } }; for (const s of S.filter(s => s.far)) box(s); for (const s of S.filter(s => s.id === "body")) box(s); for (const s of S.filter(s => !s.far && s.id !== "body")) box(s); };
  if (side.now.R !== side.old.R) paint(old, "", true); paint(now, side.c, false);
  const x0 = sideShapes(side.now, 0).find(s => s.id === "body").x, el = $("#big2 .dist b"), s = `${dec(Math.max(0, bx - x0) / 10)} cm`; if (el.textContent !== s) el.textContent = s;
}
new IntersectionObserver(e => { shopSeen = e.at(-1).isIntersecting; }).observe($("#big2"));
const still = matchMedia("(prefers-reduced-motion:reduce)").matches; if (still) shopT = 6; let shopPrev = 0;
function shopTick(n) { const dt = Math.min(.1, (n - shopPrev) / 1000); shopPrev = n; if (shopSeen && !still && $("#side")) { shopT += dt; const end = auto ? 3.2 : 7; if (shopT > end) { shopT = 0; if (auto) { const G = TEAM().find(x => x.n === team).r.gens.length; if (gen >= G) auto = false; else gen++; big(); } } drawSide(Math.min(6, shopT)); } requestAnimationFrame(shopTick); }
if (!video) requestAnimationFrame(shopTick);
function small() {
  const G = groups(), C = { flat: ["Flat", "The floor the robots were designed on."], "slippery floor (0.3)": ["Slippery", "Half the grip or less."], "uphill 5 deg": ["Uphill", "A 5 degree slope up."], "downhill 5 deg": ["Downhill", "A 5 degree slope down."], "100 g cargo": ["100 g load", "Flat floor, carrying 100 g."] }, CK = Object.keys(C), B = {};
  const des = Object.entries(G).filter(([, a]) => kind(a[0]) !== "ai").map(([n, a]) => ({ n, a, c: CSSV[kind(a[0])], of: c => a.filter(r => r.heldout[c]).map((r, i) => ({ v: r.heldout[c].best, l: `run ${i + 1}` })) })).sort((p, q) => median(q.a.map(r => last(r).best)) - median(p.a.map(r => last(r).best)));
  for (const b of D.bench || []) if (!b.think) (B[b.model === "fully random" ? "Fully random" : b.model === "random mutation" ? "Random changes" : NAME[model(b.model)] || model(b.model)] ??= []).push(b);
  const J = Object.entries(B).map(([n, v]) => { const s = v.flatMap(b => b.scores), t = v[0].tps; return [dotc(/andom/.test(n) ? "--rnd" : "--loc") + esc(n), t ? v.filter(b => !b.error).length : null, s.length ? s.reduce((x, y) => x + y, 0) / s.length : null, t ? Math.round(t) : null, v[0].solo_gb || null]; }).sort((p, q) => (q[2] ?? -1) - (p[2] ?? -1)), nb = Math.max(1, ...Object.values(B).map(v => v.length));
  const V = { chart: () => `<p class="capt">${C[cond][1]} One dot per run, bar at the median ${info("How to read this|Points are roughly millimetres walked in 6 seconds, with ideal motors. The scale is compressed on the right.")}</p>${dots(des.map(q => ({ name: q.n, c: q.c, runs: q.of(cond) })))}`,
    table: () => `<p class="capt">Median score of three runs. Best in each column highlighted.</p>${grid(["Designer", ...CK.map(c => named(...C[c]))], des.map(q => [dotc(q.c) + esc(q.n), ...CK.map(c => { const v = q.of(c).map(x => x.v); return v.length ? median(v) : null; })]), { best: [1, 2, 3, 4, 5] })}`,
    models: () => `<p class="capt">All models in a quick test, one answer at a time ${info("Why Qwen 4B|It was not the best here, but it did best over a full run of ten generations. That is the job we need it for.")}</p>${grid(["Model", named("Readable answers", `Out of ${nb}. An answer counts if a robot can be read from it.`), named("Mean score", "Average points of all robots in the quick test."), "Tokens per second", "Memory, GB"], J, { best: [2], bar: [2], f: { 4: dec, 2: dec } })}` };
  $("#small").innerHTML = `<h2>Small AIs lost to luck</h2><p class="lead">We want a model that runs on a laptop. On flat ground, none of the small ones beat random changes.</p>
<div class="ctl">${view.small === "chart" ? pills("c", CK.map(k => [k, C[k][0]]), cond) : "<span></span>"}${toggle("small", [["chart", "Chart"], ["table", "Table"], ["models", "All models"]])}</div>${V[view.small]()}`;
}
// step speed each notebook calls best, in Hz, quoted from the final notebooks (0.4 is the lowest speed allowed)
const SPEED = [[1.3, 1.8, "moderate frequency (1.3–1.8 Hz)"], [2.85, 3, "Optimal: 2.85–3.0 Hz"], [1, 1.1, "Optimal window: 1.0–1.1 Hz"], [1.4, 1.5, "Optimal freq is 1.4–1.5 Hz"], [.4, 1.1, "Clamp freq ≤ 1.1 Hz"]];
function book() {
  const el = $("#book"), N = [0, 1, 2, 3, 4].map(s => (D.memory || []).find(x => x.arm === "learn" && x.task === "t4_uphill" && x.seed === s && x.notes)); if (!N.every(Boolean)) { el.innerHTML = ""; return; } const X = v => (v - .4) / 2.6 * 100;
  el.innerHTML = `<h2>Its notes sounded sure. They did not agree.</h2><p class="lead">Five copies of the same AI each wrote down the best step speed. Pick one to read its notebook.</p>
<div class="books"><div class="spd"><div class="sax"><span></span><div>${[.5, 1, 2, 3].map(v => `<em style="left:${X(v)}%">${v}</em>`).join("")}</div></div>${SPEED.map(([a, b, q], i) => `<button data-w="${i}" aria-pressed="${i === who}" data-tip="${esc(`Copy ${i + 1} wrote|“${q}”`)}"><span>Copy ${i + 1}</span><div><i style="left:${X(a)}%;width:${Math.max(3, X(b) - X(a))}%"></i></div></button>`).join("")}<p class="capt">Best speed according to each copy, in steps per second</p></div>
<div class="page" tabindex="0" aria-label="Notebook of copy ${who + 1}"><p class="capt">Notebook of copy ${who + 1}, unedited</p><div class="note">${notesHtml(N[who].notes)}</div></div></div>`;
}
const story = () => { arch(); big(); small(); live(); book(); way(); lib(); };
$("main").addEventListener("click", e => { const b = e.target.closest("button"), d = b?.dataset; if (!b) return; const redo = (f, q) => { f(); $(q)?.focus({ preventScroll: true }); };
  if (d.t) { task = d.t; redo(live, `[data-t="${d.t}"]`); } if (d.c) { cond = d.c; redo(small, `[data-c="${d.c}"]`); } if (d.n) { team = d.n; gen = TEAM().find(x => x.n === team).r.gens.at(-1).gen; auto = false; shopT = still ? 6 : 0; redo(big, `[data-n="${d.n}"]`); } if (b.id === "auto") { auto = !auto; if (auto) { if (gen >= TEAM().find(x => x.n === team).r.gens.length) gen = 1; shopT = 0; } redo(big, "#auto"); }
  if (d.g) { gen = +d.g; auto = false; shopT = still ? 6 : 0; redo(big, `[data-g="${d.g}"]`); } if (d.w) { who = +d.w; redo(book, `[data-w="${d.w}"]`); }
  if (d.z) { ltask = d.z; redo(lib, `[data-z="${d.z}"]`); }
  if (d.y) { wtask = d.y; redo(way, `[data-y="${d.y}"]`); }
  if (d.v) { const [k, v] = d.v.split(":"); view[k] = v; redo({ live, small, way, lib }[k], `[data-v="${d.v}"]`); } });
const rail = () => { const m = $("main").getBoundingClientRect(), y = innerHeight * .6; $("#rail i").style.height = clamp((y - m.top) / m.height * 100, 0, 100) + "%"; for (const s of document.querySelectorAll("main>section")) s.classList.toggle("seen", s.getBoundingClientRect().top < y); };
addEventListener("scroll", rail, { passive: true }); addEventListener("resize", rail);

// ---------- controls
function setPlay(on) { S.play = on; const b = $("#play"), l = on ? "Pause" : "Play"; b.innerHTML = ICON[on ? "pause" : "play"]; b.setAttribute("aria-label", l); b.title = l; }
$("#tabs").innerHTML = STORIES.map((s, i) => `<button data-i="${i}">${s.tab}<i></i></button>`).join(""); $("#tabs").onclick = e => { const b = e.target.closest("button"); if (b) { go(+b.dataset.i); setPlay(true); } };
$("#play").onclick = () => setPlay(!S.play); setPlay(S.play);
go(0); if (video) document.body.classList.add("video"); else { story(); rail(); }
let prev = performance.now(); function tick(now) { const dt = Math.min(.1, (now - prev) / 1000); prev = now; const seen = scrollY < innerHeight; if (S.play && seen) { S.t += dt; if (S.t >= STORIES[S.i].len) go((S.i + 1) % STORIES.length); } if (seen) { renderAt(S.t); $("#tabs").children[S.i].querySelector("i").style.width = S.t / STORIES[S.i].len * 100 + "%"; } requestAnimationFrame(tick); }
if (!video) requestAnimationFrame(tick);
window.lab = { still(i, k, t) { go(i); lanes.forEach((l, j) => { l.g.visible = j === k; }); const l = lanes[k]; pose(l, t); const x = xAt(l, t); cam.clearViewOffset(); cam.aspect = stage.clientWidth / stage.clientHeight; gl.setSize(stage.clientWidth, stage.clientHeight, false); cam.position.set(x + 330, l.y - 480, 230); cam.lookAt(x, l.y, 30); cam.updateProjectionMatrix(); key.target.position.set(x, l.y, 0); key.position.set(x - 900, l.y - 700, 4200); scene.fog.near = 1500; scene.fog.far = 5000; gl.render(scene, cam); }, go, renderAt, len: i => STORIES[i].len, at(t) { S.t = t; S.play = false; } };
if (location.protocol.startsWith("http") && !video && !window.PUBLIC) setInterval(async () => { try { const r = await fetch("data.json", { cache: "no-store" }), m = r.headers.get("last-modified"); if (!r.ok || m === stamp) return; stamp = m; const n = await r.json(), same = Object.keys(n.replays).join() === Object.keys(D.replays).join(); D = n; if (!same) go(S.i); story(); rail(); } catch {} }, 8000);
