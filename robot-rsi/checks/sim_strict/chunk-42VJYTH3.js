// src/core/mesh.ts
function triCount(m) {
  return m.indices.length / 3;
}
function weld(soup, tolerance = 1e-4) {
  const inv = 1 / tolerance;
  const map = /* @__PURE__ */ new Map();
  const pos = [];
  const nTri = Math.floor(soup.length / 9);
  const idx = [];
  for (let t = 0; t < nTri; t++) {
    const tri2 = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const o = t * 9 + k * 3;
      const x = soup[o], y = soup[o + 1], z = soup[o + 2];
      const key = `${Math.round(x * inv)},${Math.round(y * inv)},${Math.round(z * inv)}`;
      let i = map.get(key);
      if (i === void 0) {
        i = pos.length / 3;
        pos.push(x, y, z);
        map.set(key, i);
      }
      tri2[k] = i;
    }
    if (tri2[0] === tri2[1] || tri2[1] === tri2[2] || tri2[0] === tri2[2]) continue;
    idx.push(tri2[0], tri2[1], tri2[2]);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}
function mergeMeshes(meshes) {
  let nv = 0, ni = 0;
  for (const m of meshes) {
    nv += m.positions.length;
    ni += m.indices.length;
  }
  const positions = new Float32Array(nv);
  const indices = new Uint32Array(ni);
  let vo = 0, io = 0;
  for (const m of meshes) {
    positions.set(m.positions, vo);
    const base = vo / 3;
    for (let i = 0; i < m.indices.length; i++) indices[io + i] = m.indices[i] + base;
    vo += m.positions.length;
    io += m.indices.length;
  }
  return { positions, indices };
}
function bbox(m) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  const p = m.positions;
  for (let i = 0; i < p.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      if (p[i + k] < min[k]) min[k] = p[i + k];
      if (p[i + k] > max[k]) max[k] = p[i + k];
    }
  }
  return { min, max, size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]] };
}
function tri(m, t) {
  const p = m.positions, i = m.indices;
  const a = i[t * 3] * 3, b = i[t * 3 + 1] * 3, c = i[t * 3 + 2] * 3;
  return [
    [p[a], p[a + 1], p[a + 2]],
    [p[b], p[b + 1], p[b + 2]],
    [p[c], p[c + 1], p[c + 2]]
  ];
}
function faceNormalRaw(a, b, c) {
  const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
  const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
  return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
}
function faceNormals(m) {
  const n = triCount(m);
  const normals = new Float32Array(n * 3);
  const areas = new Float32Array(n);
  for (let t = 0; t < n; t++) {
    const [a, b, c] = tri(m, t);
    const r = faceNormalRaw(a, b, c);
    const len = Math.hypot(r[0], r[1], r[2]);
    areas[t] = len / 2;
    if (len > 0) {
      normals[t * 3] = r[0] / len;
      normals[t * 3 + 1] = r[1] / len;
      normals[t * 3 + 2] = r[2] / len;
    }
  }
  return { normals, areas };
}
function massProps(m) {
  let vol = 0, area = 0, cx = 0, cy = 0, cz = 0;
  const n = triCount(m);
  for (let t = 0; t < n; t++) {
    const [a, b, c] = tri(m, t);
    const r = faceNormalRaw(a, b, c);
    area += Math.hypot(r[0], r[1], r[2]) / 2;
    const v = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
    vol += v;
    cx += v * (a[0] + b[0] + c[0]) / 4;
    cy += v * (a[1] + b[1] + c[1]) / 4;
    cz += v * (a[2] + b[2] + c[2]) / 4;
  }
  const com = vol !== 0 ? [cx / vol, cy / vol, cz / vol] : [0, 0, 0];
  return { volume: Math.abs(vol), surfaceArea: area, centerOfMass: com };
}
function meshHealth(m) {
  const n = triCount(m);
  const edges = /* @__PURE__ */ new Map();
  const idx = m.indices;
  for (let t = 0; t < n; t++) {
    for (let k = 0; k < 3; k++) {
      const a = idx[t * 3 + k], b = idx[t * 3 + (k + 1) % 3];
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      let e = edges.get(key);
      if (!e) {
        e = { fwd: 0, rev: 0 };
        edges.set(key, e);
      }
      if (a < b) e.fwd++;
      else e.rev++;
    }
  }
  let open = 0, nonMan = 0, flipped = 0;
  for (const e of edges.values()) {
    const total = e.fwd + e.rev;
    if (total === 1) open++;
    else if (total > 2) nonMan++;
    else if (e.fwd !== 1) flipped++;
  }
  const nv = m.positions.length / 3;
  const parent = new Int32Array(nv);
  for (let i = 0; i < nv; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (let t = 0; t < n; t++) {
    const a = find(idx[t * 3]), b = find(idx[t * 3 + 1]), c = find(idx[t * 3 + 2]);
    parent[b] = a;
    parent[find(c)] = find(a);
  }
  const roots = /* @__PURE__ */ new Set();
  const used = new Uint8Array(nv);
  for (let i = 0; i < idx.length; i++) used[idx[i]] = 1;
  for (let i = 0; i < nv; i++) if (used[i]) roots.add(find(i));
  let signed = 0;
  for (let t = 0; t < n; t++) {
    const [a, b, c] = tri(m, t);
    signed += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
  }
  return {
    triangles: n,
    vertices: nv,
    openEdges: open,
    nonManifoldEdges: nonMan,
    flippedEdges: flipped,
    watertight: open === 0 && nonMan === 0,
    inverted: signed < 0,
    shells: roots.size
  };
}
function transformMesh(m, f) {
  const p = new Float32Array(m.positions.length);
  for (let i = 0; i < p.length; i += 3) {
    const r = f(m.positions[i], m.positions[i + 1], m.positions[i + 2]);
    p[i] = r[0];
    p[i + 1] = r[1];
    p[i + 2] = r[2];
  }
  return { positions: p, indices: m.indices };
}
function translate(m, d) {
  return transformMesh(m, (x, y, z) => [x + d[0], y + d[1], z + d[2]]);
}
function rotateDeg(m, rx, ry, rz) {
  const [ax, ay, az] = [rx, ry, rz].map((d) => d * Math.PI / 180);
  const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay), cz = Math.cos(az), sz = Math.sin(az);
  return transformMesh(m, (x, y, z) => {
    let y1 = y * cx - z * sx, z1 = y * sx + z * cx;
    y = y1;
    z = z1;
    let x1 = x * cy + z * sy;
    z1 = -x * sy + z * cy;
    x = x1;
    z = z1;
    x1 = x * cz - y * sz;
    y1 = x * sz + y * cz;
    return [x1, y1, z];
  });
}
function flipWinding(m) {
  const idx = new Uint32Array(m.indices);
  for (let i = 0; i < idx.length; i += 3) {
    const t = idx[i + 1];
    idx[i + 1] = idx[i + 2];
    idx[i + 2] = t;
  }
  return { positions: m.positions, indices: idx };
}
function placeOnBed(m, cx, cy) {
  const b = bbox(m);
  return translate(m, [cx - (b.min[0] + b.max[0]) / 2, cy - (b.min[1] + b.max[1]) / 2, -b.min[2]]);
}
function box(sx, sy, sz, origin = [0, 0, 0]) {
  return extrude([[0, 0], [sx, 0], [sx, sy], [0, sy]], sz, origin);
}
function cylinder(r, h, segments = 48, origin = [0, 0, 0]) {
  const poly = [];
  for (let i = 0; i < segments; i++) {
    const a = i / segments * Math.PI * 2;
    poly.push([r * Math.cos(a), r * Math.sin(a)]);
  }
  return extrude(poly, h, origin);
}
function extrude(poly, h, origin = [0, 0, 0]) {
  const n = poly.length;
  const soup = [];
  const [ox, oy, oz] = origin;
  const P = (i, top) => [poly[i][0] + ox, poly[i][1] + oy, oz + (top ? h : 0)];
  const push = (a, b, c) => soup.push(...a, ...b, ...c);
  for (const [a, b, c] of earClip(poly)) {
    push(P(a, true), P(b, true), P(c, true));
    push(P(a, false), P(c, false), P(b, false));
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    push(P(i, false), P(j, false), P(j, true));
    push(P(i, false), P(j, true), P(i, true));
  }
  return weld(soup);
}
function extrudeXZ(profile, depth) {
  const m = extrude(profile, depth);
  return flipWinding(transformMesh(m, (x, y, z) => [x, z, y]));
}
function earClip(poly) {
  const idx = poly.map((_, i) => i);
  let area = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % poly.length];
    area += x1 * y2 - x2 * y1;
  }
  if (area < 0) idx.reverse();
  const out = [];
  const cross2 = (a, b, c) => (poly[b][0] - poly[a][0]) * (poly[c][1] - poly[a][1]) - (poly[b][1] - poly[a][1]) * (poly[c][0] - poly[a][0]);
  const inside = (p, a, b, c) => cross2(a, b, p) >= 0 && cross2(b, c, p) >= 0 && cross2(c, a, p) >= 0;
  let guard = 0;
  while (idx.length > 3 && guard++ < 1e4) {
    let clipped = false;
    for (let i = 0; i < idx.length; i++) {
      const a = idx[(i + idx.length - 1) % idx.length], b = idx[i], c = idx[(i + 1) % idx.length];
      if (cross2(a, b, c) <= 1e-12) continue;
      let ear = true;
      for (const p of idx) {
        if (p === a || p === b || p === c) continue;
        if (inside(p, a, b, c)) {
          ear = false;
          break;
        }
      }
      if (!ear) continue;
      out.push([a, b, c]);
      idx.splice(i, 1);
      clipped = true;
      break;
    }
    if (!clipped) break;
  }
  if (idx.length === 3) out.push([idx[0], idx[1], idx[2]]);
  return out;
}
function uvSphere(r, rings = 16, segments = 24, origin = [0, 0, 0]) {
  const soup = [];
  const P = (i, j) => {
    const th = i / rings * Math.PI, ph = j / segments * Math.PI * 2;
    return [origin[0] + r * Math.sin(th) * Math.cos(ph), origin[1] + r * Math.sin(th) * Math.sin(ph), origin[2] + r * Math.cos(th)];
  };
  for (let i = 0; i < rings; i++) for (let j = 0; j < segments; j++) {
    const a = P(i, j), b = P(i + 1, j), c = P(i + 1, j + 1), d = P(i, j + 1);
    if (i > 0) soup.push(...a, ...b, ...d);
    if (i < rings - 1) soup.push(...b, ...c, ...d);
  }
  return weld(soup, 1e-6);
}
function poseMesh(m, q, p) {
  const [x, y, z, w] = q;
  return transformMesh(m, (vx, vy, vz) => {
    const ix = w * vx + y * vz - z * vy, iy = w * vy + z * vx - x * vz, iz = w * vz + x * vy - y * vx, iw = -x * vx - y * vy - z * vz;
    return [
      ix * w + iw * -x + iy * -z - iz * -y + p[0],
      iy * w + iw * -y + iz * -x - ix * -z + p[1],
      iz * w + iw * -z + ix * -y - iy * -x + p[2]
    ];
  });
}

// src/core/loaders.ts
import { unzipSync, strFromU8 } from "fflate";

// src/core/gcode.ts
var FEATURE_PATTERNS = [
  [/^;\s*FEATURE:\s*(.+)$/i, (m) => m[1].trim()],
  // Bambu Studio / Orca
  [/^;\s*TYPE:\s*(.+)$/i, (m) => m[1].trim()]
  // Prusa / Cura / Orca
];
function parseGcode(text) {
  const segs = [];
  const ext = [];
  const feat = [];
  const feeds = [];
  const features = ["Unknown"];
  const featureIdx = /* @__PURE__ */ new Map([["Unknown", 0]]);
  let curFeature = 0;
  const header = {};
  let x = 0, y = 0, z = 0, e = 0, f = 3e3;
  let absXYZ = true, absE = true;
  let filament = 0, travel = 0, extrudeLen = 0, roughTime = 0;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  const layers = [];
  let layerZ = -Infinity;
  const addSeg = (x1, y1, z1, de) => {
    const len = Math.hypot(x1 - x, y1 - y, z1 - z);
    if (len < 1e-6) return;
    const isExt = de > 1e-6;
    if (isExt) {
      if (z1 > layerZ + 1e-3) {
        if (layers.length) layers[layers.length - 1].end = segs.length / 6;
        const prevZ = layers.length ? layers[layers.length - 1].z : 0;
        layers.push({ z: z1, height: +(z1 - prevZ).toFixed(4), start: segs.length / 6, end: segs.length / 6 });
        layerZ = z1;
      }
      extrudeLen += len;
      filament += de;
      if (x1 < min[0]) min[0] = x1;
      if (y1 < min[1]) min[1] = y1;
      if (z1 < min[2]) min[2] = z1;
      if (x1 > max[0]) max[0] = x1;
      if (y1 > max[1]) max[1] = y1;
      if (z1 > max[2]) max[2] = z1;
    } else travel += len;
    roughTime += len / Math.max(f / 60, 1);
    segs.push(x, y, z, x1, y1, z1);
    ext.push(isExt ? 1 : 0);
    feat.push(curFeature);
    feeds.push(f);
  };
  const lines = text.split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    if (line[0] === ";") {
      for (const [re, get] of FEATURE_PATTERNS) {
        const m = re.exec(line);
        if (m) {
          const name = get(m);
          let i = featureIdx.get(name);
          if (i === void 0) {
            i = features.length;
            features.push(name);
            featureIdx.set(name, i);
          }
          curFeature = i;
        }
      }
      const te = /total estimated time:\s*([^;]+)/i.exec(line);
      if (te) header["total estimated time"] = te[1].trim();
      const kv = /^;\s*([^:=]{3,60}?)\s*[:=]\s*(.+)$/.exec(line);
      if (kv && Object.keys(header).length < 400) header[kv[1].trim().toLowerCase()] = kv[2].trim();
      continue;
    }
    const code = line.split(";")[0].trim();
    const words = code.toUpperCase().match(/[A-Z][-+]?[\d.]*/g);
    if (!words) continue;
    const cmd = words[0];
    const p = {};
    for (let i = 1; i < words.length; i++) p[words[i][0]] = parseFloat(words[i].slice(1));
    switch (cmd) {
      case "G0":
      case "G1": {
        if (p.F !== void 0 && !isNaN(p.F)) f = p.F;
        const nx = p.X === void 0 ? x : absXYZ ? p.X : x + p.X;
        const ny = p.Y === void 0 ? y : absXYZ ? p.Y : y + p.Y;
        const nz = p.Z === void 0 ? z : absXYZ ? p.Z : z + p.Z;
        let de = 0;
        if (p.E !== void 0) {
          de = absE ? p.E - e : p.E;
          e = absE ? p.E : e + p.E;
        }
        addSeg(nx, ny, nz, de);
        x = nx;
        y = ny;
        z = nz;
        break;
      }
      case "G2":
      case "G3": {
        if (p.F !== void 0) f = p.F;
        const nx = p.X === void 0 ? x : absXYZ ? p.X : x + p.X;
        const ny = p.Y === void 0 ? y : absXYZ ? p.Y : y + p.Y;
        const nz = p.Z === void 0 ? z : absXYZ ? p.Z : z + p.Z;
        let de = 0;
        if (p.E !== void 0) {
          de = absE ? p.E - e : p.E;
          e = absE ? p.E : e + p.E;
        }
        const cx = x + (p.I ?? 0), cy = y + (p.J ?? 0);
        const r = Math.hypot(x - cx, y - cy);
        const a0 = Math.atan2(y - cy, x - cx), a1 = Math.atan2(ny - cy, nx - cx);
        const cw = cmd === "G2";
        let sweep2 = a1 - a0;
        if (cw && sweep2 >= 0) sweep2 -= Math.PI * 2;
        if (!cw && sweep2 <= 0) sweep2 += Math.PI * 2;
        const n = Math.max(2, Math.ceil(Math.abs(sweep2) * r / 0.5));
        const z0 = z;
        for (let i = 1; i <= n; i++) {
          const a = a0 + sweep2 * i / n;
          const px = i === n ? nx : cx + r * Math.cos(a), py = i === n ? ny : cy + r * Math.sin(a);
          const pz = z0 + (nz - z0) * i / n;
          addSeg(px, py, pz, de / n);
          x = px;
          y = py;
          z = pz;
        }
        break;
      }
      case "G90":
        absXYZ = true;
        absE = true;
        break;
      case "G91":
        absXYZ = false;
        absE = false;
        break;
      case "M82":
        absE = true;
        break;
      case "M83":
        absE = false;
        break;
      case "G92":
        if (p.E !== void 0) e = p.E;
        break;
    }
  }
  if (layers.length) layers[layers.length - 1].end = segs.length / 6;
  const slicerTime = parseDuration(
    header["total estimated time"] ?? header["estimated printing time (normal mode)"] ?? header["model printing time"]
  );
  const grams = parseFloat(header["total filament weight [g]"] ?? header["filament used [g]"] ?? "");
  return {
    segments: new Float32Array(segs),
    extruding: new Uint8Array(ext),
    feature: new Uint8Array(feat),
    feedrate: new Float32Array(feeds),
    features,
    layers,
    stats: {
      segments: ext.length,
      layers: layers.length,
      filamentMm: +filament.toFixed(1),
      travelMm: +travel.toFixed(1),
      extrudeMm: +extrudeLen.toFixed(1),
      estimatedSeconds: Math.round(slicerTime ?? roughTime * 1.15),
      estimateSource: slicerTime ? "slicer" : "phyx3d-rough",
      filamentGrams: isNaN(grams) ? void 0 : grams,
      bounds: { min, max }
    },
    header
  };
}
function parseDuration(s) {
  if (!s) return void 0;
  const part = s.split(";")[0];
  let total = 0, hit = false;
  const re = /(\d+(?:\.\d+)?)\s*([dhms])/g;
  let m;
  while (m = re.exec(part)) {
    hit = true;
    total += +m[1] * { d: 86400, h: 3600, m: 60, s: 1 }[m[2]];
  }
  return hit ? total : void 0;
}

// src/core/loaders.ts
function loadFile(name, data) {
  const lower = name.toLowerCase();
  if (lower.endsWith(".stl")) return { name, mesh: parseSTL(data), meta: {} };
  if (lower.endsWith(".gcode") || lower.endsWith(".gco") || lower.endsWith(".g")) {
    return { name, gcode: parseGcode(strFromU8(data)), meta: {} };
  }
  if (lower.endsWith(".3mf")) return load3MF(name, data);
  if (data[0] === 80 && data[1] === 75) return load3MF(name, data);
  return { name, mesh: parseSTL(data), meta: {} };
}
function parseSTL(data) {
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  if (data.byteLength >= 84) {
    const n = dv.getUint32(80, true);
    if (84 + n * 50 === data.byteLength) return parseBinarySTL(dv, n);
  }
  const text = strFromU8(data);
  if (/^\s*solid/.test(text) && text.includes("facet")) return parseAsciiSTL(text);
  if (data.byteLength >= 84) return parseBinarySTL(dv, Math.floor((data.byteLength - 84) / 50));
  throw new Error("Not a valid STL file");
}
function parseBinarySTL(dv, n) {
  const soup = new Float32Array(n * 9);
  for (let t = 0; t < n; t++) {
    const o = 84 + t * 50 + 12;
    for (let k = 0; k < 9; k++) soup[t * 9 + k] = dv.getFloat32(o + k * 4, true);
  }
  return weld(soup);
}
function parseAsciiSTL(text) {
  const soup = [];
  const re = /vertex\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)/g;
  let m;
  while (m = re.exec(text)) soup.push(+m[1], +m[2], +m[3]);
  return weld(soup);
}
function writeBinarySTL(mesh) {
  const n = mesh.indices.length / 3;
  const buf = new ArrayBuffer(84 + n * 50);
  const dv = new DataView(buf);
  const p = mesh.positions, idx = mesh.indices;
  dv.setUint32(80, n, true);
  for (let t = 0; t < n; t++) {
    const o = 84 + t * 50;
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l;
    ny /= l;
    nz /= l;
    dv.setFloat32(o, nx, true);
    dv.setFloat32(o + 4, ny, true);
    dv.setFloat32(o + 8, nz, true);
    const vs = [a, b, c];
    for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) dv.setFloat32(o + 12 + k * 12 + j * 4, p[vs[k] + j], true);
  }
  return new Uint8Array(buf);
}
var IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
function parseTransform(s) {
  if (!s) return IDENTITY;
  const v = s.trim().split(/\s+/).map(Number);
  return v.length === 12 ? v : IDENTITY;
}
function mul(a, b) {
  const r = new Array(12).fill(0);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 3; j++) {
      let s = i === 3 ? b[9 + j] : 0;
      for (let k = 0; k < 3; k++) s += a[i * 3 + k] * b[k * 3 + j];
      r[i * 3 + j] = s;
    }
  }
  return r;
}
function attrs(tag) {
  const out = {};
  const re = /([\w:]+)\s*=\s*"([^"]*)"/g;
  let m;
  while (m = re.exec(tag)) out[m[1]] = m[2];
  return out;
}
function parseModelXml(xml) {
  const objects = /* @__PURE__ */ new Map();
  const objRe = /<object\b([^>]*)>([\s\S]*?)<\/object>/g;
  let m;
  while (m = objRe.exec(xml)) {
    const a = attrs(m[1]);
    const body = m[2];
    const obj = { components: [] };
    if (body.includes("<mesh")) {
      const v = [];
      const t = [];
      const vRe = /<vertex\b([^>]*)\/>/g;
      let vm;
      while (vm = vRe.exec(body)) {
        const va = attrs(vm[1]);
        v.push(+va.x, +va.y, +va.z);
      }
      const tRe = /<triangle\b([^>]*)\/>/g;
      while (vm = tRe.exec(body)) {
        const ta = attrs(vm[1]);
        t.push(+ta.v1, +ta.v2, +ta.v3);
      }
      obj.mesh = { v, t };
    }
    const cRe = /<component\b([^>]*)\/>/g;
    let cm;
    while (cm = cRe.exec(body)) {
      const ca = attrs(cm[1]);
      obj.components.push({ objectid: ca.objectid, path: ca["p:path"], transform: parseTransform(ca.transform) });
    }
    objects.set(a.id, obj);
  }
  const items = [];
  const buildMatch = /<build\b[^>]*>([\s\S]*?)<\/build>/.exec(xml);
  if (buildMatch) {
    const iRe = /<item\b([^>]*)\/>/g;
    let im;
    while (im = iRe.exec(buildMatch[1])) {
      const ia = attrs(im[1]);
      if (ia.printable === "0") continue;
      items.push({ objectid: ia.objectid, transform: parseTransform(ia.transform) });
    }
  }
  return { objects, items };
}
function load3MF(name, data) {
  const files = unzipSync(data);
  const meta = {};
  let gcode;
  const gcodeNames = Object.keys(files).filter((f) => /Metadata\/plate_\d+\.gcode$/i.test(f)).sort();
  if (gcodeNames.length) {
    gcode = parseGcode(strFromU8(files[gcodeNames[0]]));
    meta.plate = gcodeNames[0].match(/plate_(\d+)/)[1];
    meta.plates = gcodeNames.length;
  }
  const sliceInfo = files["Metadata/slice_info.config"];
  if (sliceInfo) meta.sliceInfo = parseSliceInfo(strFromU8(sliceInfo));
  const models = /* @__PURE__ */ new Map();
  for (const f of Object.keys(files)) {
    if (f.toLowerCase().endsWith(".model")) models.set("/" + f.replace(/^\//, ""), parseModelXml(strFromU8(files[f])));
  }
  const rootPath = [...models.keys()].find((k) => /\/3D\/3dmodel\.model$/i.test(k)) ?? [...models.keys()][0];
  let mesh;
  if (rootPath) {
    const parts = [];
    const root = models.get(rootPath);
    const emit = (path, id, tf, depth) => {
      if (depth > 16) return;
      const obj = models.get(path)?.objects.get(id);
      if (!obj) return;
      if (obj.mesh && obj.mesh.t.length) {
        const soup = new Float32Array(obj.mesh.t.length * 3);
        const v = obj.mesh.v;
        for (let i = 0; i < obj.mesh.t.length; i++) {
          const vi = obj.mesh.t[i] * 3;
          const x = v[vi], y = v[vi + 1], z = v[vi + 2];
          soup[i * 3] = x * tf[0] + y * tf[3] + z * tf[6] + tf[9];
          soup[i * 3 + 1] = x * tf[1] + y * tf[4] + z * tf[7] + tf[10];
          soup[i * 3 + 2] = x * tf[2] + y * tf[5] + z * tf[8] + tf[11];
        }
        parts.push(weld(soup));
      }
      for (const c of obj.components) emit(c.path ?? path, c.objectid, mul(c.transform, tf), depth + 1);
    };
    for (const it of root.items) emit(rootPath, it.objectid, it.transform, 0);
    if (parts.length) mesh = mergeMeshes(parts);
  }
  if (!mesh && !gcode) throw new Error(`${name}: no mesh or G-code found in 3MF`);
  return { name, mesh, gcode, meta };
}
function parseSliceInfo(xml) {
  const plates = [];
  const pRe = /<plate>([\s\S]*?)<\/plate>/g;
  let m;
  while (m = pRe.exec(xml)) {
    const body = m[1];
    const md = {};
    const mRe = /<metadata\b([^>]*)\/>/g;
    let mm2;
    while (mm2 = mRe.exec(body)) {
      const a = attrs(mm2[1]);
      if (a.key) md[a.key] = a.value;
    }
    const filaments = [];
    const fRe = /<filament\b([^>]*)\/>/g;
    while (mm2 = fRe.exec(body)) {
      const a = attrs(mm2[1]);
      filaments.push({ type: a.type, color: a.color, usedGrams: a.used_g ? +a.used_g : void 0, usedMeters: a.used_m ? +a.used_m : void 0 });
    }
    plates.push({
      index: md.index ? +md.index : plates.length + 1,
      predictionSeconds: md.prediction ? +md.prediction : void 0,
      weightGrams: md.weight ? +md.weight : void 0,
      filaments
    });
  }
  return { plates };
}

// src/core/materials.ts
var MATERIALS = {
  PLA: { id: "PLA", name: "PLA", density: 1.24, youngsModulus: 2600, poisson: 0.36, tensileXY: 50, tensileZ: 28, glassTransition: 57, warpTendency: 0.15, needsEnclosure: false, friction: 0.45, restitution: 0.35, nozzleTemp: 220, bedTemp: 55 },
  PETG: { id: "PETG", name: "PETG", density: 1.27, youngsModulus: 2e3, poisson: 0.38, tensileXY: 45, tensileZ: 30, glassTransition: 80, warpTendency: 0.3, needsEnclosure: false, friction: 0.5, restitution: 0.3, nozzleTemp: 250, bedTemp: 70 },
  ABS: { id: "ABS", name: "ABS", density: 1.04, youngsModulus: 1900, poisson: 0.35, tensileXY: 36, tensileZ: 20, glassTransition: 100, warpTendency: 0.8, needsEnclosure: true, friction: 0.45, restitution: 0.35, nozzleTemp: 260, bedTemp: 100 },
  ASA: { id: "ASA", name: "ASA", density: 1.07, youngsModulus: 1900, poisson: 0.35, tensileXY: 38, tensileZ: 22, glassTransition: 100, warpTendency: 0.7, needsEnclosure: true, friction: 0.45, restitution: 0.35, nozzleTemp: 260, bedTemp: 100 },
  TPU: { id: "TPU", name: "TPU 95A", density: 1.22, youngsModulus: 26, poisson: 0.45, tensileXY: 30, tensileZ: 20, glassTransition: -30, warpTendency: 0.05, needsEnclosure: false, friction: 0.9, restitution: 0.6, nozzleTemp: 230, bedTemp: 35 },
  "PLA-CF": { id: "PLA-CF", name: "PLA-CF", density: 1.22, youngsModulus: 3900, poisson: 0.35, tensileXY: 40, tensileZ: 18, glassTransition: 60, warpTendency: 0.1, needsEnclosure: false, friction: 0.45, restitution: 0.3, nozzleTemp: 220, bedTemp: 55 },
  "PETG-CF": { id: "PETG-CF", name: "PETG-CF", density: 1.25, youngsModulus: 3500, poisson: 0.36, tensileXY: 42, tensileZ: 22, glassTransition: 80, warpTendency: 0.25, needsEnclosure: false, friction: 0.5, restitution: 0.3, nozzleTemp: 260, bedTemp: 70 },
  PC: { id: "PC", name: "PC", density: 1.2, youngsModulus: 2300, poisson: 0.37, tensileXY: 55, tensileZ: 30, glassTransition: 113, warpTendency: 0.9, needsEnclosure: true, friction: 0.4, restitution: 0.35, nozzleTemp: 270, bedTemp: 110 }
};
function getMaterial(id) {
  if (!id) return MATERIALS.PLA;
  const key = Object.keys(MATERIALS).find((k) => k.toLowerCase() === id.toLowerCase());
  if (!key) throw new Error(`Unknown material "${id}". Known: ${Object.keys(MATERIALS).join(", ")}`);
  return MATERIALS[key];
}
var PRINTERS = {
  P1S: { id: "P1S", name: "Bambu Lab P1S", volume: [256, 256, 256], nozzle: 0.4, enclosed: true, maxFlow: 21 },
  P1P: { id: "P1P", name: "Bambu Lab P1P", volume: [256, 256, 256], nozzle: 0.4, enclosed: false, maxFlow: 21 },
  P2S: { id: "P2S", name: "Bambu Lab P2S", volume: [256, 256, 256], nozzle: 0.4, enclosed: true, maxFlow: 32 },
  X1C: { id: "X1C", name: "Bambu Lab X1 Carbon", volume: [256, 256, 256], nozzle: 0.4, enclosed: true, maxFlow: 21 },
  A1: { id: "A1", name: "Bambu Lab A1", volume: [256, 256, 256], nozzle: 0.4, enclosed: false, maxFlow: 21 },
  "A1-MINI": { id: "A1-MINI", name: "Bambu Lab A1 mini", volume: [180, 180, 180], nozzle: 0.4, enclosed: false, maxFlow: 21 },
  H2D: { id: "H2D", name: "Bambu Lab H2D (single nozzle area)", volume: [325, 320, 325], nozzle: 0.4, enclosed: true, maxFlow: 40 }
};
function getPrinter(id) {
  if (!id) return PRINTERS.P1S;
  const key = Object.keys(PRINTERS).find((k) => k.toLowerCase() === id.toLowerCase().replace(/\s+/g, "-"));
  if (!key) throw new Error(`Unknown printer "${id}". Known: ${Object.keys(PRINTERS).join(", ")}`);
  return PRINTERS[key];
}
var DEFAULT_SETTINGS = {
  layerHeight: 0.2,
  walls: 2,
  lineWidth: 0.42,
  topLayers: 5,
  bottomLayers: 3,
  infill: 0.15
};

// src/core/voxel.ts
var vIndex = (g, x, y, z) => x + g.nx * (y + g.ny * z);
function voxelCenter(g, x, y, z) {
  return [g.origin[0] + (x + 0.5) * g.size, g.origin[1] + (y + 0.5) * g.size, g.origin[2] + (z + 0.5) * g.size];
}
function autoVoxelSize(m, budget, minSize = 0.2) {
  const b = bbox(m);
  const vol = Math.max(b.size[0], 0.1) * Math.max(b.size[1], 0.1) * Math.max(b.size[2], 0.1);
  return Math.max(minSize, Math.cbrt(vol / budget));
}
function voxelize(m, size) {
  const b = bbox(m);
  const nx = Math.max(1, Math.ceil(b.size[0] / size));
  const ny = Math.max(1, Math.ceil(b.size[1] / size));
  const nz = Math.max(1, Math.ceil(b.size[2] / size));
  const origin = [
    b.min[0] - (nx * size - b.size[0]) / 2,
    b.min[1] - (ny * size - b.size[1]) / 2,
    b.min[2]
  ];
  const g = { origin, size, nx, ny, nz, data: new Uint8Array(nx * ny * nz) };
  const bins = Array.from({ length: nx * ny }, () => []);
  const p = m.positions, idx = m.indices;
  const n = triCount(m);
  for (let t = 0; t < n; t++) {
    const a = idx[t * 3] * 3, bb = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const minx = Math.min(p[a], p[bb], p[c]), maxx = Math.max(p[a], p[bb], p[c]);
    const miny = Math.min(p[a + 1], p[bb + 1], p[c + 1]), maxy = Math.max(p[a + 1], p[bb + 1], p[c + 1]);
    const x0 = Math.max(0, Math.floor((minx - origin[0]) / size - 0.5));
    const x1 = Math.min(nx - 1, Math.ceil((maxx - origin[0]) / size - 0.5));
    const y0 = Math.max(0, Math.floor((miny - origin[1]) / size - 0.5));
    const y1 = Math.min(ny - 1, Math.ceil((maxy - origin[1]) / size - 0.5));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) bins[x + nx * y].push(t);
  }
  const hits = [];
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const bin = bins[x + nx * y];
      if (!bin.length) continue;
      const px = origin[0] + (x + 0.5) * size + size * 137e-6;
      const py = origin[1] + (y + 0.5) * size + size * 271e-6;
      hits.length = 0;
      for (const t of bin) {
        const a = idx[t * 3] * 3, bb = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
        const ax = p[a], ay = p[a + 1], bx = p[bb], by = p[bb + 1], cx = p[c], cy = p[c + 1];
        const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        if (Math.abs(d) < 1e-14) continue;
        const l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d;
        const l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d;
        const l3 = 1 - l1 - l2;
        if (l1 < 0 || l2 < 0 || l3 < 0) continue;
        hits.push(l1 * p[a + 2] + l2 * p[bb + 2] + l3 * p[c + 2]);
      }
      if (hits.length < 2) continue;
      hits.sort((u, v) => u - v);
      for (let k = 0; k + 1 < hits.length; k += 2) {
        const z0 = hits[k], z1 = hits[k + 1];
        const s = Math.max(0, Math.ceil((z0 - origin[2]) / size - 0.5));
        const e = Math.min(nz - 1, Math.floor((z1 - origin[2]) / size - 0.5));
        for (let z = s; z <= e; z++) g.data[vIndex(g, x, y, z)] = 1;
      }
    }
  }
  return g;
}
function countSolid(g) {
  let n = 0;
  for (let i = 0; i < g.data.length; i++) n += g.data[i];
  return n;
}
function layerStats(g) {
  const out = [];
  const v = g.size ** 3;
  let cum = 0, sx = 0, sy = 0, sz = 0;
  for (let z = 0; z < g.nz; z++) {
    let n = 0;
    for (let y = 0; y < g.ny; y++) {
      for (let x = 0; x < g.nx; x++) {
        if (!g.data[vIndex(g, x, y, z)]) continue;
        n++;
        const c = voxelCenter(g, x, y, z);
        sx += c[0];
        sy += c[1];
        sz += c[2];
      }
    }
    cum += n;
    out.push({
      zTop: (z + 1) * g.size,
      area: n * g.size * g.size,
      cumVolume: cum * v,
      cumCom: cum ? [sx / cum, sy / cum, sz / cum] : [0, 0, 0]
    });
  }
  return out;
}
function findIslands(g) {
  const islands = [];
  const { nx, ny } = g;
  const label = new Int32Array(nx * ny);
  for (let z = 1; z < g.nz; z++) {
    label.fill(0);
    let next = 1;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        if (!g.data[vIndex(g, x, y, z)] || label[x + nx * y]) continue;
        const stack = [x + nx * y];
        label[x + nx * y] = next;
        let supported = false, cnt = 0, cx = 0, cy = 0;
        let mnx = x, mxx = x, mny = y, mxy = y;
        while (stack.length) {
          const i = stack.pop();
          const ix = i % nx, iy = (i - ix) / nx;
          cnt++;
          cx += ix;
          cy += iy;
          if (ix < mnx) mnx = ix;
          if (ix > mxx) mxx = ix;
          if (iy < mny) mny = iy;
          if (iy > mxy) mxy = iy;
          if (!supported) {
            for (let dy = -1; dy <= 1 && !supported; dy++) for (let dx = -1; dx <= 1; dx++) {
              const qx = ix + dx, qy = iy + dy;
              if (qx < 0 || qy < 0 || qx >= nx || qy >= ny) continue;
              if (g.data[vIndex(g, qx, qy, z - 1)]) {
                supported = true;
                break;
              }
            }
          }
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            const qx = ix + dx, qy = iy + dy;
            if (qx < 0 || qy < 0 || qx >= nx || qy >= ny) continue;
            const j = qx + nx * qy;
            if (!label[j] && g.data[vIndex(g, qx, qy, z)]) {
              label[j] = next;
              stack.push(j);
            }
          }
        }
        next++;
        if (!supported) {
          const c = voxelCenter(g, cx / cnt, cy / cnt, z);
          islands.push({
            layer: z,
            z: +(z * g.size).toFixed(2),
            area: +(cnt * g.size * g.size).toFixed(2),
            center: [+c[0].toFixed(1), +c[1].toFixed(1), +(g.origin[2] + z * g.size).toFixed(1)],
            min: [+(g.origin[0] + mnx * g.size).toFixed(1), +(g.origin[1] + mny * g.size).toFixed(1)],
            max: [+(g.origin[0] + (mxx + 1) * g.size).toFixed(1), +(g.origin[1] + (mxy + 1) * g.size).toFixed(1)]
          });
        }
      }
    }
  }
  return islands;
}
function greedyBoxes(g) {
  const used = new Uint8Array(g.data.length);
  const boxes = [];
  const solid = (x, y, z) => g.data[vIndex(g, x, y, z)] && !used[vIndex(g, x, y, z)];
  for (let z = 0; z < g.nz; z++) for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
    if (!solid(x, y, z)) continue;
    let x1 = x + 1;
    while (x1 < g.nx && solid(x1, y, z)) x1++;
    let y1 = y + 1;
    grow: while (y1 < g.ny) {
      for (let i = x; i < x1; i++) if (!solid(i, y1, z)) break grow;
      y1++;
    }
    let z1 = z + 1;
    growZ: while (z1 < g.nz) {
      for (let j = y; j < y1; j++) for (let i = x; i < x1; i++) if (!solid(i, j, z1)) break growZ;
      z1++;
    }
    for (let k = z; k < z1; k++) for (let j = y; j < y1; j++) for (let i = x; i < x1; i++) used[vIndex(g, i, j, k)] = 1;
    boxes.push([x, y, z, x1, y1, z1]);
  }
  return boxes;
}

// src/core/context.ts
var Part = class {
  /** print pose (rotated, resting on z = 0) — used by printability, stability, physics */
  mesh;
  /** original design coordinates — used by the strength test so loads stay attached to the design */
  designMesh;
  /** build (layer-stacking) direction expressed in design coordinates */
  buildDir;
  rotation;
  /** z lift applied after rotation */
  lift;
  material;
  printer;
  settings;
  _normals;
  _mass;
  _health;
  _bbox;
  _voxels = /* @__PURE__ */ new Map();
  constructor(mesh, opts = {}) {
    this.material = getMaterial(opts.material);
    this.printer = getPrinter(opts.printer);
    this.settings = { ...DEFAULT_SETTINGS, ...opts.settings };
    const h0 = meshHealth(mesh);
    this.designMesh = h0.inverted ? flipWinding(mesh) : mesh;
    this.rotation = opts.rotate ?? [0, 0, 0];
    const rotated = this.rotation.some((a) => a) ? rotateDeg(this.designMesh, ...this.rotation) : this.designMesh;
    this.lift = -bbox(rotated).min[2];
    this.mesh = translate(rotated, [0, 0, this.lift]);
    this.buildDir = this.dirToDesign([0, 0, 1]);
    this._health = { ...meshHealth(this.mesh), inverted: h0.inverted };
  }
  get normals() {
    return this._normals ??= faceNormals(this.mesh);
  }
  get mass() {
    return this._mass ??= massProps(this.mesh);
  }
  get health() {
    return this._health ??= meshHealth(this.mesh);
  }
  get bbox() {
    return this._bbox ??= bbox(this.mesh);
  }
  /** print-pose direction → design direction */
  dirToDesign(v) {
    const [rx, ry, rz] = this.rotation.map((d) => -d * Math.PI / 180);
    let [x, y, z] = v;
    [x, y] = [x * Math.cos(rz) - y * Math.sin(rz), x * Math.sin(rz) + y * Math.cos(rz)];
    [x, z] = [x * Math.cos(ry) + z * Math.sin(ry), -x * Math.sin(ry) + z * Math.cos(ry)];
    [y, z] = [y * Math.cos(rx) - z * Math.sin(rx), y * Math.sin(rx) + z * Math.cos(rx)];
    return [x, y, z];
  }
  /** print-pose point → design point */
  toDesign(p) {
    return this.dirToDesign([p[0], p[1], p[2] - this.lift]);
  }
  /** Voxel grid of the print pose with at most ~`budget` voxels in the bounding box. */
  voxels(budget = 15e5, minSize) {
    const size = +autoVoxelSize(this.mesh, budget, minSize ?? Math.min(0.4, this.settings.layerHeight * 2)).toFixed(4);
    let g = this._voxels.get(size);
    if (!g) {
      g = voxelize(this.mesh, size);
      this._voxels.set(size, g);
    }
    return g;
  }
  /** grams at the chosen infill (walls/top/bottom solid, rest at infill %) */
  estimateGrams() {
    const { volume, surfaceArea } = this.mass;
    const s = this.settings;
    const shell = Math.min(volume, surfaceArea * s.walls * s.lineWidth);
    const core = Math.max(0, volume - shell);
    const printedVol = shell + core * s.infill;
    return { grams: printedVol / 1e3 * this.material.density, solidFraction: volume ? printedVol / volume : 1 };
  }
};

// src/core/report.ts
function worst(statuses) {
  if (statuses.includes("fail")) return "fail";
  if (statuses.includes("warn")) return "warn";
  if (statuses.includes("pass")) return "pass";
  return "info";
}
var r1 = (x) => Math.round(x * 10) / 10;
var r2 = (x) => Math.round(x * 100) / 100;
var r3 = (v) => [r1(v[0]), r1(v[1]), r1(v[2])];

// src/core/printability.ts
import { BufferGeometry, BufferAttribute, Ray, DoubleSide } from "three";
import { MeshBVH } from "three-mesh-bvh";
function checkMeshHealth(part) {
  const h = part.health;
  const findings = [];
  const fixes = [];
  if (h.openEdges) {
    findings.push({ status: "fail", message: `${h.openEdges} open edges \u2014 the mesh has holes, so the slicer has to guess what is inside.` });
    fixes.push("Export a closed solid from your CAD tool (in build123d/CadQuery export the Solid, not faces); or repair in Bambu Studio (right-click \u2192 Fix model).");
  }
  if (h.nonManifoldEdges) {
    findings.push({ status: "warn", message: `${h.nonManifoldEdges} non-manifold edges (edges shared by 3+ faces), usually two bodies touching along an edge.` });
    fixes.push("Union overlapping/touching bodies into one solid before export, or separate them by \u22650.2 mm.");
  }
  if (h.flippedEdges) findings.push({ status: "warn", message: `${h.flippedEdges} edges where neighbouring faces have opposite normals.` });
  if (h.inverted) findings.push({ status: "info", message: "Mesh was inside-out (all normals inverted); phyx3d flipped it for analysis." });
  if (h.shells > 1) findings.push({ status: "info", message: `${h.shells} separate bodies in the file (printed together on one plate).` });
  const status = h.openEdges ? "fail" : h.nonManifoldEdges || h.flippedEdges ? "warn" : "pass";
  return {
    id: "mesh",
    title: "Mesh health",
    status,
    summary: status === "pass" ? `Watertight solid, ${h.triangles} triangles, ${h.shells} bod${h.shells === 1 ? "y" : "ies"}.` : findings[0].message,
    accuracy: "exact",
    findings,
    fixes,
    data: { ...h }
  };
}
function checkBedFit(part) {
  const s = part.bbox.size;
  const v = part.printer.volume;
  const over = [0, 1, 2].filter((i) => s[i] > v[i]);
  const tight = [0, 1].filter((i) => s[i] > v[i] - 10);
  const axes = ["X", "Y", "Z"];
  const status = over.length ? "fail" : tight.length ? "warn" : "pass";
  return {
    id: "bed-fit",
    title: `Fits ${part.printer.name}`,
    status,
    summary: over.length ? `Too big: ${over.map((i) => `${axes[i]} ${r1(s[i])} mm > ${v[i]} mm`).join(", ")}.` : `Size ${r1(s[0])} \xD7 ${r1(s[1])} \xD7 ${r1(s[2])} mm fits the ${v[0]}\xD7${v[1]}\xD7${v[2]} mm build volume${tight.length ? " (very close to the edge \u2014 no room for a brim)" : ""}.`,
    accuracy: "exact",
    findings: [],
    fixes: over.length ? ["Rotate the part diagonally on the plate, scale it down, or split it into pieces with pins/dovetails."] : [],
    data: { size: r3(s), buildVolume: v }
  };
}
function checkOverhangs(part, opts = {}) {
  const warnAngle = opts.warnAngle ?? 45;
  const supportAngle = opts.supportAngle ?? 60;
  const { normals, areas } = part.normals;
  const m = part.mesh;
  const n = triCount(m);
  const zBed = part.bbox.min[2] + 0.05;
  const faceAngle = new Float32Array(n);
  const p = m.positions, idx = m.indices;
  for (let t = 0; t < n; t++) {
    const nz = normals[t * 3 + 2];
    if (nz >= 0) continue;
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    if (Math.max(p[a + 2], p[b + 2], p[c + 2]) <= zBed) continue;
    const ang = Math.asin(Math.min(1, -nz)) * 180 / Math.PI;
    if (ang > warnAngle) faceAngle[t] = ang;
  }
  const edgeOwner = /* @__PURE__ */ new Map();
  const parent = new Int32Array(n).map((_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (let t = 0; t < n; t++) {
    if (!faceAngle[t]) continue;
    for (let k = 0; k < 3; k++) {
      const u = idx[t * 3 + k], v = idx[t * 3 + (k + 1) % 3];
      const key = u < v ? `${u}_${v}` : `${v}_${u}`;
      const o = edgeOwner.get(key);
      if (o === void 0) edgeOwner.set(key, t);
      else parent[find(t)] = find(o);
    }
  }
  const groups = /* @__PURE__ */ new Map();
  for (let t = 0; t < n; t++) if (faceAngle[t]) {
    const r = find(t);
    let g = groups.get(r);
    if (!g) groups.set(r, g = []);
    g.push(t);
  }
  const clusters = [];
  let overhangArea = 0, supportArea = 0;
  for (const faces of groups.values()) {
    let area = 0, maxA = 0, cx = 0, cy = 0, cz = 0;
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    let sArea = 0;
    for (const t of faces) {
      const A = areas[t];
      area += A;
      if (faceAngle[t] > supportAngle) sArea += A;
      maxA = Math.max(maxA, faceAngle[t]);
      for (let k = 0; k < 3; k++) {
        const vi = idx[t * 3 + k] * 3;
        for (let j = 0; j < 3; j++) {
          mn[j] = Math.min(mn[j], p[vi + j]);
          mx[j] = Math.max(mx[j], p[vi + j]);
        }
        cx += p[vi] * A / 3;
        cy += p[vi + 1] * A / 3;
        cz += p[vi + 2] * A / 3;
      }
    }
    if (area < 1) continue;
    overhangArea += area;
    supportArea += sArea;
    const span = Math.min(mx[0] - mn[0], mx[1] - mn[1]);
    let bridgeLike = false;
    if (maxA > 80 && span <= 15) {
      const g = part.voxels();
      const ax = mx[0] - mn[0] <= mx[1] - mn[1] ? 0 : 1;
      const other = 1 - ax;
      const mid = (mn[other] + mx[other]) / 2;
      const z = mn[2] - g.size;
      const at = (s) => ax === 0 ? [s, mid, z] : [mid, s, z];
      bridgeLike = solidAt(g, at(mn[ax] - g.size)) && solidAt(g, at(mx[ax] + g.size));
    }
    clusters.push({
      area: r1(area),
      maxAngle: r1(maxA),
      center: r3([cx / area, cy / area, cz / area]),
      min: r3(mn),
      max: r3(mx),
      bridgeLike,
      needsSupport: sArea >= 1 && !bridgeLike
    });
  }
  clusters.sort((a, b) => Number(b.needsSupport) - Number(a.needsSupport) || b.area - a.area);
  const needing = clusters.filter((c) => c.needsSupport);
  const bridges = clusters.filter((c) => c.bridgeLike);
  const findings = clusters.slice(0, 12).map((c) => ({
    status: c.needsSupport ? "fail" : "warn",
    message: c.bridgeLike ? `Bridge-like flat ceiling ${r1(c.area)} mm\xB2 (span \u226415 mm) at z=${c.min[2]} \u2014 usually prints without support, may sag slightly.` : `${c.needsSupport ? "Needs support" : "Steep overhang (rough surface)"}: ${r1(c.area)} mm\xB2 up to ${c.maxAngle}\xB0 from vertical at z=${c.min[2]}\u2013${c.max[2]} mm.`,
    at: c.center
  }));
  const fixes = [];
  if (needing.length) {
    fixes.push("Add 45\xB0 chamfers under overhanging edges instead of flat ledges (chamfers print cleanly; fillets on the underside don't).");
    fixes.push("Try another orientation (phyx3d `orient` tool compares them) so large flat faces sit on the bed.");
    fixes.push("For holes in vertical walls use a teardrop or diamond top.");
    fixes.push("Or accept supports: in Bambu Studio enable Support \u2192 tree(auto).");
  }
  const status = needing.length ? "fail" : clusters.length - bridges.length > 0 ? "warn" : "pass";
  return {
    id: "overhangs",
    title: "Overhangs & supports",
    status,
    summary: needing.length ? `${needing.length} area(s) need support (${r1(supportArea)} mm\xB2 steeper than ${supportAngle}\xB0).` : clusters.length ? `No supports needed; ${clusters.length} steep/bridge area(s) may print a bit rough.` : "No overhangs beyond 45\xB0 \u2014 prints without supports.",
    accuracy: "exact",
    findings,
    fixes,
    data: { clusters, faceAngles: Array.from(faceAngle, (a) => Math.round(a)), overhangArea: r1(overhangArea), supportArea: r1(supportArea) }
  };
}
function solidAt(g, p) {
  const x = Math.floor((p[0] - g.origin[0]) / g.size), y = Math.floor((p[1] - g.origin[1]) / g.size), z = Math.floor((p[2] - g.origin[2]) / g.size);
  if (x < 0 || y < 0 || z < 0 || x >= g.nx || y >= g.ny || z >= g.nz) return false;
  return g.data[vIndex(g, x, y, z)] === 1;
}
function checkIslands(part) {
  const g = part.voxels();
  const islands = findIslands(g).filter((i) => i.area >= g.size * g.size * 2);
  const findings = islands.slice(0, 10).map((i) => ({
    status: "fail",
    message: `Starts in mid-air at z=${i.z} mm (${i.area} mm\xB2, x ${i.min[0]}\u2013${i.max[0]}, y ${i.min[1]}\u2013${i.max[1]}) \u2014 nothing below to print on.`,
    at: i.center
  }));
  return {
    id: "islands",
    title: "Floating islands",
    status: islands.length ? "fail" : "pass",
    summary: islands.length ? `${islands.length} region(s) begin in mid-air and will fail without support.` : "Every layer rests on the layer below.",
    accuracy: "estimate",
    findings,
    fixes: islands.length ? ["Connect the floating part to the body with a 45\xB0 slope or rib, rotate the part, or enable supports."] : [],
    data: { islands, voxelSize: g.size }
  };
}
function checkThinWalls(part, samples = 6e3) {
  const m = part.mesh;
  const geom = new BufferGeometry();
  geom.setAttribute("position", new BufferAttribute(m.positions, 3));
  geom.setIndex(new BufferAttribute(new Uint32Array(m.indices), 1));
  const bvh = new MeshBVH(geom);
  const { normals, areas } = part.normals;
  const n = triCount(m);
  const minLine = part.printer.nozzle;
  const twoLines = part.settings.lineWidth * 2;
  let total = 0;
  for (let t = 0; t < n; t++) total += areas[t];
  const step = total / samples;
  let acc = step / 2;
  const hits = [];
  const ray = new Ray();
  const p = m.positions, idx = m.indices;
  let tested = 0;
  for (let t = 0; t < n; t++) {
    acc += areas[t];
    if (acc < step) continue;
    const reps = Math.min(4, Math.floor(acc / step));
    acc -= reps * step;
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const nx = normals[t * 3], ny = normals[t * 3 + 1], nz = normals[t * 3 + 2];
    for (let r = 0; r < reps; r++) {
      let u = (r * 0.618 + 0.31) % 1, v = (r * 0.414 + 0.27) % 1;
      if (u + v > 1) {
        u = 1 - u;
        v = 1 - v;
      }
      const x = p[a] + u * (p[b] - p[a]) + v * (p[c] - p[a]);
      const y = p[a + 1] + u * (p[b + 1] - p[a + 1]) + v * (p[c + 1] - p[a + 1]);
      const z = p[a + 2] + u * (p[b + 2] - p[a + 2]) + v * (p[c + 2] - p[a + 2]);
      ray.origin.set(x - nx * 1e-3, y - ny * 1e-3, z - nz * 1e-3);
      ray.direction.set(-nx, -ny, -nz);
      const hit = bvh.raycastFirst(ray, DoubleSide, 0, twoLines * 1.01);
      tested++;
      if (hit && hit.distance < twoLines && hit.face && -(nx * hit.face.normal.x + ny * hit.face.normal.y + nz * hit.face.normal.z) > 0.87)
        hits.push({ at: [x, y, z], thickness: hit.distance + 1e-3, area: areas[t] / reps });
    }
  }
  const cells = /* @__PURE__ */ new Map();
  for (const h of hits) {
    const key = h.at.map((v) => Math.floor(v / 5)).join(",");
    let c = cells.get(key);
    if (!c) cells.set(key, c = { t: [], sx: 0, sy: 0, sz: 0, area: 0 });
    c.t.push(h.thickness);
    c.sx += h.at[0];
    c.sy += h.at[1];
    c.sz += h.at[2];
    c.area += h.area;
  }
  const raw = [...cells.values()].map((c) => ({ t: c.t, at: [c.sx / c.t.length, c.sy / c.t.length, c.sz / c.t.length], area: c.area, low: Math.min(...c.t) }));
  const regions = [];
  for (const c of raw.sort((a, b) => a.low - b.low)) {
    const n2 = c.t.length;
    const r = regions.find((g) => c.at.every((v, k) => v >= g.min[k] - 7.5 && v <= g.max[k] + 7.5));
    if (r) {
      r.t.push(...c.t);
      r.sx += c.at[0] * n2;
      r.sy += c.at[1] * n2;
      r.sz += c.at[2] * n2;
      r.area += c.area;
      for (let k = 0; k < 3; k++) {
        r.min[k] = Math.min(r.min[k], c.at[k]);
        r.max[k] = Math.max(r.max[k], c.at[k]);
      }
    } else regions.push({ t: [...c.t], sx: c.at[0] * n2, sy: c.at[1] * n2, sz: c.at[2] * n2, area: c.area, min: [...c.at], max: [...c.at] });
  }
  const TOL = 0.05;
  const spots = regions.map((g) => {
    const t = [...g.t].sort((a, b) => a - b);
    const typical = t[Math.min(t.length - 1, Math.floor(t.length * 0.2))];
    return { thickness: r2(typical), thinnest: r2(t[0]), samples: t.length, at: r3([g.sx / t.length, g.sy / t.length, g.sz / t.length]), area: r1(g.area), min: r3(g.min), max: r3(g.max) };
  }).filter((s) => s.thickness < twoLines - TOL && (s.area >= 1 || s.samples >= 3)).sort((a, b) => a.thickness - b.thickness);
  const tooThin = spots.filter((s) => s.thickness < minLine && s.samples >= 3);
  const fragile = spots.filter((s) => !tooThin.includes(s));
  const findings = spots.slice(0, 10).map((s) => ({
    status: tooThin.includes(s) ? "fail" : "warn",
    message: `${tooThin.includes(s) ? "Too thin to print" : "Thin wall"}: ${s.thickness} mm around (${s.at.join(", ")}), spanning z ${s.min[2]}\u2013${s.max[2]} mm.`,
    at: s.at
  }));
  const status = tooThin.length ? "fail" : fragile.length ? "warn" : "pass";
  return {
    id: "thin-walls",
    title: "Wall thickness",
    status,
    summary: tooThin.length ? `${tooThin.length} area(s) thinner than the ${minLine} mm nozzle \u2014 they will be missing in the print.` : fragile.length ? `${fragile.length} area(s) thinner than ${r2(twoLines)} mm (2 lines) \u2014 will print but weak.` : `All walls \u2265 ${r2(twoLines)} mm.`,
    accuracy: "estimate",
    findings,
    fixes: status === "pass" ? [] : [`Make walls at least ${r2(twoLines)} mm (2 \xD7 ${part.settings.lineWidth} mm lines); ${r2(part.settings.lineWidth * 4)} mm for parts that take load.`],
    data: { spots: spots.slice(0, 50), samplesTested: tested, minPrintable: minLine, recommended: r2(twoLines) }
  };
}
function estimatePrint(part) {
  const { grams, solidFraction } = part.estimateGrams();
  const volPrinted = grams / part.material.density * 1e3;
  const meters = volPrinted / (Math.PI * 0.875 ** 2) / 1e3;
  const seconds = volPrinted / (part.printer.maxFlow * 0.35) + 180 + part.bbox.size[2] / part.settings.layerHeight * 1.5;
  return {
    id: "estimate",
    title: "Filament & time estimate",
    status: "info",
    summary: `\u2248 ${r1(grams)} g ${part.material.name} (${r2(meters)} m), \u2248 ${formatDuration(seconds)} at ${Math.round(part.settings.infill * 100)}% infill. Slice in Bambu Studio for exact numbers.`,
    accuracy: "rough-guide",
    findings: [],
    fixes: [],
    data: {
      grams: r1(grams),
      meters: r2(meters),
      seconds: Math.round(seconds),
      solidVolumeMm3: r1(part.mass.volume),
      printedFraction: r2(solidFraction),
      infill: part.settings.infill
    }
  };
}
function formatDuration(s) {
  const h = Math.floor(s / 3600), m = Math.round(s % 3600 / 60);
  return h ? `${h}h ${m}m` : `${m}m`;
}

// src/core/geom2d.ts
function convexHull(points) {
  const pts = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length <= 2) return pts;
  const cross2 = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 1e-12) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 1e-12) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}
function signedDistanceToHull(p, hull) {
  if (hull.length < 3) {
    let best = Infinity;
    for (const q of hull) best = Math.min(best, Math.hypot(p[0] - q[0], p[1] - q[1]));
    return { distance: -(isFinite(best) ? best : 0), normal: [1, 0] };
  }
  let minInside = Infinity;
  let normal = [1, 0];
  let inside = true;
  let outsideDist = Infinity;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const len = Math.hypot(ex, ey) || 1;
    const nx = ey / len, ny = -ex / len;
    const d = (p[0] - a[0]) * nx + (p[1] - a[1]) * ny;
    if (d > 0) inside = false;
    if (-d < minInside) {
      minInside = -d;
      normal = [nx, ny];
    }
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / (len * len)));
    const dist = Math.hypot(p[0] - (a[0] + t * ex), p[1] - (a[1] + t * ey));
    if (dist < outsideDist) outsideDist = dist;
  }
  return inside ? { distance: minInside, normal } : { distance: -outsideDist, normal };
}
function minWidth(hull) {
  if (hull.length < 3) return 0;
  let best = Infinity;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const len = Math.hypot(ex, ey);
    if (len < 1e-9) continue;
    let far = 0;
    for (const p of hull) far = Math.max(far, Math.abs((p[0] - a[0]) * ey - (p[1] - a[1]) * ex) / len);
    best = Math.min(best, far);
  }
  return isFinite(best) ? best : 0;
}

// src/core/stability.ts
function checkStability(part) {
  const m = part.mesh;
  const { normals, areas } = part.normals;
  const zMin = part.bbox.min[2];
  const height = part.bbox.size[2];
  const p = m.positions, idx = m.indices;
  let contactArea = 0;
  const pts = [];
  for (let t = 0; t < triCount(m); t++) {
    if (normals[t * 3 + 2] > -0.95) continue;
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    if (Math.max(p[a + 2], p[b + 2], p[c + 2]) > zMin + 0.05) continue;
    contactArea += areas[t];
    pts.push([p[a], p[a + 1]], [p[b], p[b + 1]], [p[c], p[c + 1]]);
  }
  const g = part.voxels();
  if (contactArea < g.size * g.size * 4) {
    const firstLayerPts = [];
    let cells = 0;
    for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
      if (!g.data[vIndex(g, x, y, 0)]) continue;
      cells++;
      const [cx, cy] = voxelCenter(g, x, y, 0);
      const h = g.size / 2;
      firstLayerPts.push([cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]);
    }
    if (firstLayerPts.length) {
      pts.length = 0;
      pts.push(...firstLayerPts);
      contactArea = cells * g.size * g.size;
    }
  }
  const hull = convexHull(pts);
  const com = part.mass.centerOfMass;
  const comH = com[2] - zMin;
  const sd = signedDistanceToHull([com[0], com[1]], hull);
  const tipAngle = Math.atan2(Math.max(sd.distance, 0), Math.max(comH, 1e-6)) * 180 / Math.PI;
  const baseWidth = minWidth(hull);
  const stats = layerStats(g);
  let maxSlender = 0, slenderAt = 0;
  let leanOutAt = null;
  const profile = [];
  const every = Math.max(1, Math.floor(stats.length / 60));
  for (let z = 0; z < g.nz; z++) {
    const layerPts = [];
    for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
      if (!g.data[vIndex(g, x, y, z)]) continue;
      const [cx, cy] = voxelCenter(g, x, y, z);
      const h = g.size / 2;
      layerPts.push([cx - h, cy - h], [cx + h, cy + h], [cx - h, cy + h], [cx + h, cy - h]);
    }
    const lh = convexHull(layerPts);
    const w = minWidth(lh);
    const above = height - z * g.size;
    if (w > 0 && above > 5) {
      const s = above / w;
      if (s > maxSlender) {
        maxSlender = s;
        slenderAt = z * g.size;
      }
    }
    const st = stats[z];
    if (leanOutAt === null && z > 2 && hull.length >= 3 && signedDistanceToHull([st.cumCom[0], st.cumCom[1]], hull).distance < 0) {
      leanOutAt = r1(st.zTop);
    }
    if (z % every === 0 || z === g.nz - 1) profile.push({ z: r1(st.zTop), area: r1(st.area), width: r1(w), comX: r1(st.cumCom[0]), comY: r1(st.cumCom[1]) });
  }
  const findings = [];
  const fixes = [];
  const statuses = [];
  const heightToBase = baseWidth > 0 ? height / baseWidth : Infinity;
  if (sd.distance <= 0) {
    statuses.push("fail");
    findings.push({ status: "fail", message: `Centre of mass (${r3(com).join(", ")}) is ${r1(-sd.distance)} mm outside the footprint \u2014 it cannot stand in this orientation and pulls on the bed while printing.`, at: r3(com) });
    fixes.push("Widen the base or add a foot/outrigger on the side the part leans towards, or print it in a different orientation.");
  } else if (tipAngle < 10) {
    statuses.push("warn");
    findings.push({ status: "warn", message: `Tips over if tilted only ${r1(tipAngle)}\xB0 (COM ${r1(comH)} mm high, ${r1(sd.distance)} mm from the edge).`, at: r3(com) });
    fixes.push(`Lower the centre of mass or widen the base: every extra mm of margin adds ~${r1(Math.atan2(1, comH) * 180 / Math.PI)}\xB0 of tip resistance.`);
  } else {
    statuses.push("pass");
    findings.push({ status: "pass", message: `Stands on its own; tips only when tilted more than ${r1(tipAngle)}\xB0.` });
  }
  if (contactArea < 20) {
    statuses.push("fail");
    findings.push({ status: "fail", message: `Only ${r1(contactArea)} mm\xB2 touches the bed \u2014 very likely to detach.` });
    fixes.push("Add a flat face to sit on the bed (cut a flat on round bottoms), or use a brim (Bambu Studio \u2192 Others \u2192 Brim).");
  } else if (heightToBase > 8) {
    statuses.push("fail");
    findings.push({ status: "fail", message: `Tall and narrow: ${r1(height)} mm high on a ${r1(baseWidth)} mm wide base (ratio ${r1(heightToBase)}:1) \u2014 likely to be knocked off by the nozzle.` });
    fixes.push(`Use a brim of ~${Math.ceil(height / 10)} mm, add a sacrificial wider base/mouse ears, or print lying down.`);
  } else if (heightToBase > 4) {
    statuses.push("warn");
    findings.push({ status: "warn", message: `Height-to-base ratio ${r1(heightToBase)}:1 \u2014 add a brim to be safe.` });
    fixes.push("Enable a 5\u20138 mm brim.");
  } else {
    statuses.push("pass");
  }
  if (maxSlender > 20) {
    statuses.push("fail");
    findings.push({ status: "fail", message: `Section at z=${r1(slenderAt)} mm is very slender (${r1(maxSlender)}:1). It will sway under the nozzle \u2014 expect ringing, layer shifts or snapping.` });
    fixes.push("Thicken the slender section, add ribs/gussets, or print it lying down. Printing several copies at once gives each layer time to cool and reduces wobble.");
  } else if (maxSlender > 10) {
    statuses.push("warn");
    findings.push({ status: "warn", message: `Slender section at z=${r1(slenderAt)} mm (${r1(maxSlender)}:1) may wobble \u2014 slow outer walls help.` });
  }
  if (leanOutAt !== null) {
    statuses.push("warn");
    findings.push({ status: "warn", message: `From z\u2248${leanOutAt} mm the printed-so-far part leans past its footprint; the bed alone holds it \u2014 keep the plate clean and consider a brim.` });
  }
  const status = worst(statuses);
  return {
    id: "stability",
    title: "Stability & bed adhesion",
    status,
    summary: findings.filter((f) => f.status === status)[0]?.message ?? findings[0]?.message ?? "",
    accuracy: "estimate",
    findings,
    fixes,
    data: {
      centerOfMass: r3(com),
      contactArea: r1(contactArea),
      supportPolygon: hull.map(([x, y]) => [r2(x), r2(y)]),
      comMargin: r2(sd.distance),
      tipAngle: r1(tipAngle),
      baseMinWidth: r1(baseWidth),
      heightToBase: isFinite(heightToBase) ? r1(heightToBase) : 999,
      maxSlenderness: r1(maxSlender),
      slenderAt: r1(slenderAt),
      leanOutAt,
      profile
    }
  };
}

// src/core/warp.ts
function checkWarp(part) {
  const mat = part.material;
  const g = part.voxels();
  const pts = [];
  let cells = 0;
  for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
    if (!g.data[vIndex(g, x, y, 0)]) continue;
    cells++;
    const [cx, cy] = voxelCenter(g, x, y, 0);
    pts.push([cx, cy]);
  }
  const hull = convexHull(pts);
  let span = 0;
  for (const a of hull) for (const b of hull) span = Math.max(span, Math.hypot(a[0] - b[0], a[1] - b[1]));
  const firstLayerArea = cells * g.size * g.size;
  let sharp = 0;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[(i + hull.length - 1) % hull.length], b = hull[i], c = hull[(i + 1) % hull.length];
    const v1 = [a[0] - b[0], a[1] - b[1]], v2 = [c[0] - b[0], c[1] - b[1]];
    const l1 = Math.hypot(v1[0], v1[1]), l2 = Math.hypot(v2[0], v2[1]);
    if (l1 < 2 || l2 < 2) continue;
    const ang = Math.acos(Math.max(-1, Math.min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))) * 180 / Math.PI;
    if (ang < 100) sharp++;
  }
  const vol = part.mass.volume;
  const bulk = Math.min(1, vol / Math.max(firstLayerArea * 20, 1));
  const sizeF = Math.min(1, Math.max(0, (span - 30) / 150));
  const cornerF = Math.min(1, sharp / 4);
  let score = mat.warpTendency * (0.35 + 0.65 * sizeF) * (1 + 0.35 * cornerF) * (0.8 + 0.4 * bulk);
  const findings = [];
  const fixes = [];
  if (mat.needsEnclosure && !part.printer.enclosed) {
    score = Math.max(score, 0.75);
    findings.push({ status: "fail", message: `${mat.name} needs an enclosed printer; the ${part.printer.name} is open \u2014 expect cracking between layers and lifted corners.` });
    fixes.push(`Print in PLA/PETG instead, or build/buy an enclosure for the ${part.printer.name}.`);
  } else if (mat.needsEnclosure) {
    score *= 0.75;
    findings.push({ status: "info", message: `Keep the ${part.printer.name} door and top closed while printing ${mat.name}.` });
  }
  score = Math.min(1, score);
  const level = score < 0.2 ? "low" : score < 0.45 ? "medium" : "high";
  if (level !== "low") {
    fixes.push("Round the footprint corners (r \u2265 3 mm) or add 'mouse ear' discs at the corners.");
    fixes.push("Enable a brim (Bambu Studio \u2192 Others \u2192 Brim type: Outer brim, 5\u20138 mm).");
    fixes.push("Clean the plate with dish soap; use Textured PEI or glue stick for PETG/ABS.");
    if (span > 120) fixes.push("For long flat parts, split them or add relief slots to cut the continuous shrink length.");
  }
  if (sharp) findings.push({ status: level === "low" ? "info" : "warn", message: `${sharp} sharp corner(s) on the footprint \u2014 corners lift first.` });
  findings.unshift({ status: level === "high" ? "fail" : level === "medium" ? "warn" : "pass", message: `Warp risk ${level} (score ${r2(score)}): ${mat.name}, footprint span ${r1(span)} mm, first layer ${r1(firstLayerArea)} mm\xB2.` });
  return {
    id: "warp",
    title: "Warping risk",
    status: level === "high" ? "fail" : level === "medium" ? "warn" : "pass",
    summary: findings[0].message,
    accuracy: "rough-guide",
    findings,
    fixes,
    data: { score: r2(score), level, footprintSpan: r1(span), firstLayerArea: r1(firstLayerArea), sharpCorners: sharp }
  };
}

// src/core/mg.ts
var OMEGA_LAMBDA = 1.1;
var SWEEPS = 2;
var COARSEST = 1500;
function nodeOffsets(nx, ny) {
  const NX = nx + 1, NY = ny + 1;
  return (i, j, k) => i + NX * (j + NY * k);
}
function finishLevel(nx, ny, nz, elems, scale, nodeDof, nNodes, fixed, Ke) {
  const nid = nodeOffsets(nx, ny);
  const edofs = new Int32Array(elems.length * 24);
  for (let e = 0; e < elems.length; e++) {
    const v = elems[e];
    const i = v % nx, j = Math.floor(v / nx) % ny, k = Math.floor(v / (nx * ny));
    const ns = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)];
    for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) edofs[e * 24 + a * 3 + d] = nodeDof[ns[a]] * 3 + d;
  }
  const diag = new Float64Array(nNodes * 3);
  for (let e = 0; e < elems.length; e++) for (let a = 0; a < 24; a++) diag[edofs[e * 24 + a]] += Ke[a * 25] * scale[e];
  const invDiag = diag.map((d, i) => fixed[i] || d === 0 ? 0 : 1 / d);
  const L = { nx, ny, nz, elems, scale, nodeDof, nNodes, edofs, fixed, invDiag, omega: 0.5 };
  L.omega = OMEGA_LAMBDA / lambdaMax(L, Ke);
  return L;
}
function lambdaMax(L, Ke) {
  const n = L.nNodes * 3;
  let x = new Float64Array(n), y = new Float64Array(n);
  let seed = 12345;
  for (let i = 0; i < n; i++) {
    seed = seed * 1103515245 + 12345 & 2147483647;
    x[i] = L.fixed[i] ? 0 : seed / 2147483647 - 0.5;
  }
  let lam = 1;
  for (let it = 0; it < 15; it++) {
    applyA(L, Ke, x, y);
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) {
      y[i] *= L.invDiag[i];
      num += y[i] * y[i];
      den += x[i] * x[i];
    }
    lam = Math.sqrt(num / (den || 1));
    const norm2 = Math.sqrt(num) || 1;
    for (let i = 0; i < n; i++) y[i] /= norm2;
    [x, y] = [y, x];
  }
  return lam * 1.05;
}
function coarsen(fine, Ke) {
  const cnx = Math.ceil(fine.nx / 2), cny = Math.ceil(fine.ny / 2), cnz = Math.ceil(fine.nz / 2);
  const acc = /* @__PURE__ */ new Map();
  for (let e = 0; e < fine.elems.length; e++) {
    const v = fine.elems[e];
    const i = v % fine.nx, j = Math.floor(v / fine.nx) % fine.ny, k = Math.floor(v / (fine.nx * fine.ny));
    const c = (i >> 1) + cnx * ((j >> 1) + cny * (k >> 1));
    acc.set(c, (acc.get(c) ?? 0) + fine.scale[e]);
  }
  const elems = Int32Array.from([...acc.keys()].sort((a, b) => a - b));
  const scale = Float64Array.from(elems, (c) => acc.get(c) / 4);
  const cNX = cnx + 1, cNY = cny + 1, cNZ = cnz + 1;
  const nodeDof = new Int32Array(cNX * cNY * cNZ).fill(-1);
  const cnid = nodeOffsets(cnx, cny);
  let nNodes = 0;
  for (const v of elems) {
    const i = v % cnx, j = Math.floor(v / cnx) % cny, k = Math.floor(v / (cnx * cny));
    for (let dk = 0; dk <= 1; dk++) for (let dj = 0; dj <= 1; dj++) for (let di = 0; di <= 1; di++) {
      const n = cnid(i + di, j + dj, k + dk);
      if (nodeDof[n] < 0) nodeDof[n] = nNodes++;
    }
  }
  const fNX = fine.nx + 1, fNY = fine.ny + 1;
  const pStart = new Int32Array(fine.nNodes + 1);
  const pNode = [], pW = [];
  const fineNodeGrid = new Int32Array(fine.nNodes);
  for (let n = 0; n < fine.nodeDof.length; n++) if (fine.nodeDof[n] >= 0) fineNodeGrid[fine.nodeDof[n]] = n;
  const cFixed = new Uint8Array(nNodes * 3);
  for (let f = 0; f < fine.nNodes; f++) {
    pStart[f] = pNode.length;
    const n = fineNodeGrid[f];
    const i = n % fNX, j = Math.floor(n / fNX) % fNY, k = Math.floor(n / (fNX * fNY));
    const is = i & 1 ? [i >> 1, (i >> 1) + 1] : [i >> 1], js = j & 1 ? [j >> 1, (j >> 1) + 1] : [j >> 1], ks = k & 1 ? [k >> 1, (k >> 1) + 1] : [k >> 1];
    const w = 1 / (is.length * js.length * ks.length);
    for (const K of ks) for (const J of js) for (const I of is) {
      const c = nodeDof[cnid(I, J, K)];
      if (c < 0) continue;
      pNode.push(c);
      pW.push(w);
      for (let d = 0; d < 3; d++) if (fine.fixed[f * 3 + d]) cFixed[c * 3 + d] = 1;
    }
  }
  pStart[fine.nNodes] = pNode.length;
  fine.pStart = pStart;
  fine.pNode = Int32Array.from(pNode);
  fine.pW = Float64Array.from(pW);
  return finishLevel(cnx, cny, cnz, elems, scale, nodeDof, nNodes, cFixed, Ke);
}
function applyA(L, Ke, x, y) {
  y.fill(0);
  const ue = new Float64Array(24);
  const { edofs, scale } = L;
  for (let e = 0; e < L.elems.length; e++) {
    const o = e * 24, s = scale[e];
    for (let a = 0; a < 24; a++) ue[a] = x[edofs[o + a]];
    for (let a = 0; a < 24; a++) {
      let t = 0;
      const row = a * 24;
      for (let b = 0; b < 24; b++) t += Ke[row + b] * ue[b];
      y[edofs[o + a]] += t * s;
    }
  }
  for (let i = 0; i < y.length; i++) if (L.fixed[i]) y[i] = 0;
}
function factorCoarsest(L, Ke) {
  const free = [];
  const pos = new Int32Array(L.nNodes * 3).fill(-1);
  for (let i = 0; i < L.nNodes * 3; i++) if (!L.fixed[i]) {
    pos[i] = free.length;
    free.push(i);
  }
  const n = free.length;
  const A = new Float64Array(n * n);
  for (let e = 0; e < L.elems.length; e++) {
    const o = e * 24, s = L.scale[e];
    for (let a = 0; a < 24; a++) {
      const pa = pos[L.edofs[o + a]];
      if (pa < 0) continue;
      for (let b = 0; b < 24; b++) {
        const pb = pos[L.edofs[o + b]];
        if (pb >= 0) A[pa * n + pb] += Ke[a * 24 + b] * s;
      }
    }
  }
  let maxD = 0;
  for (let i = 0; i < n; i++) maxD = Math.max(maxD, A[i * n + i]);
  for (let i = 0; i < n; i++) A[i * n + i] += 1e-9 * maxD + (A[i * n + i] === 0 ? maxD : 0);
  for (let j = 0; j < n; j++) {
    let d = A[j * n + j];
    for (let k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
    d = Math.sqrt(Math.max(d, 1e-12 * maxD));
    A[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = A[i * n + j];
      for (let k = 0; k < j; k++) t -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = t / d;
    }
  }
  L.chol = A;
  L.free = Int32Array.from(free);
}
function solveCoarsest(L, b, x) {
  const A = L.chol, free = L.free, n = free.length;
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let t = b[free[i]];
    for (let k = 0; k < i; k++) t -= A[i * n + k] * y[k];
    y[i] = t / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let t = y[i];
    for (let k = i + 1; k < n; k++) t -= A[k * n + i] * y[k];
    y[i] = t / A[i * n + i];
  }
  x.fill(0);
  for (let i = 0; i < n; i++) x[free[i]] = y[i];
}
function multigrid(fine) {
  let nNodes = 0;
  for (const d of fine.nodeDof) if (d >= 0) nNodes++;
  const levels = [finishLevel(fine.nx, fine.ny, fine.nz, Int32Array.from(fine.elems), Float64Array.from(fine.scale), fine.nodeDof, nNodes, fine.fixed, fine.Ke)];
  while (levels[levels.length - 1].nNodes * 3 > COARSEST && levels.length < 12) {
    const c = coarsen(levels[levels.length - 1], fine.Ke);
    if (c.nNodes >= levels[levels.length - 1].nNodes * 0.8) break;
    levels.push(c);
  }
  const last = levels[levels.length - 1];
  const direct = last.nNodes * 3 <= COARSEST * 1.5;
  if (direct) factorCoarsest(last, fine.Ke);
  const Ke = fine.Ke;
  const tmp = levels.map((L) => ({ r: new Float64Array(L.nNodes * 3), Ax: new Float64Array(L.nNodes * 3), x: new Float64Array(L.nNodes * 3), b: new Float64Array(L.nNodes * 3) }));
  const smooth = (L, t, b, x, sweeps) => {
    for (let s = 0; s < sweeps; s++) {
      applyA(L, Ke, x, t.Ax);
      const w = L.omega;
      for (let i = 0; i < x.length; i++) x[i] += w * L.invDiag[i] * (b[i] - t.Ax[i]);
    }
  };
  const vcycle = (l, b, x) => {
    const L = levels[l], t = tmp[l];
    if (l === levels.length - 1) {
      if (direct) solveCoarsest(L, b, x);
      else {
        x.fill(0);
        smooth(L, t, b, x, 20);
      }
      return;
    }
    x.fill(0);
    smooth(L, t, b, x, SWEEPS);
    applyA(L, Ke, x, t.Ax);
    for (let i = 0; i < x.length; i++) t.r[i] = b[i] - t.Ax[i];
    const C = levels[l + 1], tc = tmp[l + 1];
    tc.b.fill(0);
    const pS = L.pStart, pN = L.pNode, pW = L.pW;
    for (let f = 0; f < L.nNodes; f++) for (let q = pS[f]; q < pS[f + 1]; q++) {
      const c = pN[q] * 3, w = pW[q];
      tc.b[c] += w * t.r[f * 3];
      tc.b[c + 1] += w * t.r[f * 3 + 1];
      tc.b[c + 2] += w * t.r[f * 3 + 2];
    }
    for (let i = 0; i < tc.b.length; i++) if (C.fixed[i]) tc.b[i] = 0;
    vcycle(l + 1, tc.b, tc.x);
    for (let f = 0; f < L.nNodes; f++) for (let q = pS[f]; q < pS[f + 1]; q++) {
      const c = pN[q] * 3, w = pW[q];
      x[f * 3] += w * tc.x[c];
      x[f * 3 + 1] += w * tc.x[c + 1];
      x[f * 3 + 2] += w * tc.x[c + 2];
    }
    for (let i = 0; i < x.length; i++) if (L.fixed[i]) x[i] = 0;
    smooth(L, t, b, x, SWEEPS);
  };
  return { apply: (r, z) => vcycle(0, r, z), levels: levels.map((L) => L.elems.length), omegas: levels.map((L) => +L.omega.toFixed(3)) };
}

// src/core/fea.ts
var XI = [-1, 1, 1, -1, -1, 1, 1, -1];
var ETA = [-1, -1, 1, 1, -1, -1, 1, 1];
var ZETA = [-1, -1, -1, -1, 1, 1, 1, 1];
var G = 1 / Math.sqrt(3);
var GAUSS = [];
for (const a of [-G, G]) for (const b of [-G, G]) for (const c of [-G, G]) GAUSS.push([a, b, c]);
function Bmatrix(xi, eta, zeta) {
  const B = new Float64Array(6 * 24);
  for (let i = 0; i < 8; i++) {
    const dx = XI[i] * (1 + ETA[i] * eta) * (1 + ZETA[i] * zeta) / 8 * 2;
    const dy = ETA[i] * (1 + XI[i] * xi) * (1 + ZETA[i] * zeta) / 8 * 2;
    const dz = ZETA[i] * (1 + XI[i] * xi) * (1 + ETA[i] * eta) / 8 * 2;
    const c = i * 3;
    B[0 * 24 + c] = dx;
    B[1 * 24 + c + 1] = dy;
    B[2 * 24 + c + 2] = dz;
    B[3 * 24 + c] = dy;
    B[3 * 24 + c + 1] = dx;
    B[4 * 24 + c + 1] = dz;
    B[4 * 24 + c + 2] = dy;
    B[5 * 24 + c] = dz;
    B[5 * 24 + c + 2] = dx;
  }
  return B;
}
function Dmatrix(E, nu) {
  const l = E * nu / ((1 + nu) * (1 - 2 * nu));
  const mu = E / (2 * (1 + nu));
  const D = new Float64Array(36);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) D[i * 6 + j] = l + (i === j ? 2 * mu : 0);
  for (let i = 3; i < 6; i++) D[i * 6 + i] = mu;
  return D;
}
var GAUSS_B = GAUSS.map(([a, b, c]) => Bmatrix(a, b, c));
function unitStiffness(nu) {
  const D = Dmatrix(1, nu);
  const K = new Float64Array(24 * 24);
  const detJ = 1 / 8;
  const DB = new Float64Array(6 * 24);
  for (const B of GAUSS_B) {
    DB.fill(0);
    for (let i = 0; i < 6; i++) for (let k = 0; k < 6; k++) {
      const d = D[i * 6 + k];
      if (!d) continue;
      for (let j = 0; j < 24; j++) DB[i * 24 + j] += d * B[k * 24 + j];
    }
    for (let a = 0; a < 24; a++) for (let b = 0; b < 24; b++) {
      let s = 0;
      for (let k = 0; k < 6; k++) s += B[k * 24 + a] * DB[k * 24 + b];
      K[a * 24 + b] += s * detJ;
    }
  }
  return K;
}
var TRACE = typeof process !== "undefined" && !!process.env?.PHYX3D_TRACE;
var FACE_NB = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
function solveFea(part, lc, opts = {}) {
  const target = opts.elements ?? 25e3;
  const maxEl = opts.maxElements ?? Math.max(target, 6e4);
  let size = opts.elementSize ?? Math.max(0.2, Math.cbrt(part.mass.volume / target));
  const buildModel = (grid2) => {
    const [bnx2, bny2, bnz2] = part.buildDir;
    const { nx: nx2, ny: ny2, nz: nz2 } = grid2;
    const h2 = grid2.size;
    const mat2 = part.material;
    const E2 = mat2.youngsModulus;
    const Ku2 = unitStiffness(mat2.poisson);
    const NX2 = nx2 + 1, NY2 = ny2 + 1;
    const nodeId2 = (i, j, k) => i + NX2 * (j + NY2 * k);
    const nodePos2 = (n) => {
      const i = n % NX2, j = Math.floor(n / NX2) % NY2, k = Math.floor(n / (NX2 * NY2));
      return [grid2.origin[0] + i * h2, grid2.origin[1] + j * h2, grid2.origin[2] + k * h2];
    };
    const elemVox = [];
    for (let k = 0; k < nz2; k++) for (let j = 0; j < ny2; j++) for (let i = 0; i < nx2; i++) if (grid2.data[vIndex(grid2, i, j, k)]) elemVox.push(vIndex(grid2, i, j, k));
    const elemNodes2 = (v) => {
      const i = v % nx2, j = Math.floor(v / nx2) % ny2, k = Math.floor(v / (nx2 * ny2));
      return [nodeId2(i, j, k), nodeId2(i + 1, j, k), nodeId2(i + 1, j + 1, k), nodeId2(i, j + 1, k), nodeId2(i, j, k + 1), nodeId2(i + 1, j, k + 1), nodeId2(i + 1, j + 1, k + 1), nodeId2(i, j + 1, k + 1)];
    };
    const totalNodes2 = NX2 * NY2 * (nz2 + 1);
    const used = new Uint8Array(totalNodes2);
    for (const v of elemVox) for (const n of elemNodes2(v)) used[n] = 1;
    const activeNodes = [];
    for (let n = 0; n < totalNodes2; n++) if (used[n]) activeNodes.push(n);
    let zMin = Infinity, zMax = -Infinity, xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const n of activeNodes) {
      const [x, y, z2] = nodePos2(n);
      zMin = Math.min(zMin, z2);
      zMax = Math.max(zMax, z2);
      xMin = Math.min(xMin, x);
      xMax = Math.max(xMax, x);
      yMin = Math.min(yMin, y);
      yMax = Math.max(yMax, y);
    }
    const inRegion2 = (r4, p) => {
      if ("face" in r4) {
        const d = Math.max(r4.depth ?? 0, h2 * 0.5);
        switch (r4.face) {
          case "bottom":
            return p[2] <= zMin + d;
          case "top":
            return p[2] >= zMax - d;
          case "-x":
            return p[0] <= xMin + d;
          case "+x":
            return p[0] >= xMax - d;
          case "-y":
            return p[1] <= yMin + d;
          case "+y":
            return p[1] >= yMax - d;
        }
      }
      if ("box" in r4) {
        const e = h2 * 0.5;
        return [0, 1, 2].every((i) => p[i] >= r4.box.min[i] - e && p[i] <= r4.box.max[i] + e);
      }
      if ("rel" in r4) {
        const lo = [xMin, yMin, zMin], hi = [xMax, yMax, zMax];
        const e = h2 * 0.5;
        return [0, 1, 2].every((i) => p[i] >= lo[i] + r4.rel.min[i] * (hi[i] - lo[i]) - e && p[i] <= lo[i] + r4.rel.max[i] * (hi[i] - lo[i]) + e);
      }
      const c = r4.sphere.center;
      return Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]) <= r4.sphere.radius + h2 * 0.5;
    };
    const fixedNode2 = new Uint8Array(totalNodes2);
    let nFixed = 0;
    for (const n of activeNodes) if (lc.fixed.some((r4) => inRegion2(r4, nodePos2(n)))) {
      fixedNode2[n] = 1;
      nFixed++;
    }
    if (!nFixed) throw new Error("No part of the model lies in the 'fixed' region \u2014 nothing holds the part.");
    const elemAt = new Int32Array(nx2 * ny2 * nz2).fill(-1);
    elemVox.forEach((v, e) => {
      elemAt[v] = e;
    });
    const reached = new Uint8Array(elemVox.length);
    const queue = [];
    elemVox.forEach((v, e) => {
      if (elemNodes2(v).filter((n) => fixedNode2[n]).length >= 3) {
        reached[e] = 1;
        queue.push(e);
      }
    });
    while (queue.length) {
      const v = elemVox[queue.pop()];
      const i = v % nx2, j = Math.floor(v / nx2) % ny2, k = Math.floor(v / (nx2 * ny2));
      for (const [di, dj, dk] of FACE_NB) {
        const a = i + di, b = j + dj, c = k + dk;
        if (a < 0 || b < 0 || c < 0 || a >= nx2 || b >= ny2 || c >= nz2) continue;
        const e2 = elemAt[vIndex(grid2, a, b, c)];
        if (e2 >= 0 && !reached[e2]) {
          reached[e2] = 1;
          queue.push(e2);
        }
      }
    }
    const elements2 = elemVox.filter((_, e) => reached[e]);
    const dropped2 = elemVox.length - elements2.length;
    return { bnx: bnx2, bny: bny2, bnz: bnz2, nx: nx2, ny: ny2, nz: nz2, h: h2, mat: mat2, E: E2, Ku: Ku2, NX: NX2, NY: NY2, nodeId: nodeId2, nodePos: nodePos2, elemNodes: elemNodes2, totalNodes: totalNodes2, activeNodes, inRegion: inRegion2, fixedNode: fixedNode2, elements: elements2, dropped: dropped2 };
  };
  let grid = voxelize(part.designMesh, +size.toFixed(4));
  let M = buildModel(grid);
  const keptShare = () => M.elements.length * M.h ** 3 / Math.max(part.mass.volume, 1e-9);
  while (!opts.elementSize && Math.abs(keptShare() - 1) > 0.12 && size > 0.2 && countSolid(grid) / 0.75 ** 3 <= maxEl) {
    size *= 0.75;
    grid = voxelize(part.designMesh, +size.toFixed(4));
    M = buildModel(grid);
  }
  const captured = keptShare();
  const { bnx, bny, bnz, nx, ny, nz, h, mat, E, Ku, NX, NY, nodeId, nodePos, elemNodes, totalNodes, inRegion, fixedNode, elements, dropped } = M;
  const dofOf = new Int32Array(totalNodes).fill(-1);
  let nNodes = 0;
  for (const v of elements) for (const n of elemNodes(v)) if (dofOf[n] < 0) dofOf[n] = nNodes++;
  const ndof = nNodes * 3;
  const nodeOfDof = new Int32Array(nNodes);
  for (let n = 0; n < totalNodes; n++) if (dofOf[n] >= 0) nodeOfDof[dofOf[n]] = n;
  const edofs = new Int32Array(elements.length * 24);
  elements.forEach((v, e) => {
    const ns = elemNodes(v);
    for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) edofs[e * 24 + a * 3 + d] = dofOf[ns[a]] * 3 + d;
  });
  const fixedDof = new Uint8Array(ndof);
  for (let i = 0; i < nNodes; i++) if (fixedNode[nodeOfDof[i]]) fixedDof[i * 3] = fixedDof[i * 3 + 1] = fixedDof[i * 3 + 2] = 1;
  const f = new Float64Array(ndof);
  for (const load of lc.loads) {
    const nodes = [];
    for (let i = 0; i < nNodes; i++) if (inRegion(load.region, nodePos(nodeOfDof[i]))) nodes.push(i);
    if (!nodes.length) throw new Error(`Load region ${JSON.stringify(load.region)} does not touch the part.`);
    for (const i of nodes) for (let d = 0; d < 3; d++) f[i * 3 + d] += load.force[d] / nodes.length;
  }
  if (lc.acceleration) {
    const massE = h ** 3 / 1e9 * mat.density * 1e3 * part.estimateGrams().solidFraction;
    for (let e = 0; e < elements.length; e++) for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) {
      f[edofs[e * 24 + a * 3 + d]] += massE * 9.81 * lc.acceleration[d] / 8;
    }
  }
  for (let i = 0; i < ndof; i++) if (fixedDof[i]) f[i] = 0;
  const up = new Float64Array(ndof);
  const presc = [];
  for (const dsp of lc.displacements ?? []) {
    const nodes = [];
    for (let i = 0; i < nNodes; i++) if (inRegion(dsp.region, nodePos(nodeOfDof[i]))) nodes.push(i);
    if (!nodes.length) throw new Error(`Displacement region ${JSON.stringify(dsp.region)} does not touch the part.`);
    const dofs = [];
    for (const i of nodes) for (let d = 0; d < 3; d++) {
      if (Math.abs(dsp.move[d]) < 1e-12) continue;
      const k = i * 3 + d;
      if (fixedDof[k]) continue;
      fixedDof[k] = 1;
      up[k] = dsp.move[d];
      dofs.push(k);
    }
    presc.push({ move: dsp.move, dofs });
  }
  const scale = E * h;
  const Ke = Ku;
  const ue = new Float64Array(24);
  const matvec = (x, y) => {
    y.fill(0);
    for (let e = 0; e < elements.length; e++) {
      const o = e * 24;
      for (let a = 0; a < 24; a++) ue[a] = x[edofs[o + a]];
      for (let a = 0; a < 24; a++) {
        let s = 0;
        const row = a * 24;
        for (let b = 0; b < 24; b++) s += Ke[row + b] * ue[b];
        y[edofs[o + a]] += s * scale;
      }
    }
    for (let i = 0; i < ndof; i++) if (fixedDof[i]) y[i] = 0;
  };
  const diag = new Float64Array(ndof);
  for (let e = 0; e < elements.length; e++) for (let a = 0; a < 24; a++) diag[edofs[e * 24 + a]] += Ke[a * 25] * scale;
  const invD = diag.map((d, i) => fixedDof[i] || d === 0 ? 0 : 1 / d);
  const kFull = (x, y) => {
    y.fill(0);
    for (let e = 0; e < elements.length; e++) {
      const o = e * 24;
      for (let a = 0; a < 24; a++) ue[a] = x[edofs[o + a]];
      for (let a = 0; a < 24; a++) {
        let s2 = 0;
        const row = a * 24;
        for (let b = 0; b < 24; b++) s2 += Ke[row + b] * ue[b];
        y[edofs[o + a]] += s2 * scale;
      }
    }
  };
  if (presc.length) {
    const kup = new Float64Array(ndof);
    kFull(up, kup);
    for (let i = 0; i < ndof; i++) if (!fixedDof[i]) f[i] -= kup[i];
  }
  const jacobi = (rr, zz) => {
    for (let i = 0; i < ndof; i++) zz[i] = rr[i] * invD[i];
  };
  let precond = jacobi;
  if ((opts.preconditioner ?? "multigrid") === "multigrid") {
    const mg = multigrid({ nx, ny, nz, elems: elements, scale: new Float64Array(elements.length).fill(scale), nodeDof: dofOf, fixed: fixedDof, Ke });
    if (TRACE) console.error("mg levels", mg.levels, "omega", mg.omegas);
    precond = mg.apply;
  }
  const u = new Float64Array(ndof);
  const r = Float64Array.from(f);
  const z = new Float64Array(ndof);
  precond(r, z);
  const pdir = Float64Array.from(z);
  const Ap = new Float64Array(ndof);
  let rz = dot(r, z);
  const fNorm = Math.sqrt(dot(f, f)) || 1;
  const tol = opts.tolerance ?? 1e-6;
  const maxIt = opts.maxIterations ?? 1e4;
  let it = 0, converged = false, residual = 1;
  for (; it < maxIt; it++) {
    matvec(pdir, Ap);
    const alpha = rz / (dot(pdir, Ap) || 1e-300);
    for (let i = 0; i < ndof; i++) {
      u[i] += alpha * pdir[i];
      r[i] -= alpha * Ap[i];
    }
    residual = Math.sqrt(dot(r, r)) / fNorm;
    if (TRACE && it % 500 === 0) console.error("it", it, residual.toExponential(2));
    if (residual < tol) {
      converged = true;
      it++;
      break;
    }
    precond(r, z);
    const rzNew = dot(r, z);
    const beta = rzNew / rz;
    rz = rzNew;
    for (let i = 0; i < ndof; i++) pdir[i] = z[i] + beta * pdir[i];
  }
  for (let i = 0; i < ndof; i++) if (up[i]) u[i] = up[i];
  const reactions = [];
  if (presc.length) {
    const ku = new Float64Array(ndof);
    kFull(u, ku);
    for (const p of presc) {
      const F = [0, 0, 0];
      for (const k of p.dofs) F[k % 3] += ku[k];
      reactions.push({ move: p.move, force: F, nodes: p.dofs.length });
    }
  }
  const D = Dmatrix(E, mat.poisson);
  const vm = new Float32Array(elements.length);
  const sz = new Float32Array(elements.length);
  const sf = new Float32Array(elements.length);
  const strain = new Float64Array(6), stress = new Float64Array(6);
  const knock = strengthKnockdown(part);
  for (let e = 0; e < elements.length; e++) {
    for (let a = 0; a < 24; a++) ue[a] = u[edofs[e * 24 + a]];
    let maxVm = 0, maxSz = -Infinity;
    for (const B of GAUSS_B) {
      for (let i = 0; i < 6; i++) {
        let s = 0;
        for (let j = 0; j < 24; j++) s += B[i * 24 + j] * ue[j];
        strain[i] = s / h;
      }
      for (let i = 0; i < 6; i++) {
        let s = 0;
        for (let j = 0; j < 6; j++) s += D[i * 6 + j] * strain[j];
        stress[i] = s;
      }
      const [sx, sy, szz, txy, tyz, tzx] = stress;
      const v = Math.sqrt(0.5 * ((sx - sy) ** 2 + (sy - szz) ** 2 + (szz - sx) ** 2) + 3 * (txy * txy + tyz * tyz + tzx * tzx));
      if (v > maxVm) maxVm = v;
      const tx = sx * bnx + txy * bny + tzx * bnz, ty = txy * bnx + sy * bny + tyz * bnz, tz = tzx * bnx + tyz * bny + szz * bnz;
      const sn = tx * bnx + ty * bny + tz * bnz;
      const shear = Math.hypot(tx - sn * bnx, ty - sn * bny, tz - sn * bnz);
      const across = Math.max(sn, 0) + 0.5 * shear;
      if (across > maxSz) maxSz = across;
    }
    vm[e] = maxVm;
    sz[e] = maxSz;
  }
  for (let e = 0; e < elements.length; e++) {
    const sfXY = mat.tensileXY * knock / Math.max(vm[e], 1e-9);
    const sfZ = mat.tensileZ * knock / Math.max(sz[e], 1e-9);
    sf[e] = Math.min(sfXY, sfZ, 999);
  }
  const meanU = [0, 0, 0];
  for (let e = 0; e < elements.length; e++) for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) meanU[d] += u[edofs[e * 24 + a * 3 + d]] / 8;
  for (let d = 0; d < 3; d++) meanU[d] /= Math.max(1, elements.length);
  let maxU = 0, maxUAt = 0;
  for (let i = 0; i < nNodes; i++) {
    const d = Math.hypot(u[i * 3], u[i * 3 + 1], u[i * 3 + 2]);
    if (d > maxU) {
      maxU = d;
      maxUAt = nodeOfDof[i];
    }
  }
  return {
    grid,
    elements: Int32Array.from(elements),
    vonMises: vm,
    sigmaZ: sz,
    safety: sf,
    maxDisplacement: maxU,
    maxDisplacementAt: nodePos(maxUAt),
    iterations: it,
    converged,
    residual,
    captured,
    meanDisplacement: meanU,
    droppedElements: dropped,
    reactions
  };
}
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function strengthKnockdown(part) {
  return 0.55 + 0.45 * part.estimateGrams().solidFraction;
}
function elementCenter(res, e) {
  const g = res.grid;
  const v = res.elements[e];
  const i = v % g.nx, j = Math.floor(v / g.nx) % g.ny, k = Math.floor(v / (g.nx * g.ny));
  return [g.origin[0] + (i + 0.5) * g.size, g.origin[1] + (j + 0.5) * g.size, g.origin[2] + (k + 0.5) * g.size];
}
function scaleFea(res, f) {
  const sc = (a) => a.map((v) => v * f);
  return {
    ...res,
    vonMises: res.vonMises.map((v) => v * f),
    sigmaZ: res.sigmaZ.map((v) => v * f),
    safety: res.safety.map((v) => Math.min(999, v / f)),
    maxDisplacement: res.maxDisplacement * f,
    meanDisplacement: sc(res.meanDisplacement),
    reactions: res.reactions.map((r) => ({ ...r, force: sc(r.force) }))
  };
}
function checkStrength(part, lc, opts = {}) {
  const res = opts.result ?? solveFea(part, lc, opts);
  const need = opts.requiredSafety ?? 2;
  const mat = part.material;
  const knock = strengthKnockdown(part);
  const order = Array.from(res.safety.keys()).sort((a, b) => res.safety[a] - res.safety[b]);
  const hotspots = [];
  for (const e of order) {
    const at = elementCenter(res, e);
    if (hotspots.some((h) => Math.hypot(h.at[0] - at[0], h.at[1] - at[1], h.at[2] - at[2]) < 8)) continue;
    const across = mat.tensileZ * knock / Math.max(res.sigmaZ[e], 1e-9) < mat.tensileXY * knock / Math.max(res.vonMises[e], 1e-9);
    hotspots.push({ at: r3(at), safety: r2(res.safety[e]), mode: across ? "across-layers" : "along-layers" });
    if (hotspots.length >= 5) break;
  }
  const weakest = hotspots[0];
  let maxVm = 0, maxSz = 0;
  for (let e = 0; e < res.elements.length; e++) {
    maxVm = Math.max(maxVm, res.vonMises[e]);
    maxSz = Math.max(maxSz, res.sigmaZ[e]);
  }
  const sfMin = weakest?.safety ?? 999;
  const unreliable = [];
  const size = Math.max(...part.bbox.size);
  if (!res.converged && res.residual > 1e-3) unreliable.push(`the solver stopped after ${res.iterations} iterations without converging (residual ${res.residual.toExponential(1)})`);
  if (Math.abs(res.captured - 1) > 0.2) unreliable.push(`the ${r2(res.grid.size)} mm element grid holds only ${Math.round(res.captured * 100)} % of the part's volume (walls thinner than ~${r2(res.grid.size * 2)} mm are not resolved)`);
  if (res.maxDisplacement > 0.1 * size) unreliable.push(`it bends ${res.maxDisplacement > 1e4 ? "without limit" : `${r2(res.maxDisplacement)} mm`}, more than 10 % of its size \u2014 beyond what a linear model can describe (a flexible material, or part of the model hanging by a thread)`);
  if (res.droppedElements > 0.05 * (res.elements.length + res.droppedElements)) unreliable.push(`${res.droppedElements} of ${res.elements.length + res.droppedElements} elements are not joined to the fixed region`);
  const reliable = unreliable.length === 0;
  const status = !reliable ? "warn" : sfMin < 1 ? "fail" : sfMin < need ? "warn" : "pass";
  const findings = hotspots.map((h) => ({
    status: h.safety < 1 ? "fail" : h.safety < need ? "warn" : "pass",
    message: `Safety factor ${h.safety} at (${h.at.join(", ")}) \u2014 ${h.mode === "across-layers" ? "layers would split apart here" : "material would yield/crack here"}.`,
    at: h.at
  }));
  for (const r of res.reactions) {
    const L = Math.hypot(...r.move) || 1;
    const F = Math.abs((r.force[0] * r.move[0] + r.force[1] * r.move[1] + r.force[2] * r.move[2]) / L);
    findings.push({ status: "info", message: `Pushing ${r.move.map((v) => r2(v)).join(", ")} mm takes about ${r2(F)} N (${r2(F / 9.81)} kgf).` });
  }
  if (!reliable) findings.unshift({ status: "warn", message: `Unreliable result: ${unreliable.join("; ")}.` });
  else if (!res.converged) findings.push({ status: "info", message: `Solver stopped after ${res.iterations} iterations at residual ${res.residual.toExponential(1)}; close enough that the numbers hold.` });
  if (res.droppedElements) findings.push({ status: "info", message: `${res.droppedElements} voxels not connected to the fixed region were ignored.` });
  const fixes = [];
  if (status !== "pass") {
    if (weakest?.mode === "across-layers") fixes.push("The weak spot is pulled across layers: rotate the part so the load runs along the layers (lay it on its side), or add a fillet/gusset there.");
    fixes.push(`Thicken the section near (${weakest?.at.join(", ")}) or add a fillet (r \u2265 2 mm) to spread the stress.`);
    fixes.push("In Bambu Studio raise wall loops to 4\u20136 and infill to 30\u201340% (walls add far more strength than infill).");
    if (mat.id === "PLA") fixes.push("PETG or PLA-CF handles impact/creep better than PLA for loaded parts.");
  }
  return {
    id: "strength",
    title: "Strength under load",
    status,
    summary: `${reliable ? "" : `UNRELIABLE (${unreliable.map((u) => u.split(" (")[0]).join("; ")}) \u2014 `}Minimum safety factor ${r2(sfMin)} (need \u2265 ${need}) \u2014 ${weakest?.mode === "across-layers" ? "limited by layer adhesion" : "limited by material strength"}; max deflection ${r2(res.maxDisplacement)} mm${res.reactions.length ? `; pushing it takes ${res.reactions.map((r) => {
      const L = Math.hypot(...r.move) || 1;
      return `${r2(Math.abs((r.force[0] * r.move[0] + r.force[1] * r.move[1] + r.force[2] * r.move[2]) / L))} N`;
    }).join(" + ")}` : ""}.`,
    accuracy: "rough-guide",
    findings,
    fixes,
    data: {
      minSafetyFactor: r2(sfMin),
      weakestAt: weakest?.at ?? [0, 0, 0],
      failureMode: weakest?.mode ?? "along-layers",
      maxVonMises: r2(maxVm),
      maxAcrossLayerStress: r2(maxSz),
      maxDeflection: r2(res.maxDisplacement),
      maxDeflectionAt: r3(res.maxDisplacementAt),
      elements: res.elements.length,
      elementSize: r2(res.grid.size),
      iterations: res.iterations,
      converged: res.converged,
      residual: +res.residual.toExponential(2),
      captured: r2(res.captured),
      reliable,
      unreliable,
      strengthKnockdown: r2(knock),
      hotspots,
      pushForces: res.reactions.map((r) => {
        const L = Math.hypot(...r.move) || 1;
        return { move: r.move, forceN: r2(Math.abs((r.force[0] * r.move[0] + r.force[1] * r.move[1] + r.force[2] * r.move[2]) / L)) };
      })
    },
    fea: res
  };
}

// src/core/physics.ts
import RAPIER from "@dimforge/rapier3d-compat";
var ready = null;
function initPhysics() {
  return ready ??= RAPIER.init();
}
var G2 = 9810;
var TO_N = 1e-6;
var CONTACT_TIME = { concrete: 8e-4, tile: 1e-3, wood: 2e-3, carpet: 6e-3 };
var RIGID_E = 2500;
var FLEXIBLE_E = 200;
function contactTime(floor, E) {
  return CONTACT_TIME[floor] * Math.max(1, Math.sqrt(RIGID_E / E));
}
function buildBody(part, maxBoxes = 400) {
  let size = Math.max(0.5, Math.cbrt(part.mass.volume / 6e3));
  let grid, raw;
  for (; ; ) {
    grid = voxelize(part.mesh, size);
    raw = greedyBoxes(grid);
    if (raw.length <= maxBoxes || size > 20) break;
    size *= 1.35;
  }
  const com = part.mass.centerOfMass;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const b of raw) for (let k = 0; k < 3; k++) {
    lo[k] = Math.min(lo[k], b[k]);
    hi[k] = Math.max(hi[k], b[k + 3]);
  }
  const bb = part.bbox;
  const map = (k, v) => bb.min[k] + (v - lo[k]) / Math.max(hi[k] - lo[k], 1) * bb.size[k];
  const boxes = raw.map((b) => {
    const out = [];
    for (let k = 0; k < 3; k++) out.push((map(k, b[k]) + map(k, b[k + 3])) / 2 - com[k]);
    for (let k = 0; k < 3; k++) out.push((map(k, b[k + 3]) - map(k, b[k])) / 2);
    return out;
  });
  return { boxes, com: [com[0], com[1], com[2]], massGrams: part.estimateGrams().grams, grid };
}
function makeWorld() {
  const world = new RAPIER.World({ x: 0, y: 0, z: -G2 });
  world.lengthUnit = 1e3;
  world.timestep = 1 / 600;
  world.numSolverIterations = 8;
  const floorBody = world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation(0, 0, -50));
  const floor = world.createCollider(RAPIER.ColliderDesc.cuboid(5e3, 5e3, 50).setFriction(0.5).setRestitution(0.3), floorBody);
  return { world, bodies: [], floor };
}
function addPart(sim, part, body, pos, rot, ccd = false) {
  const rb = sim.world.createRigidBody(
    RAPIER.RigidBodyDesc.dynamic().setTranslation(pos.x, pos.y, pos.z).setRotation(rot).setCcdEnabled(ccd).setCanSleep(true)
  );
  let volume = 0;
  for (const b of body.boxes) volume += 8 * b[3] * b[4] * b[5];
  const density = body.massGrams / volume;
  for (const b of body.boxes) {
    sim.world.createCollider(
      RAPIER.ColliderDesc.cuboid(b[3], b[4], b[5]).setTranslation(b[0], b[1], b[2]).setDensity(density).setFriction(part.material.friction).setRestitution(part.material.restitution).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Average).setRestitutionCombineRule(RAPIER.CoefficientCombineRule.Average),
      rb
    );
  }
  sim.bodies.push(rb);
  return rb;
}
function rotate(q, v) {
  const { x, y, z, w } = q;
  const ix = w * v[0] + y * v[2] - z * v[1];
  const iy = w * v[1] + z * v[0] - x * v[2];
  const iz = w * v[2] + x * v[1] - y * v[0];
  const iw = -x * v[0] - y * v[1] - z * v[2];
  return [ix * w + iw * -x + iy * -z - iz * -y, iy * w + iw * -y + iz * -x - ix * -z, iz * w + iw * -z + ix * -y - iy * -x];
}
var conj = (q) => ({ x: -q.x, y: -q.y, z: -q.z, w: q.w });
var IDENT = { x: 0, y: 0, z: 0, w: 1 };
function angleBetween(a, b) {
  const d = Math.abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
  return 2 * Math.acos(Math.min(1, d)) * 180 / Math.PI;
}
function mulberry32(seed) {
  return () => {
    seed |= 0;
    seed = seed + 1831565813 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function randomQuat(rnd) {
  const u1 = rnd(), u2 = rnd() * Math.PI * 2, u3 = rnd() * Math.PI * 2;
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
  return { x: a * Math.sin(u2), y: a * Math.cos(u2), z: b * Math.sin(u3), w: b * Math.cos(u3) };
}
function quatFromEulerDeg(rx, ry, rz) {
  const q = (ax, deg) => {
    const h = deg * Math.PI / 360, s = Math.sin(h);
    return { x: ax[0] * s, y: ax[1] * s, z: ax[2] * s, w: Math.cos(h) };
  };
  return qmul(q([0, 0, 1], rz), qmul(q([0, 1, 0], ry), q([1, 0, 0], rx)));
}
function qmul(a, b) {
  return {
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
  };
}
function lowest(body, pos, q) {
  let best = Infinity, local = [0, 0, 0];
  for (const b of body.boxes) {
    for (let c = 0; c < 8; c++) {
      const p = [b[0] + (c & 1 ? b[3] : -b[3]), b[1] + (c & 2 ? b[4] : -b[4]), b[2] + (c & 4 ? b[5] : -b[5])];
      const w = rotate(q, p);
      if (w[2] + pos.z < best) {
        best = w[2] + pos.z;
        local = p;
      }
    }
  }
  return { z: best, local };
}
function restingFace(q) {
  const down = rotate(conj(q), [0, 0, -1]);
  const axes = [["bottom (as printed)", -down[2]], ["top", down[2]], ["-X side", -down[0]], ["+X side", down[0]], ["-Y side", -down[1]], ["+Y side", down[1]]];
  axes.sort((a, b) => b[1] - a[1]);
  const [name, v] = axes[0];
  return v > 0.97 ? name : `${name} (tilted ${r1(Math.acos(Math.min(1, v)) * 180 / Math.PI)}\xB0)`;
}
async function dropTest(part, opts = {}) {
  await initPhysics();
  const body = buildBody(part);
  const height = opts.height ?? 1e3;
  const floor = opts.floor ?? "tile";
  const rnd = mulberry32(opts.seed ?? 42);
  const starts = opts.orientation ? [quatFromEulerDeg(...opts.orientation)] : Array.from({ length: opts.trials ?? 8 }, () => randomQuat(rnd));
  const trials = [];
  for (const q0 of starts) {
    const sim = makeWorld();
    const lo = lowest(body, { x: 0, y: 0, z: 0 }, q0);
    const rb = addPart(sim, part, body, { x: 0, y: 0, z: height - lo.z }, q0, true);
    let prevV = rb.linvel(), prevW = rb.angvel(), prevQ = rb.rotation(), prevP = rb.translation();
    let impact = null;
    let contacts = 0, inContact = false, t = 0, settle = 0;
    const frames = [];
    const dt = sim.world.timestep;
    for (let step = 0; step < 600 * 6; step++) {
      sim.world.step();
      t += dt;
      const v = rb.linvel(), q = rb.rotation(), p = rb.translation();
      const lz = lowest(body, p, q).z;
      const touching = lz < 1;
      if (touching && !inContact) contacts++;
      inContact = touching;
      if (!impact && v.z - prevV.z > 0.3 * Math.abs(prevV.z) && prevV.z < -100) {
        const low = lowest(body, prevP, prevQ);
        const r = rotate(prevQ, low.local);
        const vp = prevV.z + (prevW.x * r[1] - prevW.y * r[0]);
        const dv = Math.hypot(v.x - prevV.x, v.y - prevV.y, v.z - prevV.z);
        impact = { speed: Math.abs(vp) / 1e3, dv: dv / 1e3, point: [low.local[0] + body.com[0], low.local[1] + body.com[1], low.local[2] + body.com[2]] };
      }
      if (opts.record && step % 10 === 0) frames.push({ t: r2(t), p: [r1(p.x), r1(p.y), r1(p.z)], q: [q.x, q.y, q.z, q.w] });
      prevV = v;
      prevW = rb.angvel();
      prevQ = q;
      prevP = p;
      if (impact && rb.isSleeping()) {
        settle = t;
        break;
      }
      settle = t;
    }
    const e = part.material.restitution;
    const speed = impact?.speed ?? Math.sqrt(2 * 9.81 * (height / 1e3));
    const dvBody = Math.max(impact?.dv ?? 0, speed * (1 + e) * 0.5);
    const peakG = dvBody / contactTime(floor, part.material.youngsModulus) / 9.81;
    trials.push({
      start: [q0.x, q0.y, q0.z, q0.w].map((x) => +x.toFixed(4)),
      impactSpeed: r2(speed),
      peakG: Math.round(peakG),
      impactPoint: r3(impact?.point ?? body.com),
      bounces: Math.max(0, contacts - 1),
      restsOn: restingFace(rb.rotation()),
      settleTime: r2(settle),
      ...opts.record ? { frames } : {}
    });
    sim.world.free();
  }
  const worstTrial = trials.reduce((a, b) => b.peakG > a.peakG ? b : a);
  const findings = [];
  const statuses = [];
  let impactStress;
  const flexible = part.material.youngsModulus < FLEXIBLE_E;
  if (opts.stress !== false && flexible) {
    statuses.push("pass");
    findings.push({ status: "pass", message: `${part.material.name} is flexible: it absorbs the impact by bending (~${worstTrial.peakG} g) rather than cracking \u2014 drops don't break flexible parts. Check instead that it doesn't deform too much in use.` });
  } else if (opts.stress !== false) {
    const dir = [
      body.com[0] - worstTrial.impactPoint[0],
      body.com[1] - worstTrial.impactPoint[1],
      body.com[2] - worstTrial.impactPoint[2]
    ];
    const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
    const accel = [-dir[0] / len * worstTrial.peakG, -dir[1] / len * worstTrial.peakG, -dir[2] / len * worstTrial.peakG];
    try {
      const radius = Math.max(4, Math.max(part.bbox.size[0], part.bbox.size[1], part.bbox.size[2]) * 0.06);
      let flexNote;
      const fixedPatch = [{ sphere: { center: part.toDesign(worstTrial.impactPoint), radius } }];
      const opts2 = { elements: 6e3, maxElements: 6e4, tolerance: 1e-4, maxIterations: 3e3, requiredSafety: 1.2 };
      let s = checkStrength(part, { fixed: fixedPatch, loads: [], acceleration: part.dirToDesign(accel) }, opts2);
      const aVec = part.dirToDesign(accel);
      const aLen = Math.hypot(...aVec) || 1;
      const md = s.fea.meanDisplacement;
      const deltaCom = Math.abs((md[0] * aVec[0] + md[1] * aVec[1] + md[2] * aVec[2]) / aLen) / 1e3;
      const gFlex = deltaCom > 0 ? worstTrial.impactSpeed * Math.sqrt(worstTrial.peakG * 9.81 / deltaCom) / 9.81 : Infinity;
      if (s.data.residual < 1e-3 && gFlex < worstTrial.peakG * 0.9) {
        const f = gFlex / worstTrial.peakG;
        flexNote = { status: "info", message: `The part flexes enough to soften the impact: it stops over ~${r1(deltaCom * 1e3 * worstTrial.peakG / gFlex)} mm, so it feels ~${Math.round(gFlex)} g instead of the ${worstTrial.peakG} g a rigid part would.` };
        worstTrial.peakG = Math.round(gFlex);
        s = checkStrength(part, { fixed: fixedPatch, loads: [], acceleration: [aVec[0] * f, aVec[1] * f, aVec[2] * f] }, { ...opts2, result: scaleFea(s.fea, f) });
      }
      impactStress = s.data;
      if (!s.data.reliable) {
        statuses.push("warn");
        findings.push({ status: "warn", message: `Impact stress unreliable, so no verdict on breaking: ${s.data.unreliable.join("; ")}. Worst impact ${worstTrial.peakG} g landing on (${worstTrial.impactPoint.join(", ")}).`, at: worstTrial.impactPoint });
      } else {
        const st = s.data.minSafetyFactor < 1 ? "fail" : s.data.minSafetyFactor < 1.5 ? "warn" : "pass";
        statuses.push(st);
        findings.push({
          status: st,
          message: st === "fail" ? `Likely to break when landing on (${worstTrial.impactPoint.join(", ")}): safety factor ${s.data.minSafetyFactor}, weakest near (${s.data.weakestAt.join(", ")}).` : `Survives the worst impact (${worstTrial.peakG} g) with safety factor ${s.data.minSafetyFactor}.`,
          at: st === "fail" ? s.data.weakestAt : worstTrial.impactPoint
        });
      }
      if (flexNote) findings.push(flexNote);
    } catch (err) {
      findings.push({ status: "info", message: `Impact stress not computed: ${err.message}` });
    }
  }
  const restCounts = /* @__PURE__ */ new Map();
  for (const t of trials) restCounts.set(t.restsOn.replace(/ \(tilted.*$/, ""), (restCounts.get(t.restsOn.replace(/ \(tilted.*$/, "")) ?? 0) + 1);
  const rests = [...restCounts.entries()].sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} \xD7${n}`).join(", ");
  findings.push({ status: "info", message: `Lands on: ${rests}. Worst impact ${worstTrial.impactSpeed} m/s \u2192 ~${worstTrial.peakG} g on ${floor}.` });
  const status = worst(statuses.length ? statuses : ["pass"]);
  return {
    id: "drop",
    title: `Drop test (${height} mm onto ${floor})`,
    status,
    summary: findings[0].message,
    accuracy: "simulated",
    findings,
    fixes: status === "pass" ? [] : [
      "Add fillets (r \u2265 2 mm) where thin features meet the body \u2014 sharp inside corners crack first.",
      "Use PETG or TPU for parts that get dropped; PLA is brittle.",
      "More walls (4+) help impact strength more than infill."
    ],
    data: { trials, worst: worstTrial, impactStress, massGrams: r1(body.massGrams) }
  };
}
async function tiltTest(part, opts = {}) {
  await initPhysics();
  const body = buildBody(part);
  const nDir = opts.directions ?? 8;
  const maxAngle = opts.maxAngle ?? 60;
  const q0 = opts.orientation ? quatFromEulerDeg(...opts.orientation) : IDENT;
  const results = [];
  let frames;
  for (let d = 0; d < nDir; d++) {
    const az = d / nDir * Math.PI * 2;
    const sim = makeWorld();
    sim.world.timestep = 1 / 240;
    const lo = lowest(body, { x: 0, y: 0, z: 0 }, q0);
    const rb = addPart(sim, part, body, { x: 0, y: 0, z: -lo.z + 0.01 }, q0);
    rb.setLinearDamping(0.5);
    for (let i = 0; i < 120; i++) sim.world.step();
    const settledQ = rb.rotation(), settledP = rb.translation();
    let tipsAt = null, slidesAt = null, startsLifting = null;
    const rate = 5;
    const rec = [];
    for (let i = 0; i * sim.world.timestep * rate < maxAngle; i++) {
      const ang = i * sim.world.timestep * rate;
      const a = ang * Math.PI / 180;
      sim.world.gravity = { x: Math.sin(a) * Math.cos(az) * G2, y: Math.sin(a) * Math.sin(az) * G2, z: -Math.cos(a) * G2 };
      rb.wakeUp();
      sim.world.step();
      const q = rb.rotation(), p = rb.translation();
      if (opts.record && d === 0 && i % 4 === 0) rec.push({ t: r2(ang), p: [r1(p.x), r1(p.y), r1(p.z)], q: [q.x, q.y, q.z, q.w] });
      const rot = angleBetween(q, settledQ);
      if (rot > 0.5 && startsLifting === null) startsLifting = ang;
      if (rot < 0.3) startsLifting = null;
      if (tipsAt === null && rot > 2) {
        for (let k = 0; k < 120; k++) sim.world.step();
        if (angleBetween(rb.rotation(), settledQ) > 10) {
          tipsAt = r1(startsLifting ?? ang);
          break;
        }
      }
      if (slidesAt === null && rot < 2 && Math.hypot(p.x - settledP.x, p.y - settledP.y) > 3) slidesAt = r1(ang);
      if (slidesAt !== null && ang > slidesAt + 4) break;
    }
    if (d === 0) frames = rec;
    results.push({ direction: Math.round(az * 180 / Math.PI), tipsAt, slidesAt });
    sim.world.free();
  }
  const tipAngles = results.map((r) => r.tipsAt).filter((x) => x !== null);
  const minTip = tipAngles.length ? Math.min(...tipAngles) : null;
  const weakDir = results.find((r) => r.tipsAt === minTip)?.direction;
  const slideAngles = results.map((r) => r.slidesAt).filter((x) => x !== null);
  const status = minTip !== null && minTip < 10 ? "fail" : minTip !== null && minTip < 20 ? "warn" : "pass";
  const summary = minTip === null ? `Does not tip over up to ${maxAngle}\xB0 of table tilt${slideAngles.length ? `; slides at ~${Math.min(...slideAngles)}\xB0` : ""}.` : `Tips over at ${minTip}\xB0 of tilt (towards ${weakDir}\xB0)${slideAngles.length ? `; slides first at ~${Math.min(...slideAngles)}\xB0 in some directions` : ""}.`;
  return {
    id: "tilt",
    title: "Tilt test",
    status,
    summary,
    accuracy: "simulated",
    findings: results.map((r) => ({ status: r.tipsAt !== null && r.tipsAt < 10 ? "fail" : "info", message: `Direction ${r.direction}\xB0: ${r.tipsAt !== null ? `tips at ${r.tipsAt}\xB0` : "no tip"}${r.slidesAt !== null ? `, slides at ${r.slidesAt}\xB0` : ""}` })),
    fixes: status === "pass" ? [] : [`Widen the base towards ${weakDir}\xB0 or move mass lower/towards the centre.`, "Add a rubber foot or weight pocket if it must stand on sloped surfaces."],
    data: { results, minTipAngle: minTip, weakDirection: weakDir, ...opts.record ? { frames } : {} }
  };
}
async function pushTest(part, opts = {}) {
  await initPhysics();
  const body = buildBody(part);
  const nDir = opts.directions ?? 8;
  const q0 = opts.orientation ? quatFromEulerDeg(...opts.orientation) : IDENT;
  const weightN = body.massGrams / 1e3 * 9.81;
  const results = [];
  for (let d = 0; d < nDir; d++) {
    const az = d / nDir * Math.PI * 2;
    const sim = makeWorld();
    sim.world.timestep = 1 / 480;
    const lo = lowest(body, { x: 0, y: 0, z: 0 }, q0);
    const rb = addPart(sim, part, body, { x: 0, y: 0, z: -lo.z + 0.01 }, q0);
    for (let i = 0; i < 240; i++) sim.world.step();
    const q1 = rb.rotation(), p1 = rb.translation();
    let top = -Infinity;
    for (const b of body.boxes) for (let c = 0; c < 8; c++) {
      const w = rotate(q1, [b[0] + (c & 1 ? b[3] : -b[3]), b[1] + (c & 2 ? b[4] : -b[4]), b[2] + (c & 4 ? b[5] : -b[5])]);
      top = Math.max(top, w[2] + p1.z);
    }
    const hz = Math.min(opts.height ?? top, top);
    const maxF = weightN * 1.5;
    let outcome = "holds", forceN = maxF, liftF = null;
    const steps = 480 * 8;
    for (let i = 0; i < steps; i++) {
      const F = maxF * i / steps;
      rb.resetForces(true);
      rb.resetTorques(true);
      const pos = rb.translation();
      rb.addForceAtPoint({ x: F / TO_N * Math.cos(az), y: F / TO_N * Math.sin(az), z: 0 }, { x: pos.x, y: pos.y, z: hz }, true);
      sim.world.step();
      const q = rb.rotation(), p = rb.translation();
      const rot = angleBetween(q, q1);
      if (rot > 0.5 && liftF === null) liftF = F;
      if (rot < 0.3) liftF = null;
      if (rot > 5) {
        outcome = "tips";
        forceN = liftF ?? F;
        break;
      }
      if (Math.hypot(p.x - p1.x, p.y - p1.y) > 3) {
        outcome = "slides";
        forceN = F;
        break;
      }
    }
    results.push({ direction: Math.round(az * 180 / Math.PI), forceN: +forceN.toPrecision(3), outcome });
    sim.world.free();
  }
  const tips = results.filter((r) => r.outcome === "tips");
  const weakest = tips.length ? tips.reduce((a, b) => b.forceN < a.forceN ? b : a) : null;
  const ratio = weakest ? weakest.forceN / weightN : Infinity;
  const status = ratio < 0.1 ? "fail" : ratio < 0.25 ? "warn" : "pass";
  return {
    id: "push",
    title: "Push test",
    status,
    summary: weakest ? `A sideways push of ${weakest.forceN} N (${r1(weakest.forceN / 9.81 * 1e3)} gf, ${r2(ratio)}\xD7 its weight) at the top tips it over (direction ${weakest.direction}\xB0).` : `Slides before it tips \u2014 stable against pushes (weight ${r2(weightN)} N).`,
    accuracy: "simulated",
    findings: results.map((r) => ({ status: "info", message: `${r.direction}\xB0: ${r.outcome} at ${r.forceN} N` })),
    fixes: status === "pass" ? [] : ["Lower the centre of mass (thicker base, weight pocket for a steel nut/coins) or widen the footprint."],
    data: { results, weightN: +weightN.toFixed(3), massGrams: r1(body.massGrams), pushHeight: opts.height ?? "top" }
  };
}
async function stackTest(part, opts = {}) {
  await initPhysics();
  const body = buildBody(part);
  const n = opts.count ?? 3;
  const q0 = opts.orientation ? quatFromEulerDeg(...opts.orientation) : IDENT;
  const sim = makeWorld();
  const rnd = mulberry32(7);
  const jitter = opts.jitter ?? 1;
  let lo = Infinity, hi = -Infinity;
  for (const b of body.boxes) for (let c = 0; c < 8; c++) {
    const w = rotate(q0, [b[0] + (c & 1 ? b[3] : -b[3]), b[1] + (c & 2 ? b[4] : -b[4]), b[2] + (c & 4 ? b[5] : -b[5])]);
    lo = Math.min(lo, w[2]);
    hi = Math.max(hi, w[2]);
  }
  const hgt = hi - lo;
  const rbs = [];
  const starts = [];
  for (let i = 0; i < n; i++) {
    const p = { x: (rnd() - 0.5) * 2 * jitter, y: (rnd() - 0.5) * 2 * jitter, z: -lo + i * (hgt + 0.2) + 0.05 };
    starts.push(p);
    rbs.push(addPart(sim, part, body, p, q0));
  }
  const frames = rbs.map(() => []);
  for (let s = 0; s < 600 * 4; s++) {
    sim.world.step();
    if (opts.record && s % 10 === 0) rbs.forEach((rb, i) => {
      const p = rb.translation(), q = rb.rotation();
      frames[i].push({ t: r2(s / 600), p: [r1(p.x), r1(p.y), r1(p.z)], q: [q.x, q.y, q.z, q.w] });
    });
  }
  const res = rbs.map((rb, i) => {
    const p = rb.translation();
    return { index: i, tilt: r1(angleBetween(rb.rotation(), q0)), moved: r1(Math.hypot(p.x - starts[i].x, p.y - starts[i].y)), fell: angleBetween(rb.rotation(), q0) > 20 || p.z < starts[i].z - hgt * 0.5 };
  });
  sim.world.free();
  const fell = res.filter((r) => r.fell);
  const status = fell.length ? "fail" : res.some((r) => r.tilt > 5 || r.moved > 3) ? "warn" : "pass";
  return {
    id: "stack",
    title: `Stack test (${n} copies)`,
    status,
    summary: fell.length ? `${fell.length} of ${n} stacked copies fall off.` : status === "warn" ? `Stack holds but shifts (max tilt ${Math.max(...res.map((r) => r.tilt))}\xB0).` : `${n} copies stack stably.`,
    accuracy: "simulated",
    findings: res.map((r) => ({ status: r.fell ? "fail" : "info", message: `Copy ${r.index + 1}: tilt ${r.tilt}\xB0, slid ${r.moved} mm` })),
    fixes: status === "pass" ? [] : ["Add a locating lip/recess so copies nest, or make top and bottom faces flat and parallel."],
    data: { copies: res, ...opts.record ? { frames } : {} }
  };
}

// src/core/gcodecheck.ts
function scanUnsupported(g, cell = 0.5) {
  const flags = new Uint8Array(g.extruding.length);
  const layers = [];
  const s = g.segments;
  let prev = null;
  let firstLayerMm = 0;
  const key = (x, y) => Math.floor(x / cell) * 1e5 + Math.floor(y / cell);
  for (let li = 0; li < g.layers.length; li++) {
    const L = g.layers[li];
    const cur = /* @__PURE__ */ new Set();
    let bad = 0, bx = 0, by = 0, bn = 0;
    for (let i = L.start; i < L.end; i++) {
      if (!g.extruding[i]) continue;
      const x0 = s[i * 6], y0 = s[i * 6 + 1], x1 = s[i * 6 + 3], y1 = s[i * 6 + 4];
      const len = Math.hypot(x1 - x0, y1 - y0);
      if (li === 0) firstLayerMm += len;
      const n = Math.max(1, Math.ceil(len / cell));
      const feat = g.features[g.feature[i]] ?? "";
      const allowed = /bridge|support|brim|skirt|prime|wipe|purge/i.test(feat);
      let segBad = 0;
      for (let k = 0; k <= n; k++) {
        const x = x0 + (x1 - x0) * k / n, y = y0 + (y1 - y0) * k / n;
        cur.add(key(x, y));
        if (prev && !allowed) {
          let ok = false;
          for (let dx = -1; dx <= 1 && !ok; dx++) for (let dy = -1; dy <= 1; dy++) if (prev.has(key(x + dx * cell, y + dy * cell))) {
            ok = true;
            break;
          }
          if (!ok) {
            segBad++;
            bad += len / (n + 1);
            bx += x;
            by += y;
            bn++;
          }
        }
      }
      if (segBad > (n + 1) / 2) flags[i] = 1;
    }
    if (bad > 2) layers.push({ layer: li + 1, z: r2(L.z), mm: r1(bad), at: [r1(bx / bn), r1(by / bn), r2(L.z)] });
    prev = cur;
  }
  return { flags, layers, firstLayerMm };
}
function checkGcode(g, sliceInfo) {
  const findings = [];
  const scan = scanUnsupported(g);
  const unsupported = scan.layers;
  const firstLayerMm = scan.firstLayerMm;
  const totalBad = unsupported.reduce((a, u) => a + u.mm, 0);
  for (const u of unsupported.slice(0, 8)) findings.push({ status: u.mm > 20 ? "fail" : "warn", message: `Layer ${u.layer} (z=${u.z}): ${u.mm} mm of extrusion with nothing below near (${u.at[0]}, ${u.at[1]}).`, at: u.at });
  const secs = sliceInfo?.predictionSeconds ?? g.stats.estimatedSeconds;
  const grams = sliceInfo?.weightGrams ?? g.stats.filamentGrams ?? g.stats.filamentMm * Math.PI * 0.875 ** 2 * 1.24 / 1e3;
  const hasSupport = g.features.some((f) => /support/i.test(f));
  const status = totalBad > 50 ? "fail" : totalBad > 5 ? "warn" : "pass";
  findings.unshift({ status: "info", message: `${g.stats.layers} layers, ${formatDuration(secs)}, ${r1(grams)} g filament${hasSupport ? ", includes supports" : ""}.` });
  return {
    id: "gcode",
    title: "Sliced G-code",
    status,
    summary: status === "pass" ? `Toolpath OK: ${g.stats.layers} layers, ${formatDuration(secs)}, ${r1(grams)} g.` : `${r1(totalBad)} mm of extrusion printed over air across ${unsupported.length} layer(s) \u2014 add supports or change the design.`,
    accuracy: sliceInfo?.predictionSeconds ? "exact" : "estimate",
    findings,
    fixes: status === "pass" ? [] : ["Enable supports in Bambu Studio (Support \u2192 Enable, type tree(auto)) for the listed layers, or redesign the overhang."],
    data: {
      layers: g.stats.layers,
      seconds: Math.round(secs),
      grams: r1(grams),
      filamentMm: g.stats.filamentMm,
      firstLayerMm: r1(firstLayerMm),
      features: g.features.filter((f) => f !== "Unknown"),
      hasSupport,
      unsupported: unsupported.slice(0, 50),
      bounds: g.stats.bounds
    }
  };
}

// src/core/png.ts
import { zlibSync } from "fflate";
var CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 3988292384 ^ c >>> 1 : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(bytes, start, end) {
  let c = 4294967295;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 255] ^ c >>> 8;
  return (c ^ 4294967295) >>> 0;
}
function encodePNG(width, height, rgba) {
  const raw = new Uint8Array((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0;
    raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), y * (width * 4 + 1) + 1);
  }
  const idat = zlibSync(raw, { level: 6 });
  const chunks = [
    ["IHDR", (() => {
      const b = new Uint8Array(13);
      const dv2 = new DataView(b.buffer);
      dv2.setUint32(0, width);
      dv2.setUint32(4, height);
      b[8] = 8;
      b[9] = 6;
      return b;
    })()],
    ["IDAT", idat],
    ["IEND", new Uint8Array(0)]
  ];
  let total = 8;
  for (const [, d] of chunks) total += 12 + d.length;
  const out = new Uint8Array(total);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  let o = 8;
  const dv = new DataView(out.buffer);
  for (const [type, d] of chunks) {
    dv.setUint32(o, d.length);
    for (let i = 0; i < 4; i++) out[o + 4 + i] = type.charCodeAt(i);
    out.set(d, o + 8);
    dv.setUint32(o + 8 + d.length, crc32(out, o + 4, o + 8 + d.length));
    o += 12 + d.length;
  }
  return out;
}

// src/core/render.ts
var VIEW_DIRS = {
  iso: { dir: [-1, 1, -0.8], up: [0, 0, 1] },
  // camera at front-right-above looking in
  "iso-back": { dir: [1, -1, -0.8], up: [0, 0, 1] },
  below: { dir: [-1, 1, 0.9], up: [0, 0, 1] },
  // from below: shows overhang undersides
  front: { dir: [0, 1, 0], up: [0, 0, 1] },
  back: { dir: [0, -1, 0], up: [0, 0, 1] },
  left: { dir: [1, 0, 0], up: [0, 0, 1] },
  right: { dir: [-1, 0, 0], up: [0, 0, 1] },
  top: { dir: [0, 0, -1], up: [0, 1, 0] }
};
var BASE_COLOR = [150, 170, 196];
var Canvas = class {
  constructor(w, h, bg = [250, 250, 252]) {
    this.w = w;
    this.h = h;
    this.px = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      this.px[i * 4] = bg[0];
      this.px[i * 4 + 1] = bg[1];
      this.px[i * 4 + 2] = bg[2];
      this.px[i * 4 + 3] = 255;
    }
  }
  w;
  h;
  px;
  set(x, y, c, a = 1) {
    x = Math.round(x);
    y = Math.round(y);
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return;
    const o = (y * this.w + x) * 4;
    this.px[o] = this.px[o] * (1 - a) + c[0] * a;
    this.px[o + 1] = this.px[o + 1] * (1 - a) + c[1] * a;
    this.px[o + 2] = this.px[o + 2] * (1 - a) + c[2] * a;
  }
  rect(x, y, w, h, c, a = 1) {
    for (let j = Math.max(0, Math.floor(y)); j < Math.min(this.h, y + h); j++) for (let i = Math.max(0, Math.floor(x)); i < Math.min(this.w, x + w); i++) this.set(i, j, c, a);
  }
  circle(cx, cy, r, c, outline = [20, 20, 20]) {
    for (let y = -r - 2; y <= r + 2; y++) for (let x = -r - 2; x <= r + 2; x++) {
      const d = Math.hypot(x, y);
      if (d <= r) this.set(cx + x, cy + y, c);
      else if (d <= r + 1.8) this.set(cx + x, cy + y, outline);
    }
  }
  line(x0, y0, x1, y1, c, width = 1) {
    const n = Math.ceil(Math.hypot(x1 - x0, y1 - y0));
    for (let i = 0; i <= n; i++) {
      const t = n ? i / n : 0;
      const x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t;
      if (width <= 1) this.set(x, y, c);
      else this.rect(x - width / 2, y - width / 2, width, width, c);
    }
  }
  text(x, y, s, c = [30, 30, 40], scale = 2, bg) {
    const w = textWidth(s, scale);
    if (bg) this.rect(x - 3, y - 3, w + 6, 7 * scale + 6, bg, 0.85);
    let cx = x;
    for (const ch of s.toUpperCase()) {
      const g = FONT[ch] ?? FONT["?"];
      for (let row = 0; row < 7; row++) for (let col = 0; col < 5; col++) {
        if (g[row] & 1 << 4 - col) this.rect(cx + col * scale, y + row * scale, scale, scale, c);
      }
      cx += 6 * scale;
    }
  }
  blit(src, ox, oy) {
    for (let y = 0; y < src.h; y++) {
      const ty = oy + y;
      if (ty < 0 || ty >= this.h) continue;
      this.px.set(src.px.subarray(y * src.w * 4, (y + 1) * src.w * 4), (ty * this.w + ox) * 4);
    }
  }
};
var textWidth = (s, scale = 2) => s.length * 6 * scale;
function renderView(mesh, view, w, h, opts, normals) {
  const cv = new Canvas(w, h);
  const { dir: d0, up: up0 } = VIEW_DIRS[view];
  const dl = Math.hypot(...d0);
  const d = [d0[0] / dl, d0[1] / dl, d0[2] / dl];
  let right = cross(d, up0);
  const rl = Math.hypot(...right);
  right = [right[0] / rl, right[1] / rl, right[2] / rl];
  const camUp = cross(right, d);
  const mb = bbox(mesh);
  const b = opts.fit ? { min: opts.fit.min, max: opts.fit.max, size: [0, 1, 2].map((k) => opts.fit.max[k] - opts.fit.min[k]) } : mb;
  const center = [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2];
  const showBed = opts.bed !== false && d[2] < 0.3;
  const margin = Math.max(8, Math.max(b.size[0], b.size[1]) * 0.12);
  const groundZ = opts.groundZ ?? b.min[2];
  const bedMin = [b.min[0] - margin, b.min[1] - margin, groundZ];
  const bedMax = [b.max[0] + margin, b.max[1] + margin, groundZ];
  const corners = [];
  for (let i = 0; i < 8; i++) corners.push([i & 1 ? b.max[0] : b.min[0], i & 2 ? b.max[1] : b.min[1], i & 4 ? b.max[2] : b.min[2]]);
  if (showBed) for (let i = 0; i < 4; i++) corners.push([i & 1 ? bedMax[0] : bedMin[0], i & 2 ? bedMax[1] : bedMin[1], groundZ]);
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const c of corners) {
    const r = [c[0] - center[0], c[1] - center[1], c[2] - center[2]];
    const u = dot2(r, right), v = dot2(r, camUp);
    minU = Math.min(minU, u);
    maxU = Math.max(maxU, u);
    minV = Math.min(minV, v);
    maxV = Math.max(maxV, v);
  }
  const top = 30;
  const scale = Math.min((w - 24) / Math.max(maxU - minU, 1e-6), (h - top - 16) / Math.max(maxV - minV, 1e-6));
  const cu = (minU + maxU) / 2, cvv = (minV + maxV) / 2;
  const project = (p2) => {
    const r = [p2[0] - center[0], p2[1] - center[1], p2[2] - center[2]];
    return [w / 2 + (dot2(r, right) - cu) * scale, top + (h - top) / 2 - (dot2(r, camUp) - cvv) * scale, dot2(r, d)];
  };
  const depth = new Float32Array(w * h).fill(Infinity);
  const faceId = new Int32Array(w * h).fill(-1);
  const light1 = norm([-d[0] * 0.6 + 0.3, -d[1] * 0.6 + 0.2, -d[2] * 0.6 + 0.7]);
  const raster = (a, bb, c, color, id) => {
    const minx = Math.max(0, Math.floor(Math.min(a[0], bb[0], c[0])));
    const maxx = Math.min(w - 1, Math.ceil(Math.max(a[0], bb[0], c[0])));
    const miny = Math.max(0, Math.floor(Math.min(a[1], bb[1], c[1])));
    const maxy = Math.min(h - 1, Math.ceil(Math.max(a[1], bb[1], c[1])));
    const area = (bb[0] - a[0]) * (c[1] - a[1]) - (bb[1] - a[1]) * (c[0] - a[0]);
    if (Math.abs(area) < 1e-9) return;
    for (let y = miny; y <= maxy; y++) for (let x = minx; x <= maxx; x++) {
      const px = x + 0.5, py = y + 0.5;
      const l1 = ((bb[0] - px) * (c[1] - py) - (bb[1] - py) * (c[0] - px)) / area;
      const l2 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area;
      const l3 = 1 - l1 - l2;
      if (l1 < -1e-6 || l2 < -1e-6 || l3 < -1e-6) continue;
      const z = l1 * a[2] + l2 * bb[2] + l3 * c[2];
      const i = y * w + x;
      if (z >= depth[i]) continue;
      depth[i] = z;
      faceId[i] = id;
      const col = color(l1, l2, l3);
      const o = i * 4;
      cv.px[o] = col[0];
      cv.px[o + 1] = col[1];
      cv.px[o + 2] = col[2];
    }
  };
  if (showBed) {
    const zb = groundZ - 0.02;
    const q = [[bedMin[0], bedMin[1], zb], [bedMax[0], bedMin[1], zb], [bedMax[0], bedMax[1], zb], [bedMin[0], bedMax[1], zb]].map(project);
    const world = (l1, l2, l3, A, B, C) => [l1 * A[0] + l2 * B[0] + l3 * C[0], l1 * A[1] + l2 * B[1] + l3 * C[1]];
    const W = [[bedMin[0], bedMin[1]], [bedMax[0], bedMin[1]], [bedMax[0], bedMax[1]], [bedMin[0], bedMax[1]]];
    const checker = (x, y) => Math.floor(x / 10) + Math.floor(y / 10) & 1 ? [214, 218, 224] : [228, 231, 236];
    raster(q[0], q[1], q[2], (l1, l2, l3) => {
      const [x, y] = world(l1, l2, l3, W[0], W[1], W[2]);
      return checker(x, y);
    }, -2);
    raster(q[0], q[2], q[3], (l1, l2, l3) => {
      const [x, y] = world(l1, l2, l3, W[0], W[2], W[3]);
      return checker(x, y);
    }, -2);
  }
  const p = mesh.positions, idx = mesh.indices;
  const n = triCount(mesh);
  const fc = opts.faceColors;
  for (let t = 0; t < n; t++) {
    const nx = normals[t * 3], ny = normals[t * 3 + 1], nz = normals[t * 3 + 2];
    const facing = nx * d[0] + ny * d[1] + nz * d[2];
    if (facing > 0.02) continue;
    const A = project(p.subarray(idx[t * 3] * 3)), B = project(p.subarray(idx[t * 3 + 1] * 3)), C = project(p.subarray(idx[t * 3 + 2] * 3));
    const lam = Math.max(0, nx * light1[0] + ny * light1[1] + nz * light1[2]);
    const shade = 0.42 + 0.45 * Math.max(0, -facing) + 0.18 * lam;
    const pc = opts.pointColor;
    if (pc) {
      const ia = idx[t * 3] * 3, ib = idx[t * 3 + 1] * 3, ic = idx[t * 3 + 2] * 3;
      raster(A, B, C, (l1, l2, l3) => {
        const c = pc(l1 * p[ia] + l2 * p[ib] + l3 * p[ic], l1 * p[ia + 1] + l2 * p[ib + 1] + l3 * p[ic + 1], l1 * p[ia + 2] + l2 * p[ib + 2] + l3 * p[ic + 2], t);
        return [Math.min(255, c[0] * shade), Math.min(255, c[1] * shade), Math.min(255, c[2] * shade)];
      }, t);
      continue;
    }
    const base = fc ? [fc[t * 3], fc[t * 3 + 1], fc[t * 3 + 2]] : BASE_COLOR;
    const col = [Math.min(255, base[0] * shade), Math.min(255, base[1] * shade), Math.min(255, base[2] * shade)];
    raster(A, B, C, () => col, t);
  }
  const edgeCol = [40, 44, 56];
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    const f = faceId[i];
    if (f < 0) continue;
    for (const j of [i + 1, i + w]) {
      const g = faceId[j];
      if (g === f) continue;
      let edge = false;
      if (g < 0) edge = true;
      else {
        const dn = normals[f * 3] * normals[g * 3] + normals[f * 3 + 1] * normals[g * 3 + 1] + normals[f * 3 + 2] * normals[g * 3 + 2];
        edge = dn < 0.85 || Math.abs(depth[i] - depth[j]) > 2 / scale + 1.5;
      }
      if (edge) {
        cv.set(x, y, edgeCol, 0.8);
      }
    }
  }
  for (const l of opts.lines ?? []) {
    const pts = l.points.map(project);
    const m = l.closed ? pts.length : pts.length - 1;
    for (let i = 0; i < m; i++) {
      const a = pts[i], c = pts[(i + 1) % pts.length];
      cv.line(a[0], a[1], c[0], c[1], l.color, l.width ?? 2);
    }
  }
  for (const mk of opts.markers ?? []) {
    const [x, y] = project(mk.at);
    cv.circle(x, y, mk.size ?? 6, mk.color);
    if (mk.label) cv.text(x + (mk.size ?? 6) + 5, y - 7, mk.label, [20, 20, 30], 2, [255, 255, 255]);
  }
  cv.text(8, 8, opts.label ?? view, [80, 84, 96], 2);
  return cv;
}
function renderPNG(mesh, opts = {}) {
  const views = opts.views ?? ["iso", "below", "front", "top"];
  const w = opts.width ?? 520, h = opts.height ?? 400;
  const cols = views.length > 1 ? 2 : 1;
  const rows = Math.ceil(views.length / cols);
  const header = opts.title ? 40 : 0;
  const legendRows = opts.legend?.length ? Math.ceil(opts.legend.length / 3) : 0;
  const footer = legendRows ? legendRows * 28 + 12 : 0;
  const W = cols * w, H = header + rows * h + footer;
  const out = new Canvas(W, H, [255, 255, 255]);
  const { normals } = faceNormals(mesh);
  views.forEach((v, i) => {
    const c = renderView(mesh, v, w - 4, h - 4, opts, normals);
    out.blit(c, i % cols * w + 2, header + Math.floor(i / cols) * h + 2);
  });
  if (opts.title) out.text(10, 12, opts.title.slice(0, Math.floor((W - 20) / 12)), [20, 24, 36], 2);
  (opts.legend ?? []).forEach((l, i) => {
    const x = 12 + i % 3 * Math.floor(W / 3), y = header + rows * h + 10 + Math.floor(i / 3) * 28;
    out.rect(x, y, 18, 18, l.color);
    out.text(x + 26, y + 2, l.label.slice(0, Math.floor(W / 3 / 12) - 3), [30, 34, 46], 2);
  });
  return { png: encodePNG(W, H, out.px), width: W, height: H };
}
function renderScenes(scenes, opts = {}) {
  const w = opts.width ?? 360, h = opts.height ?? 300;
  const cols = Math.min(opts.cols ?? 3, scenes.length);
  const rows = Math.ceil(scenes.length / cols);
  const header = opts.title ? 40 : 0;
  const legendRows = opts.legend?.length ? Math.ceil(opts.legend.length / 3) : 0;
  const footer = legendRows ? legendRows * 28 + 12 : 0;
  const out = new Canvas(cols * w, header + rows * h + footer, [255, 255, 255]);
  scenes.forEach((sc, i) => {
    const { normals } = faceNormals(sc.mesh);
    const c = renderView(sc.mesh, opts.view ?? "iso", w - 4, h - 4, { faceColors: sc.faceColors, fit: sc.fit ?? opts.fit, groundZ: opts.groundZ, label: sc.label, lines: sc.lines, markers: sc.markers }, normals);
    out.blit(c, i % cols * w + 2, header + Math.floor(i / cols) * h + 2);
  });
  if (opts.title) out.text(10, 12, opts.title.slice(0, Math.floor((cols * w - 20) / 12)), [20, 24, 36], 2);
  (opts.legend ?? []).forEach((l, i) => {
    const x = 12 + i % 3 * Math.floor(cols * w / 3), y = header + rows * h + 10 + Math.floor(i / 3) * 28;
    out.rect(x, y, 18, 18, l.color);
    out.text(x + 26, y + 2, l.label.slice(0, Math.floor(cols * w / 3 / 12) - 3), [30, 34, 46], 2);
  });
  return { png: encodePNG(out.w, out.h, out.px), width: out.w, height: out.h };
}
function lerpColor(a, b, t) {
  t = Math.max(0, Math.min(1, t));
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
function safetyColor(sf) {
  if (sf < 1) return [220, 40, 40];
  if (sf < 1.5) return lerpColor([230, 90, 30], [240, 160, 30], (sf - 1) / 0.5);
  if (sf < 2) return lerpColor([240, 160, 30], [235, 215, 60], (sf - 1.5) / 0.5);
  if (sf < 3) return lerpColor([235, 215, 60], [110, 190, 90], sf - 2);
  return lerpColor([110, 190, 90], [120, 160, 200], Math.min(1, (sf - 3) / 5));
}
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function dot2(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function norm(a) {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
var FONT = {
  A: [14, 17, 17, 31, 17, 17, 17],
  B: [30, 17, 17, 30, 17, 17, 30],
  C: [14, 17, 16, 16, 16, 17, 14],
  D: [30, 17, 17, 17, 17, 17, 30],
  E: [31, 16, 16, 30, 16, 16, 31],
  F: [31, 16, 16, 30, 16, 16, 16],
  G: [14, 17, 16, 23, 17, 17, 15],
  H: [17, 17, 17, 31, 17, 17, 17],
  I: [14, 4, 4, 4, 4, 4, 14],
  J: [7, 2, 2, 2, 2, 18, 12],
  K: [17, 18, 20, 24, 20, 18, 17],
  L: [16, 16, 16, 16, 16, 16, 31],
  M: [17, 27, 21, 21, 17, 17, 17],
  N: [17, 17, 25, 21, 19, 17, 17],
  O: [14, 17, 17, 17, 17, 17, 14],
  P: [30, 17, 17, 30, 16, 16, 16],
  Q: [14, 17, 17, 17, 21, 18, 13],
  R: [30, 17, 17, 30, 20, 18, 17],
  S: [15, 16, 16, 14, 1, 1, 30],
  T: [31, 4, 4, 4, 4, 4, 4],
  U: [17, 17, 17, 17, 17, 17, 14],
  V: [17, 17, 17, 17, 17, 10, 4],
  W: [17, 17, 17, 21, 21, 21, 10],
  X: [17, 17, 10, 4, 10, 17, 17],
  Y: [17, 17, 17, 10, 4, 4, 4],
  Z: [31, 1, 2, 4, 8, 16, 31],
  "0": [14, 17, 19, 21, 25, 17, 14],
  "1": [4, 12, 4, 4, 4, 4, 14],
  "2": [14, 17, 1, 2, 4, 8, 31],
  "3": [31, 2, 4, 2, 1, 17, 14],
  "4": [2, 6, 10, 18, 31, 2, 2],
  "5": [31, 16, 30, 1, 1, 17, 14],
  "6": [6, 8, 16, 30, 17, 17, 14],
  "7": [31, 1, 2, 4, 8, 8, 8],
  "8": [14, 17, 17, 14, 17, 17, 14],
  "9": [14, 17, 17, 15, 1, 2, 12],
  " ": [0, 0, 0, 0, 0, 0, 0],
  ".": [0, 0, 0, 0, 0, 12, 12],
  "-": [0, 0, 0, 31, 0, 0, 0],
  ":": [0, 12, 12, 0, 12, 12, 0],
  ">": [8, 4, 2, 1, 2, 4, 8],
  "<": [2, 4, 8, 16, 8, 4, 2],
  "%": [24, 25, 2, 4, 8, 19, 3],
  "/": [0, 1, 2, 4, 8, 16, 0],
  "(": [2, 4, 8, 8, 8, 4, 2],
  ")": [8, 4, 2, 2, 2, 4, 8],
  "=": [0, 0, 31, 0, 31, 0, 0],
  "+": [0, 4, 4, 31, 4, 4, 0],
  ",": [0, 0, 0, 0, 12, 4, 8],
  "\xB0": [12, 18, 18, 12, 0, 0, 0],
  "?": [14, 17, 1, 2, 4, 0, 4],
  "_": [0, 0, 0, 0, 0, 0, 31],
  "\xD7": [0, 17, 10, 4, 10, 17, 0],
  "\u2265": [8, 4, 2, 4, 8, 0, 31],
  "\u2264": [2, 4, 8, 4, 2, 0, 31],
  "#": [10, 10, 31, 10, 31, 10, 10]
};

// src/core/analyze.ts
var ALL_CHECKS = ["mesh", "bed-fit", "overhangs", "islands", "thin-walls", "stability", "warp", "estimate"];
function analyze(mesh, opts = {}) {
  const part = new Part(mesh, opts);
  const want = new Set(opts.checks ?? ALL_CHECKS);
  const checks = [];
  const run = (id, f) => {
    if (!want.has(id)) return;
    try {
      checks.push(f());
    } catch (e) {
      checks.push({ id, title: id, status: "info", summary: `Check failed to run: ${e.message}`, accuracy: "estimate", findings: [], fixes: [], data: {} });
    }
  };
  run("mesh", () => checkMeshHealth(part));
  run("bed-fit", () => checkBedFit(part));
  run("overhangs", () => checkOverhangs(part));
  run("islands", () => checkIslands(part));
  run("thin-walls", () => checkThinWalls(part));
  run("stability", () => checkStability(part));
  run("warp", () => checkWarp(part));
  let fea;
  if (opts.load) {
    const s = checkStrength(part, opts.load, { requiredSafety: opts.requiredSafety });
    fea = s.fea;
    const { fea: _drop, ...plain } = s;
    checks.push(plain);
  }
  run("estimate", () => estimatePrint(part));
  return { report: buildReport(part, checks, opts.rotate), part, fea };
}
var WEIGHT = { mesh: 25, "bed-fit": 40, overhangs: 15, islands: 25, "thin-walls": 12, stability: 20, warp: 10, strength: 25, drop: 15, tilt: 10, push: 8, stack: 8, gcode: 15 };
function buildReport(part, checks, rotation) {
  const statuses = checks.map((c) => c.status);
  let score = 100;
  for (const c of checks) {
    const w2 = WEIGHT[c.id] ?? 10;
    if (c.status === "fail") score -= w2;
    else if (c.status === "warn") score -= w2 * 0.35;
  }
  score = Math.max(0, Math.round(score));
  const w = worst(statuses);
  const verdict = w === "fail" ? "needs-changes" : w === "warn" ? "printable-with-care" : "ready";
  const fails = checks.filter((c) => c.status === "fail");
  const warns = checks.filter((c) => c.status === "warn");
  const headline = verdict === "ready" ? "Ready to print \u2014 no problems found." : verdict === "needs-changes" ? `Needs changes: ${fails.map((c) => c.title.toLowerCase()).join(", ")}.` : `Printable with care: ${warns.map((c) => c.title.toLowerCase()).join(", ")}.`;
  const todo = [];
  for (const c of [...fails, ...warns]) for (const f of c.fixes) if (!todo.includes(f)) todo.push(f);
  return {
    verdict,
    score,
    headline,
    part: {
      material: part.material.name,
      printer: part.printer.name,
      size: part.bbox.size.map(r1),
      volumeMm3: r1(part.mass.volume),
      triangles: triCount(part.mesh),
      ...rotation ? { rotation } : {}
    },
    checks,
    todo
  };
}
function renderReport(part, report, mode = "overview", fea, opts = {}) {
  const nT = triCount(part.mesh);
  const colors = new Uint8Array(nT * 3);
  for (let t = 0; t < nT; t++) colors.set(BASE_COLOR, t * 3);
  const markers = [];
  const lines = [];
  const legend = [];
  const get = (id) => report.checks.find((c) => c.id === id);
  const paintOverhangs = () => {
    const oh = get("overhangs")?.data;
    if (!oh?.faceAngles) return;
    oh.faceAngles.forEach((a, t) => {
      if (a > 60) colors.set([225, 45, 45], t * 3);
      else if (a > 45) colors.set([245, 170, 40], t * 3);
    });
    legend.push({ color: [245, 170, 40], label: "overhang 45-60\xB0" }, { color: [225, 45, 45], label: "needs support >60\xB0" });
  };
  const addStability = () => {
    const st = get("stability")?.data;
    if (!st?.centerOfMass) return;
    const z0 = part.bbox.min[2];
    if (st.supportPolygon && st.supportPolygon.length > 1) lines.push({ points: st.supportPolygon.map(([x, y]) => [x, y, z0]), color: [40, 120, 220], closed: true, width: 3 });
    markers.push({ at: st.centerOfMass, color: [255, 255, 255], label: "COM", size: 7 });
    markers.push({ at: [st.centerOfMass[0], st.centerOfMass[1], z0], color: [40, 120, 220], size: 4 });
    legend.push({ color: [40, 120, 220], label: "footprint" }, { color: [255, 255, 255], label: "centre of mass" });
  };
  const addIslands = () => {
    const is = get("islands")?.data;
    for (const i of (is?.islands ?? []).slice(0, 6)) markers.push({ at: i.center, color: [200, 30, 200], label: "ISLAND", size: 6 });
    if (is?.islands?.length) legend.push({ color: [200, 30, 200], label: "floating island" });
  };
  const addThin = () => {
    const tw = get("thin-walls")?.data;
    for (const s of (tw?.spots ?? []).slice(0, 6)) markers.push({ at: s.at, color: [250, 120, 0], label: `${s.thickness}MM`, size: 5 });
    if (tw?.spots?.length) legend.push({ color: [250, 120, 0], label: "thin wall" });
  };
  if (mode === "overview" || mode === "overhangs") paintOverhangs();
  if (mode === "overview" || mode === "stability") addStability();
  if (mode === "overview" || mode === "overhangs") addIslands();
  if (mode === "overview" || mode === "thin-walls") addThin();
  let pointColor;
  let mesh = part.mesh;
  if (mode === "stress" && fea) {
    mesh = part.designMesh;
    const g = fea.grid;
    const sfByVoxel = new Float32Array(g.nx * g.ny * g.nz).fill(-1);
    fea.elements.forEach((v, e) => sfByVoxel[v] = fea.safety[e]);
    const { normals } = faceNormals(mesh);
    pointColor = (px, py, pz, t) => {
      for (const depth of [0.3, 0.9, 1.6, 2.5]) {
        const x = Math.floor((px - normals[t * 3] * g.size * depth - g.origin[0]) / g.size);
        const y = Math.floor((py - normals[t * 3 + 1] * g.size * depth - g.origin[1]) / g.size);
        const z = Math.floor((pz - normals[t * 3 + 2] * g.size * depth - g.origin[2]) / g.size);
        if (x < 0 || y < 0 || z < 0 || x >= g.nx || y >= g.ny || z >= g.nz) continue;
        const sf = sfByVoxel[vIndex(g, x, y, z)];
        if (sf >= 0) return safetyColor(sf);
      }
      return [190, 190, 190];
    };
    const sd = get("strength")?.data;
    for (const h of (sd?.hotspots ?? []).slice(0, 3)) markers.push({ at: h.at, color: safetyColor(h.safety), label: `SF ${h.safety}`, size: 6 });
    legend.push(
      { color: safetyColor(0.8), label: "SF<1 breaks" },
      { color: safetyColor(1.4), label: "SF 1-2 weak" },
      { color: safetyColor(2.5), label: "SF 2-3 ok" },
      { color: safetyColor(8), label: "SF>3 low stress" }
    );
  }
  let title = `${report.verdict.toUpperCase()} (${report.score}/100) ${mode === "overview" ? "" : "- " + mode.toUpperCase()}`;
  if (mode === "stress" && part.rotation.some((a) => a)) title += ` - design pose, printed rotated ${part.rotation.join(",")}`;
  return renderPNG(mesh, { faceColors: mode === "stress" ? void 0 : colors, pointColor, markers, lines, legend, title, views: opts.views, width: opts.width, height: opts.height });
}
function suggestOrientations(mesh, opts = {}, max = 10) {
  const base = new Part(mesh, opts);
  const { normals, areas } = base.normals;
  const dirs = /* @__PURE__ */ new Map();
  for (let t = 0; t < triCount(base.mesh); t++) {
    const n = [normals[t * 3], normals[t * 3 + 1], normals[t * 3 + 2]];
    const key = n.map((v) => Math.round(v * 20)).join(",");
    const d = dirs.get(key);
    if (d) d.area += areas[t];
    else dirs.set(key, { n, area: areas[t] });
  }
  const axis = [[0, 0, -1], [0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]];
  const cands = [...axis];
  for (const d of [...dirs.values()].sort((a, b) => b.area - a.area).slice(0, max)) {
    if (!cands.some((c) => c[0] * d.n[0] + c[1] * d.n[1] + c[2] * d.n[2] > 0.995)) cands.push(d.n);
  }
  const results = [];
  for (const n of cands) {
    const rot = eulerToFaceDown(n);
    const combined = combine(opts.rotate, rot);
    const part = new Part(mesh, { ...opts, rotate: combined });
    const oh = checkOverhangs(part);
    const is = checkIslands(part);
    const st = checkStability(part);
    const wp = checkWarp(part);
    const supportArea = oh.data.supportArea;
    const islands = is.data.islands.length;
    const score = 100 - Math.min(40, supportArea / 20) - islands * 10 - (st.status === "fail" ? 25 : st.status === "warn" ? 8 : 0) - (wp.status === "fail" ? 10 : wp.status === "warn" ? 4 : 0) - Math.min(10, part.bbox.size[2] / 25);
    results.push({
      rotation: combined.map((v) => Math.round(v * 10) / 10),
      label: describe(n),
      supportArea,
      islands,
      tipAngle: st.data.tipAngle,
      contactArea: st.data.contactArea,
      height: r1(part.bbox.size[2]),
      warpScore: wp.data.score ?? 0,
      status: worst([oh.status, is.status, st.status]),
      score: Math.round(score)
    });
  }
  results.sort((a, b) => b.score - a.score);
  return results;
}
function describe(n) {
  const names = [[[0, 0, -1], "as designed (bottom down)"], [[0, 0, 1], "upside down (top face down)"], [[1, 0, 0], "+X face down"], [[-1, 0, 0], "-X face down"], [[0, 1, 0], "+Y face down"], [[0, -1, 0], "-Y face down"]];
  for (const [v, s] of names) if (v[0] * n[0] + v[1] * n[1] + v[2] * n[2] > 0.995) return s;
  return `face (${n.map((v) => v.toFixed(2)).join(", ")}) down`;
}
function eulerToFaceDown(n) {
  const target = [0, 0, -1];
  const c = n[0] * target[0] + n[1] * target[1] + n[2] * target[2];
  let R;
  if (c > 0.9999) R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  else if (c < -0.9999) R = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
  else {
    const ax = [n[1] * target[2] - n[2] * target[1], n[2] * target[0] - n[0] * target[2], n[0] * target[1] - n[1] * target[0]];
    const s = Math.hypot(...ax);
    const k = ax.map((v) => v / s);
    const a = Math.atan2(s, c);
    const ca = Math.cos(a), sa = Math.sin(a), t = 1 - ca;
    R = [
      [ca + k[0] * k[0] * t, k[0] * k[1] * t - k[2] * sa, k[0] * k[2] * t + k[1] * sa],
      [k[1] * k[0] * t + k[2] * sa, ca + k[1] * k[1] * t, k[1] * k[2] * t - k[0] * sa],
      [k[2] * k[0] * t - k[1] * sa, k[2] * k[1] * t + k[0] * sa, ca + k[2] * k[2] * t]
    ];
  }
  return matToEuler(R);
}
function eulerToMat([x, y, z]) {
  const [a, b, c] = [x, y, z].map((d) => d * Math.PI / 180);
  const Rx = [[1, 0, 0], [0, Math.cos(a), -Math.sin(a)], [0, Math.sin(a), Math.cos(a)]];
  const Ry = [[Math.cos(b), 0, Math.sin(b)], [0, 1, 0], [-Math.sin(b), 0, Math.cos(b)]];
  const Rz = [[Math.cos(c), -Math.sin(c), 0], [Math.sin(c), Math.cos(c), 0], [0, 0, 1]];
  return mm(Rz, mm(Ry, Rx));
}
function mm(A, B) {
  return A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
}
function matToEuler(R) {
  const sy = -R[2][0];
  const y = Math.asin(Math.max(-1, Math.min(1, sy)));
  let x, z;
  if (Math.abs(sy) < 0.9999) {
    x = Math.atan2(R[2][1], R[2][2]);
    z = Math.atan2(R[1][0], R[0][0]);
  } else {
    x = Math.atan2(-R[1][2], R[1][1]);
    z = 0;
  }
  return [x, y, z].map((v) => v * 180 / Math.PI);
}
function combine(first, second) {
  if (!first) return second;
  return matToEuler(mm(eulerToMat(second), eulerToMat(first)));
}

// src/core/expr.ts
var FUNCS = {
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  asin: Math.asin,
  acos: Math.acos,
  atan: Math.atan,
  atan2: Math.atan2,
  abs: Math.abs,
  sqrt: Math.sqrt,
  exp: Math.exp,
  log: Math.log,
  min: Math.min,
  max: Math.max,
  floor: Math.floor,
  ceil: Math.ceil,
  round: Math.round,
  sign: Math.sign,
  pow: Math.pow,
  mod: (a, b) => (a % b + b) % b,
  clamp: (x, lo, hi) => Math.min(hi, Math.max(lo, x)),
  /** 1 when x >= 0 */
  step: (x) => x >= 0 ? 1 : 0,
  /** square wave with period 2π, like sin */
  square: (x) => Math.sin(x) >= 0 ? 1 : -1,
  /** triangle wave with period 2π, range −1…1 */
  tri: (x) => 2 / Math.PI * Math.asin(Math.sin(x)),
  /** sawtooth with period 2π, range −1…1 */
  saw: (x) => 2 * (x / (2 * Math.PI) - Math.floor(x / (2 * Math.PI) + 0.5)),
  /** 0 before t0, ramps to 1 at t1 */
  ramp: (x, t0, t1) => Math.min(1, Math.max(0, (x - t0) / (t1 - t0))),
  /** smooth 0→1 between t0 and t1 */
  smoothstep: (x, t0, t1) => {
    const u = Math.min(1, Math.max(0, (x - t0) / (t1 - t0)));
    return u * u * (3 - 2 * u);
  },
  lerp: (a, b, u) => a + (b - a) * u
};
function compileExpr(src) {
  const toks = tokenize(src);
  let i = 0;
  const peek = () => toks[i];
  const next = () => toks[i++];
  const expect = (v) => {
    const t = next();
    if (!t || t.v !== v) throw new Error(`Expected "${v}" in "${src}"`);
  };
  const BP = { "?": 1, "||": 2, "&&": 3, "==": 4, "!=": 4, "<": 5, ">": 5, "<=": 5, ">=": 5, "+": 6, "-": 6, "*": 7, "/": 7, "%": 7, "^": 9 };
  function parse(rbp) {
    let left = nud(next());
    while (peek() && peek().k === "op" && (BP[peek().v] ?? 0) > rbp) left = led(next(), left);
    return left;
  }
  function nud(t) {
    if (!t) throw new Error(`Unexpected end of "${src}"`);
    if (t.k === "num") {
      const v = t.n;
      return () => v;
    }
    if (t.k === "op" && t.v === "-") {
      const f2 = parse(8);
      return (s) => -f2(s);
    }
    if (t.k === "op" && t.v === "+") return parse(8);
    if (t.k === "op" && t.v === "!") {
      const f2 = parse(8);
      return (s) => f2(s) ? 0 : 1;
    }
    if (t.k === "op" && t.v === "(") {
      const f2 = parse(0);
      expect(")");
      return f2;
    }
    if (t.k === "id") {
      const name = t.v;
      if (peek()?.v === "(") {
        next();
        const fn = FUNCS[name];
        if (!fn) throw new Error(`Unknown function "${name}" in "${src}". Known: ${Object.keys(FUNCS).join(", ")}`);
        const args = [];
        if (peek()?.v !== ")") {
          args.push(parse(0));
          while (peek()?.v === ",") {
            next();
            args.push(parse(0));
          }
        }
        expect(")");
        return (s) => fn(...args.map((a) => a(s)));
      }
      if (name === "pi" || name === "PI") return () => Math.PI;
      if (name === "e") return () => Math.E;
      return (s) => {
        const v = s[name];
        if (v === void 0) throw new Error(`Unknown variable "${name}" in "${src}" (use t for time in seconds)`);
        return v;
      };
    }
    throw new Error(`Unexpected "${t.v}" in "${src}"`);
  }
  function led(t, left) {
    const op = t.v;
    if (op === "?") {
      const a = parse(0);
      expect(":");
      const b = parse(0);
      return (s) => left(s) ? a(s) : b(s);
    }
    const right = parse(op === "^" ? BP[op] - 1 : BP[op]);
    switch (op) {
      case "+":
        return (s) => left(s) + right(s);
      case "-":
        return (s) => left(s) - right(s);
      case "*":
        return (s) => left(s) * right(s);
      case "/":
        return (s) => left(s) / right(s);
      case "%":
        return (s) => left(s) % right(s);
      case "^":
        return (s) => Math.pow(left(s), right(s));
      case "<":
        return (s) => +(left(s) < right(s));
      case ">":
        return (s) => +(left(s) > right(s));
      case "<=":
        return (s) => +(left(s) <= right(s));
      case ">=":
        return (s) => +(left(s) >= right(s));
      case "==":
        return (s) => +(left(s) === right(s));
      case "!=":
        return (s) => +(left(s) !== right(s));
      case "&&":
        return (s) => +(!!left(s) && !!right(s));
      case "||":
        return (s) => +(!!left(s) || !!right(s));
    }
    throw new Error(`Bad operator ${op}`);
  }
  const f = parse(0);
  if (i < toks.length) throw new Error(`Unexpected "${toks[i].v}" in "${src}"`);
  return f;
}
function tokenize(src) {
  const out = [];
  const re = /\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)|([A-Za-z_]\w*)|(<=|>=|==|!=|&&|\|\||[-+*/%^(),?:<>!]))/y;
  let m;
  let pos = 0;
  while (pos < src.length) {
    if (/^\s*$/.test(src.slice(pos))) break;
    re.lastIndex = pos;
    m = re.exec(src);
    if (!m) throw new Error(`Can't read "${src.slice(pos, pos + 10)}" in "${src}"`);
    if (m[1] !== void 0) out.push({ k: "num", v: m[1], n: parseFloat(m[1]) });
    else if (m[2] !== void 0) out.push({ k: "id", v: m[2] });
    else out.push({ k: "op", v: m[3] });
    pos = re.lastIndex;
  }
  return out;
}
function compileSignal(s, scope = {}) {
  if (s === void 0) return () => 0;
  if (typeof s === "number") return () => s;
  if (typeof s === "string") {
    const f = compileExpr(s);
    scope.t ??= 0;
    f(scope);
    return (t) => {
      scope.t = t;
      return f(scope);
    };
  }
  const k = [...s.keyframes].sort((a, b) => a[0] - b[0]);
  if (!k.length) return () => 0;
  const period = k[k.length - 1][0];
  return (t) => {
    if (s.loop && period > 0) t = (t % period + period) % period;
    if (t <= k[0][0]) return k[0][1];
    for (let i = 1; i < k.length; i++) {
      if (t <= k[i][0]) {
        let u = (t - k[i - 1][0]) / (k[i][0] - k[i - 1][0] || 1);
        if (s.smooth) u = u * u * (3 - 2 * u);
        return k[i - 1][1] + (k[i][1] - k[i - 1][1]) * u;
      }
    }
    return k[k.length - 1][1];
  };
}

// src/core/mechanism.ts
import RAPIER2 from "@dimforge/rapier3d-compat";
var MOTOR_PRESETS = {
  SG90: { kind: "servo", maxTorque: 0.18, maxSpeed: 600, mass: 9, note: "micro servo, 1.8 kg\xB7cm" },
  MG90S: { kind: "servo", maxTorque: 0.22, maxSpeed: 600, mass: 13.4, note: "metal-gear micro servo, 2.2 kg\xB7cm" },
  MG996R: { kind: "servo", maxTorque: 0.94, maxSpeed: 430, mass: 55, note: "standard servo, 9.4 kg\xB7cm" },
  DS3218: { kind: "servo", maxTorque: 1.9, maxSpeed: 430, mass: 60, note: "20 kg\xB7cm digital servo" },
  STS3215: { kind: "servo", maxTorque: 1.9, maxSpeed: 270, mass: 55, note: "Feetech bus servo (robot arms), 19.5 kg\xB7cm @7.4 V" },
  TT: { kind: "motor", maxTorque: 0.08, maxSpeed: 200, mass: 30, note: "yellow TT gearmotor 1:48, 6 V" },
  N20: { kind: "motor", maxTorque: 0.14, maxSpeed: 150, mass: 10, note: "N20 micro gearmotor 1:100, 6 V" },
  JGA25: { kind: "motor", maxTorque: 0.6, maxSpeed: 130, mass: 90, note: "JGA25-370 gearmotor, 12 V" },
  NEMA17: { kind: "motor", maxTorque: 0.4, maxSpeed: 600, mass: 280, note: "NEMA 17 stepper (velocity mode)" },
  LINEAR: { kind: "linear", maxTorque: 20, maxSpeed: 10, mass: 50, note: "mini linear actuator, 20 N, 10 mm/s" }
};
var NM = 1e9;
var N = 1e6;
var PALETTE = [[124, 140, 255], [245, 176, 65], [62, 207, 142], [255, 120, 120], [180, 130, 255], [90, 200, 230], [240, 220, 90], [230, 130, 200], [150, 200, 120], [200, 160, 120]];
function hexColor(s, i) {
  const m = s && /^#?([0-9a-f]{6})$/i.exec(s);
  if (m) {
    const v = parseInt(m[1], 16);
    return [v >> 16 & 255, v >> 8 & 255, v & 255];
  }
  return PALETTE[i % PALETTE.length];
}
function partMesh(p, resolve) {
  let m;
  if (p.shape && "box" in p.shape) {
    const [x, y, z] = p.shape.box;
    m = box(x, y, z, [-x / 2, -y / 2, -z / 2]);
  } else if (p.shape && "cylinder" in p.shape) {
    const { r, h, axis = "z" } = p.shape.cylinder;
    m = cylinder(r, h, 48, [0, 0, -h / 2]);
    if (axis === "x") m = rotateDeg(m, 0, 90, 0);
    if (axis === "y") m = rotateDeg(m, -90, 0, 0);
  } else if (p.shape && "sphere" in p.shape) m = uvSphere(p.shape.sphere.r, 16, 24);
  else if (p.file) {
    const f = loadFile(p.file, resolve(p.file));
    if (!f.mesh) throw new Error(`Part "${p.id}": ${p.file} has no 3D shape`);
    m = f.mesh;
  } else throw new Error(`Part "${p.id}" needs a "file" or a "shape"`);
  if (p.rotation?.some((a) => a)) m = rotateDeg(m, ...p.rotation);
  if (p.position) m = translate(m, p.position);
  return m;
}
function shapeRotation(p) {
  const base = quatFromEulerDeg(...p.rotation ?? [0, 0, 0]);
  if (p.shape && "cylinder" in p.shape) {
    const axis = p.shape.cylinder.axis ?? "z";
    const align = axis === "z" ? quatFromEulerDeg(90, 0, 0) : axis === "x" ? quatFromEulerDeg(0, 0, -90) : quatFromEulerDeg(0, 0, 0);
    return qmul2(base, align);
  }
  return base;
}
function qmul2(a, b) {
  return {
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
  };
}
function addColliders(world, rb, p, mesh, friction) {
  const fr = (d) => d.setFriction(friction).setRestitution(0.15).setFrictionCombineRule(RAPIER2.CoefficientCombineRule.Average);
  const pos = p.position ?? [0, 0, 0];
  if (p.shape) {
    let d;
    if ("box" in p.shape) d = RAPIER2.ColliderDesc.cuboid(p.shape.box[0] / 2, p.shape.box[1] / 2, p.shape.box[2] / 2);
    else if ("cylinder" in p.shape) d = RAPIER2.ColliderDesc.cylinder(p.shape.cylinder.h / 2, p.shape.cylinder.r);
    else d = RAPIER2.ColliderDesc.ball(p.shape.sphere.r);
    d.setTranslation(pos[0], pos[1], pos[2]).setRotation(shapeRotation(p));
    return { colliders: [world.createCollider(fr(d), rb)], kind: "exact " + Object.keys(p.shape)[0] };
  }
  const vol = massProps(mesh).volume;
  const hullDesc = RAPIER2.ColliderDesc.convexHull(mesh.positions);
  if (hullDesc) {
    const hull = world.createCollider(fr(hullDesc), rb);
    if (vol / Math.max(hull.volume(), 1e-9) > 0.9) return { colliders: [hull], kind: "convex hull" };
    world.removeCollider(hull, false);
  }
  if (triCount(mesh) <= 6e4) {
    try {
      const dec = RAPIER2.ColliderDesc.convexDecomposition(mesh.positions, mesh.indices, { resolution: 48, maxConvexHulls: 24, concavity: 0.01 });
      if (dec) return { colliders: [world.createCollider(fr(dec), rb)], kind: "convex decomposition" };
    } catch {
    }
  }
  const b = bbox(mesh);
  const size = Math.max(0.8, Math.cbrt(b.size[0] * b.size[1] * b.size[2] / 4e4));
  const g = voxelize(mesh, size);
  const out = [];
  for (const [x0, y0, z0, x1, y1, z1] of greedyBoxes(g).slice(0, 600)) {
    const d = RAPIER2.ColliderDesc.cuboid((x1 - x0) * size / 2, (y1 - y0) * size / 2, (z1 - z0) * size / 2).setTranslation(g.origin[0] + (x0 + x1) / 2 * size, g.origin[1] + (y0 + y1) / 2 * size, g.origin[2] + (z0 + z1) / 2 * size);
    out.push(world.createCollider(fr(d), rb));
  }
  return { colliders: out, kind: "voxel boxes" };
}
async function simulateMechanism(spec, resolve, opts = {}) {
  await initPhysics();
  validate(spec);
  const duration = opts.duration ?? spec.duration ?? 6;
  const env = spec.environment ?? {};
  const anyFixed = spec.parts.some((p) => p.fixed) || (spec.joints ?? []).some((j) => j.parent === "world");
  let meshes = spec.parts.map((p) => partMesh(p, resolve));
  let lift = 0;
  if (env.settle ?? !anyFixed) {
    let zmin = Infinity;
    for (const m of meshes) zmin = Math.min(zmin, bbox(m).min[2]);
    lift = 0.2 - zmin;
    meshes = meshes.map((m) => translate(m, [0, 0, lift]));
  }
  const joints = (spec.joints ?? []).map((j) => ({ ...j, anchor: [j.anchor[0], j.anchor[1], j.anchor[2] + lift] }));
  const partsShifted = spec.parts.map((p) => ({ ...p, position: [(p.position ?? [0, 0, 0])[0], (p.position ?? [0, 0, 0])[1], (p.position ?? [0, 0, 0])[2] + lift] }));
  const grams = spec.parts.map((p, i) => {
    if (p.mass !== void 0) return p.mass;
    const part = new Part(meshes[i], { material: p.material ?? spec.material, settings: { infill: (p.infill ?? spec.infill ?? 15) / 100 } });
    return part.estimateGrams().grams + (p.extraMass ?? 0);
  });
  const idx = new Map(spec.parts.map((p, i) => [p.id, i]));
  const points = [];
  spec.parts.forEach((p, i) => {
    for (const pl of p.payloads ?? []) points.push({ part: i, mass: pl.mass, at: [pl.at[0], pl.at[1], pl.at[2] + lift] });
  });
  for (const j of joints) {
    const pr = j.motor?.preset ? MOTOR_PRESETS[j.motor.preset.toUpperCase()] : void 0;
    if (!pr) continue;
    const on = j.motor.massOn ?? "parent";
    const target = on === "child" ? j.child : on === "parent" ? j.parent : null;
    if (target && target !== "world" && spec.parts[idx.get(target)].mass === void 0) points.push({ part: idx.get(target), mass: pr.mass, at: j.anchor });
  }
  const g = env.gravity ?? 9.81;
  const world = new RAPIER2.World({ x: 0, y: 0, z: -g * 1e3 });
  world.lengthUnit = 1e3;
  world.timestep = 1 / 1200;
  world.numSolverIterations = 8;
  const worldBody = world.createRigidBody(RAPIER2.RigidBodyDesc.fixed());
  if (env.floor !== false) {
    const slope = (env.slope ?? 0) * Math.PI / 180;
    const fb = world.createRigidBody(RAPIER2.RigidBodyDesc.fixed().setRotation({ x: 0, y: Math.sin(slope / 2), z: 0, w: Math.cos(slope / 2) }));
    world.createCollider(RAPIER2.ColliderDesc.cuboid(2e4, 2e4, 50).setTranslation(0, 0, -50).setFriction(env.friction ?? 0.7), fb);
  }
  for (const o of env.obstacles ?? []) {
    const c = [0, 1, 2].map((k) => (o.min[k] + o.max[k]) / 2), h = [0, 1, 2].map((k) => Math.abs(o.max[k] - o.min[k]) / 2);
    world.createCollider(RAPIER2.ColliderDesc.cuboid(h[0], h[1], h[2]).setTranslation(c[0], c[1], c[2]).setFriction(env.friction ?? 0.7), worldBody);
  }
  const printedGrams = [...grams];
  const bodies = [];
  const colliderKinds = [];
  const colliderOwner = /* @__PURE__ */ new Map();
  partsShifted.forEach((p, i) => {
    const rb = world.createRigidBody((p.fixed ? RAPIER2.RigidBodyDesc.fixed() : RAPIER2.RigidBodyDesc.dynamic()).setCanSleep(false));
    const mat = new Part(meshes[i], { material: p.material ?? spec.material }).material;
    const { colliders, kind } = addColliders(world, rb, p, meshes[i], p.friction ?? mat.friction);
    let vol = 0;
    for (const c of colliders) vol += c.volume();
    for (const c of colliders) {
      c.setDensity(grams[i] / Math.max(vol, 1e-9));
      colliderOwner.set(c.handle, i);
    }
    for (const pm of points.filter((x) => x.part === i)) {
      world.createCollider(
        RAPIER2.ColliderDesc.ball(1).setSensor(true).setTranslation(pm.at[0], pm.at[1], pm.at[2]).setMassProperties(pm.mass, { x: 0, y: 0, z: 0 }, { x: pm.mass * 20, y: pm.mass * 20, z: pm.mass * 20 }, { x: 0, y: 0, z: 0, w: 1 }),
        rb
      );
      grams[i] += pm.mass;
    }
    colliderKinds.push(kind);
    bodies.push(rb);
  });
  const ctls = [];
  const sense = { t: 0, yaw: 0, pitch: 0, roll: 0, x: 0, y: 0, z: 0, speed: 0 };
  const noCollide = /* @__PURE__ */ new Set();
  const limitCount = /* @__PURE__ */ new Map();
  const unitJoints = [];
  const allJoints = [];
  const ranges = /* @__PURE__ */ new Map();
  const childrenOf = /* @__PURE__ */ new Map();
  for (const j of joints) childrenOf.set(j.parent, [...childrenOf.get(j.parent) ?? [], j.child]);
  const subtree = (id, seen = /* @__PURE__ */ new Set()) => {
    if (seen.has(id)) return [];
    seen.add(id);
    return [id, ...(childrenOf.get(id) ?? []).flatMap((c) => subtree(c, seen))];
  };
  joints.forEach((j) => {
    const name = j.id ?? `${j.parent}\u2192${j.child}`;
    const parent = j.parent === "world" ? worldBody : bodies[idx.get(j.parent)];
    const child = bodies[idx.get(j.child)];
    const a = { x: j.anchor[0], y: j.anchor[1], z: j.anchor[2] };
    const ax0 = j.axis ?? [0, 1, 0];
    const al = Math.hypot(...ax0) || 1;
    const axis = [ax0[0] / al, ax0[1] / al, ax0[2] / al];
    const av = { x: axis[0], y: axis[1], z: axis[2] };
    const type = j.type === "hinge" ? "revolute" : j.type === "slider" ? "prismatic" : j.type;
    const data2 = type === "revolute" ? RAPIER2.JointData.revolute(a, a, av) : type === "prismatic" ? RAPIER2.JointData.prismatic(a, a, av) : type === "ball" ? RAPIER2.JointData.spherical(a, a) : RAPIER2.JointData.fixed(a, { x: 0, y: 0, z: 0, w: 1 }, a, { x: 0, y: 0, z: 0, w: 1 });
    const joint = world.createImpulseJoint(data2, parent, child, true);
    joint.setContactsEnabled(!!j.collide);
    if (!j.collide) noCollide.add(pairKey(j.parent === "world" ? -1 : idx.get(j.parent), idx.get(j.child)));
    allJoints.push({ name, parent, child, anchor: j.anchor, slideAxis: type === "prismatic" ? axis : void 0 });
    if (type !== "revolute" && type !== "prismatic") return;
    const rotary = type === "revolute";
    const uj = joint;
    const toInternal = (v) => rotary ? v * Math.PI / 180 : v;
    if (j.limits) {
      uj.setLimits(toInternal(j.limits[0]), toInternal(j.limits[1]));
      limitCount.set(name, 0);
    }
    unitJoints.push({ name, joint: uj, lo: j.limits ? toInternal(j.limits[0]) : -Infinity, hi: j.limits ? toInternal(j.limits[1]) : Infinity, rotary, parent, child, axis });
    if (!j.motor) return;
    const m = j.motor;
    const pr = m.preset ? MOTOR_PRESETS[m.preset.toUpperCase()] : void 0;
    if (m.preset && !pr) throw new Error(`Unknown motor preset "${m.preset}". Known: ${Object.keys(MOTOR_PRESETS).join(", ")}`);
    const mode = m.mode ?? (pr?.kind === "motor" ? "velocity" : "position");
    const maxTorque = m.maxTorque ?? pr?.maxTorque ?? (rotary ? 0.5 : 20);
    const maxSpeed = m.maxSpeed ?? pr?.maxSpeed ?? (rotary ? mode === "velocity" ? 200 : 400 : 20);
    const maxT = maxTorque * (rotary ? NM : N);
    const maxV = rotary ? mode === "velocity" ? maxSpeed * 2 * Math.PI / 60 : maxSpeed * Math.PI / 180 : maxSpeed;
    const inertiaOf = (ids) => {
      let I = 0;
      for (const id of ids) {
        const i = idx.get(id);
        const mb = bbox(meshes[i]);
        const c = massProps(meshes[i]).centerOfMass;
        const r22 = rotary ? distToAxisSq(c, j.anchor, axis) : 0;
        const L2 = mb.size[0] ** 2 + mb.size[1] ** 2 + mb.size[2] ** 2;
        I += printedGrams[i] * (rotary ? r22 + L2 / 12 : 1);
      }
      for (const pm of points) if (ids.includes(spec.parts[pm.part].id)) I += pm.mass * (rotary ? distToAxisSq(pm.at, j.anchor, axis) + 25 : 1);
      return I;
    };
    const Ichild = inertiaOf(subtree(j.child));
    const parentFree = j.parent !== "world" && !spec.parts[idx.get(j.parent)].fixed;
    const Iparent = parentFree ? inertiaOf([j.parent]) : Infinity;
    let armature = 0;
    if (rotary) {
      const wMax = mode === "velocity" ? maxV : Math.max(maxV, 1);
      armature = maxT * 0.03 / wMax;
      const q = arcQuat([1, 0, 0], axis);
      world.createCollider(
        RAPIER2.ColliderDesc.ball(0.5).setSensor(true).setTranslation(j.anchor[0], j.anchor[1], j.anchor[2]).setMassProperties(0.01, { x: 0, y: 0, z: 0 }, { x: armature, y: armature * 1e-3, z: armature * 1e-3 }, q),
        child
      );
    }
    const Ieff = Math.max(isFinite(Iparent) ? (Ichild + armature) * Iparent / (Ichild + armature + Iparent) : Ichild + armature, 1e-3);
    const k0 = maxT / (rotary ? 4 * Math.PI / 180 : 2);
    const vf0 = maxT / maxV;
    const dtNeed = mode === "position" ? 0.5 / Math.sqrt(k0 / Ieff) : 0.5 * Ieff / vf0;
    ctls.push({
      j,
      name,
      joint: uj,
      parent,
      child,
      axis,
      rotary,
      mode,
      sig: compileSignal(m.target, sense),
      maxT,
      maxV,
      k: k0,
      c: 0,
      vf: vf0,
      Ieff,
      dtNeed,
      eff: 0,
      stats: { joint: name, preset: m.preset?.toUpperCase(), mode, unit: rotary ? "N\xB7m" : "N", rated: maxTorque, peak: 0, peakDemand: 0, p95: 0, saturated: 0, maxSpeed: 0, avgPowerW: 0, ...mode === "position" ? { maxTrackingError: 0 } : {} },
      power: 0,
      hist: new Uint32Array(51)
    });
  });
  const coord = (c, anchor) => {
    const qp = c.parent.rotation(), qc = c.child.rotation();
    const aw = rotate(qp, c.axis);
    if (c.rotary) {
      const qr = qmul2(conj(qp), qc);
      const ang = 2 * Math.atan2(qr.x * c.axis[0] + qr.y * c.axis[1] + qr.z * c.axis[2], qr.w);
      const wp = c.parent.angvel(), wc = c.child.angvel();
      return { pos: wrap(ang), vel: (wc.x - wp.x) * aw[0] + (wc.y - wp.y) * aw[1] + (wc.z - wp.z) * aw[2] };
    }
    const pa = worldPoint(c.parent, anchor), ca = worldPoint(c.child, anchor);
    const va = pointVel(c.parent, pa), vc = pointVel(c.child, ca);
    return {
      pos: (ca[0] - pa[0]) * aw[0] + (ca[1] - pa[1]) * aw[1] + (ca[2] - pa[2]) * aw[2],
      vel: (vc[0] - va[0]) * aw[0] + (vc[1] - va[1]) * aw[1] + (vc[2] - va[2]) * aw[2]
    };
  };
  const applyDrive = (c, torque) => {
    const aw = rotate(c.parent.rotation(), c.axis);
    if (c.rotary) {
      c.child.addTorque({ x: aw[0] * torque, y: aw[1] * torque, z: aw[2] * torque }, true);
      if (c.parent.isDynamic()) c.parent.addTorque({ x: -aw[0] * torque, y: -aw[1] * torque, z: -aw[2] * torque }, true);
    } else {
      const pc = worldPoint(c.child, c.j.anchor), pp = worldPoint(c.parent, c.j.anchor);
      c.child.addForceAtPoint({ x: aw[0] * torque, y: aw[1] * torque, z: aw[2] * torque }, { x: pc[0], y: pc[1], z: pc[2] }, true);
      if (c.parent.isDynamic()) c.parent.addForceAtPoint({ x: -aw[0] * torque, y: -aw[1] * torque, z: -aw[2] * torque }, { x: pp[0], y: pp[1], z: pp[2] }, true);
    }
  };
  world.timestep = clamp(Math.min(1 / 1e3, ...ctls.map((c) => c.dtNeed)), 1 / 6e3, 1 / 1e3);
  for (const c of ctls) {
    const h = world.timestep;
    c.k = Math.min(c.k, c.Ieff * (0.5 / h) ** 2);
    c.c = Math.min(2 * Math.sqrt(c.k * c.Ieff), 0.5 * c.Ieff / h);
    c.vf = Math.min(c.vf, 0.5 * c.Ieff / h);
  }
  world.timestep = world.timestep / Number(process.env.DT_DIV || 1);
  const dt = world.timestep;
  const steps = Math.round(duration / dt);
  const frameEvery = Math.max(1, Math.round(1 / 60 / dt));
  const contactEvery = Math.max(1, Math.round(1 / 30 / dt));
  const trackId = spec.track ?? spec.parts.filter((p) => !p.fixed).reduce((a, p) => grams[idx.get(p.id)] > grams[idx.get(a.id)] ? p : a, spec.parts.find((p) => !p.fixed) ?? spec.parts[0]).id;
  const tb = bodies[idx.get(trackId)];
  const startCom = vec(tb.worldCom());
  const startHeading = heading(tb.rotation());
  const path = [];
  let pathLength = 0, prev = startCom, maxTilt = 0;
  const frames = opts.record ? { times: [], bodies: spec.parts.map((p) => ({ id: p.id, poses: [] })), joints: ctls.map((c) => ({ id: c.name, values: [] })) } : void 0;
  const collide = /* @__PURE__ */ new Map();
  const interference = [];
  let checks = 0, exploded = false;
  const drift = /* @__PURE__ */ new Map();
  for (let s = 0; s <= steps; s++) {
    const t = s * dt;
    for (const b of bodies) {
      b.resetForces(false);
      b.resetTorques(false);
    }
    {
      const q = tb.rotation(), c = tb.worldCom(), v = tb.linvel();
      const e = eulerZYX(q);
      sense.yaw = angDiff(e[2], startHeading);
      sense.pitch = e[1];
      sense.roll = e[0];
      sense.x = c.x;
      sense.y = c.y;
      sense.z = c.z;
      sense.speed = Math.hypot(v.x, v.y);
    }
    for (const c of ctls) {
      const cur = coord(c, c.j.anchor);
      const raw = c.sig(t);
      let torque, demand;
      if (c.mode === "position") {
        const want = c.rotary ? raw * Math.PI / 180 : raw;
        const stepMax = c.maxV * dt;
        const prevEff = s === 0 ? cur.pos : c.eff;
        c.eff = prevEff + clamp(want - prevEff, -stepMax, stepMax);
        const effVel = s === 0 ? 0 : (c.eff - prevEff) / dt;
        demand = c.k * (c.eff - cur.pos) + c.c * (effVel - cur.vel);
        if (t > 0.3) c.stats.maxTrackingError = Math.max(c.stats.maxTrackingError, Math.abs(want - cur.pos));
      } else {
        const want = clamp(c.rotary ? raw * 2 * Math.PI / 60 : raw, -c.maxV, c.maxV);
        demand = c.vf * (want - cur.vel);
      }
      torque = clamp(demand, -c.maxT, c.maxT);
      if (process.env.TS_CURVE) { const lim = c.maxT * clamp(1 - Math.abs(cur.vel) / c.maxV, 0, 1); if (torque * cur.vel > 0) torque = clamp(torque, -lim, lim); }
      applyDrive(c, torque);
      c.stats.peak = Math.max(c.stats.peak, Math.abs(torque));
      c.stats.peakDemand = Math.max(c.stats.peakDemand, Math.abs(demand));
      c.hist[Math.min(50, Math.floor(Math.abs(torque) / c.maxT * 50))]++;
      if (Math.abs(demand) >= c.maxT * 0.98) c.stats.saturated++;
      c.stats.maxSpeed = Math.max(c.stats.maxSpeed, Math.abs(cur.vel));
      c.power += Math.abs(torque * cur.vel);
      if (frames && s % frameEvery === 0) frames.joints[ctls.indexOf(c)].values.push(r2(t), r2(c.rotary ? cur.pos * 180 / Math.PI : cur.pos), +(torque / c.maxT).toFixed(3));
    }
    world.step();
    const com = vec(tb.worldCom());
    if (!isFinite(com[0]) || Math.hypot(...vec(tb.linvel())) > 5e4) {
      exploded = true;
      break;
    }
    const up = rotate(tb.rotation(), [0, 0, 1]);
    maxTilt = Math.max(maxTilt, Math.acos(clamp(up[2], -1, 1)) * 180 / Math.PI);
    if (s % frameEvery === 0) {
      pathLength += Math.hypot(com[0] - prev[0], com[1] - prev[1]);
      prev = com;
      path.push([r1(com[0]), r1(com[1]), r1(com[2])]);
      if (frames) {
        frames.times.push(r2(t));
        bodies.forEach((b, i) => {
          const p = b.translation(), q = b.rotation();
          frames.bodies[i].poses.push(r2(p.x), r2(p.y), r2(p.z), +q.x.toFixed(5), +q.y.toFixed(5), +q.z.toFixed(5), +q.w.toFixed(5));
        });
      }
      for (const u of unitJoints) {
        const cur = coord(u, joints.find((j) => (j.id ?? `${j.parent}\u2192${j.child}`) === u.name).anchor);
        const tol = u.rotary ? 1 * Math.PI / 180 : 0.5;
        if (limitCount.has(u.name) && (cur.pos <= u.lo + tol || cur.pos >= u.hi - tol)) limitCount.set(u.name, limitCount.get(u.name) + 1);
        const rg = ranges.get(u.name) ?? { min: Infinity, max: -Infinity, rotary: u.rotary };
        rg.min = Math.min(rg.min, cur.pos);
        rg.max = Math.max(rg.max, cur.pos);
        ranges.set(u.name, rg);
      }
      for (const jn of allJoints) {
        let d = sub(worldPoint(jn.parent, jn.anchor), worldPoint(jn.child, jn.anchor));
        if (jn.slideAxis) {
          const a = rotate(jn.parent.rotation(), jn.slideAxis);
          const along = d[0] * a[0] + d[1] * a[1] + d[2] * a[2];
          d = [d[0] - along * a[0], d[1] - along * a[1], d[2] - along * a[2]];
        }
        drift.set(jn.name, Math.max(drift.get(jn.name) ?? 0, Math.hypot(...d)));
      }
    }
    if (s % contactEvery === 1) {
      checks++;
      const seen = /* @__PURE__ */ new Set();
      world.forEachCollider((c1) => {
        const i1 = colliderOwner.get(c1.handle);
        if (i1 === void 0) return;
        world.contactPairsWith(c1, (c2) => {
          const i2 = colliderOwner.get(c2.handle);
          if (i2 === void 0 || i2 === i1) return;
          const key = pairKey(i1, i2);
          if (noCollide.has(key) || seen.has(key)) return;
          let depth = Infinity;
          world.contactPair(c1, c2, (man) => {
            for (let k = 0; k < man.numContacts(); k++) depth = Math.min(depth, man.contactDist(k));
          });
          if (depth > 0.05) return;
          seen.add(key);
          if (s === 1 && depth < -0.3) interference.push({ a: spec.parts[Math.min(i1, i2)].id, b: spec.parts[Math.max(i1, i2)].id, depth: r2(-depth) });
          const e = collide.get(key);
          if (e) e.count++;
          else collide.set(key, { first: t, count: 1 });
        });
      });
    }
  }
  const ranSteps = exploded ? 1 : steps + 1;
  const endQ = tb.rotation();
  const endHeading = heading(endQ);
  const finalUp = rotate(endQ, [0, 0, 1]);
  world.free();
  const endCom = path[path.length - 1] ?? startCom;
  const disp = [endCom[0] - startCom[0], endCom[1] - startCom[1], endCom[2] - startCom[2]];
  const distance = Math.hypot(disp[0], disp[1]);
  const finalTilt = Math.acos(clamp(finalUp[2], -1, 1)) * 180 / Math.PI;
  const mobile = !anyFixed;
  const fell = mobile && (finalTilt > 45 || maxTilt > 70);
  for (const c of ctls) {
    c.stats.saturated = r2(c.stats.saturated / ranSteps);
    const scale = c.rotary ? NM : N;
    c.stats.peak = r2(c.stats.peak / scale);
    c.stats.peakDemand = r2(c.stats.peakDemand / scale);
    let acc = 0, total = 0;
    for (const h of c.hist) total += h;
    for (let b = 0; b < 51; b++) {
      acc += c.hist[b];
      if (acc >= total * 0.95) {
        c.stats.p95 = r2((b + 1) / 50 * c.stats.rated);
        break;
      }
    }
    if (c.stats.maxTrackingError !== void 0) c.stats.maxTrackingError = r1(c.rotary ? c.stats.maxTrackingError * 180 / Math.PI : c.stats.maxTrackingError);
    c.stats.maxSpeed = r1(c.rotary ? c.mode === "velocity" ? c.stats.maxSpeed * 60 / (2 * Math.PI) : c.stats.maxSpeed * 180 / Math.PI : c.stats.maxSpeed);
    c.stats.avgPowerW = +(c.power / ranSteps / (c.rotary ? 1e9 : 1e9)).toFixed(3);
  }
  const collisions = [...collide.entries()].map(([k, v]) => {
    const [a, b] = k.split("|").map(Number);
    return { a: spec.parts[a].id, b: spec.parts[b].id, firstAt: r2(v.first), share: r2(v.count / Math.max(checks, 1)) };
  }).filter((c) => !interference.some((x) => x.a === c.a && x.b === c.b || x.a === c.b && x.b === c.a));
  const limitHits = [...limitCount.entries()].map(([joint, n]) => ({ joint, share: r2(n / Math.max(path.length, 1)) })).filter((l) => l.share > 0);
  const jointRanges = [...ranges.entries()].map(([joint, r]) => ({
    joint,
    min: r1(r.rotary ? r.min * 180 / Math.PI : r.min),
    max: r1(r.rotary ? r.max * 180 / Math.PI : r.max),
    unit: r.rotary ? "\xB0" : "mm"
  }));
  const jointDrift = [...drift.entries()].map(([joint, mm2]) => ({ joint, mm: r2(mm2) })).filter((d) => d.mm > 1);
  const findings = [];
  const statuses = [];
  const push = (status2, message) => {
    statuses.push(status2);
    findings.push({ status: status2, message });
  };
  if (exploded) push("fail", "The simulation became unstable (parts flew apart). Check that joint anchors sit inside both parts and that motors aren't absurdly strong for very light parts.");
  for (const x of interference) push("fail", `"${x.a}" and "${x.b}" overlap by ${x.depth} mm in the starting pose \u2014 the printed parts would not fit together. Add clearance (\u2265 0.3 mm) or connect them with a joint.`);
  if (mobile) {
    const dirWord = distance < 5 ? "barely moves" : `moves ${r1(distance)} mm (${r1(disp[0])} in X, ${r1(disp[1])} in Y)`;
    push(fell ? "fail" : "info", `${trackId} ${dirWord} in ${duration} s \u2014 ${r1(distance / duration)} mm/s; ${fell ? `FALLS OVER (max tilt ${r1(maxTilt)}\xB0)` : `stays upright (max tilt ${r1(maxTilt)}\xB0)`}; heading changed ${r1(angDiff(endHeading, startHeading))}\xB0.`);
  }
  if (mobile && ctls.length && !fell && distance > 20 && Math.abs(angDiff(endHeading, startHeading)) > 20) {
    push("warn", `Veers off course: heading changed ${r1(angDiff(endHeading, startHeading))}\xB0 while moving \u2014 left and right sides don't push equally (uneven weight, grip or timing).`);
  }
  if (!mobile) {
    const moving = jointRanges.filter((r) => r.max - r.min > (r.unit === "\xB0" ? 2 : 1));
    if (moving.length) push("info", `Range of motion: ${moving.map((r) => r.unit === "\xB0" && r.max - r.min > 350 ? `${r.joint} full turns` : `${r.joint} ${r.min}\u2026${r.max} ${r.unit} (${r1(r.max - r.min)} ${r.unit})`).join("; ")}.`);
    else if (ctls.length) push("warn", "Nothing moves: the mechanism is jammed or the motors can't overcome the load.");
  }
  for (const m of ctls.map((c) => c.stats)) {
    const name = `${m.joint}${m.preset ? ` (${m.preset})` : ""}`;
    if (m.saturated > 0.25 || (m.maxTrackingError ?? 0) > 20 && m.saturated > 0.05) {
      push("fail", `Motor ${name} is too weak: at its limit ${Math.round(m.saturated * 100)}% of the time${m.maxTrackingError !== void 0 ? `, lags up to ${m.maxTrackingError}${m.unit === "N" ? " mm" : "\xB0"} behind` : ""}. It wanted ${m.peakDemand} ${m.unit} (rated ${m.rated}). Use a stronger motor, lighter/shorter parts, or slower motion.`);
    } else if (m.saturated > 0.05 || m.p95 > m.rated * 0.7) {
      push("warn", `Motor ${name} runs close to its limit (typically ${m.p95}, peak ${m.peak} of ${m.rated} ${m.unit}; at the limit ${Math.round(m.saturated * 100)}% of the time${m.maxTrackingError !== void 0 ? `, lags up to ${m.maxTrackingError}${m.unit === "N" ? " mm" : "\xB0"}` : ""}) \u2014 little margin for friction, wear and battery sag.`);
    } else {
      push("pass", `Motor ${name}: typically ${m.p95}, peak ${m.peak} of ${m.rated} ${m.unit}${m.maxTrackingError !== void 0 ? `, follows within ${m.maxTrackingError}${m.unit === "N" ? " mm" : "\xB0"}` : ""}.`);
    }
  }
  for (const c of collisions) push(c.share > 0.02 ? "warn" : "info", `"${c.a}" hits "${c.b}" (first at ${c.firstAt} s, ${Math.round(c.share * 100)}% of the time) \u2014 parts collide during motion.`);
  for (const l of limitHits) if (l.share > 0.1) push("warn", `Joint ${l.joint} sits on its end stop ${Math.round(l.share * 100)}% of the time \u2014 the motion asks for more travel than the limits allow.`);
  for (const d of jointDrift) if (d.mm > 3) push("warn", `Joint ${d.joint} was pulled ${d.mm} mm apart at peak load \u2014 results near that joint are less reliable (very light part on a heavy one?).`);
  const status = worst(statuses.length ? statuses : ["pass"]);
  const fixes = [];
  if (ctls.some((c) => c.stats.saturated > 0.25)) fixes.push("Pick a stronger preset (SG90 \u2192 MG90S \u2192 MG996R), shorten the lever arm, make moving parts lighter (lower infill, hollow), or reduce the motion amplitude/frequency.");
  if (fell) fixes.push("Widen the stance or lower the body; for walkers keep at least 3 feet on the ground (slower gait) or shift weight over the support feet.");
  if (interference.length) fixes.push("Leave 0.3\u20130.5 mm clearance between separate printed parts (0.2 mm for tight press fits).");
  if (collisions.some((c) => c.share > 0.02)) fixes.push("Change the phase between joints or add clearance so parts don't swing into each other.");
  if (mobile && distance < 5 && !fell && ctls.length) fixes.push("It doesn't travel: add grip (TPU feet/tyres, friction 0.9), make the power stroke longer than the return stroke, or lift feet during the return swing.");
  const data = {
    name: spec.name ?? "mechanism",
    duration,
    track: trackId,
    mobile,
    displacement: disp.map(r1),
    distance: r1(distance),
    pathLength: r1(pathLength),
    speed: r1(distance / duration),
    headingChange: r1(angDiff(endHeading, startHeading)),
    maxTilt: r1(maxTilt),
    finalTilt: r1(finalTilt),
    fell,
    motors: ctls.map((c) => c.stats),
    collisions,
    interference,
    limitHits,
    jointDrift,
    jointRanges,
    masses: spec.parts.map((p, i) => ({ id: p.id, grams: r1(grams[i]), collider: colliderKinds[i] })),
    path: path.filter((_, i) => i % 6 === 0)
  };
  const headline = exploded ? "Simulation unstable." : !ctls.length ? `Passive assembly: ${fell ? "falls over" : `settles, max tilt ${r1(maxTilt)}\xB0`}${interference.length ? " \u2014 parts overlap" : ""}.` : mobile ? `${fell ? "Falls over" : distance < 5 ? "Doesn't travel" : `Travels ${r1(distance)} mm at ${r1(distance / duration)} mm/s`}${ctls.some((c) => c.stats.saturated > 0.25) ? "; motor(s) too weak" : ""}.` : `${ctls.length} motor(s) over ${duration} s${ctls.some((c) => c.stats.saturated > 0.25) ? " \u2014 motor(s) too weak" : ""}${interference.length ? " \u2014 parts overlap" : ""}${collisions.some((c) => c.share > 0.02) ? " \u2014 parts collide" : ""}.`;
  return {
    check: { id: "mechanism", title: `Mechanism: ${data.name}`, status, summary: headline, accuracy: "simulated", findings, fixes, data },
    parts: spec.parts.map((p, i) => ({ id: p.id, mesh: meshes[i], color: hexColor(p.color, i), fixed: !!p.fixed })),
    frames,
    lift
  };
}
function renderMechanism(out, count = 6) {
  const f = out.frames;
  if (!f || !f.times.length) throw new Error("renderMechanism needs a run with record: true");
  const n = f.times.length;
  const picks = Array.from({ length: count }, (_, k) => Math.min(n - 1, Math.round(k / (count - 1) * (n - 1))));
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const posed = (fi) => out.parts.map((p, i) => {
    const o = f.bodies[i].poses.slice(fi * 7, fi * 7 + 7);
    return poseMesh(p.mesh, [o[3], o[4], o[5], o[6]], [o[0], o[1], o[2]]);
  });
  for (const fi of picks) for (const m of posed(fi)) {
    const b = bbox(m);
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], b.min[k]);
      hi[k] = Math.max(hi[k], b.max[k]);
    }
  }
  lo[2] = Math.min(lo[2], 0);
  const d = out.check.data;
  const trailTo = (fi) => {
    if (!d.mobile) return [];
    const ti0 = out.parts.findIndex((p) => p.id === d.track);
    const pts = [];
    for (let k = 0; k <= fi; k += 3) {
      const o = f.bodies[ti0].poses.slice(k * 7, k * 7 + 3);
      pts.push([o[0], o[1], 0.1]);
    }
    return pts.length > 1 ? [{ points: pts, color: [124, 140, 255], width: 2 }] : [];
  };
  const size0 = out.parts.map((p) => bbox(p.mesh)).reduce((m, b) => Math.max(m, b.size[0], b.size[1], b.size[2]), 0);
  const follow = d.mobile && d.distance > size0 * 1.5;
  const ti = out.parts.findIndex((p) => p.id === d.track);
  const fitFor = (fi) => {
    if (!follow) return { min: lo, max: hi };
    const o = f.bodies[ti].poses.slice(fi * 7, fi * 7 + 3);
    const h = size0 * 1.1;
    return { min: [o[0] - h, o[1] - h, 0], max: [o[0] + h, o[1] + h, Math.max(hi[2], h)] };
  };
  const scenes = picks.map((fi) => {
    const ms = posed(fi);
    const colors = [];
    ms.forEach((m, i) => {
      for (let t = 0; t < triCount(m); t++) colors.push(...out.parts[i].color);
    });
    return { mesh: mergeMeshes(ms), faceColors: new Uint8Array(colors), label: `T = ${f.times[fi].toFixed(1)} S`, lines: trailTo(fi), fit: fitFor(fi) };
  });
  return renderScenes(scenes, {
    fit: { min: lo, max: hi },
    groundZ: 0,
    cols: 3,
    title: `${out.check.status.toUpperCase()} - ${out.check.summary}`.slice(0, 90),
    legend: out.parts.slice(0, 9).map((p) => ({ color: p.color, label: p.id }))
  }).png;
}
function validate(spec) {
  if (!spec || !Array.isArray(spec.parts) || !spec.parts.length) throw new Error("Mechanism needs a non-empty `parts` list");
  const ids = /* @__PURE__ */ new Set();
  for (const p of spec.parts) {
    if (!p.id) throw new Error("Every part needs an `id`");
    if (ids.has(p.id)) throw new Error(`Duplicate part id "${p.id}"`);
    if (p.id === "world") throw new Error(`"world" is reserved`);
    ids.add(p.id);
  }
  for (const j of spec.joints ?? []) {
    if (j.parent !== "world" && !ids.has(j.parent)) throw new Error(`Joint parent "${j.parent}" is not a part`);
    if (!ids.has(j.child)) throw new Error(`Joint child "${j.child}" is not a part`);
    if (!Array.isArray(j.anchor) || j.anchor.length !== 3) throw new Error(`Joint ${j.id ?? j.child} needs anchor [x,y,z]`);
    if (!["revolute", "hinge", "prismatic", "slider", "fixed", "ball"].includes(j.type)) throw new Error(`Joint ${j.id ?? j.child}: unknown type "${j.type}"`);
    if (j.motor && !["revolute", "hinge", "prismatic", "slider"].includes(j.type)) throw new Error(`Joint ${j.id ?? j.child}: only revolute/prismatic joints can have motors`);
  }
}
function arcQuat(a, b) {
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (d < -0.999999) return { x: 0, y: 0, z: 1, w: 0 };
  const c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const w = 1 + d, l = Math.hypot(c[0], c[1], c[2], w);
  return { x: c[0] / l, y: c[1] / l, z: c[2] / l, w: w / l };
}
var pairKey = (a, b) => a < b ? `${a}|${b}` : `${b}|${a}`;
var clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
var vec = (v) => [v.x, v.y, v.z];
var sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
function eulerZYX(q) {
  const { x, y, z, w } = q;
  const roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
  const pitch = Math.asin(clamp(2 * (w * y - z * x), -1, 1));
  const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  return [roll * 180 / Math.PI, pitch * 180 / Math.PI, yaw * 180 / Math.PI];
}
var heading = (q) => {
  const f = rotate(q, [1, 0, 0]);
  return Math.atan2(f[1], f[0]) * 180 / Math.PI;
};
var angDiff = (a, b) => {
  let d = a - b;
  while (d > 180) d -= 360;
  while (d < -180) d += 360;
  return d;
};
function worldPoint(b, local) {
  const t = b.translation();
  const r = rotate(b.rotation(), local);
  return [r[0] + t.x, r[1] + t.y, r[2] + t.z];
}
function pointVel(b, p) {
  const v = b.linvel(), w = b.angvel(), c = b.worldCom();
  const r = [p[0] - c.x, p[1] - c.y, p[2] - c.z];
  return [v.x + w.y * r[2] - w.z * r[1], v.y + w.z * r[0] - w.x * r[2], v.z + w.x * r[1] - w.y * r[0]];
}
function distToAxisSq(p, a, axis) {
  const d = sub(p, a);
  const along = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
  return d[0] ** 2 + d[1] ** 2 + d[2] ** 2 - along * along;
}

// src/core/interlock.ts
import { BufferGeometry as BufferGeometry2, BufferAttribute as BufferAttribute2, Box3, Matrix4, Vector3, Ray as Ray2, DoubleSide as DoubleSide2, Line3 } from "three";
import { MeshBVH as MeshBVH2 } from "three-mesh-bvh";
var SLIDE = { family: "slide", hold: "none", clearance: [0.1, 0.4] };
var TWIST = { family: "twist", hold: "detent", clearance: [0.1, 0.5] };
var SNAP_DETENT = { family: "snap", hold: "detent", clearance: [0.1, 0.5] };
var SNAP_LOCK = { family: "snap", hold: "lock", clearance: [0.1, 0.5] };
var FRICTION = { family: "friction", hold: "none", clearance: [-0.25, -0.02] };
var INTERLOCK_TYPES = {
  // sliding / keyed
  dovetail: SLIDE,
  "t-slot": SLIDE,
  tslot: SLIDE,
  "t-track": SLIDE,
  "t-key": SLIDE,
  "trapezoidal-slide": SLIDE,
  "l-key": SLIDE,
  "l-slot": SLIDE,
  "v-groove": SLIDE,
  "v-key": SLIDE,
  spline: SLIDE,
  "tongue-and-groove": SLIDE,
  "finger-slide": SLIDE,
  "keyed-slide": SLIDE,
  "puzzle-lock": SLIDE,
  slide: SLIDE,
  // structural (push together along one direction)
  "mortise-and-tenon": SLIDE,
  "finger-joint": SLIDE,
  "box-joint": SLIDE,
  "scarf-joint": SLIDE,
  "lap-joint": SLIDE,
  "half-lap": SLIDE,
  "bridle-joint": SLIDE,
  "cross-lap": SLIDE,
  "comb-joint": SLIDE,
  "key-and-slot": SLIDE,
  key: SLIDE,
  trap: SLIDE,
  // puzzle / decorative
  "jigsaw": SLIDE,
  "star-interlock": SLIDE,
  "cross-interlock": SLIDE,
  "z-lock": SLIDE,
  "s-lock": SLIDE,
  "dovetail-puzzle": SLIDE,
  // couplings and pins
  "pin-and-hole": SLIDE,
  "clevis-and-pin": SLIDE,
  "spline-coupling": SLIDE,
  "gear-coupling": SLIDE,
  "dog-clutch": SLIDE,
  "hirth": SLIDE,
  // twist / rotational
  bayonet: TWIST,
  "quarter-turn": { ...TWIST, angle: 90 },
  "quarter-turn-tab": { ...TWIST, angle: 90 },
  "twist-lock": TWIST,
  "cam-lock": TWIST,
  "rotary-dovetail": TWIST,
  "mousetrap-lock": TWIST,
  keyhole: { ...TWIST, family: "slide" },
  // screw
  thread: { family: "screw", hold: "none", clearance: [0.1, 0.4] },
  helical: { family: "screw", hold: "none", clearance: [0.1, 0.4] },
  // snap / clip
  detent: SNAP_DETENT,
  "ball-snap": SNAP_DETENT,
  "spring-tab": SNAP_DETENT,
  "annular-snap": SNAP_LOCK,
  "cantilever-snap": SNAP_LOCK,
  "torsional-snap": SNAP_LOCK,
  "u-clip": SNAP_LOCK,
  "hook-and-latch": SNAP_LOCK,
  "barbed-snap": SNAP_LOCK,
  snap: SNAP_LOCK,
  "ball-and-socket": SNAP_LOCK,
  // friction
  "press-fit": FRICTION,
  "friction-lock": FRICTION,
  "wedge-lock": FRICTION,
  collet: FRICTION,
  "self-locking-polygon": FRICTION,
  custom: { family: "custom", hold: "none", clearance: [0.1, 0.5] }
};
var ALIASES = {
  "t-track-t-key": "t-track",
  "finger-joint-box": "box-joint",
  "cross-shaped": "cross-interlock",
  "l-key-l-slot": "l-key",
  "v-groove-v-key": "v-groove",
  "finger-keyed-slide": "finger-slide",
  "finger-box": "box-joint",
  "box": "box-joint",
  "finger": "finger-joint",
  "3d-puzzle": "puzzle-lock",
  puzzle: "puzzle-lock",
  "interlocking-comb": "comb-joint",
  comb: "comb-joint",
  "interlocking-ring": "twist-lock",
  ring: "twist-lock",
  "geometric-friction": "friction-lock",
  "geometric-friction-lock": "friction-lock",
  "wedge-lock-coupling": "wedge-lock",
  wedge: "wedge-lock",
  "helical-threaded": "thread",
  threaded: "thread",
  screw: "thread",
  "mousetrap": "mousetrap-lock",
  "mousetrap-style-rotating": "mousetrap-lock",
  "hirth-style-serration": "hirth",
  "hirth-serration": "hirth",
  serration: "hirth",
  "u-shaped-snap-clip": "u-clip",
  "u-snap-clip": "u-clip",
  clip: "u-clip",
  "hook-latch": "hook-and-latch",
  latch: "hook-and-latch",
  barb: "barbed-snap",
  "spring": "spring-tab",
  "self-locking-polygon-joint": "self-locking-polygon",
  pin: "pin-and-hole",
  clevis: "clevis-and-pin",
  tenon: "mortise-and-tenon",
  "mortise-tenon": "mortise-and-tenon",
  "tongue-groove": "tongue-and-groove",
  "key-slot": "key-and-slot",
  "pressfit": "press-fit",
  "interference-fit": "press-fit",
  friction: "friction-lock",
  twist: "twist-lock",
  "turn-lock": "twist-lock",
  "ball-socket": "ball-and-socket"
};
function interlockPreset(type) {
  const key = (type ?? "custom").toLowerCase().trim().replace(/[\s_/]+/g, "-").replace(/-+/g, "-");
  const stripped = key.replace(/-(joint|fit|interlock|style)$/, "");
  const cands = [key, stripped, `${key}-joint`, `${stripped}-lock`, `${stripped}-joint`, stripped.replace(/-lock$/, ""), stripped.replace(/-(lock|coupling)$/, "")];
  for (const k of cands) {
    if (INTERLOCK_TYPES[k]) return { name: k, preset: INTERLOCK_TYPES[k] };
    if (ALIASES[k]) return { name: ALIASES[k], preset: INTERLOCK_TYPES[ALIASES[k]] };
  }
  throw new Error(`Unknown interlock type "${type}". Known: ${Object.keys(INTERLOCK_TYPES).join(", ")} \u2014 or use "custom" with an \`insert\` path.`);
}
var CONTACT = 0.02;
var NUDGE = 0.03;
var FINE = 5e-3;
var Body = class {
  constructor(id, mesh) {
    this.id = id;
    this.mesh = mesh;
    this.box = boxOf(mesh);
    this.geom = geometry(mesh.positions, mesh.indices);
    this.bvh = new MeshBVH2(this.geom);
    this.geom.boundsTree = this.bvh;
    this.coll = this.geom;
    this.collBvh = this.bvh;
    this.probe = interiorPoint(mesh);
  }
  id;
  mesh;
  geom;
  bvh;
  /** the same solid shrunk inward by CONTACT — used when this body is the one that moves */
  coll;
  collBvh;
  probe;
  box;
  /**
   * Is point p (in this body's frame) inside the solid? Ray parity, voted over three skew rays:
   * one ray grazing an edge or vertex counts that crossing twice and flips the answer.
   */
  contains(p) {
    let inside = 0;
    for (const d of RAYS) if (this.bvh.raycast(new Ray2(p.clone(), d), DoubleSide2).length % 2 === 1) inside++;
    return inside >= 2;
  }
};
var RAYS = [new Vector3(0.5773, 0.5774, 0.5773), new Vector3(-0.2673, 0.5345, 0.8018), new Vector3(0.8729, -0.2182, 0.4364)].map((v) => v.normalize());
function boxOf(mesh, m) {
  const b = bbox(mesh);
  const box2 = new Box3(new Vector3(...b.min), new Vector3(...b.max));
  return m ? box2.applyMatrix4(m) : box2;
}
function overlaps(fixed, mover, m, nudge = NUDGE) {
  const bm = boxOf(mover.mesh, m), bf = fixed.box;
  if (!bm.intersectsBox(bf)) return false;
  if (crosses(fixed, mover, m)) {
    for (const [, d] of AXES) {
      const nudged = new Matrix4().makeTranslation(d[0] * nudge, d[1] * nudge, d[2] * nudge).multiply(m);
      if (!crosses(fixed, mover, nudged)) return false;
    }
    return true;
  }
  if (bf.containsBox(bm) && fixed.contains(mover.probe.clone().applyMatrix4(m))) return true;
  if (bm.containsBox(bf) && mover.contains(fixed.probe.clone().applyMatrix4(m.clone().invert()))) return true;
  return false;
}
function crosses(fixed, mover, m) {
  const n1 = new Vector3(), n2 = new Vector3();
  return fixed.bvh.bvhcast(mover.collBvh, m, {
    intersectsTriangles(t1, t2) {
      if (!t1.intersectsTriangle(t2)) return false;
      t1.getNormal(n1);
      t2.getNormal(n2);
      if (Math.abs(n1.dot(n2)) > 0.9995 && Math.abs(n1.dot(t2.a) - n1.dot(t1.a)) < CONTACT) return false;
      return true;
    }
  });
}
function geometry(positions, indices) {
  const g = new BufferGeometry2();
  g.setAttribute("position", new BufferAttribute2(positions, 3));
  g.setIndex(new BufferAttribute2(new Uint32Array(indices), 1));
  return g;
}
function interiorPoint(m) {
  const p = m.positions, i = m.indices;
  let best = 0, bi = 0;
  for (let t = 0; t < i.length; t += 3) {
    const a2 = i[t] * 3, b2 = i[t + 1] * 3, c2 = i[t + 2] * 3;
    const ux2 = p[b2] - p[a2], uy2 = p[b2 + 1] - p[a2 + 1], uz2 = p[b2 + 2] - p[a2 + 2];
    const vx2 = p[c2] - p[a2], vy2 = p[c2 + 1] - p[a2 + 1], vz2 = p[c2 + 2] - p[a2 + 2];
    const area = Math.hypot(uy2 * vz2 - uz2 * vy2, uz2 * vx2 - ux2 * vz2, ux2 * vy2 - uy2 * vx2);
    if (area > best) {
      best = area;
      bi = t;
    }
  }
  const a = i[bi] * 3, b = i[bi + 1] * 3, c = i[bi + 2] * 3;
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
  const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
  const n = new Vector3(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx).normalize();
  return new Vector3((p[a] + p[b] + p[c]) / 3, (p[a + 1] + p[b + 1] + p[c + 1]) / 3, (p[a + 2] + p[b + 2] + p[c + 2]) / 3).addScaledVector(n, -0.05);
}
function interferenceDepth(fixed, mover) {
  const deep = (host, guest) => {
    let max = 0;
    const p = guest.mesh.positions, n = p.length / 3, stride = Math.max(1, Math.floor(n / 2e4));
    const v = new Vector3(), t = { point: new Vector3(), distance: 0 };
    for (let i = 0; i < n; i += stride) {
      v.set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
      if (!host.box.containsPoint(v)) continue;
      const h = host.bvh.closestPointToPoint(v, t, 0, 100);
      if (h && h.distance > max && host.contains(v)) max = h.distance;
    }
    return max;
  };
  return Math.max(deep(fixed, mover), deep(mover, fixed));
}
function sinksIn(fixed, mover) {
  const deep = (host, guest, toHost) => {
    const p = guest.mesh.positions, n = p.length / 3, stride = Math.max(1, Math.floor(n / 4e3));
    const v = new Vector3(), t = { point: new Vector3(), distance: 0 };
    for (let i = 0; i < n; i += stride) {
      v.set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]).applyMatrix4(toHost);
      if (!host.box.containsPoint(v)) continue;
      const h = host.bvh.closestPointToPoint(v, t, 0, 100);
      if (h && h.distance > CONTACT && host.contains(v)) return true;
    }
    return false;
  };
  const idm = new Matrix4();
  return deep(fixed, mover, idm) || deep(mover, fixed, idm);
}
function contactPoint(fixed, mover, m, before) {
  const n1 = new Vector3(), n2 = new Vector3(), seg = new Line3(), mid = new Vector3();
  const collect = (pose, keep, max) => {
    const out = [];
    fixed.bvh.bvhcast(mover.collBvh, pose, {
      intersectsTriangles(t1, t2, i1, i2) {
        if (!keep(i1, i2)) return false;
        t1.getNormal(n1);
        t2.getNormal(n2);
        if (Math.abs(n1.dot(n2)) > 0.9995 || !t1.intersectsTriangle(t2, seg)) return false;
        out.push({ key: `${i1}:${i2}`, p: seg.getCenter(mid).clone() });
        return out.length >= max;
      }
    });
    return out;
  };
  const old = before ? new Set(collect(before, () => true, 1e5).map((c) => c.key)) : /* @__PURE__ */ new Set();
  let pts = collect(m, (a, b) => !old.has(`${a}:${b}`), 300).map((c) => c.p);
  if (!pts.length) pts = collect(m, () => true, 300).map((c) => c.p);
  if (!pts.length) return null;
  const mean = pts.reduce((a, b) => a.clone().add(b), new Vector3()).divideScalar(pts.length);
  const best = pts.reduce((a, b) => b.distanceToSquared(mean) < a.distanceToSquared(mean) ? b : a);
  return [best.x, best.y, best.z];
}
function gap(fixed, mover, m, maxDist = 20) {
  const t1 = { point: new Vector3(), distance: Infinity }, t2 = { point: new Vector3(), distance: Infinity };
  const hit = fixed.bvh.closestPointToGeometry(mover.geom, m, t1, t2, 0, maxDist);
  if (!hit) return null;
  if (t1.distance > 1e-4) return { d: t1.distance, pFixed: [t1.point.x, t1.point.y, t1.point.z] };
  const p = mover.mesh.positions, n = p.length / 3, stride = Math.max(1, Math.floor(n / 3e3));
  const v = new Vector3(), t = { point: new Vector3(), distance: 0 };
  let sx = 0, sy = 0, sz = 0, c = 0;
  for (let i = 0; i < n; i += stride) {
    v.set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]).applyMatrix4(m);
    const h = fixed.bvh.closestPointToPoint(v, t, 0, 0.05);
    if (h) {
      sx += v.x;
      sy += v.y;
      sz += v.z;
      c++;
    }
  }
  return { d: 0, pFixed: c ? [sx / c, sy / c, sz / c] : [NaN, NaN, NaN] };
}
var v3 = (a) => new Vector3(a[0], a[1], a[2]);
var unit = (a) => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
function stepMatrix(s, f, center) {
  if ("move" in s) return new Matrix4().makeTranslation(s.move[0] * f, s.move[1] * f, s.move[2] * f);
  const c = s.about ?? center;
  const deg = "rotate" in s ? s.rotate : s.screw;
  const a = unit(s.axis);
  const r = new Matrix4().makeRotationAxis(v3(a), deg * f * Math.PI / 180);
  const m = new Matrix4().makeTranslation(c[0], c[1], c[2]).multiply(r).multiply(new Matrix4().makeTranslation(-c[0], -c[1], -c[2]));
  if ("screw" in s) {
    const adv = deg * f / 360 * s.pitch;
    return new Matrix4().makeTranslation(a[0] * adv, a[1] * adv, a[2] * adv).multiply(m);
  }
  return m;
}
function removalOf(insert) {
  return [...insert].reverse().map((s) => "move" in s ? { move: [-s.move[0], -s.move[1], -s.move[2]] } : "rotate" in s ? { ...s, rotate: -s.rotate } : { ...s, screw: -s.screw });
}
var stepSize = (s) => "move" in s ? Math.hypot(...s.move) : Math.abs("rotate" in s ? s.rotate : s.screw);
var stepUnit = (s) => "move" in s ? "mm" : "\xB0";
function sweep(fixed, mover, start, steps, center, o, skipStart = true) {
  let pose = start.clone();
  for (let si = 0; si < steps.length; si++) {
    const s = steps[si];
    const size = stepSize(s);
    const inc = "move" in s ? o.step : o.angleStep;
    const n = Math.max(1, Math.ceil(size / inc));
    let lastFree = 0;
    for (let k = 1; k <= n; k++) {
      const f = k / n;
      const m = stepMatrix(s, f, center).multiply(pose);
      const hit = fixed.find((b) => overlaps(b, mover, m));
      if (hit) {
        let lo = lastFree, hi = f;
        for (let it = 0; it < 8; it++) {
          const mid = (lo + hi) / 2;
          if (fixed.some((b) => overlaps(b, mover, stepMatrix(s, mid, center).multiply(pose)))) hi = mid;
          else lo = mid;
        }
        const a0 = Math.max(0, lo - 1.5 / n);
        const pAt = (f2) => stepMatrix(s, f2, center).multiply(pose);
        if (!overlaps(hit, mover, pAt(a0), FINE)) {
          let a = a0, b = hi;
          for (let it = 0; it < 10; it++) {
            const mid = (a + b) / 2;
            if (overlaps(hit, mover, pAt(mid), FINE)) b = mid;
            else a = mid;
          }
          lo = Math.min(lo, a);
        }
        const cp = contactPoint(hit, mover, pAt(hi), pAt(Math.max(0, lo - 0.5 / n)));
        const g = cp ? null : gap(hit, mover, pAt(hi), 5);
        const where = cp ?? (g && isFinite(g.pFixed[0]) ? g.pFixed : void 0);
        return { step: si, at: r2(lo * size), by: hit.id, where: where ? r3(where) : void 0 };
      }
      lastFree = f;
    }
    pose = stepMatrix(s, 1, center).multiply(pose);
  }
  return { step: -1, at: 0 };
}
var AXES = [["+X", [1, 0, 0]], ["-X", [-1, 0, 0]], ["+Y", [0, 1, 0]], ["-Y", [0, -1, 0]], ["+Z", [0, 0, 1]], ["-Z", [0, 0, -1]]];
function checkInterlock(parts, spec, opts = {}) {
  const o = { step: opts.step ?? 0.1, angleStep: opts.angleStep ?? 1, layerHeight: opts.layerHeight ?? 0.2 };
  const { name: type, preset } = interlockPreset(spec.type);
  const family = preset.family;
  const sliding = family !== "friction";
  const hold = spec.hold ?? preset.hold;
  const [cMin, cMax] = spec.clearance ?? preset.clearance;
  const movingPart = parts.find((p) => p.id === spec.moving);
  if (!movingPart) throw new Error(`Interlock "${spec.name ?? type}": moving part "${spec.moving}" not found`);
  const againstIds = spec.against ?? parts.filter((p) => p.id !== spec.moving).map((p) => p.id);
  const fixed = againstIds.map((id2) => {
    const p = parts.find((q) => q.id === id2);
    if (!p) throw new Error(`Interlock "${spec.name ?? type}": part "${id2}" not found`);
    return new Body(id2, p.mesh);
  });
  const mover = new Body(movingPart.id, movingPart.mesh);
  const mb = bbox(movingPart.mesh);
  const center = [(mb.min[0] + mb.max[0]) / 2, (mb.min[1] + mb.max[1]) / 2, (mb.min[2] + mb.max[2]) / 2];
  const reach = Math.max(...mb.size) + 5;
  const insert = spec.insert ?? presetPath(family, preset, spec, mb.size, center);
  const removal = insert ? removalOf(insert) : void 0;
  const id = new Matrix4();
  const findings = [];
  const statuses = [];
  const fixes = [];
  const add = (s, message, at) => {
    statuses.push(s);
    findings.push({ status: s, message, at });
  };
  const name = spec.name ?? `${type} (${spec.moving})`;
  const fit = fixed.map((b) => {
    let inter = overlaps(b, mover, id);
    let clamped = false;
    if (inter && !sinksIn(b, mover)) {
      inter = false;
      clamped = true;
    }
    const g = gap(b, mover, id, 10);
    const d = g ? g.d : 10;
    const status2 = inter ? "interfering" : clamped ? "clamped" : d < CONTACT ? "touching" : "apart";
    return { against: b.id, status: status2, gap: inter ? 0 : r2(d), at: g && isFinite(g.pFixed[0]) ? r3(g.pFixed) : void 0 };
  });
  for (const f of fit) {
    if (family === "friction") {
      const [iMin, iMax] = [r2(-cMax), r2(-cMin)];
      if (f.status !== "interfering") {
        add("fail", `Press fit with ${f.against} doesn't grip: ${f.gap} mm gap (needs ${iMin}\u2013${iMax} mm interference per side).`, f.at);
        fixes.push(`Make ${spec.moving} ${iMin}\u2013${iMax} mm bigger per side than the hole in ${f.against} (FDM holes print ~0.1 mm small, so test-print a gauge first).`);
        continue;
      }
      const depth = r2(interferenceDepth(fixed.find((b) => b.id === f.against), mover));
      f.interference = depth;
      if (depth > iMax) {
        add("fail", `Press fit with ${f.against} is too tight: ${depth} mm interference per side (aim ${iMin}\u2013${iMax}) \u2014 it won't go in, or it splits the part along its layers.`, f.at);
        fixes.push(`Reduce the interference between ${spec.moving} and ${f.against} to ${iMin}\u2013${iMax} mm per side.`);
      } else if (depth < iMin) add("warn", `Press fit with ${f.against} is barely tight: ${depth} mm interference per side (aim ${iMin}\u2013${iMax}); FDM tolerance may make it loose.`, f.at);
      else add("pass", `Press fit with ${f.against}: ${depth} mm interference per side (aim ${iMin}\u2013${iMax}). Check the wall around it with \`phyx3d stress --move\` at that interference.`, f.at);
      continue;
    }
    if (f.status === "interfering") {
      add("fail", `${spec.moving} overlaps ${f.against} in the assembled position \u2014 they can't both exist there.`, f.at);
      fixes.push(`Leave ${cMin}\u2013${cMax} mm clearance between ${spec.moving} and ${f.against}.`);
    } else if (f.status === "clamped") {
      add("fail", `${spec.moving} is clamped by ${f.against}: surfaces touch on opposite sides with zero clearance near (${f.at?.join(", ")}) \u2014 it will bind (or fuse). Leave ${cMin}\u2013${cMax} mm on at least one side.`, f.at);
      fixes.push(`Open up the zero-gap faces between ${spec.moving} and ${f.against} to ${cMin}\u2013${cMax} mm.`);
    } else if (f.status === "touching") {
      add("info", `${spec.moving} rests on ${f.against} (surfaces touch, no gap) near (${f.at?.join(", ")}) \u2014 fine for a bearing face on separately printed parts; print them apart or they fuse.`, f.at);
    } else if (f.gap > cMax && f.gap < 5 && sliding) add("info", `Smallest gap to ${f.against} is ${f.gap} mm (designed ${cMin}\u2013${cMax}); check the joint isn't loose.`, f.at);
    else add("pass", `Fit with ${f.against}: ${f.gap} mm gap.`, f.at);
  }
  let insertion;
  if (removal && sliding) {
    const sw = sweep(fixed, mover, id, removal, center, o);
    if (sw.step < 0) {
      insertion = { clear: true };
      if (hold === "none") add("pass", `Goes together along its path with no contact (${describePath(insert)}).`);
      else add("warn", `Nothing stops ${spec.moving} coming back out along its path \u2014 the ${hold} doesn't engage.`);
    } else {
      const fromHome = r2(sw.at);
      insertion = { clear: false, firstContact: { step: sw.step, at: fromHome, unit: stepUnit(removal[sw.step]), by: sw.by, where: sw.where } };
      if (hold === "none") {
        add("fail", `Jams: contact with ${sw.by} ${sw.at === 0 && sw.step === 0 ? "right at the assembled position" : `${fromHome} ${stepUnit(removal[sw.step])} before home`}${insert.length > 1 ? ` on step ${insert.length - sw.step} of ${insert.length}` : ""} (near ${sw.where?.join(", ")}).`, sw.where);
        fixes.push("Clear the path: every point along the slide/twist needs the same clearance as the final position (check chamfers and lead-ins).");
      } else {
        add("pass", `Held by the ${hold}: removing it touches ${sw.by} after ${fromHome} ${stepUnit(removal[sw.step])} (near ${sw.where?.join(", ")}).`, sw.where);
      }
    }
  }
  const escapes = [];
  if (sliding) for (const [label, dir] of AXES) {
    const sw = sweep(fixed, mover, id, [{ move: [dir[0] * reach, dir[1] * reach, dir[2] * reach] }], center, o);
    escapes.push({ direction: label, blockedAfter: sw.step < 0 ? null : sw.at, by: sw.by });
  }
  if (sliding && removal && removal[0] && !("move" in removal[0])) {
    const s0 = removal[0];
    for (const sign of [1, -1]) {
      const sw = sweep(fixed, mover, id, [{ rotate: 360 * sign, axis: s0.axis, about: s0.about }], center, o);
      escapes.push({ direction: `${sign > 0 ? "+" : "-"}twist`, blockedAfter: sw.step < 0 ? null : sw.at, by: sw.by });
    }
  }
  const expectedOut = removal ? firstDirection(removal[0]) : null;
  const free = escapes.filter((e) => e.blockedAfter === null);
  const unexpected = free.filter((e) => e.direction !== expectedOut);
  const playText = escapes.filter((e) => e.blockedAfter !== null).map((e) => `${e.direction} ${e.blockedAfter}${e.direction.includes("twist") ? "\xB0" : " mm"}`).join(", ");
  if (escapes.length && free.length === escapes.length) {
    add("fail", `${spec.moving} isn't held in any direction \u2014 it can simply fall/lift out.`);
  } else if (unexpected.length) {
    add(hold === "none" && !removal ? "info" : "warn", `${spec.moving} can come off towards ${unexpected.map((e) => e.direction).join(", ")} with nothing stopping it${removal ? " (not its assembly direction)" : ""}.`);
    if (removal) fixes.push(`Add an end stop, lip or cap so ${spec.moving} can't leave towards ${unexpected.map((e) => e.direction).join(", ")} \u2014 or ignore this if something else in the assembly blocks it.`);
  }
  if (playText) findings.push({ status: "info", message: `Free play before contact: ${playText}.` });
  let engagement;
  if (removal && hold !== "none" && insertion && !insertion.clear) {
    const s = removal[insertion.firstContact.step];
    const { fixedCatch, moverCatch } = catchBodies(fixed, mover, s, insertion.firstContact.at, center);
    const lifts = liftDirections(s);
    let best;
    for (const [lname, u] of lifts) {
      const needed = moverCatch ? liftOverCatch(fixedCatch, moverCatch, s, u, center) : null;
      if (needed === null) continue;
      const play = playAlong(fixed, mover, u, o);
      const net = r2(needed - play);
      if (!best || net < best.net) best = { direction: firstDirection(s) ?? "out", lift: lname, needed: r2(needed), freePlay: r2(play), net, target: hold === "lock" ? 0.6 : 0.2 };
    }
    if (best) {
      engagement = best;
      const ok = best.net >= best.target;
      const layers = best.needed / o.layerHeight;
      add(ok ? "pass" : "fail", `${hold === "lock" ? "Lock" : "Detent"} engagement ${best.net} mm after ${best.freePlay} mm free play (the catch is ${best.needed} mm tall along ${best.lift}; needs \u2265 ${best.target} mm left after play)${Math.abs(layers - Math.round(layers)) > 0.15 ? ` \u2014 ${best.needed} mm is not a whole number of ${o.layerHeight} mm layers if it is built along Z, so it may print as ${r2(Math.floor(layers) * o.layerHeight)} or ${r2(Math.ceil(layers) * o.layerHeight)} mm` : ""}.`);
      if (!ok) fixes.push(`Make the catch taller: free play (${best.freePlay} mm) + ${best.target} mm, rounded up to whole ${o.layerHeight} mm layers = ${r2(Math.ceil((best.freePlay + best.target) / o.layerHeight) * o.layerHeight)} mm.`);
    }
  }
  const wrongWays = [];
  if (insert && sliding && spec.wrongWays !== false) {
    for (const [label, axis] of [["flipped about X", [1, 0, 0]], ["flipped about Y", [0, 1, 0]], ["turned about Z", [0, 0, 1]]]) {
      const flip = new Matrix4().makeTranslation(...center).multiply(new Matrix4().makeRotationAxis(v3(axis), Math.PI)).multiply(new Matrix4().makeTranslation(-center[0], -center[1], -center[2]));
      if (sameShape(mover, flip)) {
        wrongWays.push({ variant: label, result: "same-as-correct" });
        continue;
      }
      const jamsHome = fixed.some((b) => overlaps(b, mover, flip));
      const sw = jamsHome ? { step: 0, at: 0 } : sweep(fixed, mover, flip, removalOf(insert), center, o);
      if (jamsHome || sw.step >= 0) wrongWays.push({ variant: label, result: "jams", at: jamsHome ? "in place" : `${sw.at} ${stepUnit(removalOf(insert)[sw.step])} from home` });
      else wrongWays.push({ variant: label, result: "assembles" });
    }
    const bad = wrongWays.filter((w) => w.result === "assembles");
    if (bad.length) {
      add("warn", `Can be assembled the wrong way: ${bad.map((w) => w.variant).join(", ")}.`);
      fixes.push("Make it one way only: an off-centre key, a pin, or an asymmetric profile that jams when flipped.");
    } else if (wrongWays.some((w) => w.result === "jams")) add("pass", `One way only: ${wrongWays.filter((w) => w.result === "jams").map((w) => w.variant).join(", ")} jam${wrongWays.some((w) => w.result === "same-as-correct") ? " (symmetric flips are the same part and don't matter)" : ""}.`);
  }
  const status = worst(statuses.length ? statuses : ["info"]);
  const data = { interlock: name, type, family, moving: spec.moving, fit, insertion, escapes, engagement, wrongWays };
  const picture = renderInterlock(parts.filter((p) => p.id === spec.moving || againstIds.includes(p.id)), spec, name, insertion?.firstContact?.where, insert, center);
  const summary = status === "pass" && family === "friction" ? `Grips: ${fit.map((f) => f.interference).filter((x) => x !== void 0).join(" / ")} mm interference per side.` : status === "pass" ? `Fits, goes together${hold !== "none" ? `, holds (${engagement?.net ?? "?"} mm engagement)` : ""}${wrongWays.some((w) => w.result === "jams") ? ", one way only" : ""}.` : findings.filter((f) => f.status === status).map((f) => f.message).slice(0, 2).join(" ");
  return { id: "interlock", title: `Interlock: ${name}`, status, summary, accuracy: "exact", findings, fixes, data, picture };
}
function presetPath(family, preset, s, size, center) {
  const ax = s.axis ? unit(s.axis) : void 0;
  const alongLen = (a) => Math.abs(a[0]) * size[0] + Math.abs(a[1]) * size[1] + Math.abs(a[2]) * size[2];
  if (s.drop && s.slide) return [{ move: s.drop }, { move: s.slide }];
  if (!ax) return void 0;
  switch (family) {
    case "slide":
    case "snap":
    case "friction": {
      const L = s.travel ?? alongLen(ax) + 2;
      return [{ move: [ax[0] * L, ax[1] * L, ax[2] * L] }];
    }
    case "twist": {
      const angle = s.angle ?? preset.angle;
      if (angle === void 0) throw new Error("twist interlocks need `angle` (twist in degrees, right-hand rule about `axis`)");
      const d = s.depth ?? 5;
      return [{ move: [ax[0] * d, ax[1] * d, ax[2] * d] }, { rotate: angle, axis: ax, about: s.center ?? center }];
    }
    case "screw": {
      if (!s.pitch) throw new Error("thread interlocks need `pitch` (mm per turn) and `turns`");
      return [{ screw: 360 * (s.turns ?? 3), pitch: s.pitch, axis: ax, about: s.center ?? center }];
    }
    default:
      return void 0;
  }
}
function describePath(steps) {
  return steps.map((s) => "move" in s ? `move ${s.move.map((v) => r2(v)).join(", ")} mm` : "rotate" in s ? `twist ${s.rotate}\xB0` : `screw ${s.screw / 360} turns at ${s.pitch} mm pitch`).join(", then ");
}
function firstDirection(s) {
  if (!s) return null;
  if ("rotate" in s) return s.rotate > 0 ? "+twist" : "-twist";
  if ("screw" in s) return s.screw > 0 ? "+screw" : "-screw";
  const u = unit(s.move);
  const i = [0, 1, 2].reduce((a, b) => Math.abs(u[b]) > Math.abs(u[a]) ? b : a, 0);
  return `${u[i] > 0 ? "+" : "-"}${"XYZ"[i]}`;
}
function liftDirections(s) {
  if (!("move" in s)) {
    const a = unit(s.axis);
    return [["along +axis", a], ["along -axis", [-a[0], -a[1], -a[2]]]];
  }
  const u = unit(s.move);
  return AXES.filter(([, d]) => Math.abs(d[0] * u[0] + d[1] * u[1] + d[2] * u[2]) < 0.3);
}
function catchBodies(fixed, mover, s, at, center) {
  const size = stepSize(s);
  const f = Math.min(1, (at + ("move" in s ? 0.3 : 3)) / size);
  const m = stepMatrix(s, f, center);
  const out = [];
  const n1 = new Vector3(), c1 = new Vector3();
  const travel = (p) => {
    if ("move" in s) return v3(unit(s.move));
    const a = v3(unit(s.axis)), o0 = v3(s.about ?? center);
    const deg = "rotate" in s ? s.rotate : s.screw;
    return a.clone().cross(p.clone().sub(o0)).multiplyScalar(Math.sign(deg)).normalize();
  };
  const n2 = new Vector3(), c2 = new Vector3();
  const moverHit = /* @__PURE__ */ new Set();
  const crossing = (b, mm2, collectMover) => {
    const set = /* @__PURE__ */ new Set();
    b.bvh.bvhcast(mover.bvh, mm2, {
      intersectsTriangles(t1, t2, i1, i2) {
        if (!t1.intersectsTriangle(t2)) return false;
        t1.getNormal(n1);
        t1.getMidpoint(c1);
        if (n1.dot(travel(c1)) < -0.2) set.add(i1);
        t2.getNormal(n2);
        t2.getMidpoint(c2);
        if (collectMover && n2.dot(travel(c2)) > 0.2) moverHit.add(i2);
        return false;
      }
    });
    return set;
  };
  for (const b of fixed) {
    const atRest = crossing(b, new Matrix4(), false);
    const hit = new Set([...crossing(b, m, true)].filter((t) => !atRest.has(t)));
    if (!hit.size) continue;
    const pos = b.geom.getAttribute("position").array, idx = b.geom.index.array;
    const tri2 = [];
    for (const t of hit) for (let k = 0; k < 3; k++) {
      const v = idx[t * 3 + k] * 3;
      tri2.push(pos[v], pos[v + 1], pos[v + 2]);
    }
    if (tri2.length) out.push(patch(`${b.id} (catch)`, tri2));
  }
  const mpos = mover.geom.getAttribute("position").array, midx = mover.geom.index.array;
  const mtri = [];
  for (const t of moverHit) for (let k = 0; k < 3; k++) {
    const v = midx[t * 3 + k] * 3;
    mtri.push(mpos[v], mpos[v + 1], mpos[v + 2]);
  }
  return { fixedCatch: out, moverCatch: mtri.length ? patch(`${mover.id} (catch)`, mtri) : null };
}
var patch = (id, tri2) => new Body(id, { positions: new Float32Array(tri2), indices: Uint32Array.from({ length: tri2.length / 3 }, (_, i) => i) });
function liftOverCatch(fixedCatch, moverCatch, s, u, center) {
  const pts = (b) => {
    const p = b.mesh.positions, out = [];
    for (let i = 0; i < p.length; i += 3) out.push(new Vector3(p[i], p[i + 1], p[i + 2]));
    return out;
  };
  const mv = pts(moverCatch);
  const mid = mv.reduce((a, b) => a.add(b), new Vector3()).multiplyScalar(1 / mv.length);
  const t = "move" in s ? v3(unit(s.move)) : v3(unit(s.axis)).cross(mid.clone().sub(v3(s.about ?? center))).multiplyScalar(Math.sign("rotate" in s ? s.rotate : s.screw)).normalize();
  const U = v3(u), W = t.clone().cross(U).normalize();
  const range = (ps, d) => {
    let lo = Infinity, hi = -Infinity;
    for (const q of ps) {
      const v = q.dot(d);
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    return [lo, hi];
  };
  const [mwLo, mwHi] = range(mv, W), [muLo] = range(mv, U);
  let needed = null;
  for (const f of fixedCatch) {
    const fp = pts(f);
    const [fwLo, fwHi] = range(fp, W), [, fuHi] = range(fp, U);
    if (Math.min(mwHi, fwHi) - Math.max(mwLo, fwLo) < 0.05) continue;
    const h = fuHi - muLo;
    if (h > 0) needed = Math.max(needed ?? 0, h);
  }
  return needed;
}
function playAlong(fixed, mover, u, o) {
  const sw = sweep(fixed, mover, new Matrix4(), [{ move: [u[0] * 3, u[1] * 3, u[2] * 3] }], [0, 0, 0], { ...o, step: Math.min(o.step, 0.05) });
  return sw.step < 0 ? 3 : sw.at;
}
function sameShape(b, m) {
  const p = b.mesh.positions, n = p.length / 3;
  const stride = Math.max(1, Math.floor(n / 400));
  const v = new Vector3(), target = {};
  for (let i = 0; i < n; i += stride) {
    v.set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]).applyMatrix4(m);
    const h = b.bvh.closestPointToPoint(v, target, 0, 1);
    if (!h || h.distance > 0.05) return false;
  }
  return true;
}
function renderInterlock(parts, spec, name, contact, insert, center) {
  const meshes = parts.map((p) => p.mesh);
  const colors = [];
  parts.forEach((p) => {
    const c = p.id === spec.moving ? [124, 140, 255] : [205, 208, 216];
    for (let t = 0; t < triCount(p.mesh); t++) colors.push(...c);
  });
  const markers = contact ? [{ at: contact, color: [255, 92, 92], label: "CONTACT", size: 6 }] : [];
  const lines = [];
  if (insert) {
    let pts = [center];
    let p = new Vector3(...center);
    for (const s of removalOf(insert)) {
      const n = "move" in s ? 1 : 24;
      for (let k = 1; k <= n; k++) {
        const q = p.clone().applyMatrix4(stepMatrix(s, k / n, center));
        pts.push([q.x, q.y, q.z]);
      }
      p = new Vector3(...pts[pts.length - 1]);
    }
    pts = pts.reverse();
    lines.push({ points: pts, color: [245, 176, 65], width: 3 });
  }
  return renderPNG(mergeMeshes(meshes), {
    faceColors: new Uint8Array(colors),
    markers,
    lines,
    views: ["iso", "front", "top", "right"],
    bed: false,
    title: `INTERLOCK: ${name.toUpperCase()} - ${spec.moving.toUpperCase()} IN BLUE`,
    legend: [{ color: [124, 140, 255], label: `${spec.moving} (moving)` }, { color: [245, 176, 65], label: "insertion path" }, { color: [255, 92, 92], label: "first contact" }]
  }).png;
}
function checkInterlockFile(spec, resolve) {
  if (!spec.parts?.length) throw new Error('Interlock spec needs "parts"');
  if (!spec.interlocks?.length) throw new Error('Interlock spec needs "interlocks"');
  const ids = /* @__PURE__ */ new Set();
  for (const p of spec.parts) {
    if (ids.has(p.id)) throw new Error(`Part id "${p.id}" is used twice`);
    ids.add(p.id);
  }
  const parts = spec.parts.map((p) => ({ id: p.id, mesh: partMesh(p, resolve) }));
  const opts = { layerHeight: spec.layerHeight, step: spec.step, angleStep: spec.angleStep };
  const checks = spec.interlocks.map((j) => checkInterlock(parts, j, opts));
  const status = worst(checks.map((c) => c.status));
  const bad = checks.filter((c) => c.status === "fail").length, warn = checks.filter((c) => c.status === "warn").length;
  const summary = `${checks.length} interlock${checks.length > 1 ? "s" : ""}: ${checks.length - bad - warn} ok` + (warn ? `, ${warn} to look at` : "") + (bad ? `, ${bad} failing` : "") + ".";
  return { name: spec.name ?? "interlocks", status, summary, checks, parts };
}

export {
  triCount,
  weld,
  mergeMeshes,
  bbox,
  tri,
  faceNormalRaw,
  faceNormals,
  massProps,
  meshHealth,
  transformMesh,
  translate,
  rotateDeg,
  flipWinding,
  placeOnBed,
  box,
  cylinder,
  extrude,
  extrudeXZ,
  uvSphere,
  poseMesh,
  parseGcode,
  parseDuration,
  loadFile,
  parseSTL,
  writeBinarySTL,
  MATERIALS,
  getMaterial,
  PRINTERS,
  getPrinter,
  DEFAULT_SETTINGS,
  vIndex,
  voxelCenter,
  autoVoxelSize,
  voxelize,
  countSolid,
  layerStats,
  findIslands,
  greedyBoxes,
  Part,
  worst,
  r1,
  r2,
  r3,
  checkMeshHealth,
  checkBedFit,
  checkOverhangs,
  checkIslands,
  checkThinWalls,
  estimatePrint,
  formatDuration,
  checkStability,
  checkWarp,
  solveFea,
  strengthKnockdown,
  elementCenter,
  scaleFea,
  checkStrength,
  initPhysics,
  buildBody,
  rotate,
  conj,
  quatFromEulerDeg,
  dropTest,
  tiltTest,
  pushTest,
  stackTest,
  scanUnsupported,
  checkGcode,
  encodePNG,
  BASE_COLOR,
  textWidth,
  renderPNG,
  renderScenes,
  lerpColor,
  safetyColor,
  ALL_CHECKS,
  analyze,
  buildReport,
  renderReport,
  suggestOrientations,
  eulerToFaceDown,
  compileExpr,
  compileSignal,
  MOTOR_PRESETS,
  partMesh,
  simulateMechanism,
  renderMechanism,
  INTERLOCK_TYPES,
  interlockPreset,
  checkInterlock,
  checkInterlockFile
};
//# sourceMappingURL=chunk-42VJYTH3.js.map