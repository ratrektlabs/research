// stdin: [{key, spec, env}] -> records motion with the untouched simulator (or the strict copy when env.TS_CURVE is set).
// Poses are packed as base64 Int16: per frame, per body: x y z (0.1 mm), qx qy qz qw (1/32000).
import fs from "fs";
const jobs = JSON.parse(fs.readFileSync(0, "utf8")), strict = !!process.env.TS_CURVE;
const { simulateMechanism } = await import(strict ? "../checks/sim_strict/index.js" : "../node_modules/phyx3d/dist/index.js");
for (const j of jobs) {
  const r = await simulateMechanism(j.spec, () => { throw new Error("no files"); }, { record: true });
  const f = r.frames, n = f.times.length, idx = []; for (let i = 0; i < n; i += 2) idx.push(i);
  const a = new Int16Array(idx.length * f.bodies.length * 7); let k = 0;
  for (const i of idx) for (const b of f.bodies) for (let c = 0; c < 7; c++) a[k++] = Math.round(b.poses[i * 7 + c] * (c < 3 ? 10 : 32000));
  const d = r.check.data;
  console.log(JSON.stringify({ key: j.key, dt: f.times[idx[1]] - f.times[idx[0]], frames: idx.length, bodies: f.bodies.map(b => b.id),
    dx: d.displacement[0], dy: d.displacement[1], fell: d.fell, poses: Buffer.from(a.buffer).toString("base64"),
    sizes: j.spec.parts.map(p => p.shape.box), at: j.spec.parts.map(p => [p.position[0], p.position[1], p.position[2] + r.lift]) }));
}
