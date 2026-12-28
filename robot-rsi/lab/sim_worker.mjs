// Persistent scorer worker: one JSON spec per stdin line, one JSON result per stdout line. Always the speed-limited motor.
process.env.TS_CURVE = "1"; delete process.env.DT_DIV;
const { simulateMechanism } = await import("./sim/index.js"); import readline from "readline";
for await (const line of readline.createInterface({ input: process.stdin })) {
  let o; try { const d = (await simulateMechanism(JSON.parse(line), () => { throw new Error("no files"); }, {})).check.data;
    o = { dx: d.displacement[0], dy: d.displacement[1], fell: d.fell, tilt: d.maxTilt, torque: Math.max(...d.motors.map(m => m.peakDemand / m.rated)) }; if (![o.dx, o.dy].every(Number.isFinite)) throw new Error("not finite");
  } catch (e) { o = { error: String(e.message).slice(0, 200) }; }
  console.log(JSON.stringify(o));
}
