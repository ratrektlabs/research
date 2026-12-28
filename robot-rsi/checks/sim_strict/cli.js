#!/usr/bin/env node
import {
  PHYX_HOME,
  compactCheck,
  compactReport,
  findBambuStudio,
  interlockPayload,
  loadPath,
  parseVec,
  requireMesh,
  runInterlockFile,
  runMechanismFile,
  saveInterlockRun,
  saveMechanismRun,
  saveRun,
  sliceWithBambu
} from "./chunk-32CWDZCJ.js";
import {
  MATERIALS,
  PRINTERS,
  Part,
  analyze,
  buildReport,
  checkGcode,
  checkStrength,
  dropTest,
  pushTest,
  renderReport,
  stackTest,
  suggestOrientations,
  tiltTest
} from "./chunk-42VJYTH3.js";

// src/node/cli.ts
import { Command } from "commander";
import { writeFileSync, readFileSync as readFileSync2, existsSync as existsSync2, mkdirSync as mkdirSync2, cpSync } from "fs";
import { homedir } from "os";
import { join as join2, dirname as dirname2, basename, resolve as resolvePath } from "path";
import { fileURLToPath as fileURLToPath2 } from "url";

// src/node/server.ts
import { createServer } from "http";
import { existsSync, readFileSync, readdirSync, statSync, mkdirSync, watch } from "fs";
import { join, extname, normalize, dirname } from "path";
import { fileURLToPath } from "url";
var TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".png": "image/png",
  ".stl": "model/stl",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".ico": "image/x-icon"
};
function webRoot() {
  const here = dirname(fileURLToPath(import.meta.url));
  for (const c of [join(here, "web"), join(here, "../web"), join(here, "../../dist/web")]) if (existsSync(join(c, "index.html"))) return c;
  return null;
}
async function startServer(port) {
  const root = webRoot();
  const runsDir = join(PHYX_HOME, "runs");
  mkdirSync(runsDir, { recursive: true });
  const clients = /* @__PURE__ */ new Set();
  try {
    watch(runsDir, (_e, name) => {
      if (!name) return;
      setTimeout(() => {
        for (const c of clients) c.write(`data: ${JSON.stringify({ run: name })}

`);
      }, 300);
    });
  } catch {
  }
  const server = createServer((req, res) => {
    const url = new URL(req.url ?? "/", "http://x");
    const send = (code, body, type = "application/json") => {
      res.writeHead(code, { "content-type": type, "cache-control": "no-store", "access-control-allow-origin": "*" });
      res.end(body);
    };
    try {
      if (url.pathname === "/api/runs") {
        const runs = readdirSync(runsDir).filter((d) => existsSync(join(runsDir, d, "run.json"))).sort().reverse().slice(0, 100).map((d) => JSON.parse(readFileSync(join(runsDir, d, "run.json"), "utf8")));
        return send(200, JSON.stringify(runs));
      }
      if (url.pathname === "/api/events") {
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-store", connection: "keep-alive" });
        res.write(": hello\n\n");
        clients.add(res);
        req.on("close", () => clients.delete(res));
        return;
      }
      const m = /^\/api\/runs\/([^/]+)\/([^/]+)$/.exec(url.pathname);
      if (m) {
        const file = join(runsDir, m[1], m[2]);
        if (!normalize(file).startsWith(runsDir) || !existsSync(file)) return send(404, "{}");
        return send(200, readFileSync(file), TYPES[extname(file)] ?? "application/octet-stream");
      }
      if (!root) return send(500, "Web app not built. Run: pnpm build", "text/plain");
      let p = normalize(join(root, decodeURIComponent(url.pathname)));
      if (!p.startsWith(root)) return send(403, "no", "text/plain");
      if (!existsSync(p) || statSync(p).isDirectory()) p = join(root, "index.html");
      return send(200, readFileSync(p), TYPES[extname(p)] ?? "application/octet-stream");
    } catch (e) {
      return send(500, JSON.stringify({ error: e.message }));
    }
  });
  await new Promise((r) => server.listen(port, "127.0.0.1", r));
  console.log(`phyx3d web app: http://localhost:${port}  (agent runs from ${runsDir})`);
}

// src/node/cli.ts
var HERE = dirname2(fileURLToPath2(import.meta.url));
var PKG_ROOT = existsSync2(join2(HERE, "..", "package.json")) ? join2(HERE, "..") : join2(HERE, "..", "..");
var PKG_VERSION = (() => {
  try {
    return JSON.parse(readFileSync2(join2(PKG_ROOT, "package.json"), "utf8")).version;
  } catch {
    return "0.0.0";
  }
})();
var ICON = { pass: "\u2705", warn: "\u26A0\uFE0F ", fail: "\u274C", info: "\u2139\uFE0F " };
function printCheck(c) {
  console.log(`${ICON[c.status]} ${c.title}: ${c.summary}  [${c.accuracy}]`);
  for (const f of c.findings.slice(0, 6)) if (f.message !== c.summary) console.log(`     \xB7 ${f.message}`);
}
function printReport(r) {
  console.log(`
${r.verdict === "ready" ? "\u2705" : r.verdict === "needs-changes" ? "\u274C" : "\u26A0\uFE0F "} ${r.headline}  (score ${r.score}/100)`);
  console.log(`   ${r.part.material} on ${r.part.printer}, ${r.part.size.join(" \xD7 ")} mm${r.part.rotation ? `, rotated ${r.part.rotation.join(",")}\xB0` : ""}
`);
  for (const c of r.checks) printCheck(c);
  if (r.todo.length) {
    console.log("\nHow to fix:");
    r.todo.slice(0, 8).forEach((t, i) => console.log(`  ${i + 1}. ${t}`));
  }
  console.log();
}
function parseRegion(s) {
  const [kind, a, b] = s.split(":");
  if (["bottom", "top", "-x", "+x", "-y", "+y"].includes(kind)) return { face: kind, depth: a ? +a : void 0 };
  if (kind === "box") return { box: { min: parseVec(a), max: parseVec(b) } };
  if (kind === "sphere") return { sphere: { center: parseVec(a), radius: +b } };
  if (kind === "rel") return { rel: { min: parseVec(a), max: parseVec(b) } };
  throw new Error(`Bad region "${s}". Use bottom|top|-x|+x|-y|+y, box:x0,y0,z0:x1,y1,z1, sphere:x,y,z:r or rel:fx0,fy0,fz0:fx1,fy1,fz1 (fractions of the part size)`);
}
var common = (c) => c.option("-m, --material <id>", `filament: ${Object.keys(MATERIALS).join(", ")}`, "PLA").option("-p, --printer <id>", `printer: ${Object.keys(PRINTERS).join(", ")}`, "P1S").option("-r, --rotate <x,y,z>", "rotate before analysis (degrees)").option("--infill <percent>", "sparse infill %", "15").option("--walls <n>", "wall loops", "2").option("--json", "print JSON instead of text").option("--no-save", "don't record this run in ~/.phyx3d/runs");
var partOpts = (o) => ({
  material: o.material,
  printer: o.printer,
  rotate: parseVec(o.rotate),
  settings: { infill: +o.infill / 100, walls: +o.walls }
});
var program = new Command();
program.name("phyx3d").description("Test 3D prints before printing: printability, stability, physics, strength and mechanisms.").version(PKG_VERSION);
common(program.command("check <file>").description("run all printability & stability checks (STL, 3MF, .gcode.3mf)")).option("--png <file>", "also save an annotated picture").option("--fixed <region...>", "strength check: where the part is held (e.g. bottom, -x, box:0,0,0:10,10,5)").option("--force <spec...>", "strength check: region=fx,fy,fz in newtons (e.g. +x=0,0,-20)").action(async (file, o) => {
  const f = loadPath(file);
  const mesh = requireMesh(f);
  let load;
  if (o.fixed || o.force) {
    load = {
      fixed: (o.fixed ?? ["bottom"]).map(parseRegion),
      loads: (o.force ?? []).map((s) => {
        const [r, v] = s.split("=");
        return { region: parseRegion(r), force: parseVec(v) };
      })
    };
  }
  const { report, part, fea } = analyze(mesh, { ...partOpts(o), load });
  if (f.gcode) report.checks.push(checkGcode(f.gcode, f.meta.sliceInfo?.plates?.[0]));
  const img = renderReport(part, report, "overview");
  if (o.png) writeFileSync(o.png, img.png);
  const images = { overview: img.png };
  if (fea) images.stress = renderReport(part, report, "stress", fea).png;
  if (o.save) saveRun("check", f.name, part.mesh, report, images);
  if (o.json) console.log(JSON.stringify(compactReport(report), null, 1));
  else printReport(report);
  process.exitCode = report.verdict === "needs-changes" ? 2 : 0;
});
common(program.command("stress <file>").description("strength test: hold the part somewhere, push somewhere else")).requiredOption("--fixed <region...>", "held region(s): bottom|top|-x|+x|-y|+y|box:..|sphere:..|rel:0,0,0:0.1,1,1").option("--force <spec...>", "region=fx,fy,fz newtons, e.g. top=0,0,-50").option("--accel <x,y,z>", "body acceleration in g, e.g. 0,0,-1 for own weight").option("--move <spec...>", "region=dx,dy,dz mm: push a region a set distance (snap/detent/clip travel); reports the force it takes").option("--safety <n>", "required safety factor", "2").option("--elements <n>", "FE resolution (solid voxels)", "25000").option("--element-size <mm>", "fix the element size instead (compare builds of a design at the same resolution)").option("--png <file>", "save the stress picture").action(async (file, o) => {
  const f = loadPath(file);
  const part = new Part(requireMesh(f), partOpts(o));
  const lc = {
    fixed: o.fixed.map(parseRegion),
    loads: (o.force ?? []).map((s2) => {
      const [r, v] = s2.split("=");
      return { region: parseRegion(r), force: parseVec(v) };
    }),
    acceleration: parseVec(o.accel),
    displacements: (o.move ?? []).map((s2) => {
      const [r, v] = s2.split("=");
      return { region: parseRegion(r), move: parseVec(v) };
    })
  };
  if (!lc.loads.length && !lc.displacements.length && !lc.acceleration) throw new Error("Give at least one --force, --move or --accel.");
  const t0 = Date.now();
  const s = checkStrength(part, lc, { requiredSafety: +o.safety, elements: +o.elements, elementSize: o.elementSize ? +o.elementSize : void 0 });
  const { fea, ...check } = s;
  const report = buildReport(part, [check]);
  const img = renderReport(part, report, "stress", fea);
  if (o.png) writeFileSync(o.png, img.png);
  if (o.save) saveRun("stress", f.name, part.mesh, compactCheck(check), { stress: img.png });
  if (o.json) console.log(JSON.stringify(compactCheck(check), null, 1));
  else {
    printCheck(check);
    for (const x of check.fixes) console.log(`  \u2192 ${x}`);
    console.log(`  (${check.data.elements} elements, ${Date.now() - t0} ms)`);
  }
});
for (const [name, desc] of [["drop", "drop test from a height (random orientations)"], ["tilt", "tilt the table until it tips or slides"], ["push", "push the top sideways until it tips"], ["stack", "stack copies and see if the tower holds"]]) {
  const cmd = common(program.command(`${name} <file>`).description(desc));
  if (name === "drop") cmd.option("--height <mm>", "drop height", "1000").option("--floor <type>", "concrete|tile|wood|carpet", "tile").option("--trials <n>", "random orientations", "8");
  if (name === "stack") cmd.option("--count <n>", "copies", "3");
  if (name !== "drop") cmd.option("--orientation <x,y,z>", "how the part sits on the table (degrees)");
  cmd.action(async (file, o) => {
    const f = loadPath(file);
    const part = new Part(requireMesh(f), partOpts(o));
    const r = name === "drop" ? await dropTest(part, { height: +o.height, floor: o.floor, trials: +o.trials }) : name === "tilt" ? await tiltTest(part, { orientation: parseVec(o.orientation) }) : name === "push" ? await pushTest(part, { orientation: parseVec(o.orientation) }) : await stackTest(part, { count: +o.count, orientation: parseVec(o.orientation) });
    if (o.save) saveRun(name, f.name, part.mesh, compactCheck(r));
    if (o.json) console.log(JSON.stringify(compactCheck(r), null, 1));
    else {
      printCheck(r);
      for (const x of r.fixes) console.log(`  \u2192 ${x}`);
    }
  });
}
common(program.command("orient <file>").description("compare print orientations and rank them")).action(async (file, o) => {
  const f = loadPath(file);
  const res = suggestOrientations(requireMesh(f), partOpts(o));
  if (o.json) return console.log(JSON.stringify(res, null, 1));
  console.log("\nBest print orientations (use --rotate x,y,z with other commands):\n");
  for (const c of res.slice(0, 6)) {
    console.log(`${ICON[c.status]} ${String(c.score).padStart(3)}  rotate ${c.rotation.join(",").padEnd(16)} ${c.label.padEnd(30)} supports ${c.supportArea} mm\xB2, islands ${c.islands}, tip ${c.tipAngle}\xB0, height ${c.height} mm`);
  }
  console.log();
});
common(program.command("render <file>").description("save an annotated PNG")).option("--mode <mode>", "overview|overhangs|stability|thin-walls|plain", "overview").option("-o, --out <file>", "output PNG", "phyx3d.png").option("--views <list>", "comma list: iso,below,front,back,left,right,top,iso-back").action(async (file, o) => {
  const f = loadPath(file);
  const { report, part } = analyze(requireMesh(f), partOpts(o));
  const img = renderReport(part, report, o.mode, void 0, { views: o.views?.split(",") });
  writeFileSync(o.out, img.png);
  console.log(`Saved ${o.out} (${img.width}\xD7${img.height})`);
});
program.command("mech <file>").description("simulate a mechanism (.mech.json): robots, vehicles, linkages with joints and motors").option("--duration <s>", "seconds to simulate").option("--png <file>", "save the filmstrip picture").option("--json", "print JSON").option("--no-save", "don't record this run in ~/.phyx3d/runs").action(async (file, o) => {
  const t0 = Date.now();
  const { out, png, spec } = await runMechanismFile(file, { duration: o.duration ? +o.duration : void 0 });
  if (o.png) writeFileSync(o.png, png);
  if (o.save) saveMechanismRun(spec.name ?? file, spec, out, png);
  if (o.json) return console.log(JSON.stringify(compactCheck(out.check), null, 1));
  printCheck(out.check);
  for (const f of out.check.findings.slice(6)) console.log(`     \xB7 ${f.message}`);
  for (const x of out.check.fixes) console.log(`  \u2192 ${x}`);
  console.log(`  (${Date.now() - t0} ms)`);
});
program.command("interlock <files...>").description("interlocking parts (dovetail, T-slot, bayonet, snap, thread, press-fit, \u2026): fit, assembly path, what holds it, wrong-way assembly. Give a .interlock.json, or the fixed part(s) then the moving part with --type").option("--type <type>", "interlock type, e.g. dovetail, t-slot, bayonet, detent, cantilever-snap, thread, press-fit (see docs/INTERLOCKS.md)").option("--axis <x,y,z>", "direction the moving part travels to go IN (slide/snap/push); for twist/screw the twist axis").option("--travel <mm>", "how far it slides in (default: its length + 2)").option("--depth <mm>", "twist types: how far it pushes in before turning").option("--angle <deg>", "twist types: turn angle (sign = direction)").option("--center <x,y,z>", "twist/screw: a point on the turning axis (default: moving part's centre)").option("--pitch <mm>", "screw: thread pitch").option("--turns <n>", "screw: turns to seat").option("--hold <kind>", "what should keep it assembled: lock | detent | none").option("--layer <mm>", "layer height for the catch-size check", "0.2").option("--png <file>", "save the picture (first interlock; -N suffix for more)").option("--json", "print JSON").option("--no-save", "don't record this run in ~/.phyx3d/runs").action(async (files, o) => {
  const t0 = Date.now();
  const specs = files.filter((f) => f.endsWith(".json"));
  if (specs.length && specs.length !== files.length) throw new Error("Give .interlock.json files, or part files \u2014 not both.");
  const runs = specs.length ? specs.map((f) => runInterlockFile(f).run) : [(() => {
    if (files.length < 2) throw new Error("Give a .interlock.json, or at least two part files: the fixed part(s), then the moving part.");
    const parts = files.map((f) => ({ id: basename(f).replace(/\.[^.]+$/, ""), file: resolvePath(f) }));
    const num = (v) => v === void 0 ? void 0 : +v;
    return runInterlockFile(void 0, { spec: {
      name: parts[parts.length - 1].id,
      parts,
      layerHeight: +o.layer,
      interlocks: [{
        type: o.type,
        moving: parts[parts.length - 1].id,
        axis: parseVec(o.axis),
        travel: num(o.travel),
        depth: num(o.depth),
        angle: num(o.angle),
        center: parseVec(o.center),
        pitch: num(o.pitch),
        turns: num(o.turns),
        hold: o.hold
      }]
    } }).run;
  })()];
  const pictures = runs.flatMap((r) => r.checks.map((c) => c.picture));
  if (o.png) pictures.forEach((p, i) => writeFileSync(i ? o.png.replace(/(\.png)?$/i, `-${i + 1}.png`) : o.png, p));
  if (o.save) runs.forEach(saveInterlockRun);
  if (o.json) return console.log(JSON.stringify(runs.length === 1 ? interlockPayload(runs[0]) : runs.map(interlockPayload), null, 1));
  for (const run of runs) {
    if (runs.length > 1) console.log(`
\u2014 ${run.name}`);
    for (const c of run.checks) {
      printCheck(c);
      for (const f of c.findings.slice(6)) console.log(`     \xB7 ${f.message}`);
      for (const x of c.fixes) console.log(`  \u2192 ${x}`);
    }
    if (run.checks.length > 1) console.log(`
${ICON[run.status]} ${run.summary}`);
  }
  if (runs.some((r) => r.status === "fail")) process.exitCode = 2;
  console.log(`  (${Date.now() - t0} ms)`);
});
program.command("gcode <file>").description("check a sliced .gcode or Bambu .gcode.3mf").option("--json").action(async (file, o) => {
  const f = loadPath(file);
  if (!f.gcode) throw new Error("No G-code in this file.");
  const r = checkGcode(f.gcode, f.meta.sliceInfo?.plates?.[0]);
  if (o.json) console.log(JSON.stringify(compactCheck(r), null, 1));
  else printCheck(r);
});
program.command("slice <file>").description("slice with Bambu Studio (must be installed)").option("--profiles <dir>", "folder with machine.json, process.json, filament.json (default ~/.phyx3d/profiles)").option("--out <dir>", "output folder", ".").option("--json").action(async (file, o) => {
  const r = await sliceWithBambu(file, { profiles: o.profiles, outDir: o.out });
  if (o.json) console.log(JSON.stringify({ output: r.output, check: compactCheck(r.check) }, null, 1));
  else {
    console.log(`Sliced \u2192 ${r.output}`);
    printCheck(r.check);
  }
});
program.command("serve").description("open the web app (shows your files and the agent's latest runs)").option("--port <n>", "port", "5217").action(async (o) => {
  await startServer(+o.port);
});
program.command("mcp").description("run the MCP server on stdio (for Claude Code, Claude Desktop, Cursor, \u2026)").action(async () => {
  await import("./mcp.js");
});
program.command("install-skill").description("install the print-design skill for Claude Code (~/.claude/skills)").option("--dir <path>", "skills folder", join2(homedir(), ".claude", "skills")).option("--force", "overwrite an existing copy").action((o) => {
  const src = [join2(PKG_ROOT, "skills", "print-design")].find((d) => existsSync2(join2(d, "SKILL.md")));
  if (!src) throw new Error("Skill files not found in this installation.");
  const dest = join2(o.dir, "print-design");
  if (existsSync2(dest) && !o.force) throw new Error(`${dest} already exists \u2014 use --force to overwrite it.`);
  mkdirSync2(o.dir, { recursive: true });
  cpSync(src, dest, { recursive: true, force: true, dereference: true });
  console.log(`Installed the print-design skill \u2192 ${dest}`);
});
program.command("doctor").description("check the environment").action(() => {
  console.log(`node ${process.version}`);
  const b = findBambuStudio();
  console.log(b ? `Bambu Studio: ${b.join(" ")}` : "Bambu Studio: not found (only needed for `phyx3d slice`)");
});
program.command("materials").description("list material presets").action(() => {
  for (const m of Object.values(MATERIALS)) console.log(`${m.id.padEnd(8)} ${String(m.tensileXY).padStart(3)} MPa along / ${String(m.tensileZ).padStart(2)} MPa across layers, E=${m.youngsModulus} MPa, ${m.density} g/cm\xB3${m.needsEnclosure ? ", needs enclosure" : ""}`);
});
program.parseAsync().catch((e) => {
  console.error(`phyx3d: ${e.message}`);
  process.exit(1);
});
export {
  parseRegion
};
//# sourceMappingURL=cli.js.map