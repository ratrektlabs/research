import {
  checkGcode,
  checkInterlockFile,
  loadFile,
  renderMechanism,
  simulateMechanism,
  writeBinarySTL
} from "./chunk-42VJYTH3.js";

// src/node/shared.ts
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "fs";
import { homedir } from "os";
import { join, basename, resolve, dirname, isAbsolute } from "path";
function loadPath(path) {
  const p = resolve(path);
  if (!existsSync(p)) throw new Error(`File not found: ${p}`);
  return loadFile(basename(p), new Uint8Array(readFileSync(p)));
}
function requireMesh(f) {
  if (!f.mesh) throw new Error(`${f.name} has no 3D shape (only G-code). Use the G-code check, or pass the STL/3MF.`);
  return f.mesh;
}
function compactCheck(c) {
  const data = { ...c.data };
  for (const k of ["faceAngles", "profile", "frames"]) delete data[k];
  if (Array.isArray(data.clusters)) data.clusters = data.clusters.slice(0, 10);
  if (Array.isArray(data.islands)) data.islands = data.islands.slice(0, 10);
  if (Array.isArray(data.spots)) data.spots = data.spots.slice(0, 10);
  if (Array.isArray(data.trials)) data.trials = data.trials.map(({ frames: _f, ...t }) => t);
  if (Array.isArray(data.supportPolygon) && data.supportPolygon.length > 24) data.supportPolygon = `${data.supportPolygon.length} points`;
  return { ...c, findings: c.findings.slice(0, 12), data };
}
function compactReport(r) {
  return { ...r, checks: r.checks.map(compactCheck) };
}
var PHYX_HOME = process.env.PHYX3D_HOME ?? join(homedir(), ".phyx3d");
function saveRun(kind, name, mesh, payload, images = {}, extra = {}) {
  const time = /* @__PURE__ */ new Date();
  const id = `${time.toISOString().replace(/[:.]/g, "-")}-${kind}-${name.replace(/[^\w.-]+/g, "_")}`.slice(0, 120);
  const dir = join(PHYX_HOME, "runs", id);
  mkdirSync(dir, { recursive: true });
  if (mesh) writeFileSync(join(dir, "model.stl"), writeBinarySTL(mesh));
  writeFileSync(join(dir, "result.json"), JSON.stringify(payload, null, 1));
  for (const [k, v] of Object.entries(images)) writeFileSync(join(dir, `${k}.png`), v);
  for (const [k, v] of Object.entries(extra)) writeFileSync(join(dir, k), v);
  const r = payload;
  const rec = { id, name, time: time.toISOString(), kind, verdict: r.verdict ?? r.status, score: r.score, headline: r.headline ?? r.summary };
  writeFileSync(join(dir, "run.json"), JSON.stringify(rec));
  return dir;
}
function parseVec(s) {
  if (!s) return void 0;
  const v = s.split(/[ ,]+/).filter(Boolean).map(Number);
  if (v.length !== 3 || v.some((x) => isNaN(x))) throw new Error(`Expected three numbers like "0,0,-20", got "${s}"`);
  return v;
}
async function runMechanismFile(path, opts = {}) {
  const spec = opts.spec ?? JSON.parse(readFileSync(resolve(path), "utf8"));
  const base = opts.baseDir ?? dirname(resolve(path));
  const out = await simulateMechanism(spec, (f) => new Uint8Array(readFileSync(isAbsolute(f) ? f : join(base, f))), { record: true, duration: opts.duration });
  return { out, png: renderMechanism(out), spec };
}
function saveMechanismRun(name, spec, out, png) {
  const lift = out.lift ?? 0;
  const resolved = {
    ...spec,
    joints: (spec.joints ?? []).map((j) => ({ ...j, anchor: [j.anchor[0], j.anchor[1], j.anchor[2] + lift] })),
    environment: { ...spec.environment, settle: false },
    parts: spec.parts.map((p) => {
      const { shape: _s, position: _p, rotation: _r, file: _f, ...rest } = p;
      return { ...rest, file: `part-${p.id}.stl` };
    })
  };
  const extra = {
    "mechanism.json": JSON.stringify(resolved, null, 1),
    "frames.json": JSON.stringify(out.frames ?? {})
  };
  for (const p of out.parts) extra[`part-${p.id}.stl`] = writeBinarySTL(p.mesh);
  return saveRun("mechanism", name, void 0, compactCheck(out.check), { film: png }, extra);
}
function runInterlockFile(path, opts = {}) {
  if (!path && !opts.spec) throw new Error("Give a .interlock.json path or an inline spec");
  const spec = opts.spec ?? JSON.parse(readFileSync(resolve(path), "utf8"));
  const base = opts.baseDir ?? (path ? dirname(resolve(path)) : process.cwd());
  const run = checkInterlockFile(spec, (f) => {
    const p = isAbsolute(f) ? f : join(base, f);
    if (!existsSync(p)) throw new Error(`Part file not found: ${p}`);
    return new Uint8Array(readFileSync(p));
  });
  return { run, spec };
}
function interlockPayload(run) {
  return { name: run.name, status: run.status, summary: run.summary, interlocks: run.checks.map(({ picture: _p, ...c }) => compactCheck(c)) };
}
function saveInterlockRun(run) {
  const images = {};
  run.checks.forEach((c, i) => {
    images[`interlock-${i + 1}`] = c.picture;
  });
  const extra = {};
  for (const p of run.parts) extra[`part-${p.id}.stl`] = writeBinarySTL(p.mesh);
  return saveRun("interlock", run.name, void 0, interlockPayload(run), images, extra);
}

// src/node/slice.ts
import { spawn } from "child_process";
import { existsSync as existsSync2, mkdtempSync, readdirSync, readFileSync as readFileSync2, rmSync, copyFileSync, statSync } from "fs";
import { tmpdir, homedir as homedir2 } from "os";
import { join as join2, basename as basename2, resolve as resolve2 } from "path";
function findBambuStudio() {
  const env = process.env.PHYX3D_BAMBU_STUDIO;
  if (env) return env.split(" ");
  const pathDirs = (process.env.PATH ?? "").split(":");
  for (const name of ["bambu-studio", "BambuStudio", "bambu_studio"]) {
    for (const d of pathDirs) if (existsSync2(join2(d, name))) return [join2(d, name)];
  }
  const candidates = [
    "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio",
    "/opt/bambu-studio/bin/bambu-studio",
    "/usr/bin/bambu-studio"
  ];
  for (const c of candidates) if (existsSync2(c)) return [c];
  for (const dir of [join2(homedir2(), "Applications"), join2(homedir2(), "Downloads"), homedir2()]) {
    if (!existsSync2(dir)) continue;
    const app = readdirSync(dir).find((f) => /bambu.*studio.*\.appimage$/i.test(f));
    if (app) return [join2(dir, app)];
  }
  if (existsSync2("/var/lib/flatpak/app/com.bambulab.BambuStudio") || existsSync2(join2(homedir2(), ".local/share/flatpak/app/com.bambulab.BambuStudio"))) {
    return ["flatpak", "run", "--command=bambu-studio", "com.bambulab.BambuStudio"];
  }
  return null;
}
function profileFiles(o) {
  const dir = o.profiles ?? process.env.PHYX3D_PROFILES ?? join2(homedir2(), ".phyx3d", "profiles");
  const pick = (explicit, kind) => {
    if (explicit) return resolve2(explicit);
    if (!existsSync2(dir)) return void 0;
    const f = readdirSync(dir).find((n) => n.toLowerCase().startsWith(kind) && n.endsWith(".json"));
    return f ? join2(dir, f) : void 0;
  };
  return { machine: pick(o.machine, "machine"), process: pick(o.process, "process"), filament: pick(o.filament, "filament") };
}
async function sliceWithBambu(input, o = {}) {
  const exe = findBambuStudio();
  if (!exe) {
    throw new Error(
      "Bambu Studio not found. Install it (AppImage from https://github.com/bambulab/BambuStudio/releases, or flatpak com.bambulab.BambuStudio) or set PHYX3D_BAMBU_STUDIO to its path."
    );
  }
  const prof = profileFiles(o);
  const isProject = input.toLowerCase().endsWith(".3mf");
  if (!isProject && (!prof.machine || !prof.process || !prof.filament)) {
    throw new Error(
      "Slicing an STL needs Bambu Studio profiles. Put machine.json, process.json and filament.json (exported from Bambu Studio: Printer/Process/Filament \u2192 \u22EF \u2192 Export) into ~/.phyx3d/profiles, or pass a .3mf project saved from Bambu Studio (it carries its own settings)."
    );
  }
  const work = mkdtempSync(join2(tmpdir(), "phyx3d-slice-"));
  const src = join2(work, basename2(input));
  copyFileSync(input, src);
  const outName = basename2(input).replace(/(\.gcode)?\.(stl|3mf|obj|step)$/i, "") + ".gcode.3mf";
  const args = [
    ...exe.slice(1),
    "--slice",
    String(o.plate ?? 0),
    "--arrange",
    o.arrange === false ? "0" : "1",
    "--orient",
    o.orient ? "1" : "0",
    "--allow-newer-file",
    "--min-save",
    "--export-3mf",
    outName,
    "--outputdir",
    work
  ];
  if (prof.machine && prof.process) args.push("--load-settings", `${prof.machine};${prof.process}`);
  if (prof.filament) args.push("--load-filaments", prof.filament);
  args.push(src);
  const log = await new Promise((res, rej) => {
    const p = spawn(exe[0], args, { cwd: work, env: { ...process.env } });
    let out = "";
    p.stdout.on("data", (d) => out += d);
    p.stderr.on("data", (d) => out += d);
    const timer = setTimeout(() => {
      p.kill("SIGKILL");
      rej(new Error("Bambu Studio timed out"));
    }, o.timeoutMs ?? 3e5);
    p.on("error", (e) => {
      clearTimeout(timer);
      rej(e);
    });
    p.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) rej(new Error(`Bambu Studio exited with code ${code}.
${out.slice(-2e3)}`));
      else res(out);
    });
  });
  const produced = join2(work, outName);
  if (!existsSync2(produced) || statSync(produced).size === 0) {
    rmSync(work, { recursive: true, force: true });
    throw new Error(`Bambu Studio finished but produced no ${outName}.
${log.slice(-2e3)}`);
  }
  const outDir = resolve2(o.outDir ?? ".");
  const final = join2(outDir, outName);
  copyFileSync(produced, final);
  rmSync(work, { recursive: true, force: true });
  const loaded = loadFile(final, new Uint8Array(readFileSync2(final)));
  const info = loaded.meta.sliceInfo?.plates?.[0];
  const check = loaded.gcode ? checkGcode(loaded.gcode, info) : { id: "gcode", title: "Sliced G-code", status: "info", summary: "No G-code found in output", accuracy: "exact", findings: [], fixes: [], data: {} };
  return { output: final, check, seconds: info?.predictionSeconds, grams: info?.weightGrams, log: log.slice(-1500) };
}

export {
  loadPath,
  requireMesh,
  compactCheck,
  compactReport,
  PHYX_HOME,
  saveRun,
  parseVec,
  runMechanismFile,
  saveMechanismRun,
  runInterlockFile,
  interlockPayload,
  saveInterlockRun,
  findBambuStudio,
  sliceWithBambu
};
//# sourceMappingURL=chunk-32CWDZCJ.js.map