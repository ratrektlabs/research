// Renders the MP4 frame by frame from dashboard.html: node viewer/video.mjs OUT.mp4 [WIDTH HEIGHT] [STORIES, e.g. 2]
import { chromium } from "playwright-core"; import { pathToFileURL } from "url"; import { spawnSync } from "child_process"; import fs from "fs"; import os from "os"; import path from "path";
const [out, W = 1920, H = 1080, only] = process.argv.slice(2), FPS = 30, N = 5, dir = fs.mkdtempSync(path.join(os.tmpdir(), "robotvid-")), jobs = [];
[[0, 20], [1, 8.5], [2, 9]].filter(x => !only || only.split(",").includes(String(x[0]))).forEach(([k, len]) => { for (let i = 0; i < len * FPS; i++) jobs.push({ k, t: i / FPS, i: jobs.length }); });
const b = await chromium.launch({ channel: "chrome", args: ["--use-angle=metal"] });
await Promise.all([...Array(N)].map(async (_, w) => {
  const p = await b.newPage({ viewport: { width: +W, height: +H } }); await p.goto(pathToFileURL(new URL("dashboard.html", import.meta.url).pathname).href + "?video=1"); let cur = -1;
  for (const j of jobs.slice(Math.floor(jobs.length * w / N), Math.floor(jobs.length * (w + 1) / N))) { await p.evaluate(([k, t, n]) => { if (n) lab.go(k); lab.renderAt(t); }, [j.k, j.t, j.k !== cur]); cur = j.k; await p.screenshot({ path: `${dir}/${String(j.i).padStart(5, "0")}.jpg`, type: "jpeg", quality: 94 }); }
})); await b.close(); fs.mkdirSync(path.dirname(out), { recursive: true });
const r = spawnSync("ffmpeg", ["-y", "-loglevel", "error", "-framerate", FPS, "-i", `${dir}/%05d.jpg`, "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], { encoding: "utf8" });
fs.rmSync(dir, { recursive: true }); if (r.status) throw new Error(r.stderr); console.log(out, jobs.length, "frames");
