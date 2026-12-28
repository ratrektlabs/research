// data.json + src.js -> dashboard.html, one self-contained file
import { build } from "esbuild"; import fs from "fs"; import path from "path"; import { fileURLToPath } from "url";
const V = path.dirname(fileURLToPath(import.meta.url));
const r = await build({ entryPoints: [V + "/src.js"], bundle: true, minify: true, write: false, format: "iife", nodePaths: [V + "/../node_modules"], logLevel: "error" });
const js = r.outputFiles[0].text.replace(/<\/script/g, "<\\/script"), data = fs.readFileSync(V + "/data.json", "utf8").replace(/</g, "\\u003c");
const page = (head, f) => { fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, fs.readFileSync(V + "/template.html", "utf8").replace("__HEAD__", () => head).replace("__LOGO__", () => "data:image/png;base64," + fs.readFileSync(V + "/logo.png").toString("base64")).replace("__DATA__", () => data).replace("__JS__", () => js)); console.log(path.relative(V, f), (fs.statSync(f).size / 1024 | 0) + " KB"); };
const url = "https://research.ratrektlabs.com/robot/", t = "Can a small AI make itself smarter?", d = "A small open model designs walking robots and tries to improve itself. An interactive story, with every run compared against luck.";
const og = { "og:type": "website", "og:site_name": "Ratrekt Labs", "og:title": t, "og:description": d, "og:url": url, "og:image": url + "preview.png", "og:image:width": 1200, "og:image:height": 630 };
page("", V + "/dashboard.html");                                     // local, reloads when data.json changes
page(`<meta name="description" content="${d}"><link rel="canonical" href="${url}">${Object.entries(og).map(([k, v]) => `<meta property="${k}" content="${v}">`).join("")}<meta name="twitter:card" content="summary_large_image"><script>window.PUBLIC=true</script>`, V + "/public/robot/index.html");
