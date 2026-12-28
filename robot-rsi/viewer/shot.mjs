import { chromium } from "playwright-core"; import { pathToFileURL } from "url";
// node shot.mjs OUT W H STORY T [full]
const [out, w, h, i, t, full] = process.argv.slice(2), b = await chromium.launch({ channel: "chrome", args: ["--use-angle=metal"] }), p = await b.newPage({ viewport: { width: +w, height: +h } });
p.on("console", m => ["error", "warning"].includes(m.type()) && console.log(m.text())); p.on("pageerror", e => console.log("ERR", e.message));
await p.goto(pathToFileURL(new URL("dashboard.html", import.meta.url).pathname).href); await p.evaluate(([i, t]) => { lab.go(+i); lab.at(+t); }, [i, t]); await p.waitForTimeout(500);
console.log("overflow", await p.evaluate(() => document.documentElement.scrollWidth - innerWidth)); await p.screenshot({ path: out, fullPage: !!full }); await b.close();
