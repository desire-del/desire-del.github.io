// Link-preview cards (1200×630 PNG) for LinkedIn, X and other sites that read og:image.
// One card per published article or project, drawn from its title and categories in the site's
// own style, plus the site-wide card used by every other page.
//
//   node tools/social-cards.mjs            all cards
//   node tools/social-cards.mjs adaround   only pages whose folder name contains "adaround"
//
// Writes posts/<slug>/social-card.png, projects/<slug>/social-card.png and assets/social-card.png.
// Each page points to its card with  image: social-card.png  in its front matter.
// Needs Google Chrome (or set CHROME to another Chromium browser) and a network connection
// for the Google Fonts the site uses.
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = resolve(import.meta.dirname, "..");
const only = process.argv[2] || "";
const chrome = process.env.CHROME || [
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
].find((path) => existsSync(path));
if (!chrome) throw new Error("No Chrome found: set CHROME to a Chromium browser executable.");

const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const logo = readFileSync(join(root, "assets/soussou.svg"), "utf8").replace(/<title[^>]*>.*?<\/title>/s, "");

// The page's fingerprint, a small causal attention matrix drawn from its folder name (and its
// series, which gives articles of one series the same base pattern). A copy of the function in
// article-preview.ejs, which draws it in the listings: keep the two in step.
function fingerprint(slug, series) {
  const hash = (text) => { let h = 2166136261; for (const c of text) { h ^= c.codePointAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
  const random = (seed) => () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const own = random(hash(slug)), base = random(hash(series || slug));
  const n = 8, cells = [];
  for (let i = 0; i < n; i++) {
    const logits = [];
    for (let j = 0; j <= i; j++) logits.push(2.4 * base() + 1.6 * own() + (i === j ? 0.9 : 0));
    const weights = logits.map((l) => Math.exp(l)), top = Math.max(...weights);
    for (let j = 0; j < n; j++) {
      const x = j * 8, y = i * 8;
      if (j <= i) {
        const opacity = (0.14 + 0.86 * (weights[j] / top) ** 1.6).toFixed(2);
        cells.push(`<rect x="${x}" y="${y}" width="7" height="7" rx="1.2" fill-opacity="${opacity}"/>`);
      } else {
        cells.push(`<circle cx="${x + 3.5}" cy="${y + 3.5}" r=".85" fill-opacity=".28"/>`);
      }
    }
  }
  return `<svg class="fingerprint" viewBox="0 0 63 63" aria-hidden="true">${cells.join("")}</svg>`;
}

// Reads the few front-matter fields the card needs; the values in this blog are one-line strings and lists.
function frontMatter(file) {
  const yaml = readFileSync(file, "utf8").match(/^---\r?\n([\s\S]*?)\r?\n---/)?.[1] ?? "";
  const field = (name) => yaml.match(new RegExp(`^${name}:\\s*(.+)$`, "m"))?.[1].trim();
  const unquote = (value) => value?.replace(/^(["'])(.*)\1$/, "$2");
  const list = field("categories");
  return {
    title: unquote(field("title")),
    draft: field("draft") === "true",
    series: unquote(field("series")?.replace(/\s+#.*$/, "")),
    categories: list ? list.replace(/^\[|\]$/g, "").split(",").map((c) => unquote(c.trim())).filter(Boolean) : [],
  };
}

function card({ title, categories = [], tagline = "", print = "" }) {
  const size = title.length <= 40 ? 78 : title.length <= 64 ? 66 : 58;
  return `<!DOCTYPE html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&family=JetBrains+Mono:wght@400;500&display=block">
<style>
  html, body { margin: 0; width: 1200px; height: 630px; overflow: hidden; }
  body { box-sizing: border-box; display: flex; flex-direction: column; padding: 70px 84px 64px; background: #f7f5f0; color: #12110f; font-family: Newsreader, Georgia, serif; }
  .brand { display: flex; align-items: center; gap: 14px; font-size: 36px; font-weight: 600; letter-spacing: -.02em; }
  .brand svg { width: 42px; height: 42px; }
  .top { display: flex; justify-content: space-between; align-items: flex-start; gap: 40px; }
  .fingerprint { flex: none; width: 104px; height: 104px; fill: #2a56a0; }
  h1 { margin: auto 0; font-size: ${size}px; font-weight: 500; line-height: 1.08; letter-spacing: -.025em; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 3; overflow: hidden; }
  h1 em { color: #2a56a0; }
  .tagline { margin: -18px 0 auto; font-size: 30px; color: #57534c; }
  .foot { display: flex; justify-content: space-between; align-items: baseline; gap: 32px; padding-top: 24px; border-top: 2px solid #e3dfd5; font-family: 'JetBrains Mono', monospace; font-size: 23px; }
  .topics { color: #2a56a0; display: flex; flex-wrap: wrap; gap: 6px 26px; }
  .topics span::before { content: '#'; opacity: .6; }
  .url { color: #6f6a62; white-space: nowrap; }
</style></head><body>
  <div class="top"><div class="brand">${logo}<span>soussou.</span></div>${print}</div>
  <h1>${title}</h1>
  ${tagline ? `<p class="tagline">${escape(tagline)}</p>` : ""}
  <div class="foot"><div class="topics">${categories.map((c) => `<span>${escape(c)}</span>`).join("")}</div><div class="url">desire-del.github.io</div></div>
</body></html>`;
}

const work = mkdtempSync(join(tmpdir(), "social-cards-"));
function render(name, html, output) {
  const page = join(work, `${name}.html`);
  writeFileSync(page, html);
  execFileSync(chrome, [
    "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
    "--window-size=1200,630", "--virtual-time-budget=8000", `--user-data-dir=${join(work, "profile")}`,
    `--screenshot=${output}`, pathToFileURL(page).href,
  ], { stdio: "ignore" });
  console.log("wrote", output.replace(root, "."));
}

try {
  for (const section of ["posts", "projects"]) {
    for (const slug of readdirSync(join(root, section))) {
      const source = join(root, section, slug, "index.qmd");
      if (!existsSync(source) || !slug.includes(only)) continue;
      const page = frontMatter(source);
      if (page.draft || !page.title) continue;
      render(slug, card({ title: escape(page.title), categories: page.categories, print: fingerprint(slug, page.series) }), join(root, section, slug, "social-card.png"));
    }
  }
  if (!only) {
    render("site", card({ title: "Ideas, experiments, and <em>things I’m learning</em>.", tagline: "Notes on ideas, research, and engineering." }),
      join(root, "assets", "social-card.png"));
  }
} finally {
  rmSync(work, { recursive: true, force: true });
}
