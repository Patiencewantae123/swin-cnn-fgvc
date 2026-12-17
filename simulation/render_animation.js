// Renders simulation/how_it_works.svg scene by scene with headless Chrome or Edge and joins the frames into an
// animated PNG (APNG), simulation/how_it_works.png. The READMEs use the PNG because GitHub blocks the pictures
// embedded in an SVG shown as an image; an APNG plays like a GIF in GitHub, VS Code and every browser.
//
// Usage (Node.js only, no packages):  node simulation/render_animation.js [path to chrome or msedge]
// Run node simulation/build_assets.js first if you changed the scenes.

const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");
const { pathToFileURL } = require("url");

const SVG = path.join(__dirname, "how_it_works.svg");
const OUT = path.join(__dirname, "how_it_works.png");
const SECONDS_PER_SCENE = 4.5;

const browser = [
  process.argv[2], process.env.BROWSER,
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
].find((b) => b && fs.existsSync(b));
if (!browser) {
  console.error("No Chrome or Edge found: pass its path as the first argument.");
  process.exit(1);
}

// ---------------------------------------------------------------- render one PNG per scene
const svg = fs.readFileSync(SVG, "utf8");
const scenes = (svg.match(/class="scene s\d+"/g) || []).length;
const [, width, height] = svg.match(/<svg[^>]*width="(\d+)" height="(\d+)"/);
// Temporary files go to the system temp folder: headless browsers can fail on paths with non-ASCII characters.
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "swincnn-animation-"));
const frames = [];
for (let k = 0; k < scenes; k++) {
  const still = svg.replace("<style>", `<style>\n.scene { animation: none !important; opacity: 0 !important; } .s${k} { opacity: 1 !important; }`);
  const svgFile = path.join(tmp, `scene${k}.svg`), pngFile = path.join(tmp, `scene${k}.png`);
  fs.writeFileSync(svgFile, still);
  execFileSync(browser, ["--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
    "--no-default-browser-check", `--user-data-dir=${path.join(tmp, "profile")}`, `--window-size=${width},${height}`,
    "--force-device-scale-factor=1", `--screenshot=${pngFile}`, pathToFileURL(svgFile).href], { stdio: "ignore", timeout: 60000 });
  frames.push(fs.readFileSync(pngFile));
  console.log(`scene ${k + 1}/${scenes} rendered`);
}
fs.rmSync(tmp, { recursive: true, force: true });

// ---------------------------------------------------------------- join the frames into an APNG
const crcTable = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});
function crc32(buf) { let c = -1; for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ -1) >>> 0; }
function chunk(type, data) {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, "latin1");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])), 0);
  return Buffer.concat([head, data, crc]);
}
function readChunks(png) {
  const out = [];
  for (let p = 8; p < png.length;) {
    const len = png.readUInt32BE(p);
    out.push({ type: png.toString("latin1", p + 4, p + 8), data: png.subarray(p + 8, p + 8 + len) });
    p += 12 + len;
  }
  return out;
}
const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32BE(v, 0); return b; };

const parsed = frames.map(readChunks);
const ihdr = parsed[0].find((c) => c.type === "IHDR").data;
if (parsed.some((p) => !p.find((c) => c.type === "IHDR").data.equals(ihdr))) {
  console.error("Frames differ in size or colour format");
  process.exit(1);
}
let seq = 0;
function frameControl() {
  const b = Buffer.alloc(26);
  b.writeUInt32BE(seq++, 0);
  b.writeUInt32BE(ihdr.readUInt32BE(0), 4);   // width
  b.writeUInt32BE(ihdr.readUInt32BE(4), 8);   // height
  b.writeUInt16BE(Math.round(SECONDS_PER_SCENE * 10), 20);   // delay numerator
  b.writeUInt16BE(10, 22);                                   // delay denominator: tenths of a second
  return chunk("fcTL", b);                                   // offsets 0, dispose 0, blend 0
}
const parts = [Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("acTL", Buffer.concat([u32(scenes), u32(0)]))];
for (const c of parsed[0]) if (["sRGB", "gAMA", "cHRM", "iCCP", "pHYs"].includes(c.type)) parts.push(chunk(c.type, c.data));
parsed.forEach((p, i) => {
  parts.push(frameControl());
  for (const c of p) {
    if (c.type !== "IDAT") continue;
    parts.push(i === 0 ? chunk("IDAT", c.data) : chunk("fdAT", Buffer.concat([u32(seq++), c.data])));
  }
});
parts.push(chunk("IEND", Buffer.alloc(0)));
const apng = Buffer.concat(parts);
fs.writeFileSync(OUT, apng);
console.log(`${path.relative(process.cwd(), OUT)}: ${scenes} frames, ${SECONDS_PER_SCENE} s each, ${(apng.length / 1024).toFixed(0)} KiB`);
