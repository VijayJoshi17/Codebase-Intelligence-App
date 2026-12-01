// Renders promo.html frame by frame and encodes it with ffmpeg.
//   node render.js                 -> promo.mp4 (1920x1080, 30 fps, with soundtrack.wav if present)
//   node render.js --stills 3,12,27 -> stills/t-<sec>.png for a quick look
const { chromium } = require("playwright");
const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");

const FPS = 30;
const args = process.argv.slice(2);
const stillsArg = args.includes("--stills") ? args[args.indexOf("--stills") + 1] : null;

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  await page.goto("file://" + path.join(__dirname, "promo.html") + "?capture=1");
  await page.evaluate(() => document.fonts.ready);
  const duration = await page.evaluate(() => window.DURATION);

  if (stillsArg) {
    fs.mkdirSync(path.join(__dirname, "stills"), { recursive: true });
    for (const s of stillsArg.split(",").map(Number)) {
      await page.evaluate(t => window.render(t), s);
      await page.screenshot({ path: path.join(__dirname, "stills", `t-${s}.png`) });
    }
    await browser.close();
    return;
  }

  const audio = path.join(__dirname, "soundtrack.wav");
  const ff = spawn("ffmpeg", [
    "-y", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "png", "-i", "-",
    ...(fs.existsSync(audio) ? ["-i", audio, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "256k", "-shortest"] : []),
    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    path.join(__dirname, "promo.mp4"),
  ], { stdio: ["pipe", "inherit", "inherit"] });

  const frames = Math.round(duration * FPS);
  for (let i = 0; i < frames; i++) {
    await page.evaluate(t => window.render(t), i / FPS);
    const buf = await page.screenshot({ type: "png" });
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once("drain", r));
    if (i % 60 === 0) process.stdout.write(`frame ${i}/${frames}\n`);
  }
  ff.stdin.end();
  await new Promise(r => ff.on("close", r));
  await browser.close();
})();
