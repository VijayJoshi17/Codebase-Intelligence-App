# Promo video

A 44-second, 1920×1080 promo for Codebase Intelligence: [`promo.mp4`](promo.mp4).

The video is a web page (`promo.html`) animated by a single `render(t)` function, so any frame can be reproduced exactly. `render.js` steps through it at 30 fps with Playwright and pipes the frames into ffmpeg. The audio is synthesised in code (`soundtrack.py`, numpy and scipy), with a sound for every motion on screen and a 120 BPM music bed, so it always lines up with the frames.

| Time | Scene |
| --- | --- |
| 0–8 s | Hook: a wall of code speeds past, "Nobody knows where anything lives", the answer line gets highlighted |
| 8–11 s | Logo reveal |
| 11–17 s | Paste a GitHub URL; clone, parse, graph and embed run |
| 17–23 s | The knowledge graph builds, clusters into modules, and a local search walks it |
| 23–33 s | Deep mode: the agent's trace, a streamed answer, and a citation that opens the cited lines |
| 33–39 s | 100% local · 300+ languages · 2.9 s re-index · every answer cited |
| 39–44 s | "Stop grepping. Start asking." |

The colours, Geist fonts and amber highlighter come from the app's own design tokens in `frontend/src/styles.css`.

## Re-render

Needs Node 18+, Python 3 with `numpy` and `scipy`, ffmpeg and a Chromium for Playwright.

```bash
cd promo
npm install
npm run stills    # quick PNG checks in stills/
npm run render    # soundtrack.wav, then promo.mp4 (takes about 5 minutes)
```

Open `promo.html` in a browser to watch the animation play live (without audio), or `promo.html?t=21.5` to look at one moment.
