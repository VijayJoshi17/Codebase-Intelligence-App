# Promo video

A 44-second, 1920×1080 promo for Codebase Intelligence: [`promo.mp4`](promo.mp4).

The video is a web page (`promo.html`) animated by a single `render(t)` function, so any frame can be reproduced exactly. `render.js` steps through it at 30 fps with Playwright and pipes the frames into ffmpeg. The audio is synthesised in code (`soundtrack.py`, numpy and scipy): a soft 120 BPM bed and a sound for every motion, timed to the same clock.

The motion follows the rules in HeyGen's [HyperFrames](https://github.com/heygen-com/hyperframes) motion doctrine:

- Scenes never crossfade. Ordinary cuts travel left and happen mid-motion, with matched power4 easing on both sides; zoom-throughs push deeper into the same idea, and an inverse zoom lands the end card.
- The camera always travels with intent (push in on what's being typed, follow the question up, ride down the agent trace), so no half-second of the film is still.
- An oversized cursor causes the beats: it drags the highlighter, types, and clicks Index, Send and a citation.
- Objects turn into the next thing: the highlighted line becomes the logo, and a citation chip grows into the code panel.
- Text arrives as word cascades, and headline swaps zoom through the camera.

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
