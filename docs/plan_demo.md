# Live demo, version one

Plan of 2026-12-24 (Alex: "yes and then build"). Upload a photo, get a map, a plain-English "why" and an honest certainty.

## What runs where

- **Browser:** shrinks the photo to at most 1,600 px and re-saves it, so its hidden data (GPS position, time, camera) never leaves the browser. It draws the globe itself; no map tiles, so no outside service learns where a guess points.
- **Server:** FastAPI (`scripts/serve.py`), listening on this computer only. `src/astrolabe/live.py` runs the same models, weights and confidence curve as the published results.
- **Processor, not graphics card,** by default: the plan is to host it on the laptop later, and here the card is busy.

## Safeguards

1. Faces are blurred before any model sees the photo, and the page shows the blurred copy.
2. Answers are areas about 125 km across, never a point or an address.
3. "Not sure" is said plainly when the evidence is thin.
4. Nothing is stored: the photo stays in memory for the one answer, and nothing about it is logged.
5. Limits: 12 MB, 40 megapixels, JPEG, PNG or WebP only; one photo at a time with a short queue; 10 photos a minute per visitor.
6. The same photo always gets the same answer: the random draws start from the same place every time.

## What differs from the published results

- **Driving side:** the average of the five models, not the one that never saw the country (which can't be known for a new photo). Measured separately: 82% right.
- **Text clues are off.** They need 12 text readers in memory and rarely fire.

Since 2026-12-25 a clearly everyday photo is read as three squares, as in the published results. That takes about 24 seconds on the processor instead of about 10.

Since the same day it also runs our own everyday-photo model, which adds about 2 seconds and 1.3 GB of memory. Checked afterwards on 18 test photos (12 everyday, 6 road): the live demo named the published country on all 18, with its probability within 0.03.

## Left out of version one

A public address, Docker (not installed on this PC), ONNX versions of the models, text reading, and photos in HEIC format where the browser can't open them. Going public also needs a decision on hosting, and StreetCLIP's licence only allows non-commercial use.

## Done when

- The page's photos get nearly the same answers live as published. (Checked on 8 of the 24: same country in all.)
- Broken, huge and wrong files are refused politely, and tests cover the limits.
- It works on a phone-sized screen.
