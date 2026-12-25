(async function () {
  const $ = (i) => document.getElementById(i), css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches, pct = (x) => (100 * x).toFixed(x < 0.095 ? 1 : 0) + "%";
  const SIDE = 1600, BUSY = "Looking at the photo";
  let land = [], globe = null, view = null, frame = 0, busy = false, turn = 0;

  function draw(v) { view = v; globe.draw(v); }
  function rest() { globe = Globe($("globe"), land, [], css); draw(globe.empty()); }
  function rise(a) { // the globe turns to the answer and the hexagons grow
    globe = Globe($("globe"), land, a.rings, css);
    const [lat, lon] = a.centre; let held = 0, far = 1;
    a.rings.forEach((r, i) => { if (held < 0.6) far = Math.max(far, Math.hypot(r[1] - lat, (((r[0] - lon + 540) % 360) - 180) * Math.cos(lat * Math.PI / 180))); held += a.p[i]; });
    const to = { h: Float32Array.from(a.p), lat, lon, zoom: Math.max(1.3, Math.min(5, 70 / far)), truth: 0, full: Math.max(...a.p) };
    const from = { ...globe.empty(), full: to.full }, t0 = performance.now(); cancelAnimationFrame(frame);
    const step = () => { const u = still ? 1 : globe.ease((performance.now() - t0) / 1800); draw(globe.blend(from, to, u)); if (u < 1) frame = requestAnimationFrame(step); };
    step();
  }
  function say(title, text, note, bad) { $("title").textContent = title; $("title").className = bad ? "bad" : ""; $("text").textContent = text || ""; $("note").textContent = note || ""; }

  async function shrink(file) { // a fresh copy at most SIDE pixels long: the hidden data stays behind
    const b = await createImageBitmap(file, { imageOrientation: "from-image" }), s = Math.min(1, SIDE / Math.max(b.width, b.height));
    const c = document.createElement("canvas"); c.width = Math.max(1, Math.round(b.width * s)); c.height = Math.max(1, Math.round(b.height * s));
    const x = c.getContext("2d"); x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.imageSmoothingQuality = "high"; x.drawImage(b, 0, 0, c.width, c.height); b.close();
    return new Promise((ok, no) => c.toBlob((q) => (q ? ok(q) : no(new Error("no copy"))), "image/jpeg", 0.92));
  }

  async function ask(file) {
    if (busy || !file) return;
    busy = true; $("file").disabled = true; $("again").hidden = true; $("list").textContent = ""; $("photo").hidden = true;
    $("pick").hidden = true; $("hint").textContent = "Blurring faces and asking seven models"; cancelAnimationFrame(frame); rest();
    const t0 = performance.now(); say(BUSY, "This usually takes 10 to 30 seconds.");
    turn = setInterval(() => { $("note").textContent = `${Math.round((performance.now() - t0) / 1000)} s`; }, 1000);
    try {
      let copy; try { copy = await shrink(file); } catch (e) { throw new Error("This browser can't open that file. A JPEG, PNG or WebP photo works best."); }
      let r; try { r = await fetch("answer", { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: copy }); } catch (e) { throw new Error("The demo isn't answering. It may have been stopped."); }
      const a = await r.json().catch(() => ({})); if (!r.ok) throw new Error(a.detail || "Something went wrong.");
      clearInterval(turn); $("photo").src = a.photo; $("photo").hidden = false; rise(a);
      const word = { confident: "Confident", "fairly sure": "Fairly sure", unsure: "Not sure" }[a.word] || a.word;
      say(a.word === "unsure" ? `Not sure. Best guess: ${a.country}, ${pct(a.sure)}` : `${word}: ${a.country}, ${pct(a.sure)}`, a.line.replace(/^.*?\.\s+(?=[A-Z])/, "").replace(/^Best guess.*?\.\s+(?=[A-Z])/, ""),
        `${a.faces ? `${a.faces} face${a.faces > 1 ? "s" : ""} or face-like spot${a.faces > 1 ? "s" : ""} blurred. ` : ""}Took ${a.seconds} s. Taller hexagons are likelier; heights are softened so small chances show.`);
      for (const [n, p] of a.top) { const d = document.createElement("div"); d.className = "row"; const s = [0, 1, 2].map(() => document.createElement("span"));
        s[0].className = "n"; s[0].textContent = n; const b = document.createElement("div"); b.className = "bar"; b.style.width = 100 * p / a.top[0][1] + "%"; s[1].append(b); s[2].className = "v"; s[2].textContent = pct(p); d.append(...s); $("list").append(d); }
      const f = document.createElement("div"); f.className = "small"; f.textContent = "The map's own chances, before the certainty is corrected for how often such answers are right"; $("list").append(f);
    } catch (e) { say("No answer for that one", e.message, "", true); $("pick").hidden = false; $("hint").textContent = "or drop one here"; }
    clearInterval(turn); busy = false; $("file").disabled = false; $("file").value = ""; $("again").hidden = $("photo").hidden;
  }

  $("file").onchange = (e) => ask(e.target.files[0]); $("again").onclick = () => $("file").click();
  const d = $("drop"); for (const n of ["dragenter", "dragover"]) d.addEventListener(n, (e) => { e.preventDefault(); d.classList.add("over"); });
  for (const n of ["dragleave", "drop"]) d.addEventListener(n, (e) => { e.preventDefault(); d.classList.remove("over"); });
  d.addEventListener("drop", (e) => ask(e.dataTransfer.files[0]));
  addEventListener("resize", () => view && globe.draw(view)); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => view && globe.draw(view));
  try { land = await (await fetch("land")).json(); } catch (e) { land = []; }
  if (!busy) rest();
})();
