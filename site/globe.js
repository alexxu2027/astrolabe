// The globe both pages draw: country outlines, hexagons standing taller where a photo is likelier to be from.
// const g = Globe(canvas, outlines, rings, css); g.draw(view); view = { h, lat, lon, zoom, full, truth }
window.Globe = function (gc, outlines, rings, css) {
  const g2 = gc.getContext("2d"), rad = Math.PI / 180, TILT = 38;
  const clamp = (x) => Math.max(0, Math.min(1, x)), ease = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
  const xyz = (lon, lat) => [Math.cos(lat * rad) * Math.cos(lon * rad), Math.cos(lat * rad) * Math.sin(lon * rad), Math.sin(lat * rad)];
  const line = (a) => { const o = []; for (let i = 0; i < a.length; i += 2) o.push(xyz(a[i], a[i + 1])); return o; };
  const land = outlines.map(line);
  const hexes = rings.map((r) => { const q = line(r), m = [0, 1, 2].map((k) => q.reduce((s, p) => s + p[k], 0) / q.length), n = Math.hypot(...m); return { q, m: m.map((v) => v / n) }; });
  const empty = () => ({ h: new Float32Array(hexes.length), lat: 12, lon: -40, zoom: 0.95, truth: 0, full: 1 });
  function drawGlobe(v) {
    const r = gc.parentElement.getBoundingClientRect(), k = window.devicePixelRatio || 1, w = r.width, h = r.height;
    if (gc.width !== Math.round(w * k) || gc.height !== Math.round(h * k)) { gc.width = Math.round(w * k); gc.height = Math.round(h * k); }
    g2.setTransform(k, 0, 0, k, 0, 0); g2.clearRect(0, 0, w, h);
    const t = ease((v.zoom - 0.95) / 1.1), tilt = TILT * t, R = Math.min(w, h) * 0.46 * v.zoom, cx = w / 2, cy = h * (0.5 + 0.12 * t) + R * Math.sin(tilt * rad);
    const b = (v.lat - tilt) * rad, l = v.lon * rad, sb = Math.sin(b), cb = Math.cos(b), sl = Math.sin(l), cl = Math.cos(l);
    const turn = (p) => { const x = p[0] * cl + p[1] * sl, y = -p[0] * sl + p[1] * cl; return [y, p[2] * cb - x * sb, x * cb + p[2] * sb]; };
    g2.fillStyle = css("--sea"); g2.beginPath(); g2.arc(cx, cy, R, 0, 7); g2.fill();
    g2.fillStyle = css("--land"); g2.strokeStyle = css("--edge"); g2.lineWidth = 0.7;
    for (const o of land) { let seen = false; const q = o.map((p) => { const a = turn(p); if (a[2] > 0) { seen = true; return a; } const n = Math.hypot(a[0], a[1]) || 1; return [a[0] / n, a[1] / n, 0]; });
      if (!seen) continue; g2.beginPath(); q.forEach((a, i) => g2[i ? "lineTo" : "moveTo"](cx + R * a[0], cy - R * a[1])); g2.closePath(); g2.fill(); g2.stroke(); }
    const tall = h * 0.34 / R, up = [], hc = css("--hex"), hs = css("--hexside");
    hexes.forEach((x, i) => { if (v.h[i] > 1e-5) { const m = turn(x.m); if (m[2] > 0.02) up.push([m[1], i]); } });
    up.sort((a, c) => c[0] - a[0]); // far ones (higher on the screen) first
    for (const [, i] of up) { const q = hexes[i].q.map(turn), s = 1 + tall * Math.sqrt(Math.min(1.2, v.h[i] / v.full)), at = (a, m) => [cx + R * a[0] * m, cy - R * a[1] * m];
      g2.globalAlpha = 0.35 + 0.6 * Math.sqrt(Math.min(1.2, v.h[i] / v.full)); g2.fillStyle = hs;
      for (let j = 0; j < q.length; j++) { const a = q[j], c = q[(j + 1) % q.length]; if ((a[1] + c[1]) / 2 > turn(hexes[i].m)[1]) continue; g2.beginPath(); g2.moveTo(...at(a, 1)); g2.lineTo(...at(c, 1)); g2.lineTo(...at(c, s)); g2.lineTo(...at(a, s)); g2.fill(); }
      g2.fillStyle = hc; g2.beginPath(); q.forEach((a, j) => g2[j ? "lineTo" : "moveTo"](...at(a, s))); g2.closePath(); g2.fill(); }
    g2.globalAlpha = 1;
    if (v.truth > 0.01) { const a = turn(xyz(v.spot[0], v.spot[1])), x = cx + R * a[0], y = cy - R * a[1]; g2.globalAlpha = v.truth; g2.strokeStyle = css("--ink"); g2.fillStyle = css("--ink"); g2.lineWidth = 1.5;
      g2.beginPath(); g2.moveTo(x, y); g2.lineTo(x + 46, y + 40); g2.stroke(); g2.beginPath(); g2.arc(x, y, 5, 0, 7); g2.fill(); g2.strokeStyle = css("--panel"); g2.lineWidth = 2; g2.stroke();
      g2.font = "600 14px system-ui,sans-serif"; g2.fillText("True location", x + 50, y + 46); g2.globalAlpha = 1; }
    if (v.zoom > 1.5) { g2.font = "12px system-ui,sans-serif"; g2.fillStyle = css("--soft"); g2.fillText("Heights are softened (square root) so small chances show", 12, h - 12); }
  }
  const blend = (a, c, u) => { let d = ((c.lon - a.lon + 540) % 360) - 180; const h = new Float32Array(hexes.length); for (let i = 0; i < h.length; i++) h[i] = a.h[i] + (c.h[i] - a.h[i]) * u;
    return { ...c, h, lat: a.lat + (c.lat - a.lat) * u, lon: a.lon + d * u, zoom: a.zoom + (c.zoom - a.zoom) * u, truth: a.truth + (c.truth - a.truth) * u, full: a.full + (c.full - a.full) * u }; };
  return { draw: drawGlobe, blend, empty, ease };
};
