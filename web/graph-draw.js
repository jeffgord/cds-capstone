// Drawing for the book graph page, on D3 (web/vendor/). GraphView is the big map, drawn on a canvas
// (3,473 dots stay fast), with d3-zoom for zoom, pan and pinch, animated moves between layouts, class labels
// on clusters, language shapes, and a labelled focus mode. It doesn't know about the page; graph.js feeds it
// positions, neighbor lists, colors and shapes.

const TAU = 2 * Math.PI;
const MORPH_MS = 900;
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
// Two shapes D3 doesn't have, in its symbol-type format: draw(context, area), centered on 0,0. (A hexagon
// was tried first: at map size it reads as a circle.)
const symbolBar = { // a wide, flat bar, 2.5 times as wide as it is tall
  draw(ctx, area) {
    const hh = Math.sqrt(area / 10); // a bar of 5hh by 2hh has area 10hh^2
    ctx.rect(-2.5 * hh, -hh, 5 * hh, 2 * hh);
  },
};
const symbolHourglass = { // two triangles meeting at their tips
  draw(ctx, area) {
    const h = Math.sqrt(area / 2); // two triangles of base 2h and height h make 2h^2, the same area as the others
    ctx.moveTo(-h, -h); ctx.lineTo(h, -h); ctx.lineTo(-h, h); ctx.lineTo(h, h); ctx.closePath();
  },
};
// Shapes for a second category (language), when the page turns them on.
const SHAPES = [d3.symbolCircle, d3.symbolSquare, d3.symbolTriangle, d3.symbolDiamond, d3.symbolCross,
  d3.symbolStar, d3.symbolWye, "triangle-down", symbolBar, symbolHourglass];
const SHAPE_R = 3.6; // with shapes on, dots grow to at least this radius on a full-width map (scaled down on
// narrower ones, where 3,473 bigger marks would cover the whole map), so the shapes stay tellable apart

// SVG path for shape s at a given area, centered on 0,0 (also used by the page's legend).
function shapePath(s, area) {
  const down = SHAPES[s] === "triangle-down";
  const path = d3.symbol(down ? d3.symbolTriangle : SHAPES[s], area)();
  return down ? path.replace(/(-?[\d.]+),(-?[\d.]+)/g, (_, x, y) => `${x},${-y}`) : path;
}

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

class GraphView {
  // opts: colorOf(i), shapeOf(i) (index into SHAPES, or -1 for plain dots), classOf(i), titleOf(i), classLabel(code), matches(i) -> bool (search),
  //       langOf(i), onHover(i, event), onSelect(i), linkedState() -> {hover, selected, highlight, lang}
  constructor(canvas, opts) {
    this.canvas = canvas;
    this.opts = opts;
    this.pos = null; // Float32Array [x0, y0, x1, y1, ...] in 0..1000
    this.nb = [];
    this.t = d3.zoomIdentity;
    this.layoutId = 0; // bumped whenever positions change, so cached label spots know they're stale
    this.zoom = d3.zoom().scaleExtent([0.6, 14]).on("zoom", (e) => {
      this.t = e.transform;
      this.requestDraw();
    });
    d3.select(canvas).call(this.zoom);
    this.bindPointer();
    new ResizeObserver(() => this.requestDraw()).observe(canvas);
  }

  // At most one redraw per screen frame: mouse moves and wheel events can fire several times per frame.
  requestDraw() {
    this.frame ||= requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  setData(pos, nb, animate) {
    const next = Float32Array.from(pos.flat());
    this.nb = nb;
    this.timer?.stop();
    this.layoutId++;
    if (!this.pos || !animate || REDUCED_MOTION) {
      this.pos = next;
      this.draw();
      return;
    }
    const from = this.pos.slice();
    this.morphing = true; // class labels wait until the dots land
    this.timer = d3.timer((elapsed) => {
      const e = d3.easeCubicInOut(Math.min(1, elapsed / MORPH_MS));
      for (let i = 0; i < next.length; i++) this.pos[i] = from[i] + (next[i] - from[i]) * e;
      if (elapsed >= MORPH_MS) {
        this.timer.stop();
        this.morphing = false;
      }
      this.draw();
    });
  }

  // ---- geometry ----
  size() {
    const ratio = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (this.canvas.width !== Math.round(w * ratio)) this.canvas.width = Math.round(w * ratio);
    if (this.canvas.height !== Math.round(h * ratio)) this.canvas.height = Math.round(h * ratio);
    return { w, h, ratio };
  }

  // Layouts are 0..1000 on both axes, stretched to fill the canvas; the top pad leaves room for the caption.
  base(i, w, h) {
    return [24 + (this.pos[2 * i] / 1000) * (w - 48), 64 + (this.pos[2 * i + 1] / 1000) * (h - 88)];
  }

  toScreen(i, w, h) {
    return this.t.apply(this.base(i, w, h));
  }

  nearest(px, py) {
    if (!this.pos) return -1;
    const { w, h } = this.size();
    let best = -1;
    let bestD = 100; // within 10px
    for (let i = 0; i < this.pos.length / 2; i++) {
      const [x, y] = this.toScreen(i, w, h);
      const d = (x - px) ** 2 + (y - py) ** 2;
      if (d < bestD) [best, bestD] = [i, d];
    }
    return best;
  }

  zoomBy(factor) {
    d3.select(this.canvas).transition().duration(250).call(this.zoom.scaleBy, factor);
  }

  reset() {
    d3.select(this.canvas).transition().duration(500).call(this.zoom.transform, d3.zoomIdentity);
  }

  // Flies to one book, zoomed in enough to read its neighborhood.
  focusOn(i) {
    if (!this.pos) return;
    const { w, h } = this.size();
    const [x, y] = this.base(i, w, h);
    const k = Math.max(this.t.k, 2.5);
    const target = d3.zoomIdentity.translate(w / 2, h / 2).scale(k).translate(-x, -y);
    d3.select(this.canvas).transition().duration(REDUCED_MOTION ? 0 : 750).call(this.zoom.transform, target);
  }

  // Hover and click; d3-zoom already handles drag, wheel and pinch, and swallows the click after a drag.
  bindPointer() {
    const c = this.canvas;
    const at = (e) => {
      const r = c.getBoundingClientRect();
      return this.nearest(e.clientX - r.left, e.clientY - r.top);
    };
    c.addEventListener("pointermove", (e) => {
      const i = at(e);
      c.style.cursor = i >= 0 ? "pointer" : "grab";
      this.opts.onHover(i, e);
    });
    c.addEventListener("pointerleave", (e) => this.opts.onHover(-1, e));
    c.addEventListener("click", (e) => this.opts.onSelect(at(e)));
  }

  // ---- drawing ----
  draw() {
    if (!this.pos || !this.canvas.clientWidth) return;
    const { w, h, ratio } = this.size();
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const n = this.pos.length / 2;
    const pts = Array.from({ length: n }, (_, i) => this.toScreen(i, w, h));
    const { hover, selected, highlight, lang } = this.opts.linkedState();
    const focus = selected >= 0 ? selected : hover;
    const near = new Set(focus >= 0 ? [focus, ...this.nb[focus]] : []);
    const lit = (i) => (!highlight || this.opts.classOf(i) === highlight) && (!lang || this.opts.langOf(i) === lang)
      && this.opts.matches(i);
    const dimmed = (i) => (selected >= 0 ? !near.has(i) : !lit(i));

    // Faint links to each book's 3 closest, so clusters read as connected without a hairball.
    ctx.lineWidth = 0.6;
    ctx.strokeStyle = css("--graph-edge");
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      if (dimmed(i)) continue;
      for (const j of this.nb[i].slice(0, 3)) {
        ctx.moveTo(...pts[i]);
        ctx.lineTo(...pts[j]);
      }
    }
    ctx.stroke();

    const shapes = n && this.opts.shapeOf(0) >= 0;
    const r = Math.max(shapes ? SHAPE_R * Math.min(1, w / 900) : 0, Math.min(5, 2.4 * Math.sqrt(this.t.k)));
    for (let i = 0; i < n; i++) {
      ctx.globalAlpha = dimmed(i) ? 0.12 : 0.92;
      ctx.fillStyle = this.opts.colorOf(i);
      this.mark(ctx, pts[i], r, i);
    }
    ctx.globalAlpha = 1;

    if (focus >= 0) this.drawFocus(ctx, pts, focus, r);
    else if (!this.morphing) this.drawClassLabels(ctx, w, h, highlight);
    if (selected >= 0 && hover >= 0 && hover !== selected) { // a book hovered in the side panel's list
      ctx.strokeStyle = css("--ink");
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(...pts[hover], r + 6, 0, TAU);
      ctx.stroke();
    }
  }

  // Fills (and, with stroke, outlines) book i at x, y: its shape when shapes are on, else a circle. A shape
  // is built once per size and moved into place, since making 3,473 new paths per redraw is slow.
  mark(ctx, [x, y], r, i, stroke = false) {
    const s = this.opts.shapeOf(i);
    if (s <= 0) {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, TAU);
      ctx.fill();
      if (stroke) ctx.stroke();
      return;
    }
    const key = `${s}:${r}`;
    this.shapes ||= {};
    this.shapes[key] ||= new Path2D(shapePath(s, Math.PI * r * r * 1.15)); // about a circle's ink
    ctx.translate(x, y);
    ctx.fill(this.shapes[key]);
    if (stroke) ctx.stroke(this.shapes[key]);
    ctx.translate(-x, -y);
  }

  // Names every class where its books cluster most densely (the spot with the most of its books within a
  // small radius), so the grey classes are named too. A label that would overlap another moves below or
  // further out; only when all four spots are taken is it left off.
  drawClassLabels(ctx, w, h, highlight) {
    const placed = [];
    ctx.font = "700 12px 'Open Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const { text, x, y } of this.classSpots(w, h, highlight)) {
      const [mx, my] = this.t.apply([x, y]);
      const half = ctx.measureText(text).width / 2 + 4;
      if (mx < 0 || mx > w || my < 0 || my > h) continue;
      const cx = Math.min(Math.max(mx, half), w - half); // keep the whole label on the canvas
      // Just above the cluster; when another label is there, below it, then a step further out each way
      for (const dy of [-14, 14, -32, 32]) {
        const cy = my + dy;
        const box = [cx - half, cy - 9, 2 * half, 18];
        if (cy < 9 || cy > h - 9 || placed.some((b) => overlaps(b, box))) continue;
        placed.push(box);
        label(ctx, text, cx, cy, css("--ink"), css("--page"));
        break;
      }
    }
  }

  // Each class's densest spot, in unzoomed coordinates, biggest class first. Finding it compares every book
  // with every book of its class (millions of distances for 3,473 books), so it's cached per layout, canvas
  // size and highlight; zooming and panning only move the cached spots.
  classSpots(w, h, highlight) {
    const key = `${this.layoutId}|${w}x${h}|${highlight}`;
    if (this.spots?.key === key) return this.spots.list;
    const groups = {};
    for (let i = 0; i < this.pos.length / 2; i++) {
      const c = this.opts.classOf(i);
      if (c && (!highlight || c === highlight)) (groups[c] ||= []).push(this.base(i, w, h));
    }
    const radius = Math.min(w, h) * 0.07;
    const list = [];
    for (const [c, ps] of Object.entries(groups).sort((a, b) => b[1].length - a[1].length)) {
      let best = [];
      for (const p of ps) {
        const near = ps.filter((q) => (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < radius * radius);
        if (near.length > best.length) best = near;
      }
      list.push({ text: this.opts.classLabel(c), x: best.reduce((t, p) => t + p[0], 0) / best.length,
                  y: best.reduce((t, p) => t + p[1], 0) / best.length });
    }
    this.spots = { key, list };
    return list;
  }

  // A book and its 10 closest: links, rings and titles that don't overlap or run off the canvas.
  drawFocus(ctx, pts, focus, r) {
    const halo = css("--page");
    ctx.strokeStyle = css("--accent");
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (const j of this.nb[focus]) {
      ctx.moveTo(...pts[focus]);
      ctx.lineTo(...pts[j]);
    }
    ctx.stroke();
    for (const j of [...this.nb[focus], focus]) {
      ctx.fillStyle = this.opts.colorOf(j);
      ctx.strokeStyle = j === focus ? css("--ink") : halo;
      ctx.lineWidth = j === focus ? 2.5 : 1.5;
      this.mark(ctx, pts[j], j === focus ? r + 4 : r + 1.5, j, true);
    }
    const { w, h } = this.size();
    const placed = [];
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const j of [focus, ...this.nb[focus]]) {
      ctx.font = j === focus ? "700 13px 'Open Sans', sans-serif" : "12px 'Open Sans', sans-serif";
      const text = shorten(this.opts.titleOf(j), j === focus ? 60 : 38);
      const [x, y] = pts[j];
      const tw = ctx.measureText(text).width;
      const spots = [[x + r + 6, y], [x - r - 6 - tw, y], [x - tw / 2, y - 14], [x - tw / 2, y + 14]];
      for (const [lx, ly] of spots) {
        const box = [lx - 2, ly - 8, tw + 4, 16];
        if (box[0] < 0 || box[0] + box[2] > w || box[1] < 0 || box[1] + box[3] > h) continue;
        if (placed.some((b) => overlaps(b, box))) continue;
        placed.push(box);
        label(ctx, text, lx, ly, css(j === focus ? "--ink" : "--ink-2"), halo);
        break;
      }
    }
  }
}

function label(ctx, text, x, y, color, halo) {
  ctx.lineWidth = 4;
  ctx.lineJoin = "round";
  ctx.strokeStyle = halo;
  ctx.strokeText(text, x, y);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
}

function overlaps(a, b) {
  return a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
}

function shorten(text, max) {
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
}

window.GraphView = GraphView;
window.shapePath = shapePath;
