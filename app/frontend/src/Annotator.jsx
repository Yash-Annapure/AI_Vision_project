import { useCallback, useEffect, useRef, useState } from "react";
import { api, goodUrl, imageUrl, typeColor } from "./api.js";
import { aiMode, DeleteImages, go, guard } from "./App.jsx";
import { Tour } from "./tour.jsx";

const pts = (poly) => poly.map(([x, y]) => `${x},${y}`).join(" ");
const NO_ANOMALY = "No anomalies found. Small or faint defects can still be missed.";
const EMPTY = { polygons: [], clicks: [], box: null, smaller: false, bigger: false };
const GREY = "#9aa0a6"; // hidden objects, wherever they show
const DOCK = 120; // px at the bottom of the stage kept for the floating dock and its options bar when fitting the image
const MAX_ZOOM = 40; // 40 screen px per image pixel: pixel-level work on tiny defects (a viewer's 2x would be too little)
// tools in the dock: [key, name, shortcut, what the options bar says, needs AI]
const TOOLS = [
  ["hand", "Hand", "H", "Drag to move the image · scroll to zoom · Space pans with any tool"],
  ["click", "Click", "C", "Click an object · click the next one for another · Shift+click adds a separate piece · right click removes", true],
  ["box", "Box", "B", "Drag a box · click adds a missed part · a new box over it redraws it", true],
  ["erase", "Erase", "E", "Paint over outlines to remove those parts", true],
  ["polygon", "Polygon", "P", "Click points · click the first point to close"],
];
const TOOL_HINT = Object.fromEntries(TOOLS.map((t) => [t[0], t[3]]));
// line icons drawn for the dock (24 px grid, stroke follows the text colour); no icon library needed
const ICONS = {
  hand: '<path d="M8 13V6.5a1.5 1.5 0 0 1 3 0V12M11 11.5V5a1.5 1.5 0 0 1 3 0v6.5M14 11.5V7a1.5 1.5 0 0 1 3 0v7a6 6 0 0 1-6 6h-.6a5.5 5.5 0 0 1-4.5-2.4L3.6 14a1.5 1.5 0 0 1 2.4-1.8L8 14.5"/>',
  click: '<path d="M5 3l6.5 16 2.3-6.7L20.5 10z"/>',
  box: '<rect x="4" y="5" width="16" height="14" rx="1" stroke-dasharray="3 2.5"/><rect x="2.5" y="3.5" width="3" height="3"/><rect x="18.5" y="17.5" width="3" height="3"/>',
  erase: '<path d="M7 20h11"/><path d="M5.6 13.4l7.1-7.1a2 2 0 0 1 2.8 0l3.2 3.2a2 2 0 0 1 0 2.8L12 19H8.4l-2.8-2.8a2 2 0 0 1 0-2.8z"/><path d="M9.5 9.5l5 5"/>',
  polygon: '<path d="M5 18L4 8l8-5 8 6-3 10z"/><circle cx="5" cy="18" r="1.4" fill="currentColor"/><circle cx="12" cy="3" r="1.4" fill="currentColor"/><circle cx="20" cy="9" r="1.4" fill="currentColor"/>',
  undo: '<path d="M9 14L4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>',
  clear: '<path d="M6 6l12 12M18 6L6 18"/>',
  fit: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  ai: '<path d="M11 3l1.7 4.8L17.5 9.5l-4.8 1.7L11 16l-1.7-4.8L4.5 9.5l4.8-1.7z"/><path d="M18.5 14l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
};
const Icon = ({ k }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" dangerouslySetInnerHTML={{ __html: ICONS[k] }} />
);
const lastProject = {}; // project data per id, kept between images: paging shows the next image at once, no Loading page
const carried = { text: "" }; // a notice for the next image's screen (Done moves on, and the screen is a new one)
// the project page hands a project (with its running timed test) to this screen before opening it
export const remember = (pid, p) => (lastProject[pid] = p);

// the timed test's chip in the header: which test image, which mode, the active time on this image
function TestClock({ test, slot, ms, paused }) {
  const k = test.images.findIndex((i) => i.id === slot.id) + 1;
  const s = Math.floor(ms / 1000);
  return (
    <div className={`testclock ${slot.mode}`} role="timer" title={`Timed test: ${slot.mode === "ai" ? "AI assistance on" : "AI off, manual drawing"} for this image${slot.warmup ? "; a warm-up, not counted" : ""}. The clock counts active time: after ${test.idle} s without input it pauses and drops those ${test.idle} s; a hidden tab doesn't count.`}>
      Timed test · {k} of {test.images.length} · <b>{slot.mode === "ai" ? "AI assisted" : "Manual"}</b>
      {slot.warmup && " · warm-up"} · {Math.floor(s / 60)}:{String(s % 60).padStart(2, "0")}
      {paused && " · paused"}
    </div>
  );
}
// the shortcut list in the side panel (folded away; the keys themselves are handled in the keydown listener below)
const KEYS = [
  [["Enter"], "save"],
  [["N"], "done, next image"],
  [["1–9"], "pick a label"],
  [["Tab"], "bigger outline"],
  [["Shift", "Tab"], "smaller outline"],
  [["Esc"], "clear this object"],
  [["Ctrl", "Z"], "undo"],
  [["Shift", "click"], "add a separate piece to this object"],
  [["Alt", "click"], "remove (like right click)"],
  [["C"], "click tool"],
  [["B"], "box tool"],
  [["E"], "eraser"],
  [["[", "]"], "brush size"],
  [["P"], "polygon tool"],
  [["H"], "hand (move the image)"],
  [["Space"], "hold and drag to pan"],
  [["+", "−"], "zoom (or scroll)"],
  [["F"], "fit the image"],
];
// the eraser's cursor: a ring the size of the brush (radius r screen px), white and black so it shows on any image
const brushCursor = (r) =>
  `url("data:image/svg+xml,${encodeURIComponent(
    `<svg xmlns='http://www.w3.org/2000/svg' width='${2 * r + 2}' height='${2 * r + 2}'><circle cx='${r + 1}' cy='${r + 1}' r='${r}' fill='none' stroke='white'/><circle cx='${r + 1}' cy='${r + 1}' r='${r - 1}' fill='none' stroke='black'/></svg>`
  )}") ${r + 1} ${r + 1}, crosshair`;
// how objects are drawn: any mix of box, outline and fill (View panel), remembered in this browser
const SHOW = { box: true, outline: true, fill: true };
const loadShow = () => {
  try {
    return { ...SHOW, ...JSON.parse(localStorage.getItem("show") || "{}") };
  } catch {
    return SHOW;
  }
};

// overlap of two boxes [x0, y0, x1, y1]: shared area / combined area (IoU)
const overlap = (p, q) => {
  const i = Math.max(0, Math.min(p[2], q[2]) - Math.max(p[0], q[0])) * Math.max(0, Math.min(p[3], q[3]) - Math.max(p[1], q[1]));
  return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i || 1);
};
const bounds = (polys) => {
  const xy = polys.flat();
  return xy.length ? [Math.min(...xy.map((p) => p[0])), Math.min(...xy.map((p) => p[1])), Math.max(...xy.map((p) => p[0])), Math.max(...xy.map((p) => p[1]))] : null;
};

// hot: the row under the mouse (drawn thick); faded: another row is under the mouse. The tags are drawn separately, above every shape.
function Shape({ polys, color, show, fill = 0.25, dash, hot, faded }) {
  const b = bounds(polys);
  const w = hot ? 4 : 2;
  return (
    <g opacity={faded ? 0.15 : 1}>
      {(show.outline || show.fill) &&
        polys.map((pl, j) => (
          <polygon key={j} points={pts(pl)} fill={show.fill ? color : "none"} fillOpacity={fill} stroke={show.outline ? color : "none"} strokeDasharray={dash} strokeWidth={w} vectorEffect="non-scaling-stroke" />
        ))}
      {show.box && b && <rect x={b[0]} y={b[1]} width={b[2] - b[0]} height={b[3] - b[1]} fill="none" stroke={color} strokeDasharray={dash} strokeWidth={w - 0.5} vectorEffect="non-scaling-stroke" />}
    </g>
  );
}

// a label tag as a filled chip above the object's top-left corner (inside it at the image's top edge), so the text
// stays readable on any photo; black or white text, whichever contrasts more with the label colour
function Chip({ x, y, text, color, size, s }) {
  const pad = 3 / s,
    h = size + 2 * pad,
    top = y - h < 0 ? y : y - h;
  return (
    <>
      <rect x={x} y={top} width={text.length * size * 0.62 + 2 * pad} height={h} rx={2 / s} fill={color} />
      <text x={x + pad} y={top + h - pad - size * 0.18} fontSize={size} fill={ink(color)}>
        {text}
      </text>
    </>
  );
}
const ink = (hex) => {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.179 ? "#000" : "#fff"; // WCAG relative luminance
};

// car 1, car 2, ... by position, for proposals (not saved yet); saved objects carry permanent numbers from the server
const numbered = (names) => {
  const n = {};
  return names.map((t) => `${t} ${(n[t] = (n[t] || 0) + 1)}`);
};

export default function Annotator({ pid, iid }) {
  const [project, setProject] = useState(() => lastProject[pid] || null); // drawn at once from the last image's data, refreshed below
  // a running timed test decides AI off or on for each of its images (the project page hands the test to this screen
  // before it opens, so the right mode holds from the first moment); other images follow the project's setting
  const test = project?.test?.status === "running" ? project.test : null;
  const slot = test?.images.find((i) => i.id === iid) || null;
  const ai = slot ? slot.mode === "ai" : aiMode(pid);
  const [anns, setAnns] = useState([]);
  const [outline, setOutline] = useState(EMPTY); // layer 1's outline of the object being annotated
  const [poly, setPoly] = useState([]); // manual polygon (AI off, or the polygon tool)
  const [closed, setClosed] = useState(false);
  const [tool, setTool] = useState(ai ? "click" : "polygon");
  // opened straight from a link, the test's mode is known only once the project loads: drop an AI tool picked before
  useEffect(() => {
    if (!ai && TOOLS.find((t) => t[0] === tool)?.[4]) setTool("polygon");
  }, [ai]);
  const [sugg, setSugg] = useState(null); // layer 3: { ranked, preselect }
  const [type, setType] = useState("");
  const [l2, setL2] = useState(null); // layer 2: { ready, flagged, glow, golden } or { ready: false, status }
  const [showGlow, setShowGlow] = useState(true);
  const [flip, setFlip] = useState(false); // hold S: the most similar normal image instead of this one (inspection)
  const [view, setView] = useState({ s: 1, x: 0, y: 0 });
  const [filters, setFilters] = useState({ contrast: 1, brightness: 1, sharpness: 0 });
  const [drag, setDrag] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [removing, setRemoving] = useState(false); // the delete-image dialog (like CVAT's Delete frame)
  // what just happened to saved objects, e.g. "Deleted car 3" with an Undo button next to it; clears itself after 8 s
  const [notice, setNotice] = useState(null); // { text, undo }
  const noticeTimer = useRef(0);
  const tell = (text, undo = false) => {
    setError("");
    setNotice({ text, undo });
    clearTimeout(noticeTimer.current);
    noticeTimer.current = setTimeout(() => setNotice(null), 8000);
  };
  useEffect(() => {
    if (carried.text) tell(carried.text); // "Image 3 done and saved", said on the next image's screen
    carried.text = "";
  }, []);
  const [newType, setNewType] = useState("");
  const [proposed, setProposed] = useState([]); // outlines from the learning loop or found from label names, to accept or reject
  const [pending, setPending] = useState([]); // earlier outlines waiting for the label: draw many boxes, label once
  const [show, setShow] = useState(loadShow);
  const toggleShow = (n) =>
    setShow((s) => {
      const v = { ...s, [n]: !s[n] };
      try {
        localStorage.setItem("show", JSON.stringify(v));
      } catch {}
      return v;
    });
  const stage = useRef(null);
  const svg = useRef(null);
  const space = useRef(false);
  const picked = useRef(false); // the person chose a type themselves: later suggestions don't overwrite it
  const asked = useRef(0); // ignore suggestions that arrive after a newer request
  const t = useRef({ opened: Date.now(), last: Date.now(), clicks: 0, total: 0 });
  // active time (timed test): visible-tab time since the last mouse or keyboard input waits in `pend`; the next input
  // adds it, and `idle` seconds (30) without input drop it whole, as Toggl's idle detection discards the idle stretch,
  // so a break or another tab doesn't count, while a short wait for the AI does
  const idleMs = (test?.idle || 30) * 1000;
  const act = useRef({ ms: 0, pend: 0, input: Date.now(), tick: Date.now(), atSave: 0 });
  const commit = () => {
    act.current.ms += act.current.pend;
    act.current.pend = 0;
  };
  const [, setTick] = useState(0);
  useEffect(() => {
    const poke = () => {
      commit();
      act.current.input = Date.now();
    };
    const kinds = ["pointerdown", "pointermove", "keydown", "wheel"];
    kinds.forEach((k) => window.addEventListener(k, poke, { passive: true }));
    const clock = setInterval(() => {
      const a = act.current;
      const now = Date.now();
      if (document.visibilityState === "visible") a.pend += now - a.tick;
      if (now - a.input >= idleMs) a.pend = 0;
      a.tick = now;
      if (slot) setTick((x) => x + 1); // the timer on screen
    }, 1000);
    return () => {
      kinds.forEach((k) => window.removeEventListener(k, poke));
      clearInterval(clock);
    };
  }, [idleMs, !!slot]);
  const activeSince = () => {
    commit(); // a save or Done follows an input, so the time waiting in pend was work
    const s = (act.current.ms - act.current.atSave) / 1000;
    act.current.atSave = act.current.ms;
    return s;
  };
  const inTest = slot ? test.id : undefined; // sent with saves, rejects and Done, so the report finds them
  const img = project?.images.find((i) => i.id === iid);
  const base = `/projects/${pid}/images/${iid}`;
  const [hot, setHot] = useState(null); // the list row under the mouse: "a<id>" saved, "p<j>" proposed
  const annTag = anns.map((a) => `${a.type} ${a.num ?? "?"}`), propTag = numbered(proposed.map((p) => p.label)); // saved: permanent numbers (a delete leaves a gap)
  const lit = [...anns.map((a) => `a${a.id}`), ...proposed.map((_, j) => `p${j}`)].includes(hot) ? hot : null; // a deleted row fades nothing
  const look = (k) => ({ onMouseEnter: () => setHot(k), onMouseLeave: () => setHot(null) });
  const [brush, setBrush] = useState(10); // eraser radius in screen pixels ([ and ]); zoom in to erase finer
  const sizeBrush = (f) => setBrush((b) => Math.round(Math.min(60, Math.max(3, b * f))));
  const [hidden, setHidden] = useState(new Set()); // saved objects hidden from the image, e.g. to see what's under them; hovering the row still shows it
  const hideAll = (ids, on) =>
    setHidden((h) => {
      const n = new Set(h);
      ids.forEach((id) => (on ? n.add(id) : n.delete(id)));
      return n;
    });
  const toggleHide = (id) => hideAll([id], !hidden.has(id));
  const tint = (a) => (hidden.has(a.id) ? GREY : color(a.type)); // grey for a hidden object, on the image and in the list

  useEffect(() => {
    api.get(`/projects/${pid}`).then(setProject).catch((e) => setError(e.message));
    api.get(`${base}/annotations`).then(setAnns);
    if (ai) {
      api.post(`${base}/open`).catch(() => {}); // SAM reads the whole image ahead, so later clicks don't wait for it
      api.get(`${base}/layer2`).then(setL2).catch(() => setL2(null));
      api.get(`${base}/proposals`).then((r) => setProposed(r.proposals || [])).catch(() => {});
    }
    return () => {
      api.post(`${base}/outline/reset`).catch(() => {});
    };
  }, [pid, iid]);

  useEffect(() => {
    if (project) lastProject[pid] = project; // every change (a label added here, the refresh) carries over to the next image
  }, [pid, project]);

  // View limits, after the deep-zoom viewer conventions (OpenSeadragon's constraints, set stricter on request): no zooming
  // out past "fit"; the image never leaves the view, checked while dragging, not snapped back after: centred along an
  // axis where it is smaller than the view, its edges never inside the view where it is larger. The view's bottom is the
  // top of the dock, so the image fits above the dock and its lowest part can always be scrolled up into sight.
  const clampView = (v) => {
    if (!img || !stage.current) return v;
    const r = stage.current.getBoundingClientRect();
    const h = r.height - DOCK;
    const s = Math.min(MAX_ZOOM, Math.max(Math.min(r.width / img.width, h / img.height) * 0.98, v.s));
    const w = img.width * s,
      ih = img.height * s;
    return { s, x: w <= r.width ? (r.width - w) / 2 : Math.min(0, Math.max(r.width - w, v.x)), y: ih <= h ? (h - ih) / 2 : Math.min(0, Math.max(h - ih, v.y)) };
  };
  const setViewIn = (f) => setView((v) => clampView(f(v)));
  const fit = useCallback(() => setViewIn(() => ({ s: 0, x: 0, y: 0 })), [img]); // the smallest zoom allowed is "fit", centred
  useEffect(fit, [fit]);
  useEffect(() => {
    const keep = () => setViewIn((v) => v); // a resized window keeps the image within the new view
    window.addEventListener("resize", keep);
    return () => window.removeEventListener("resize", keep);
  }, [img]);

  // mouse position -> photo pixels, through the zoom and pan
  const toImg = (e) => {
    const p = svg.current.createSVGPoint();
    p.x = e.clientX;
    p.y = e.clientY;
    const q = p.matrixTransform(svg.current.getScreenCTM().inverse());
    return [Math.round(q.x), Math.round(q.y)];
  };

  const call = async (label, fn) => {
    if (busy) return;
    setBusy(label);
    setError("");
    try {
      return await fn();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  const suggest = (polygons) => {
    if (!ai) return;
    const n = ++asked.current;
    api
      .post(`${base}/suggest`, polygons ? { polygons } : {})
      .then((r) => {
        if (n !== asked.current) return;
        setSugg(r);
        if (!picked.current) setType(r.preselect || "");
      })
      .catch((e) => setError(e.message));
  };

  const countClick = () => {
    t.current.clicks++;
    t.current.total++;
  };

  // a click on a separate object starts a new one (the server tells: its outline doesn't touch the current one); the
  // current one then waits for the label like a box does, and Undo right after brings it back. add (Shift+click):
  // always the current object, e.g. the other half of a car behind a tree.
  const addClick = (xy, positive, add = false) =>
    call(positive ? "Outlining…" : "Removing…", async () => {
      const r = await api.post(`${base}/outline/click`, { x: xy[0], y: xy[1], positive, add });
      countClick();
      const c = { x: xy[0], y: xy[1], positive };
      if (r.queued) {
        const waiting = r.queued.polygons;
        waiting.parked = r.queued.id; // what Undo asks the server to bring back
        setPending((p) => [...p, waiting]);
        setOutline({ ...r, clicks: [c] });
        tell("New object: the previous one waits for the label (one Save labels them all). Shift+click adds to the same object instead");
      } else setOutline((o) => ({ ...r, clicks: [...o.clicks, c] }));
      suggest();
    });

  // a box over a new object: the previous one waits for the label (draw many, label once). A box mostly over the object
  // being outlined (overlap > 50%) redraws that object instead of adding a second one; Undo brings the first box back.
  const finishBox = (a, b) =>
    call("Outlining…", async () => {
      const cur = outline.box || bounds(outline.polygons);
      const replace = outline.polygons.length > 0 && !!cur && overlap([Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])], cur) > 0.5;
      const r = await api.post(`${base}/outline/box`, { x0: a[0], y0: a[1], x1: b[0], y1: b[1], replace });
      countClick();
      if (outline.polygons.length && !replace) setPending((p) => [...p, outline.polygons]);
      setOutline({ ...r, clicks: [] });
      if (replace) tell("Redrawn: the new box replaced the one over the same object (Undo brings it back)");
      suggest();
    });

  // right after the first click: SAM's next bigger or smaller candidate (a wheel, or the whole car?)
  const stepMask = (bigger) => {
    if (!(bigger ? outline.bigger : outline.smaller)) return;
    call(bigger ? "Bigger…" : "Smaller…", async () => {
      const r = await api.post(`${base}/outline/step`, { bigger });
      countClick();
      setOutline((o) => ({ ...r, clicks: o.clicks }));
      suggest();
    });
  };

  // eraser, like paint: exactly the painted pixels go. While an object is being outlined it erases from that object
  // (stays out through later clicks); otherwise from every saved object under the brush, hidden ones excepted. Undo restores.
  const busyObject = outline.clicks.length > 0 || !!outline.box;
  const eraseStroke = (points) =>
    call("Erasing…", async () => {
      countClick();
      if (busyObject) {
        const r = await api.post(`${base}/outline/erase`, { points, radius: brush / view.s });
        setOutline((o) => ({ ...r, clicks: o.clicks }));
        return r.polygons.length ? suggest() : setSugg(null);
      }
      const r = await api.post(`${base}/erase`, { points, radius: brush / view.s, skip: [...hidden] });
      if (!r.changed) return setError(`No saved outline under the brush${proposed.length ? " (accept a proposal first to erase from it)" : ""}`);
      setAnns(await api.get(`${base}/annotations`));
      tell(`Erased from ${r.changed} object${r.changed > 1 ? "s" : ""}${r.removed ? `, ${r.removed} removed` : ""}`, true);
    });

  const reset = () => {
    setOutline(EMPTY);
    setPending([]);
    setPoly([]);
    setClosed(false);
    setSugg(null);
    setType("");
    picked.current = false;
    asked.current++;
    t.current.clicks = 0;
  };

  const cancel = () => {
    api.post(`${base}/outline/reset`).catch(() => {});
    reset();
  };

  // the last change to saved objects (a delete or an eraser stroke) undone; also the notice's Undo button
  const undoSaved = () =>
    call("Undoing…", async () => {
      const { restored } = await api.post(`${base}/saved/undo`);
      if (restored) {
        setAnns(await api.get(`${base}/annotations`));
        tell(`Restored ${restored} object${restored > 1 ? "s" : ""}`);
      }
    });
  const undo = () => {
    if (poly.length) {
      setClosed(false);
      return setPoly((p) => p.slice(0, -1));
    }
    const last = pending[pending.length - 1];
    if (outline.steps === 1 && last?.parked) // steps, not clicks: a Tab or an eraser stroke after that click is undone first
      // the click that started this object: back to the previous one, to keep refining it
      return call("Undoing…", async () => {
        const r = await api.post(`${base}/outline/undo`, { restore: last.parked });
        if (!r.restored) return;
        setPending((p) => p.slice(0, -1));
        setOutline({ ...r, clicks: r.points.map(([x, y, positive]) => ({ x, y, positive })) });
        suggest();
      });
    if (!busyObject && pending.length) return setPending((p) => p.slice(0, -1)); // nothing on the current object: drop the last box
    // a delete or eraser stroke on saved objects is undone only while its notice shows (an undo window, like "Undo
    // send"): Undo past the start of the object being drawn must not bring back objects deleted minutes ago
    if (!busyObject) return notice?.undo ? undoSaved() : undefined;
    call("Undoing…", async () => {
      const r = await api.post(`${base}/outline/undo`);
      setOutline((o) => ({ ...r, clicks: o.clicks.slice(0, r.clicks) }));
      r.polygons.length ? suggest() : setSugg(null);
    });
  };

  const closePoly = () => {
    if (poly.length < 3) return;
    setClosed(true);
    suggest([poly]);
  };

  const shape = closed ? poly.length >= 3 : outline.polygons.length > 0;
  // the label: one passed in, else the chosen one, else a name typed in New label but not added yet (asked 2026-11-30:
  // typing a new name and pressing Save said "Choose a label"); the server adds a new name to the project when it saves
  const save = (label) => {
    const name = (typeof label === "string" && label) || type || newType.trim();
    if (!shape && !pending.length) return setError(closed || tool !== "polygon" ? "Outline an object first" : "Close the shape first (click its first point)");
    if (!name) return setError("Choose a label, or type a new one");
    call("Saving…", async () => {
      const now = Date.now();
      const secs = (now - t.current.last) / 1000 / (pending.length + (shape ? 1 : 0)); // time shared between the objects
      const active = activeSince() / (pending.length + (shape ? 1 : 0)); // active time, shared the same way
      const top = sugg?.ranked?.[0];
      const saved = [];
      if (shape) // first: saving any object ends the server's current outline
        saved.push(
          await api.post(`${base}/annotations`, {
            type: name,
            polygons: closed ? [poly] : null,
            suggested: top && top.score != null ? top.type : null,
            preselected: sugg?.preselect || null,
            mode: ai && !closed ? "ai" : "manual", // a polygon drawn by hand is manual even with AI on (the comparison reads this)
            clicks: t.current.clicks,
            seconds: secs,
            active,
            test: inTest,
          })
        );
      // the waiting boxes get the same label; the suggestion was made for the current object only, so none is logged for them
      for (const polygons of pending) saved.push(await api.post(`${base}/annotations`, { type: name, polygons, mode: "ai", clicks: 1, seconds: secs, active, test: inTest }));
      t.current.last = now;
      keepSaved(saved);
      const redrawn = saved.filter((a) => a.redrawn);
      if (redrawn.length) tell(`Redrawn ${redrawn.map((a) => `${a.type} ${a.num}`).join(", ")}: the new outline replaced the saved one`, true);
      else tell(`✓ Saved ${saved.map((a) => `${a.type} ${a.num}`).join(", ")}`); // it is on disk now: nothing to save by hand
      if (!project.types.includes(name)) setProject((p) => ({ ...p, types: [...p.types, name] }));
      if (name === newType.trim()) setNewType("");
      reset();
    });
  };

  // saved objects into the list: a redrawn one (the same object saved again, same id) replaces its row; proposals
  // for an object now saved (same label, boxes overlapping > 50%) leave the Proposed list
  const keepSaved = (saved) => {
    setAnns((x) => [...x.map((a) => saved.find((s) => s.id === a.id) || a), ...saved.filter((s) => !x.some((a) => a.id === s.id))]);
    setProposed((x) => x.filter((p) => !saved.some((s) => s.type === p.label && overlap(bounds(s.polygons), bounds(p.polygons)) > 0.5)));
  };

  const neighbour = (step) => {
    const list = project?.images || [];
    return list[list.findIndex((i) => i.id === iid) + step];
  };
  // leaving the image with an object still being outlined (or boxes waiting for their label) would drop it silently, and
  // "Done" would mark the image complete, so the learning loop would learn the unsaved object as background
  const unsaved = !!shape || pending.length > 0 || poly.length > 0;
  const leave = (fn) => (unsaved ? setError("Save the object you're outlining first (Enter), or clear it (Esc)") : fn?.());
  // the same while closing or reloading the tab (the browser asks, in its own words: pages may no longer set the text)
  // and on the browser's Back / Forward (App's guard). Only while something is unsaved: MDN advises listening for
  // beforeunload only then (an always-on prompt would be a false alarm nearly every time)
  useEffect(() => {
    if (!unsaved) return;
    const ask = (e) => {
      e.preventDefault();
      e.returnValue = "";
    };
    guard.unsaved = () => leave();
    window.addEventListener("beforeunload", ask);
    return () => {
      guard.unsaved = null;
      window.removeEventListener("beforeunload", ask);
    };
  }, [unsaved]);
  const mark = (finished) => setProject((x) => ({ ...x, images: x.images.map((i) => (i.id === iid ? { ...i, done: finished } : i)) }));
  const done = () =>
    leave(() => call("…", async () => {
      const wall = (Date.now() - t.current.opened) / 1000;
      commit();
      await api.post(`${base}/done`, { seconds: wall, wall, active: act.current.ms / 1000, mode: ai ? "ai" : "manual", clicks: t.current.total, test: inTest });
      mark(true); // carried to the next image's screen, so Previous shows this one as done at once
      if (slot) {
        // in a timed test: its next image not done yet; after the last one, the project page with the test's report
        const after = test.images.find((i) => i.id !== iid && !project.images.find((x) => x.id === i.id)?.done);
        carried.text = after ? `✓ Image ${position} done and saved` : "";
        if (!after) sessionStorage.setItem(`tab:${pid}`, "test");
        return go(pid, after?.id);
      }
      const n = neighbour(1);
      carried.text = n ? `✓ Image ${position} done and saved` : "";
      go(pid, n?.id);
    }));
  // Done pressed by mistake: back to To do (and out of the learning loop's training set until it's done again)
  const todo = () =>
    call("…", async () => {
      await api.post(`${base}/done`, { done: false });
      mark(false);
    });

  // a proposal accepted as it is (one click); its label counts as pre-selected, so changing it later is logged. One for
  // an object already saved is refused by the server (an AI guess never overwrites a person's outline): it just leaves.
  const saveProposal = async (p) => {
    const now = Date.now();
    t.current.total++;
    let a;
    try {
      a = await api.post(`${base}/annotations`, {
        type: p.label,
        polygons: p.polygons,
        suggested: p.label,
        preselected: p.label,
        mode: p.mode || "proposal",
        clicks: 1,
        seconds: (now - t.current.last) / 1000,
        active: activeSince(),
        test: inTest,
      });
    } catch (e) {
      if (!e.message.startsWith("already saved as")) throw e;
      setProposed((x) => x.filter((q) => q !== p));
      return e.message.slice("already saved as ".length);
    }
    t.current.last = now;
    setProposed((x) => x.filter((q) => q !== p));
    keepSaved([a]);
    setProject((x) => (x.types.includes(a.type) ? x : { ...x, types: [...x.types, a.type] }));
  };
  const skipped = (names) => names.length && tell(`Skipped: already saved as ${names.join(", ")}`);
  const accept = (p) => call("Saving…", async () => skipped([await saveProposal(p)].filter(Boolean)));
  const acceptAll = () =>
    call("Saving…", async () => {
      const names = [];
      for (const p of proposed) names.push(await saveProposal(p));
      skipped(names.filter(Boolean));
    });
  const reject = (p) => {
    t.current.total++;
    api.post(`${base}/proposals/reject`, { label: p.label, score: p.score, mode: p.mode, test: inTest }).catch(() => {});
    setProposed((x) => x.filter((q) => q !== p));
  };
  // on request: objects found from the project's label names (the model loads the first time, then a few seconds)
  const findLabels = () =>
    call("Finding your labels…", async () => {
      const r = await api.post(`${base}/find`);
      setProposed((x) => [...x.filter((q) => q.mode !== "found"), ...r.proposals]);
      if (!r.proposals.length) setError("Nothing found from the label names. Works best on everyday objects.");
    });

  // on request: objects of any kind the AI knows, each with its name; a name that isn't a label yet comes as a new
  // label (accepting the object adds it). An object Find my labels already proposed under that name isn't repeated.
  const findEverything = () =>
    call("Looking for objects…", async () => {
      const r = await api.post(`${base}/find_everything`);
      setProposed((x) => {
        const kept = x.filter((q) => q.mode !== "everything");
        const fresh = r.proposals.filter((p) => !kept.some((q) => q.label === p.label && overlap(bounds(q.polygons), bounds(p.polygons)) > 0.5));
        return [...kept, ...fresh];
      });
      if (!r.proposals.length) setError("Nothing new found on this image (objects already saved are left out).");
      else tell(`Found ${r.proposals.length}: accept ✓ or reject ✕ each in Proposed (new names become labels when accepted)`);
    });

  // deleted at once, Undo brings it back (an undo keeps routine removals fast; "are you sure?" gets clicked through)
  const remove = (id, name) =>
    api
      .del(`/projects/${pid}/annotations/${id}`)
      .then(() => setAnns((x) => x.filter((a) => a.id !== id)))
      .then(() => tell(`Deleted ${name}`, true))
      .catch((e) => setError(e.message));

  // Enter in New label: with an object waiting, it is saved with the new name at once; otherwise the name is added and
  // chosen; an empty field saves, as Enter does everywhere else
  const addType = async (e) => {
    e.preventDefault();
    const name = newType.trim();
    if (!name || shape || pending.length) return save(name || undefined);
    try {
      const p = await api.post(`/projects/${pid}/types`, { name });
      setProject((x) => ({ ...x, types: p.types }));
      setType(name);
      picked.current = true;
      setNewType("");
    } catch (err) {
      setError(err.message);
    }
  };

  // the suggestion's ranking first, then any label it doesn't know yet (added since it was made)
  const types = ai && sugg ? [...sugg.ranked.map((r) => r.type), ...(project?.types || []).filter((t) => !sugg.ranked.some((r) => r.type === t))] : project?.types || [];
  const choose = (name) => {
    setType(name);
    picked.current = true;
  };

  useEffect(() => {
    const down = (e) => {
      if (e.target.tagName === "INPUT") return;
      // a button reached with the keyboard: Enter / Space press it, Tab moves on (not Save, pan or Bigger)
      if (e.target.matches?.("button:focus-visible") && ["Enter", " "].includes(e.key)) return;
      const k = e.key.toLowerCase();
      if (e.key === "Enter") save();
      else if (e.key === "Escape") cancel();
      else if (e.key === "Tab" && (outline.smaller || outline.bigger)) {
        // Tab steps Bigger / Smaller only while they apply; otherwise it moves keyboard focus as usual
        e.preventDefault();
        stepMask(!e.shiftKey);
      }
      else if ((e.ctrlKey || e.metaKey) && k === "z") {
        e.preventDefault();
        undo();
      } else if (k === "h") setTool("hand");
      else if (k === "c" && ai) setTool("click");
      else if (k === "b" && ai) setTool("box");
      else if (k === "e" && ai) setTool("erase");
      else if (e.key === "[" || e.key === "]") sizeBrush(e.key === "]" ? 1.5 : 1 / 1.5);
      else if ((e.key === "+" || e.key === "=" || e.key === "-") && !e.ctrlKey && !e.metaKey) zoomBy(e.key === "-" ? 1 / 1.2 : 1.2); // Ctrl +/- stays the browser's
      else if (k === "p") setTool("polygon");
      else if (k === "n") done();
      else if (k === "g") setShowGlow((v) => !v);
      else if (k === "s") setFlip(true);
      else if (k === "f") fit();
      else if (/^[1-9]$/.test(e.key) && types[+e.key - 1]) choose(types[+e.key - 1]);
      else if (e.key === " ") {
        space.current = true;
        e.preventDefault();
      }
    };
    const up = (e) => {
      if (e.key.toLowerCase() === "s") setFlip(false);
      if (e.key === " ") space.current = false;
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  });

  const onDown = (e) => {
    if (!img) return;
    if (e.button === 1 || space.current || (tool === "hand" && e.button === 0)) {
      e.preventDefault();
      return setDrag({ pan: true, sx: e.clientX, sy: e.clientY, vx: view.x, vy: view.y });
    }
    const xy = toImg(e);
    if (xy[0] < 0 || xy[1] < 0 || xy[0] >= img.width || xy[1] >= img.height) return;
    if (tool === "box" && e.button === 0) setDrag({ box: true, a: xy, b: xy, alt: e.altKey });
    else if ((tool === "click" || tool === "box") && (e.button === 0 || e.button === 2)) addClick(xy, e.button === 0 && !e.altKey, e.shiftKey);
    else if (tool === "erase" && e.button === 0) setDrag({ erase: true, pts: [xy] });
    else if (tool === "polygon" && e.button === 0) {
      if (closed) {
        setPoly([xy]);
        setClosed(false);
      } else if (poly.length >= 3 && Math.hypot(xy[0] - poly[0][0], xy[1] - poly[0][1]) * view.s < 10) return closePoly();
      else setPoly((p) => [...p, xy]);
      countClick();
    }
  };
  const onMove = (e) => {
    if (drag?.pan) setViewIn((v) => ({ ...v, x: drag.vx + e.clientX - drag.sx, y: drag.vy + e.clientY - drag.sy }));
    else if (drag?.box) setDrag((d) => ({ ...d, b: toImg(e) }));
    else if (drag?.erase) setDrag((d) => ({ ...d, pts: [...d.pts, toImg(e)] }));
  };
  const onUp = () => {
    if (drag?.box && Math.abs(drag.a[0] - drag.b[0]) > 3 && Math.abs(drag.a[1] - drag.b[1]) > 3) finishBox(drag.a, drag.b);
    else if (drag?.box) addClick(drag.a, !drag.alt); // Box tool, a plain click: adds a missed part (Alt: removes), like the Click tool
    if (drag?.erase) eraseStroke(drag.pts);
    setDrag(null);
  };
  // zoom by factor f around a point of the stage (the mouse for scrolling, the middle for the zoom buttons)
  const zoomAt = (f, mx, my) =>
    setViewIn((v) => {
      const s = Math.min(MAX_ZOOM, v.s * f);
      return { s, x: mx - ((mx - v.x) * s) / v.s, y: my - ((my - v.y) * s) / v.s };
    });
  const onWheel = (e) => {
    const r = stage.current.getBoundingClientRect();
    zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top);
  };
  const zoomBy = (f) => {
    const r = stage.current.getBoundingClientRect();
    zoomAt(f, r.width / 2, r.height / 2);
  };

  if (!project) return <div className="page">{error || "Loading…"}</div>;
  if (!img) return <div className="page">No such image. <a href={`#/p/${pid}`}>Back</a></div>;
  const k = filters.sharpness;
  // every name its own colour: the labels first, then each name suggested by Find everything that isn't a label yet,
  // in the order they appear (person and shorts used to share the first label's colour)
  const named = [...project.types, ...new Set(proposed.map((p) => p.label).filter((n) => !project.types.includes(n)))];
  const color = (name) => typeColor(named, name);
  const position = project.images.findIndex((i) => i.id === iid) + 1;
  return (
    <div className="annotator">
      <svg width="0" height="0" style={{ position: "absolute" }}>
        <filter id="sharpen">
          <feConvolveMatrix order="3" preserveAlpha="true" kernelMatrix={`0 ${-k} 0 ${-k} ${1 + 4 * k} ${-k} 0 ${-k} 0`} />
        </filter>
      </svg>
      <header>
        <a href={`#/p/${pid}`} onClick={(e) => unsaved && (e.preventDefault(), leave())}>
          ← {project.name}
        </a>
        <span className="muted">
          Image {position} of {project.images.length} · {img.name}
        </span>
        {slot && <TestClock test={test} slot={slot} ms={act.current.ms + act.current.pend} paused={Date.now() - act.current.input >= idleMs || document.visibilityState !== "visible"} />}
        <span className={error ? "error" : "muted"} title={error || notice?.text || ""}>
          {error ||
            busy ||
            (notice ? (
              <span className="notice" role="status">
                <span className="text">{notice.text}</span>
                {notice.undo && (
                  <button onClick={undoSaved} title="Undo (or Ctrl+Z while this shows)">
                    Undo
                  </button>
                )}
              </span>
            ) : ai ? (
              "AI assistance on"
            ) : (
              "AI assistance off: manual drawing"
            ))}
        </span>
        <div className="tools">
          {img.done && (
            <button onClick={todo} title="Put this image back in To do (also leaves the learning loop's training set until it's done again)">
              ✓ Done · Mark as to do
            </button>
          )}
          {!slot && (
            <button onClick={() => setRemoving(true)} title="Delete this image and its saved objects (asks first)">
              Delete image
            </button>
          )}
          {neighbour(-1) && <button onClick={() => leave(() => go(pid, neighbour(-1).id))}>Previous</button>}
          <button className="primary" onClick={done} title="Done with this image (N)" data-tour="done">
            Done, next image
          </button>
          <Tour screen="annotate" />
        </div>
      </header>
      {removing && (
        <DeleteImages
          pid={pid}
          images={[{ ...img, annotations: anns.length }]}
          onClose={() => setRemoving(false)}
          onDone={() => {
            // on to the next image (the previous one at the end, the project page if none is left); the outline in
            // progress went with the image, so the leave guard has nothing to hold
            const next = neighbour(1) || neighbour(-1);
            lastProject[pid] = { ...project, images: project.images.filter((x) => x.id !== iid) };
            guard.unsaved = null;
            carried.text = next ? `✓ Deleted ${img.name}` : "";
            go(pid, next?.id);
          }}
        />
      )}
      <div className="work">
        {/* the image fills the middle; tools float over it in a dock at the bottom (picked from three drafts: like Figma
            and tldraw), the active tool's options in a small bar just above, zoom at the bottom right. The overlays sit
            beside the stage, not inside it, so a click on them never reaches the image as an outline click. */}
        <div className="canvas">
        <div
          className={`stage tool-${tool}${drag?.pan ? " panning" : ""}`}
          style={tool === "erase" ? { cursor: brushCursor(brush) } : undefined}
          ref={stage}
          onMouseDown={onDown}
          onMouseMove={onMove}
          onMouseUp={onUp}
          onMouseLeave={onUp}
          onWheel={onWheel}
          onContextMenu={(e) => e.preventDefault()}
        >
          <div className="layer" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})`, width: img.width, height: img.height }}>
            <img
              src={flip && l2?.golden ? goodUrl(pid, l2.golden) : imageUrl(pid, iid)}
              width={img.width}
              height={img.height}
              draggable={false}
              alt=""
              style={{ filter: `contrast(${filters.contrast}) brightness(${filters.brightness})${k > 0 ? " url(#sharpen)" : ""}` }}
            />
            {ai && showGlow && !flip && l2?.glow && <img className="glow" src={`data:image/png;base64,${l2.glow}`} width={img.width} height={img.height} draggable={false} alt="" />}
            <svg ref={svg} width={img.width} height={img.height} viewBox={`0 0 ${img.width} ${img.height}`}>
              {anns.map((a, i) => (!hidden.has(a.id) || lit === `a${a.id}`) && (
                <Shape key={a.id} polys={a.polygons} color={tint(a)} show={show} hot={lit === `a${a.id}`} faded={lit && lit !== `a${a.id}`} />
              ))}
              {proposed.map((p, j) => (
                <Shape key={`p${j}`} polys={p.polygons} color={color(p.label)} show={show} fill={0.08} dash="6 4" hot={lit === `p${j}`} faded={lit && lit !== `p${j}`} />
              ))}
              {/* tags in one layer above every outline, so no outline covers a tag; the hovered one on top */}
              {[
                ...anns.map((a, i) => ({ k: `a${a.id}`, polys: a.polygons, text: annTag[i], color: tint(a), off: hidden.has(a.id) })),
                ...proposed.map((p, j) => ({ k: `p${j}`, polys: p.polygons, text: propTag[j], color: color(p.label) })),
              ]
                .filter((c) => !c.off || lit === c.k)
                .sort((x, y) => (x.k === lit) - (y.k === lit))
                .map((c) => {
                  const b = bounds(c.polys);
                  return (
                    b && (
                      <g key={`t${c.k}`} opacity={lit && lit !== c.k ? 0.15 : 1}>
                        <Chip x={b[0]} y={b[1]} text={c.text} color={c.color} size={(lit === c.k ? 16 : 13) / view.s} s={view.s} />
                      </g>
                    )
                  );
                })}
              {pending.map((pl, j) => (
                <Shape key={`w${j}`} polys={pl} color="#00e5ff" show={show} fill={0.3} />
              ))}
              <Shape polys={outline.polygons} color="#00e5ff" show={show} fill={0.3} />
              {outline.box && (
                <rect x={outline.box[0]} y={outline.box[1]} width={outline.box[2] - outline.box[0]} height={outline.box[3] - outline.box[1]} fill="none" stroke="#ffdc00" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
              )}
              {drag?.box && (
                <rect
                  x={Math.min(drag.a[0], drag.b[0])}
                  y={Math.min(drag.a[1], drag.b[1])}
                  width={Math.abs(drag.b[0] - drag.a[0])}
                  height={Math.abs(drag.b[1] - drag.a[1])}
                  fill="none"
                  stroke="#ffdc00"
                  strokeDasharray="4"
                  strokeWidth={1.5}
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {drag?.erase && (
                <polyline points={pts(drag.pts)} fill="none" stroke="#ff4136" strokeOpacity={0.5} strokeWidth={(2 * brush) / view.s} strokeLinecap="round" strokeLinejoin="round" />
              )}
              {poly.length > 0 &&
                (closed ? (
                  <polygon points={pts(poly)} fill="#00e5ff" fillOpacity={0.3} stroke="#00e5ff" strokeWidth={2} vectorEffect="non-scaling-stroke" />
                ) : (
                  <polyline points={pts(poly)} fill="none" stroke="#00e5ff" strokeWidth={2} vectorEffect="non-scaling-stroke" />
                ))}
              {!closed && poly.map(([x, y], j) => <circle key={j} cx={x} cy={y} r={(j ? 3 : 5) / view.s} fill="#00e5ff" />)}
              {outline.clicks.map((c, j) => (
                <circle key={j} cx={c.x} cy={c.y} r={6 / view.s} fill={c.positive ? "#2ecc40" : "#ff4136"} stroke="white" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
              ))}
            </svg>
          </div>
        </div>
        <div className="dock-ctx">
          <b>{TOOLS.find((t) => t[0] === tool)?.[1]}</b>
          <span>{TOOL_HINT[tool]}</span>
          {tool === "erase" && (
            <label className="brush" title="Brush size ([ and ]); zoom in to erase finer">
              Size <input type="range" min={3} max={60} value={brush} onChange={(e) => setBrush(+e.target.value)} />
              <kbd>[</kbd>
              <kbd>]</kbd>
            </label>
          )}
          {(tool === "click" || tool === "box") && (outline.smaller || outline.bigger) && (
            <>
              <button className="chip" onClick={() => stepMask(true)} disabled={!outline.bigger} title="SAM's next bigger outline, e.g. the whole object instead of a part">
                Bigger <kbd>Tab</kbd>
              </button>
              <button className="chip" onClick={() => stepMask(false)} disabled={!outline.smaller} title="SAM's next smaller outline">
                Smaller <kbd>⇧Tab</kbd>
              </button>
            </>
          )}
        </div>
        <div className="dock" role="toolbar" aria-label="Tools" data-tour="dock">
          {TOOLS.filter((t) => ai || !t[4]).map(([k, name, key]) => (
            <button key={k} className={`ib ${tool === k ? "on" : ""}`} onClick={() => setTool(k)} aria-label={name} aria-pressed={tool === k} data-tip={`${name} · ${key}`}>
              <Icon k={k} />
            </button>
          ))}
          <span className="vsep" />
          <button className="ib" onClick={undo} aria-label="Undo" data-tip="Undo · Ctrl+Z">
            <Icon k="undo" />
          </button>
          <button className="ib" onClick={cancel} aria-label="Clear this object" data-tip="Clear this object · Esc">
            <Icon k="clear" />
          </button>
          {ai && <span className="vsep" />}
          {ai && (
            <span className="findpair" data-tour="find">
              {project.types.length > 0 && (
                <button className="ib wide ai" onClick={findLabels} disabled={!!busy} data-tip="Look for objects matching your label names">
                  <Icon k="ai" /> Find my labels
                </button>
              )}
              <button className="ib wide ai" onClick={findEverything} disabled={!!busy} data-tip="Look for objects of any kind; new names become labels when you accept them" data-tour="everything">
                <Icon k="ai" /> Find everything
              </button>
            </span>
          )}
        </div>
        <div className="zoom" role="toolbar" aria-label="Zoom">
          <button className="ib" onClick={() => zoomBy(1 / 1.2)} aria-label="Zoom out" data-tip="Zoom out · − or scroll">
            <Icon k="minus" />
          </button>
          <button className="ib pct" onClick={() => zoomBy(1 / view.s)} aria-label="Zoom to 100%" data-tip="100%: one image pixel per screen pixel (fit, if the image is smaller than the view)">
            {Math.round(view.s * 100)}%
          </button>
          <button className="ib" onClick={() => zoomBy(1.2)} aria-label="Zoom in" data-tip="Zoom in · + or scroll">
            <Icon k="plus" />
          </button>
          <button className="ib" onClick={fit} aria-label="Fit the image" data-tip="Fit · F">
            <Icon k="fit" />
          </button>
        </div>
        </div>
        <aside>
          {project?.instructions && (
            <details>
              <summary>Instructions</summary>
              <p className="instructions muted">{project.instructions}</p>
            </details>
          )}
          {ai && l2 && l2.status !== "off" && (
            <section>
              <h3>Inspection: unusual areas</h3>
              {!l2.ready ? (
                <p className="muted">Highlights {l2.status}</p>
              ) : l2.flagged ? (
                <p>
                  <span className="dot" /> Highlighted where this image differs from the normal ones. <label><input type="checkbox" checked={showGlow} onChange={() => setShowGlow(!showGlow)} /> show (G)</label>
                </p>
              ) : (
                <p>{NO_ANOMALY}</p>
              )}
              {l2.golden && (
                <div className="golden">
                  <img src={goodUrl(pid, l2.golden)} alt="most similar normal image" />
                  <span className="muted">Most similar normal image · hold S to flip</span>
                </div>
              )}
            </section>
          )}
          <section data-tour="label">
            {/* nothing above the label buttons changes height while outlining, so they stay where the person is about
                to click (the how-to used to vanish on the first click and lift them 209 px) */}
            <h3>Label {ai && !sugg && shape && <span className="suggesting">· suggesting…</span>}</h3>
            {ai && (
              <ul className="howto">
                <li>
                  <b>Click</b> an object to outline it, then the next: each becomes its own object, one <b>Save</b> labels them all
                </li>
                <li>
                  Missed a part? <b>Click</b> it (<kbd>Shift</kbd>+click if it's a separate piece). Too much? <b>Right-click</b> it
                </li>
                <li>
                  Thin or crowded objects: drag a <b>Box</b> <kbd>B</kbd>
                </li>
                <li>
                  Wrong part? <kbd>Tab</kbd> bigger, <kbd>Shift</kbd>+<kbd>Tab</kbd> smaller
                </li>
                <li>
                  Stray bits? <b>Erase</b> <kbd>E</kbd>
                </li>
              </ul>
            )}
            <div className="types">
              {types.map((name, j) => {
                const r = sugg?.ranked?.find((x) => x.type === name);
                const top = ai && j === 0 && r && r.score != null;
                return (
                  <button
                    key={name}
                    className={`type ${type === name ? "on" : ""}`}
                    onClick={() => choose(name)}
                    style={{ borderColor: color(name) }}
                    title={top ? `${name} · ${sugg.preselect === name ? "suggested" : "closest"} · ${sugg.record.of ? `right ${sugg.record.right} of last ${sugg.record.of}` : "no track record yet"}` : name}
                  >
                    <span className="key">{j < 9 ? j + 1 : ""}</span> {name}
                    {top && (
                      <span className="muted">
                        {" "}
                        · {sugg.preselect === name ? "suggested" : "closest"} ·{" "}
                        {sugg.record.of ? `right ${sugg.record.right} of last ${sugg.record.of}` : "no track record yet"}
                      </span>
                    )}
                    {r && r.score == null && ai && <span className="muted"> · no example yet</span>}
                  </button>
                );
              })}
            </div>
            <form onSubmit={addType} className="newtype">
              <input value={newType} onChange={(e) => setNewType(e.target.value)} placeholder="New label…" />
            </form>
            <button className="primary wide" onClick={() => save()} disabled={!!busy}>
              Save (Enter)
            </button>
            {pending.length > 0 && <p className="note">{pending.length + (shape ? 1 : 0)} objects get this label when you save · Undo steps back one</p>}
            {ai && sugg?.new_type && <p className="note">Maybe a new label: far from every saved label. Pick one from the list or add a new label.</p>}
          </section>
          <section>
            <h3>
              Saved on this image ({anns.length}
              {anns.some((a) => hidden.has(a.id)) && `, ${anns.filter((a) => hidden.has(a.id)).length} hidden`})
            </h3>
            {anns.length > 1 && (
              <div className="label-hide">
                {[...new Set(anns.map((a) => a.type))].map((t) => {
                  const ids = anns.filter((a) => a.type === t).map((a) => a.id);
                  const all = ids.every((id) => hidden.has(id));
                  return (
                    <button key={t} onClick={() => hideAll(ids, !all)} title={`Hide or show every ${t} on this image`}>
                      <span style={{ color: all ? GREY : color(t) }} aria-hidden="true">■</span> {all ? "show" : "hide"} all {t} ({ids.length})
                    </button>
                  );
                })}
              </div>
            )}
            {anns.map((a, i) => (
              <div key={a.id} className="saved" {...look(`a${a.id}`)} style={{ opacity: hidden.has(a.id) ? 0.5 : 1 }}>
                <span style={{ color: tint(a) }} aria-hidden="true">■</span> {annTag[i]}
                <button onClick={() => toggleHide(a.id)} title="Hide or show on the image (hovering the row still shows it)">
                  {hidden.has(a.id) ? "show" : "hide"}
                </button>
                <button onClick={() => remove(a.id, annTag[i])} title="Delete (Undo brings it back)" aria-label={`Delete ${annTag[i]}`}>
                  ✕
                </button>
              </div>
            ))}
          </section>
          {proposed.length > 0 && (
            <section>
              <h3>Proposed ({proposed.length})</h3>
              {proposed.map((p, j) => (
                <div key={j} className="saved proposed" {...look(`p${j}`)} title={`${propTag[j]} · ${Math.round(p.score * 100)}% sure · ${{ found: "found from your label name", everything: "recognised by Find everything" }[p.mode] || "proposed by the learning loop"}`}>
                  <span style={{ color: color(p.label) }} aria-hidden="true">▭</span>
                  <span className="pname">{propTag[j]}</span>
                  <span className="muted">{Math.round(p.score * 100)}%</span>
                  {!project.types.includes(p.label) && <span className="tag">new</span>}
                  <button onClick={() => accept(p)} title="Accept this outline and label" aria-label={`Accept ${propTag[j]}`}>
                    ✓
                  </button>
                  <button onClick={() => reject(p)} title="Reject" aria-label={`Reject ${propTag[j]}`}>
                    ✕
                  </button>
                </div>
              ))}
              <button onClick={acceptAll} disabled={!!busy}>
                Accept all
              </button>
            </section>
          )}
          <section>
            <h3>View</h3>
            <div style={{ display: "flex", gap: 14 }}>
              {["box", "outline", "fill"].map((n) => (
                <label key={n}>
                  <input type="checkbox" checked={show[n]} onChange={() => toggleShow(n)} /> {n}
                </label>
              ))}
            </div>
            {[
              ["contrast", 0.5, 3],
              ["brightness", 0.5, 2.5],
              ["sharpness", 0, 2],
            ].map(([name, lo, hi]) => (
              <label key={name} className="slider">
                {name}
                <input type="range" min={lo} max={hi} step={0.05} value={filters[name]} onChange={(e) => setFilters((f) => ({ ...f, [name]: +e.target.value }))} />
              </label>
            ))}
          </section>
          <details className="keys">
            <summary>Keyboard shortcuts</summary>
            <dl>
              {KEYS.map(([keys, what]) => (
                <div key={what}>
                  <dt>
                    {keys.map((k, j) => (
                      <kbd key={j}>{k}</kbd>
                    ))}
                  </dt>
                  <dd>{what}</dd>
                </div>
              ))}
            </dl>
          </details>
        </aside>
      </div>
    </div>
  );
}
