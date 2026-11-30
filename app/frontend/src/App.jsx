import { useEffect, useRef, useState } from "react";
import { api, imageUrl, typeColor } from "./api.js";
import Annotator, { remember } from "./Annotator.jsx";
import { Tour } from "./tour.jsx";

// Routes in the URL hash, so refresh and back work: #/ (projects), #/p/<project>, #/p/<project>/<image>
const route = () => {
  const [, p, pid, iid] = window.location.hash.split("/");
  return p === "p" ? { pid, iid } : {};
};
export const go = (pid, iid) => (window.location.hash = pid ? `#/p/${pid}${iid ? `/${iid}` : ""}` : "#/");
export const aiMode = (pid) => localStorage.getItem(`ai:${pid}`) !== "off";
// set by the annotation screen while an object is outlined but not saved: then the browser's Back / Forward is held
// like the screen's own back link (the object would be dropped), and this says why
export const guard = { unsaved: null };

export default function App() {
  const [{ pid, iid }, setRoute] = useState(route());
  useEffect(() => {
    let here = window.location.hash;
    const on = () => {
      if (guard.unsaved) {
        window.history.pushState(null, "", here || "#/"); // back where the person was; pushState fires no hashchange
        return guard.unsaved();
      }
      here = window.location.hash;
      setRoute(route());
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  if (pid && iid) return <Annotator key={iid} pid={pid} iid={iid} />;
  return <Shell screen={pid ? "project" : "projects"}>{pid ? <Project key={pid} pid={pid} /> : <Projects />}</Shell>;
}

const Plus = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
    <path d="M12 5v14M5 12h14" />
  </svg>
);

// A native modal dialog: the page behind can't be reached, Esc closes, focus returns to what opened it (the WAI-ARIA
// APG dialog pattern, done by the browser). Spread `props` on a <dialog>; close with ref.current.close().
function useDialog() {
  const ref = useRef(null);
  useEffect(() => {
    if (!ref.current.open) ref.current.showModal();
  }, []);
  // closes on a click on the backdrop: outside the dialog's box (a click in a gap between its parts is still inside)
  const outside = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  return [ref, { ref, className: "modal", onMouseDown: (e) => e.target === e.currentTarget && outside(e) && e.currentTarget.close() }];
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function RenameProject({ project, onClose, onDone }) {
  const [ref, props] = useDialog();
  const [name, setName] = useState(project.name);
  const [error, setError] = useState("");
  const save = (e) => {
    e.preventDefault();
    api
      .post(`/projects/${project.id}/name`, { name })
      .then((x) => {
        onDone(x.name);
        ref.current.close();
      })
      .catch((err) => setError(err.message));
  };
  return (
    <dialog {...props} aria-labelledby="rename-title" onClose={onClose}>
      <form onSubmit={save}>
        <header>
          <h2 id="rename-title">Rename project</h2>
        </header>
        <div className="content">
          <label className="field">
            <span>Project name</span>
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} required />
          </label>
          {error && <p className="error">{error}</p>}
        </div>
        <footer>
          <button type="button" className="ghost" onClick={() => ref.current.close()}>
            Cancel
          </button>
          <button className="primary">Rename</button>
        </footer>
      </form>
    </dialog>
  );
}

// Deleting can't be undone, so it is confirmed, naming exactly what goes (NN/g, confirmation dialogs); Cancel comes
// first and gets the focus (APG: the least destructive action when undoing is impossible)
function DeleteProject({ project, images, objects, onClose, onDone }) {
  const [ref, props] = useDialog();
  const [error, setError] = useState("");
  const remove = () =>
    api
      .del(`/projects/${project.id}`)
      .then(() => {
        ref.current.close();
        onDone();
      })
      .catch((err) => setError(err.message));
  return (
    <dialog {...props} role="alertdialog" aria-labelledby="delete-title" aria-describedby="delete-what" onClose={onClose}>
      <header>
        <h2 id="delete-title">Delete “{project.name}”?</h2>
      </header>
      <div className="content">
        <p id="delete-what">
          {plural(images, "image")}, {plural(objects, "object")} and everything the app learned from them (label suggestions, the trained detector) are removed for good.
          This can't be undone; back the project up first (Export tab, or Back up in its card's menu) to be able to bring it back.
        </p>
        {error && <p className="error">{error}</p>}
      </div>
      <footer>
        <button type="button" className="ghost" onClick={() => ref.current.close()}>
          Cancel
        </button>
        <button type="button" className="danger" onClick={remove}>
          Delete project
        </button>
      </footer>
    </dialog>
  );
}

// Deleting images: the same confirmation, naming the images and the saved objects that go with them (Roboflow and
// CVAT ask first too, and neither brings the objects back). Used by the Images tab (ticked images) and the annotator.
export function DeleteImages({ pid, images, onClose, onDone }) {
  const [ref, props] = useDialog();
  const [error, setError] = useState("");
  const one = images.length === 1;
  const objects = images.reduce((n, i) => n + (i.annotations || 0), 0);
  const remove = () =>
    api
      .post(`/projects/${pid}/images/delete`, { ids: images.map((i) => i.id) })
      .then((x) => {
        ref.current.close();
        onDone(x);
      })
      .catch((err) => setError(err.message));
  return (
    <dialog {...props} role="alertdialog" aria-labelledby="delimg-title" aria-describedby="delimg-what" onClose={onClose}>
      <header>
        <h2 id="delimg-title">Delete {one ? `“${images[0].name}”` : plural(images.length, "image")}?</h2>
      </header>
      <div className="content">
        <p id="delimg-what">
          {one ? "The image" : `The ${plural(images.length, "image")}`}
          {objects ? ` and ${one ? "its" : "their"} ${plural(objects, "saved object")}` : ""} {one && !objects ? "is" : "are"} removed for good. This can't be
          undone; back the project up first (Export tab) to be able to bring {one ? "it" : "them"} back.
        </p>
        {error && <p className="error">{error}</p>}
      </div>
      <footer>
        <button type="button" className="ghost" onClick={() => ref.current.close()}>
          Cancel
        </button>
        <button type="button" className="danger" onClick={remove}>
          Delete {one ? "image" : plural(images.length, "image")}
        </button>
      </footer>
    </dialog>
  );
}

// ⋯ menu on a project card, the WAI-ARIA APG menu button: Enter / Space / ↓ open it on the first item, ↑ on the last;
// arrows, Home and End move; Esc closes it and returns to the button; Tab or a click elsewhere closes it
function CardMenu({ label, items }) {
  const [open, setOpen] = useState(null); // null: closed; otherwise the item to focus first (-1 = the last)
  const btn = useRef(null);
  const menu = useRef(null);
  const all = () => [...(menu.current?.querySelectorAll('[role="menuitem"]') || [])];
  const move = (k) => {
    const els = all();
    els[(k + els.length) % els.length]?.focus();
  };
  useEffect(() => {
    if (open === null) return;
    move(open);
    const away = (e) => !menu.current?.contains(e.target) && !btn.current?.contains(e.target) && setOpen(null);
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, [open]);
  const close = () => {
    setOpen(null);
    btn.current?.focus();
  };
  const keys = (e) => {
    const k = all().indexOf(document.activeElement);
    const to = { ArrowDown: k + 1, ArrowUp: k - 1, Home: 0, End: -1 }[e.key];
    if (to !== undefined) {
      e.preventDefault();
      move(to);
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    } else if (e.key === "Tab") setOpen(null);
  };
  return (
    <div className="cardmenu" data-tour="cardmenu">
      <button
        ref={btn}
        className="menubtn"
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open !== null}
        onClick={() => setOpen(open === null ? 0 : null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            setOpen(e.key === "ArrowDown" ? 0 : -1);
          }
        }}
      >
        <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <circle cx="5" cy="12" r="1.8" />
          <circle cx="12" cy="12" r="1.8" />
          <circle cx="19" cy="12" r="1.8" />
        </svg>
      </button>
      {open !== null && (
        <div ref={menu} role="menu" aria-label={label} className="menu" onKeyDown={keys}>
          {items.map(([text, run, danger]) => (
            <button
              key={text}
              role="menuitem"
              tabIndex={-1}
              className={danger ? "danger" : ""}
              onClick={() => {
                close();
                run();
              }}
            >
              {text}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// the app frame on every page but the annotation screen: brand bar, then the page
function Shell({ screen, children }) {
  const [sys, setSys] = useState(null); // where the AI runs: the GPU when there is one, otherwise the CPU
  useEffect(() => {
    api.get("/system").then(setSys).catch(() => {});
  }, []);
  return (
    <div className="shell">
      <div className="topbar">
        <a className="brand" href="#/">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" aria-hidden="true">
            <path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" />
            <path d="M8.5 15.5l2-6 4.5 1.5 1 4.5z" fill="currentColor" fillOpacity=".2" />
          </svg>
          AI Annotation
        </a>
        <span className="grow" />
        {sys && (
          <span
            className={`device ${sys.device === "cuda" ? "gpu" : ""}`}
            title={sys.device === "cuda" ? `The AI runs on the GPU: ${sys.gpu}` : "The AI runs on the CPU: no NVIDIA GPU visible to PyTorch. Slower, the same results (README: GPU install)"}
          >
            {sys.device === "cuda" ? `GPU · ${sys.gpu.replace(/^NVIDIA (GeForce )?/, "")}` : "CPU only"}
          </span>
        )}
        <Tour key={screen} screen={screen} />
      </div>
      <main className="main">{children}</main>
    </div>
  );
}

function Projects() {
  const [list, setList] = useState(null);
  const [q, setQ] = useState("");
  const [creating, setCreating] = useState(false);
  const [renaming, setRenaming] = useState(null);
  const [deleting, setDeleting] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const restoring = useRef(null);
  useEffect(() => {
    api.get("/projects").then(setList).catch((e) => setError(e.message));
  }, []);
  // five street photos with labels and instructions (app/sample), to try the app straight away (like Figma's examples)
  const trySample = async () => {
    setBusy("Creating the sample project…");
    setError("");
    try {
      go((await api.post("/projects/sample")).id);
    } catch (err) {
      setError(err.message);
    }
    setBusy("");
  };
  // a backup made with "Download backup" (Export tab) or "Back up" (card menu), back as a project
  const restore = async (e) => {
    const file = e.target.files[0];
    e.target.value = ""; // the same file can be picked again
    if (!file) return;
    setBusy(`Restoring ${file.name}…`);
    setError("");
    try {
      go((await api.upload("/projects/restore", [file])).id);
    } catch (err) {
      setError(err.message);
    }
    setBusy("");
  };
  const shown = (list || []).filter((p) => p.name.toLowerCase().includes(q.trim().toLowerCase()));
  return (
    <>
      <div className="head">
        <div className="grow">
          <h1>Projects</h1>
          <p className="sub">
            Any images, your own labels. Click an object and the AI outlines it; it learns your labels from what you save.{" "}
            <button className="link" onClick={trySample} disabled={!!busy} data-tour="sample">
              Try a sample project
            </button>
          </p>
        </div>
        {list?.length > 0 && (
          <label className="search">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <path d="M20 20l-3.5-3.5" />
            </svg>
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search projects" aria-label="Search projects" />
          </label>
        )}
        <button className="ghost" onClick={() => restoring.current?.click()} disabled={!!busy}>
          Import backup
        </button>
        <input ref={restoring} type="file" accept=".zip,application/zip" hidden onChange={restore} />
        <button className="primary" onClick={() => setCreating(true)} data-tour="new">
          <Plus /> New project
        </button>
      </div>
      {busy && <p className="muted">{busy}</p>}
      {error && <p className="error">{error}</p>}
      {list?.length === 0 && (
        <div className="empty">
          <svg viewBox="0 0 120 90" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <rect x="10" y="12" width="100" height="66" rx="8" opacity=".35" />
            <path d="M28 62l18-20 14 12 12-10 20 18" opacity=".6" />
            <circle cx="84" cy="32" r="7" opacity=".6" />
            <path d="M48 30l6-10 16 4 2 14z" fill="currentColor" fillOpacity=".15" />
          </svg>
          <h2>Start your first project</h2>
          <p className="sub">Name it, add the labels you want (car, person, scratch…), upload images, and start clicking.</p>
          <button className="primary" onClick={() => setCreating(true)}>
            Create a project
          </button>
        </div>
      )}
      {list?.length > 0 && (
        <div className="cards">
          {shown.map((p) => (
            <div key={p.id} className="cardwrap">
            <a className="card" href={`#/p/${p.id}`}>
              <div className="mosaic">
                {[0, 1, 2, 3].map((k) => (p.thumbs?.[k] ? <img key={k} src={imageUrl(p.id, p.thumbs[k])} loading="lazy" alt="" /> : <span key={k} />))}
              </div>
              <div className="body">
                <h3>{p.name}</h3>
                <div className="chips">
                  {p.types.slice(0, 5).map((t) => (
                    <span key={t} className="chip">
                      <span className="dot" style={{ background: typeColor(p.types, t) }} />
                      {t}
                    </span>
                  ))}
                  {p.types.length > 5 && <span className="chip">+{p.types.length - 5}</span>}
                  {!p.types.length && <span className="muted small">No labels yet</span>}
                </div>
                <div className="meta">
                  <span>
                    {p.images} image{p.images === 1 ? "" : "s"} · {p.annotations} object{p.annotations === 1 ? "" : "s"}
                  </span>
                  {p.images > 0 && p.done === p.images ? (
                    <span className="ok">✓ Complete</span>
                  ) : (
                    <span>
                      {p.done} / {p.images} done
                    </span>
                  )}
                </div>
                <div className="bar">
                  <i style={{ width: `${p.images ? (100 * p.done) / p.images : 0}%` }} />
                </div>
              </div>
            </a>
            <CardMenu
              label={`Actions for ${p.name}`}
              items={[
                ["Rename…", () => setRenaming(p)],
                ["Back up", () => (window.location.href = `/api/projects/${p.id}/backup`)], // a download: the page stays
                ["Delete…", () => setDeleting(p), true],
              ]}
            />
            </div>
          ))}
          {!q && (
            <button className="newcard" onClick={() => setCreating(true)}>
              <span className="plus">
                <Plus />
              </span>
              <b>New project</b>
              <span className="muted small">Your images, your labels</span>
            </button>
          )}
          {q && !shown.length && <p className="muted">No project matches “{q}”.</p>}
        </div>
      )}
      {creating && <NewProject onClose={() => setCreating(false)} />}
      {renaming && (
        <RenameProject
          project={renaming}
          onClose={() => setRenaming(null)}
          onDone={(name) => setList((l) => l.map((x) => (x.id === renaming.id ? { ...x, name } : x)))}
        />
      )}
      {deleting && (
        <DeleteProject
          project={deleting}
          images={deleting.images}
          objects={deleting.annotations}
          onClose={() => setDeleting(null)}
          onDone={() => setList((l) => l.filter((x) => x.id !== deleting.id))}
        />
      )}
    </>
  );
}

// what a first click outlines; a project setting, changeable later in the project's settings
const DETAILS = [
  ["whole", "Whole objects", "cars, people, animals, products", <path key="w" d="M3 15l2-5 3-2h7l3 2 3 5v3H3z M7.5 19.8a1.8 1.8 0 1 0 0-3.6a1.8 1.8 0 1 0 0 3.6 M16.5 19.8a1.8 1.8 0 1 0 0-3.6a1.8 1.8 0 1 0 0 3.6" />],
  ["small", "Small details", "defects, scratches, specks", <path key="s" d="M10 16a6 6 0 1 0 0-12a6 6 0 1 0 0 12z M14.5 14.5L20 20 M8 9l1.5 2 2-3" />],
];
function DetailChoice({ value, onChange }) {
  return (
    <div className="choices" role="radiogroup" aria-label="A first click outlines">
      {DETAILS.map(([k, name, hint, icon]) => (
        <button key={k} type="button" role="radio" aria-checked={value === k} className={`choice ${value === k ? "on" : ""}`} onClick={() => onChange(k)}>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            {icon}
          </svg>
          <b>{name}</b>
          <span>{hint}</span>
        </button>
      ))}
    </div>
  );
}

function NewProject({ onClose }) {
  const [name, setName] = useState("");
  const [labels, setLabels] = useState([]);
  const [draft, setDraft] = useState("");
  const [detail, setDetail] = useState("whole");
  const [error, setError] = useState("");
  const addLabel = () => {
    const t = draft.trim().replace(/,$/, "").trim();
    if (t && !labels.includes(t)) setLabels((l) => [...l, t]);
    setDraft("");
  };
  const create = async (e) => {
    e.preventDefault();
    try {
      const p = await api.post("/projects", { name, types: draft.trim() ? [...labels, draft.trim()] : labels, detail });
      go(p.id);
    } catch (err) {
      setError(err.message);
    }
  };
  useEffect(() => {
    const esc = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);
  return (
    <div className="scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <form className="modal" role="dialog" aria-modal="true" aria-label="New project" onSubmit={create}>
        <header>
          <h2>New project</h2>
          <p className="sub">You can change the labels and settings later.</p>
        </header>
        <div className="content">
          <label className="field">
            <span>Project name</span>
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Street scenes" required autoFocus />
          </label>
          <div className="field">
            <span>
              Labels <small>· press Enter after each</small>
            </span>
            <div className="chipbox">
              {labels.map((t, k) => (
                <span key={t} className="chip">
                  <span className="dot" style={{ background: typeColor(labels, t) }} />
                  {t}
                  <button type="button" className="x" aria-label={`Remove ${t}`} onClick={() => setLabels(labels.filter((_, j) => j !== k))}>
                    ×
                  </button>
                </span>
              ))}
              <input
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === ",") {
                    if (draft.trim()) {
                      e.preventDefault();
                      addLabel();
                    }
                  } else if (e.key === "Backspace" && !draft && labels.length) setLabels(labels.slice(0, -1));
                }}
                placeholder={labels.length ? "Add another…" : "car, person, bicycle…"}
                aria-label="Add a label"
              />
            </div>
          </div>
          <div className="field">
            <span>What will you annotate?</span>
            <DetailChoice value={detail} onChange={setDetail} />
          </div>
          {error && <p className="error">{error}</p>}
        </div>
        <footer>
          <button type="button" className="ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="primary">Create project</button>
        </footer>
      </form>
    </div>
  );
}

// Learning loop: a detector (YOLO26) trained on the project's saved labels proposes outlines on the other images.
function Loop({ pid }) {
  const [s, setS] = useState(null);
  const [error, setError] = useState("");
  const load = () => api.get(`/projects/${pid}/loop`).then(setS).catch((e) => setError(e.message));
  const busy = /^(preparing|training)/.test(s?.status || "");
  useEffect(() => {
    load();
  }, [pid]);
  useEffect(() => {
    if (!busy) return;
    const t = setTimeout(load, 3000);
    return () => clearTimeout(t);
  }, [s]);
  const train = () => api.post(`/projects/${pid}/loop/train`).then(setS).catch((e) => setError(e.message));
  return (
    <div className="panel">
      <div className="split">
        <div>
          <h3>Learning loop</h3>
          <p className="muted">
            Trains a detector (YOLO26) on the images you marked done; it then proposes outlines on the other images, which you accept or reject. Retrain as your labels grow.
          </p>
          {/* measured in experiments/app-testbench (follow-up 4: the small-data training settings) */}
          <p className="muted small">
            In our test, with labels new to the model, it found 11 of 17 objects on unseen photos after 32 done images (training about 13 minutes on a laptop CPU, 7 on a laptop GPU,
            same result). Everyday objects it already knows a little come sooner.
          </p>
        </div>
        <button className="primary" onClick={train} disabled={!s || busy || s.ready_images < s.min}>
          {s?.meta ? "Retrain" : "Train"} on {s?.ready_images ?? 0} image{s?.ready_images === 1 ? "" : "s"}
        </button>
      </div>
      {s && (
        <p className="muted small">
          <b>{s.status}</b>
          {s.ready_images < s.min && !busy && ` · needs at least ${s.min} images marked done with objects (${s.ready_images} so far)`}
          {s.meta &&
            ` · last trained on ${s.meta.images} done images (${s.meta.objects} objects) in ${s.meta.seconds} s; mask mAP50 on ${s.meta.held_out} held-out images: ${
              s.meta.map50 == null ? "n/a" : s.meta.map50.toFixed(2)
            }${s.meta.held_out < 10 ? " (few images: a rough number)" : ""}`}
        </p>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

// The project's label set: add, rename (renaming onto another label merges them), delete if unused.
function Labels({ pid, p, setP, setError }) {
  const [name, setName] = useState("");
  const [editing, setEditing] = useState(null);
  const [newName, setNewName] = useState("");
  const apply = (req) =>
    req
      .then((proj) => setP((x) => ({ ...x, types: proj.types })))
      .then(() => api.get(`/projects/${pid}`).then(setP))
      .catch((e) => setError(e.message));
  const add = (e) => {
    e.preventDefault();
    if (name.trim()) apply(api.post(`/projects/${pid}/types`, { name }));
    setName("");
  };
  const rename = (e) => {
    e.preventDefault();
    if (newName.trim() && newName.trim() !== editing) {
      const merge = p.types.includes(newName.trim());
      if (!merge || window.confirm(`Merge "${editing}" into "${newName.trim()}"?`)) apply(api.post(`/projects/${pid}/types/rename`, { old: editing, new: newName }));
    }
    setEditing(null);
  };
  const most = Math.max(1, ...p.types.map((t) => p.label_counts?.[t] || 0));
  return (
    <div className="panel">
      {!p.types.length && <p className="muted">No labels yet: add some here, or while annotating.</p>}
      <div className="rows">
        {p.types.map((t) => (
          <div key={t} className="r">
            <span className="dot big" style={{ background: typeColor(p.types, t) }} />
            {editing === t ? (
              <form onSubmit={rename} className="name">
                <input
                  className="input"
                  autoFocus
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  onBlur={() => setEditing(null)}
                  onKeyDown={(e) => e.key === "Escape" && setEditing(null)}
                  aria-label={`New name for ${t}`}
                  title="Enter to rename, Esc to cancel; renaming onto another label merges them"
                />
              </form>
            ) : (
              <span className="name">{t}</span>
            )}
            <span className="count">
              {p.label_counts?.[t] || 0} object{(p.label_counts?.[t] || 0) === 1 ? "" : "s"}
            </span>
            <div className="bar minibar">
              <i style={{ width: `${(100 * (p.label_counts?.[t] || 0)) / most}%`, background: typeColor(p.types, t) }} />
            </div>
            <button
              className="icon"
              title="Rename (renaming onto another label merges them)"
              aria-label={`Rename ${t}`}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                setEditing(t);
                setNewName(t);
              }}
            >
              ✎
            </button>
            <button className="icon" title="Delete (only if unused)" aria-label={`Delete ${t}`} onClick={() => apply(api.del(`/projects/${pid}/types/${encodeURIComponent(t)}`))}>
              ✕
            </button>
          </div>
        ))}
      </div>
      <form onSubmit={add} className="addrow">
        <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="New label…" aria-label="New label" />
        <button className="ghost">Add</button>
      </form>
    </div>
  );
}

// Labeling instructions: what counts as each label, unclear cases; shown while annotating. Saved when the box loses focus.
function Instructions({ pid, p, setP, setError }) {
  const [text, setText] = useState(p.instructions || "");
  const save = () =>
    text !== (p.instructions || "") &&
    api
      .post(`/projects/${pid}/instructions`, { text })
      .then((x) => setP((y) => ({ ...y, instructions: x.instructions })))
      .catch((e) => setError(e.message));
  return (
    <div className="panel">
      <h3>Instructions</h3>
      <p className="muted small">
        For the people annotating: what counts as each label and how to handle unclear cases. The AI only reads the label names, not these rules: apply them when you accept or reject its
        proposals. Shown while annotating and included in exports; saved when you click outside the box.
      </p>
      <textarea className="input" rows={5} maxLength={5000} value={text} onChange={(e) => setText(e.target.value)} onBlur={save} placeholder="e.g. car: include the mirrors; skip cars less than half visible" />
    </div>
  );
}

// The timed test of manual vs AI-assisted work (decided 2026-11-30, from how such tests are run): the same person,
// different images, ABBA order so practice and tiredness hit both modes alike; untimed warm-ups; active time only
function TimedTest({ pid, p, setP, setError }) {
  const t = p.test;
  const [report, setReport] = useState(null);
  useEffect(() => {
    if (t?.status === "finished") api.get(`/projects/${pid}/test/report`).then(setReport).catch((e) => setError(e.message));
  }, [t?.id, t?.status]);
  // hand the project with its running test to the annotation screen, so its first moment already has the right mode
  const open = (test, next) => {
    const q = { ...p, test };
    setP(q);
    remember(pid, q);
    go(pid, next);
  };
  const start = (first) =>
    api
      .post(`/projects/${pid}/test/start`, { first })
      .then((x) => open(x, x.images[0].id))
      .catch((e) => setError(e.message));
  const stop = () =>
    api
      .post(`/projects/${pid}/test/stop`)
      .then((x) => setP((y) => ({ ...y, test: x })))
      .catch((e) => setError(e.message));
  const done = new Set(p.images.filter((i) => i.done).map((i) => i.id));
  const todo = p.images.length - done.size;
  const running = t?.status === "running";
  const next = running && t.images.find((i) => !done.has(i.id));
  return (
    <section className="two">
      <div className="panel">
        <h3>Timed test: manual vs AI-assisted</h3>
        <p className="muted small">Measures how much time the AI saves on your own images. You annotate the images still to do; the app switches the AI off or on for each one and times you.</p>
        <ul className="howto">
          <li>
            The images are shuffled and come in <b>ABBA order</b>: <b>Manual</b> (AI off, polygons only) and <b>AI assisted</b> forward, then reversed (blocks of up to 5), so practice and tiredness affect both
            modes alike.
          </li>
          <li>
            The first image of each mode is an untimed <b>warm-up</b>.
          </li>
          <li>
            The clock counts <b>active time</b>: after 30 s without mouse or keyboard input it pauses and drops those 30 s, and a hidden tab doesn't count, so breaks are left out.
          </li>
          <li>
            Annotate each image completely, then <b>Done</b> (N). The test ends by itself after the last image, and the report appears here.
          </li>
        </ul>
        {running ? (
          <div className="split">
            <span>
              {t.images.filter((i) => done.has(i.id)).length} of {t.images.length} test images done
            </span>
            <div className="pair">
              <button className="primary" onClick={() => open(t, next.id)} disabled={!next}>
                Continue test →
              </button>
              <button className="ghost" onClick={stop}>
                Stop test
              </button>
            </div>
          </div>
        ) : (
          <div>
            <p className="muted small">
              {todo < 4 ? `A test needs at least 4 images still to do (${todo} now): upload more, or mark done ones as to do.` : `Uses the ${plural(todo, "image")} still to do.`}
              {t ? " A new test replaces this report: download it first." : ""}
            </p>
            <div className="pair">
              <button className="primary" disabled={todo < 4} onClick={() => start("manual")}>
                Manual first
              </button>
              <button className="ghost" disabled={todo < 4} onClick={() => start("ai")}>
                AI assisted first
              </button>
            </div>
            <p className="muted small">With several people, alternate which mode comes first.</p>
          </div>
        )}
      </div>
      {report && <TestReport pid={pid} r={report} />}
    </section>
  );
}

function TestReport({ pid, r }) {
  const s = r.summary;
  const cell = (v, c) => (v == null ? "–" : c ? `${v} (${c[0]}–${c[1]})` : v);
  const rows = [
    ["Timed images (warm-ups left out)", (m) => m.images],
    ["Total active time, timed images", (m) => `${Math.floor(Math.round(m.total_s) / 60)} min ${Math.round(m.total_s) % 60} s`],
    ["Objects saved", (m) => m.objects],
    ["Seconds per object: total ÷ objects (95% range)", (m) => cell(m.s_per_object, m.s_per_object_ci)],
    ["Seconds per image, median (95% range)", (m) => cell(m.s_per_image, m.s_per_image_ci)],
    ["Clicks per object", (m) => cell(m.clicks_per_object)],
    ["Objects from accepted AI suggestions", (m) => m.from_ai],
    ["AI suggestions rejected", (m) => m.rejected],
    ["Idle seconds (not counted)", (m) => m.idle_s],
  ];
  return (
    <div className="panel">
      <h3>Report{r.test.stopped_early ? " (stopped early)" : ""}</h3>
      <table className="report">
        <thead>
          <tr>
            <th />
            <th>Manual</th>
            <th>AI assisted</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, f]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{f(s.manual)}</td>
              <td>{f(s.ai)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        <b>Speed-up with AI:</b> {cell(s.speedup_per_object && `${s.speedup_per_object}×`, s.speedup_per_object_ci)} per object,{" "}
        {cell(s.speedup_per_image && `${s.speedup_per_image}×`, s.speedup_per_image_ci)} per image
      </p>
      <p className="muted small">
        Seconds per object: all active time ÷ objects saved; per image: medians; 95% bootstrap ranges. One annotator: this shows the size of the effect on these images, not a general result. Objects from accepted AI suggestions were
        checked by you but drawn by the AI.
      </p>
      <div className="pair">
        <a className="ghost" href={`/api/projects/${pid}/test/report?format=md`}>
          Report (.md)
        </a>
        <a className="ghost" href={`/api/projects/${pid}/test/report?format=images.csv`}>
          Per image (.csv)
        </a>
        <a className="ghost" href={`/api/projects/${pid}/test/report?format=objects.csv`}>
          Per object (.csv)
        </a>
      </div>
    </div>
  );
}

// Checks before exporting, so problems show up before training, not after (the idea of a "dataset health" view):
// labels too rare to learn, lopsided label counts, labels never used, images with objects that aren't marked done
function Health({ p }) {
  const counts = p.types.map((t) => [t, p.label_counts?.[t] || 0]);
  const used = counts.filter(([, n]) => n > 0);
  const rare = used.filter(([, n]) => n < 10);
  const most = Math.max(0, ...used.map(([, n]) => n));
  const least = Math.min(...used.map(([, n]) => n));
  const unused = counts.filter(([, n]) => n === 0).map(([t]) => t);
  const open = p.images.filter((i) => !i.done && i.annotations > 0).length;
  const untouched = p.images.filter((i) => !i.done && !i.annotations).length;
  const list = (l) => l.slice(0, 6).join(", ") + (l.length > 6 ? ` and ${l.length - 6} more` : "");
  const items = [
    rare.length > 0 && ["warn", `${list(rare.map(([t, n]) => `${t} (${n})`))}: fewer than 10 objects each, very few for a model to learn from`],
    used.length > 1 && most >= 10 * least && ["warn", `Lopsided labels: ${most} objects of the most common, ${least} of the rarest (10× or more); a model trained on this favours the common ones`],
    open > 0 && ["warn", `${plural(open, "image")} with objects ${open === 1 ? "isn't" : "aren't"} marked done: exported, but may still be missing objects`],
    unused.length > 0 && ["info", `Never used: ${list(unused)} (still in the export's list of classes)`],
    untouched > 0 && ["info", `${plural(untouched, "image")} nobody has looked at yet ${untouched === 1 ? "stays" : "stay"} out of the export`],
  ].filter(Boolean);
  if (!used.length) items.unshift(["warn", "No objects saved yet: the export would hold no annotations"]);
  return (
    <div className="panel health">
      <h3>Before you export</h3>
      {items.length ? (
        <ul>
          {items.map(([kind, text]) => (
            <li key={text} className={kind}>
              <span aria-hidden="true">{kind === "warn" ? "⚠" : "ℹ"}</span> {text}
            </li>
          ))}
        </ul>
      ) : (
        <p className="ok">✓ Ready: every label has at least 10 objects, the counts are balanced, and every image with objects is marked done.</p>
      )}
    </div>
  );
}

const FORMATS = [
  ["coco", "COCO", "Instance segmentation with polygons. Works with most training tools."],
  ["yolo-seg", "YOLO outlines", "Segmentation labels for Ultralytics YOLO, one line per object."],
  ["yolo-det", "YOLO boxes", "Detection labels: one box per object."],
];
const TABS = [
  ["images", "Images"],
  ["labels", "Labels"],
  ["loop", "Learning loop"],
  ["test", "Timed test"],
  ["export", "Export"],
  ["settings", "Settings"],
];

function Project({ pid }) {
  const [p, setP] = useState(null);
  const [ai, setAi] = useState(aiMode(pid));
  // a finished timed test opens this page on its report (the annotator leaves a note)
  const [tab, setTab] = useState(() => {
    const k = sessionStorage.getItem(`tab:${pid}`);
    sessionStorage.removeItem(`tab:${pid}`);
    return k || "images";
  });
  const [filter, setFilter] = useState("all");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [over, setOver] = useState(false); // files dragged over the drop zone
  const [name, setName] = useState(""); // the name field in Settings
  const [deleting, setDeleting] = useState(false);
  const [note, setNote] = useState(""); // after an upload: images left out because they were already in the project
  // ticked images (Images tab), for deleting: a tick box on each thumbnail; once one is ticked a click on a thumbnail
  // ticks it instead of opening it (GNOME HIG, selection mode) and Shift+click ticks the range from the last one
  // (Google Photos); Esc or Cancel unticks all
  const [ticked, setTicked] = useState([]);
  const anchor = useRef(null);
  const [removing, setRemoving] = useState(null); // the images the delete dialog asks about
  const picker = useRef(null);
  const folder = useRef(null);
  const load = () => api.get(`/projects/${pid}`).then(setP).catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, [pid]);
  useEffect(() => {
    if (p) setName(p.name); // follows the saved name, not every refresh (one comes every 3 s while inspection builds)
  }, [p?.name]);
  // saved when the field is left (Enter leaves it too); an emptied field goes back to the saved name
  const rename = () => {
    if (!name.trim()) return setName(p.name);
    if (name.trim() === p.name) return setName(p.name);
    api
      .post(`/projects/${pid}/name`, { name })
      .then((x) => setP((y) => ({ ...y, name: x.name })))
      .catch((e) => setError(e.message));
  };
  useEffect(() => {
    // poll while the inspection module (layer 2) is building
    if (!p?.layer2?.startsWith("building")) return;
    const t = setTimeout(load, 3000);
    return () => clearTimeout(t);
  }, [p]);
  // the server decides what it can read; files it skips (other formats, damaged files) are named, not silently dropped,
  // and so are images already in the project (left out, so uploading a folder again adds only what is new)
  const upload = async (url, files, what) => {
    if (!files.length) return;
    setBusy(`Uploading ${files.length} ${what}…`);
    setError("");
    setNote("");
    const names = (l) => l.slice(0, 10).join(", ") + (l.length > 10 ? ` and ${l.length - 10} more` : ""); // a folder can hold many
    try {
      const r = await api.upload(url, files);
      setP(r);
      if (r.duplicates?.length) setNote(`${plural(r.duplicates.length, "image")} already in the project, left out: ${names(r.duplicates)}`);
      if (r.skipped?.length) setError(`Skipped ${r.skipped.length} file${r.skipped.length > 1 ? "s" : ""} that ${r.skipped.length > 1 ? "aren't" : "isn't"} a readable JPG, PNG, BMP or TIFF: ${names(r.skipped)}`);
    } catch (e) {
      setError(e.message);
    }
    setBusy("");
  };
  // from a file input; it is emptied afterwards, or picking the same folder again (to add what's new) would do nothing
  // sorted by path in natural order (day1 before day2, frame_2 before frame_10): images queue in folder order, and of
  // two identical files the first by name is kept (the browser's own order is arbitrary)
  const picked = (url, what) => (e) => {
    const path = (f) => f.webkitRelativePath || f.name;
    const files = [...e.target.files].sort((a, b) => path(a).localeCompare(path(b), undefined, { numeric: true }));
    e.target.value = "";
    upload(url, files, what);
  };
  const toggleAi = () => {
    localStorage.setItem(`ai:${pid}`, ai ? "off" : "on");
    setAi(!ai);
  };
  useEffect(() => setTicked([]), [filter, tab]);
  useEffect(() => {
    if (!ticked.length || removing) return;
    const esc = (e) => e.key === "Escape" && setTicked([]);
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [ticked.length, removing]);
  if (!p) return <p className="muted">{error || "Loading…"}</p>;
  const done = p.images.filter((i) => i.done).length;
  const complete = p.images.length > 0 && done === p.images.length; // finished: the next step is the export
  // during a timed test, Start annotating opens the test's next image (in its order, so the warm-ups come first); before
  // 2026-11-30 it opened the first image to do, and a test could be annotated without its clock
  const testNext = p.test?.status === "running" && p.test.images.find((x) => !p.images.find((i) => i.id === x.id)?.done);
  const next = (testNext && p.images.find((i) => i.id === testNext.id)) || p.images.find((i) => !i.done) || p.images[0];
  const pct = p.images.length ? Math.round((100 * done) / p.images.length) : 0;
  const shown = p.images.filter((i) => filter === "all" || (filter === "done") === !!i.done);
  const tick = (i, range) => {
    const ids = shown.map((x) => x.id);
    if (range && ids.includes(anchor.current)) {
      const [a, b] = [ids.indexOf(anchor.current), ids.indexOf(i.id)].sort((x, y) => x - y);
      setTicked((s) => [...new Set([...s, ...ids.slice(a, b + 1)])]);
    } else setTicked((s) => (s.includes(i.id) ? s.filter((x) => x !== i.id) : [...s, i.id]));
    anchor.current = i.id;
  };
  return (
    <>
      <div className="crumb">
        <a href="#/">Projects</a> / {p.name}
      </div>
      <div className="hero">
        <svg className="ring" viewBox="0 0 36 36" role="img" aria-label={`${pct}% of images done`}>
          <circle cx="18" cy="18" r="15" fill="none" stroke="var(--surface2)" strokeWidth="3.5" />
          <circle cx="18" cy="18" r="15" fill="none" stroke="var(--ok)" strokeWidth="3.5" strokeLinecap="round" strokeDasharray={`${(94.25 * pct) / 100} 94.25`} transform="rotate(-90 18 18)" />
          <text x="18" y="20.5" textAnchor="middle" fontSize="7.5" fontWeight="700" fill="currentColor">
            {pct}%
          </text>
        </svg>
        <div className="grow">
          <h1>{p.name}</h1>
          <div className="stats">
            <div>
              <b>{p.images.length}</b>
              <span>images</span>
            </div>
            <div>
              <b>
                {done} / {p.images.length}
              </b>
              <span>done</span>
            </div>
            <div>
              <b>{p.annotations}</b>
              <span>objects</span>
            </div>
            <div>
              <b>{p.types.length}</b>
              <span>labels</span>
            </div>
            <div>
              <b>{ai ? "On" : "Off"}</b>
              <span>AI assistance</span>
            </div>
          </div>
          <p className="muted small autosave">
            {complete ? <b className="ok">✓ All {p.images.length} images done. </b> : null}
            Saved automatically as you work: each object when you save it, each image when you mark it done. Nothing to save by hand
            {complete ? "; export the dataset, or back up the whole project (Export tab)." : "."}
          </p>
        </div>
        <div className="actions">
          {complete ? (
            <>
              <button className="primary" onClick={() => setTab("export")} data-tour="start">
                Export dataset →
              </button>
              <button className="ghost" onClick={() => go(pid, p.images[0].id)}>
                Review images
              </button>
            </>
          ) : next ? (
            <button className="primary" onClick={() => go(pid, next.id)} data-tour="start">
              {done ? "Continue annotating" : "Start annotating"} →
            </button>
          ) : (
            <button className="primary" onClick={() => picker.current?.click()} data-tour="start">
              Upload images to start
            </button>
          )}
          {/* uploading lives in the Images tab's drop zone (drag, browse, choose a folder), right above the images */}
          <input ref={picker} type="file" multiple accept="image/*" hidden onChange={picked(`/projects/${pid}/images`, "images")} />
          {/* a whole folder with its subfolders (webkitdirectory: every current browser, MDN) */}
          <input ref={folder} type="file" webkitdirectory="" hidden onChange={picked(`/projects/${pid}/images`, "files from the folder")} />
        </div>
      </div>
      {(error || busy) && <p className={error ? "error" : "muted"}>{error || busy}</p>}
      {note && !busy && <p className="muted">{note}</p>}
      <div className="tabs" role="tablist">
        {TABS.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={`tab ${tab === k ? "on" : ""}`} onClick={() => setTab(k)} data-tour={k}>
            {label}
          </button>
        ))}
      </div>
      {tab === "images" && (
        <section>
          <div
            className={`drop ${over ? "over" : ""}`}
            data-tour="drop"
            onDragOver={(e) => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setOver(false);
              upload(`/projects/${pid}/images`, e.dataTransfer.files, "images");
            }}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <path d="M12 16V4M7 9l5-5 5 5" />
              <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
            </svg>
            <div>
              <b>Drop images here</b> or{" "}
              <button className="link" onClick={() => picker.current?.click()}>
                browse
              </button>{" "}
              or{" "}
              <button className="link" onClick={() => folder.current?.click()}>
                choose a folder
              </button>
              <div className="muted small">JPG, PNG, BMP or TIFF; photos with a rotation tag are turned upright</div>
            </div>
          </div>
          {p.images.length > 0 && (
            <div className="filters">
              {[
                ["all", "All", p.images.length],
                ["todo", "To do", p.images.length - done],
                ["done", "Done", done],
              ].map(([k, label, n]) => (
                <button key={k} className={`pill ${filter === k ? "on" : ""}`} onClick={() => setFilter(k)}>
                  {label} {n}
                </button>
              ))}
            </div>
          )}
          {ticked.length > 0 && (
            <div className="selbar" role="toolbar" aria-label="Ticked images">
              <b>{ticked.length} ticked</b>
              {ticked.length < shown.length && (
                <button className="link" onClick={() => setTicked(shown.map((i) => i.id))}>
                  Tick all {shown.length}
                </button>
              )}
              <span className="grow" />
              <button className="ghost" onClick={() => setTicked([])}>
                Cancel <kbd>Esc</kbd>
              </button>
              <button className="danger" onClick={() => setRemoving(p.images.filter((i) => ticked.includes(i.id)))}>
                Delete {plural(ticked.length, "image")}
              </button>
            </div>
          )}
          <div className={`thumbs ${ticked.length ? "picking" : ""}`}>
            {shown.map((i) => (
              <div key={i.id} className={`thumb ${ticked.includes(i.id) ? "picked" : ""}`}>
                <a href={`#/p/${pid}/${i.id}`} title={i.name} onClick={(e) => (ticked.length || e.shiftKey) && (e.preventDefault(), tick(i, e.shiftKey))}>
                  <img src={imageUrl(pid, i.id)} loading="lazy" alt={i.name} />
                  <span className={`badge ${i.done ? "done" : ""}`}>
                    {i.flagged ? "● " : ""}
                    {i.done ? "✓ " : ""}
                    {i.annotations ? `${i.annotations} object${i.annotations > 1 ? "s" : ""}` : i.done ? "nothing to annotate" : "to do"}
                  </span>
                </a>
                <input type="checkbox" className="tick" checked={ticked.includes(i.id)} onChange={(e) => tick(i, e.nativeEvent.shiftKey)} aria-label={`Tick ${i.name}`} />
              </div>
            ))}
          </div>
          {p.images.length > 0 && !shown.length && <p className="muted">No images here.</p>}
          {removing && (
            <DeleteImages
              pid={pid}
              images={removing}
              onClose={() => setRemoving(null)}
              onDone={(x) => {
                setTicked([]);
                setNote(`Deleted ${plural(x.images, "image")}${x.objects ? ` and ${plural(x.objects, "saved object")}` : ""}.`);
                load();
              }}
            />
          )}
        </section>
      )}
      {tab === "labels" && <Labels pid={pid} p={p} setP={setP} setError={setError} />}
      {tab === "loop" && <Loop pid={pid} />}
      {tab === "test" && <TimedTest pid={pid} p={p} setP={setP} setError={setError} />}
      {tab === "export" && (
        <section>
          <Health p={p} />
          <div className="formats">
            {FORMATS.map(([k, name, about]) => (
              <div key={k} className="panel">
                <h3>{name}</h3>
                <p className="muted">{about}</p>
                <a className="ghost" href={`/api/projects/${pid}/export?format=${k}`}>
                  Download .zip
                </a>
              </div>
            ))}
          </div>
          <p className="muted small">
            Every export includes the images that were annotated or marked done (images nobody has looked at stay out), split 70 / 20 / 10 into train / valid / test by
            count (small sets can end up with no valid or test images; the README in the zip lists the counts), and your labeling instructions. Each image keeps its part
            from the first export it was in, so exporting again after adding images never moves an image between train, valid and test.
          </p>
          <div className="panel split backup">
            <div>
              <h3>Back up the whole project</h3>
              <p className="muted small">
                One .zip with everything (images, outlines, labels, instructions, settings, what label suggestions learned) to keep or move to another computer; bring it back
                with “Import backup” on the Projects page. The trained detector isn't included: train again after restoring.
              </p>
            </div>
            <a className="ghost" href={`/api/projects/${pid}/backup`}>
              Download backup
            </a>
          </div>
        </section>
      )}
      {tab === "settings" && (
        <section className="two">
          <Instructions pid={pid} p={p} setP={setP} setError={setError} />
          <div className="stack">
          <div className="panel">
            <label className="field">
              <span>Project name</span>
              <input
                className="input"
                value={name}
                onChange={(e) => setName(e.target.value)}
                onBlur={rename}
                onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
              />
            </label>
          </div>
          <div className="panel stack">
            <div className="split">
              <div>
                <h3>AI assistance</h3>
                <p className="muted small">{ai ? "On: outline by clicking, label suggestions, Find my labels" : "Off: manual drawing only (for comparison)"}</p>
              </div>
              <button className={`toggle ${ai ? "on" : ""}`} role="switch" aria-checked={ai} aria-label="AI assistance" onClick={toggleAi} />
            </div>
            {ai && (
              <div>
                <h3>A first click outlines</h3>
                <DetailChoice
                  value={p.detail || "whole"}
                  onChange={(d) => api.post(`/projects/${pid}/detail`, { detail: d }).then((x) => setP((y) => ({ ...y, detail: x.detail }))).catch((e) => setError(e.message))}
                />
              </div>
            )}
            <details>
              <summary>
                <b>Inspection mode</b> <span className="muted small">(optional) · {p.layer2}</span>
              </summary>
              <p className="muted small">
                For inspection projects (products, parts, surfaces): upload 10 or more images of normal, defect-free items, and the app highlights areas of each image that look different
                from them, with the most similar normal image for comparison. {p.good} normal images so far.
              </p>
              <label className="ghost">
                Upload normal images
                <input type="file" multiple accept="image/*" hidden onChange={picked(`/projects/${pid}/good`, "normal images")} />
              </label>
            </details>
          </div>
          <div className="panel split">
            <div>
              <h3>Delete project</h3>
              <p className="muted small">Removes its images, objects and everything learned from them. Back it up first (Export tab) to be able to bring it back.</p>
            </div>
            <button className="danger" onClick={() => setDeleting(true)}>
              Delete…
            </button>
          </div>
          </div>
        </section>
      )}
      {deleting && (
        <DeleteProject project={{ ...p, id: pid }} images={p.images.length} objects={p.annotations} onClose={() => setDeleting(false)} onDone={() => go()} />
      )}
    </>
  );
}
