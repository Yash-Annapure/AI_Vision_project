import { useEffect, useState } from "react";
import { api, imageUrl, typeColor } from "./api.js";
import Annotator from "./Annotator.jsx";

// Routes in the URL hash, so refresh and back work: #/ (projects), #/p/<project>, #/p/<project>/<image>
const route = () => {
  const [, p, pid, iid] = window.location.hash.split("/");
  return p === "p" ? { pid, iid } : {};
};
export const go = (pid, iid) => (window.location.hash = pid ? `#/p/${pid}${iid ? `/${iid}` : ""}` : "#/");

export default function App() {
  const [{ pid, iid }, setRoute] = useState(route());
  useEffect(() => {
    const on = () => setRoute(route());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  if (pid && iid) return <Annotator key={iid} pid={pid} iid={iid} />;
  if (pid) return <Project pid={pid} />;
  return <Projects />;
}

function Projects() {
  const [list, setList] = useState([]);
  const [name, setName] = useState("");
  const [types, setTypes] = useState("");
  const [detail, setDetail] = useState("whole");
  const [error, setError] = useState("");
  useEffect(() => {
    api.get("/projects").then(setList).catch((e) => setError(e.message));
  }, []);
  const create = async (e) => {
    e.preventDefault();
    const p = await api.post("/projects", { name, types: types.split(","), detail });
    go(p.id);
  };
  return (
    <div className="page">
      <h1>AI-assisted annotation</h1>
      <p className="muted">Any images, your own labels. Outline an object with a click; the AI learns your labels from what you save.</p>
      {error && <p className="error">{error}</p>}
      <div className="cards">
        {list.map((p) => (
          <a key={p.id} className="card" href={`#/p/${p.id}`}>
            <b>{p.name}</b>
            <span className="muted">
              {p.images} images · {p.types.length} labels
            </span>
          </a>
        ))}
      </div>
      <form className="panel" onSubmit={create}>
        <h2>New project</h2>
        <label>
          Project name
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. street scenes, cell images, pcb4" required />
        </label>
        <label>
          Labels (comma separated; you can add, rename and delete them later)
          <input value={types} onChange={(e) => setTypes(e.target.value)} placeholder="e.g. car, person, bicycle" />
        </label>
        <Detail value={detail} onChange={setDetail} />
        <button>Create</button>
      </form>
    </div>
  );
}

// what a first click outlines; a project setting, changeable later
const Detail = ({ value, onChange }) => (
  <label>
    A first click outlines
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="whole">Whole objects (cars, people, animals, products)</option>
      <option value="small">Small details (defects, scratches, specks)</option>
    </select>
  </label>
);

export const aiMode = (pid) => localStorage.getItem(`ai:${pid}`) !== "off";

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
      <h2>Learning loop</h2>
      <p className="muted">
        Trains a detector (YOLO26) on the images you have marked done; it then proposes outlines on the other images, which you accept or reject. Retrain as your labels grow.
      </p>
      {s && (
        <p>
          <b>{s.status}</b>
          {s.meta &&
            ` · last trained on ${s.meta.images} done images (${s.meta.objects} objects) in ${s.meta.seconds} s; mask mAP50 on ${s.meta.held_out} held-out images: ${
              s.meta.map50 == null ? "n/a" : s.meta.map50.toFixed(2)
            }${s.meta.held_out < 10 ? " (few images: a rough number)" : ""}`}
        </p>
      )}
      <button onClick={train} disabled={!s || busy || s.ready_images < s.min}>
        {s?.meta ? "Retrain" : "Train"} on my labels ({s?.ready_images ?? 0} images marked done with objects{s && s.ready_images < s.min ? `, ${s.min} needed` : ""})
      </button>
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
  return (
    <div className="panel">
      <h2>Labels</h2>
      {!p.types.length && <p className="muted">No labels yet: add some here, or while annotating.</p>}
      {p.types.map((t) => (
        <div key={t} className="label-row">
          <span className="swatch" style={{ background: typeColor(p.types, t) }} />
          {editing === t ? (
            <form onSubmit={rename}>
              <input
                autoFocus
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                onKeyDown={(e) => e.key === "Escape" && setEditing(null)}
                title="Enter to rename, Esc to cancel"
              />
            </form>
          ) : (
            <span className="label-name">{t}</span>
          )}
          <span className="muted">{p.label_counts?.[t] || 0}</span>
          <button
            title="Rename (renaming onto another label merges them)"
            aria-label={`Rename ${t}`}
            onClick={() => {
              setEditing(t);
              setNewName(t);
            }}
          >
            ✎
          </button>
          <button title="Delete (only if unused)" aria-label={`Delete ${t}`} onClick={() => apply(api.del(`/projects/${pid}/types/${encodeURIComponent(t)}`))}>
            ✕
          </button>
        </div>
      ))}
      <form onSubmit={add}>
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="New label…" />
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
      <h2>Instructions</h2>
      <p className="muted">
        For the people annotating: what counts as each label and how to handle unclear cases. The AI only reads the label names, not these rules: apply them when you accept or reject
        its proposals. Shown while annotating and included in exports; saved when you click outside the box.
      </p>
      <textarea rows={4} maxLength={5000} value={text} onChange={(e) => setText(e.target.value)} onBlur={save} placeholder="e.g. car: include the mirrors; skip cars less than half visible" />
    </div>
  );
}

function Project({ pid }) {
  const [p, setP] = useState(null);
  const [ai, setAi] = useState(aiMode(pid));
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const load = () => api.get(`/projects/${pid}`).then(setP).catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, [pid]);
  useEffect(() => {
    // poll while layer 2 is building
    if (!p?.layer2?.startsWith("building")) return;
    const t = setTimeout(load, 3000);
    return () => clearTimeout(t);
  }, [p]);
  const upload = async (url, files, what) => {
    setBusy(`Uploading ${files.length} ${what}…`);
    try {
      setP(await api.upload(url, files));
    } catch (e) {
      setError(e.message);
    }
    setBusy("");
  };
  const toggleAi = () => {
    localStorage.setItem(`ai:${pid}`, ai ? "off" : "on");
    setAi(!ai);
  };
  if (!p) return <div className="page">{error || "Loading…"}</div>;
  const done = p.images.filter((i) => i.done).length;
  const next = p.images.find((i) => !i.done) || p.images[0];
  return (
    <div className="page">
      <a href="#/">← Projects</a>
      <h1>{p.name}</h1>
      {error && <p className="error">{error}</p>}
      <div className="row">
        <div className="panel">
          <h2>Images</h2>
          <p className="muted">
            {p.images.length} images · {done} done · {p.annotations} objects annotated
          </p>
          <label className="button">
            Upload images
            <input type="file" multiple accept="image/*" hidden onChange={(e) => upload(`/projects/${pid}/images`, e.target.files, "images")} />
          </label>
          {next && (
            <button onClick={() => go(pid, next.id)} className="primary">
              {done ? "Continue annotating" : "Start annotating"}
            </button>
          )}
          <div className="exports">
            Export with images:
            <a className="button" href={`/api/projects/${pid}/export?format=coco`} title="COCO instance segmentation (polygons)">
              COCO
            </a>
            <a className="button" href={`/api/projects/${pid}/export?format=yolo-seg`} title="YOLO segmentation labels (outlines)">
              YOLO outlines
            </a>
            <a className="button" href={`/api/projects/${pid}/export?format=yolo-det`} title="YOLO detection labels (boxes)">
              YOLO boxes
            </a>
          </div>
          <h2 className="gap">AI assistance</h2>
          <label className="switch">
            <input type="checkbox" checked={ai} onChange={toggleAi} /> {ai ? "On: outline by clicking, label suggestions" : "Off: manual drawing only (for comparison)"}
          </label>
          {ai && (
            <Detail
              value={p.detail || "whole"}
              onChange={(d) => api.post(`/projects/${pid}/detail`, { detail: d }).then((x) => setP((y) => ({ ...y, detail: x.detail }))).catch((e) => setError(e.message))}
            />
          )}
        </div>
        <Labels pid={pid} p={p} setP={setP} setError={setError} />
      </div>
      <Instructions pid={pid} p={p} setP={setP} setError={setError} />
      <Loop pid={pid} />
      <details className="panel">
        <summary>
          Optional: inspection mode (highlight unusual areas) · <b>{p.layer2}</b>
        </summary>
        <p className="muted">
          For inspection projects (products, parts, surfaces): upload 10 or more images of normal, defect-free items, and the app highlights areas of each image that look different from them, with the most
          similar normal image for comparison. {p.good} normal images so far.
        </p>
        <label className="button">
          Upload normal images
          <input type="file" multiple accept="image/*" hidden onChange={(e) => upload(`/projects/${pid}/good`, e.target.files, "normal images")} />
        </label>
      </details>
      {busy && <p>{busy}</p>}
      <div className="grid">
        {p.images.map((i) => (
          <a key={i.id} className={`thumb ${i.done ? "done" : ""}`} href={`#/p/${pid}/${i.id}`} title={i.name}>
            <img src={imageUrl(pid, i.id)} loading="lazy" alt={i.name} />
            <span>
              {i.flagged ? "● " : ""}
              {i.annotations ? `${i.annotations} object${i.annotations > 1 ? "s" : ""}` : i.done ? "nothing to annotate" : ""}
            </span>
          </a>
        ))}
      </div>
    </div>
  );
}
