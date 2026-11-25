import { useEffect, useState } from "react";
import { api, imageUrl } from "./api.js";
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
  const [error, setError] = useState("");
  useEffect(() => {
    api.get("/projects").then(setList).catch((e) => setError(e.message));
  }, []);
  const create = async (e) => {
    e.preventDefault();
    const p = await api.post("/projects", { name, types: types.split(",") });
    go(p.id);
  };
  return (
    <div className="page">
      <h1>Defect annotation</h1>
      <p className="muted">One project per product: the AI learns that product's good parts and defect types.</p>
      {error && <p className="error">{error}</p>}
      <div className="cards">
        {list.map((p) => (
          <a key={p.id} className="card" href={`#/p/${p.id}`}>
            <b>{p.name}</b>
            <span className="muted">
              {p.images} photos · {p.types.length} defect types
            </span>
          </a>
        ))}
      </div>
      <form className="panel" onSubmit={create}>
        <h2>New project</h2>
        <label>
          Product name
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. pcb4" required />
        </label>
        <label>
          Defect types (comma separated, more can be added while labelling)
          <input value={types} onChange={(e) => setTypes(e.target.value)} placeholder="e.g. Missing, Scratch, Dirt" />
        </label>
        <button>Create</button>
      </form>
    </div>
  );
}

export const aiMode = (pid) => localStorage.getItem(`ai:${pid}`) !== "off";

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
          <h2>Photos to label</h2>
          <p className="muted">
            {p.images.length} photos · {done} done · {p.annotations} defects outlined
          </p>
          <label className="button">
            Upload photos
            <input type="file" multiple accept="image/*" hidden onChange={(e) => upload(`/projects/${pid}/images`, e.target.files, "photos")} />
          </label>
          {next && (
            <button onClick={() => go(pid, next.id)} className="primary">
              {done ? "Continue labelling" : "Start labelling"}
            </button>
          )}
          <a className="button" href={`/api/projects/${pid}/export`}>
            Export (COCO + images)
          </a>
        </div>
        <div className="panel">
          <h2>AI assistance</h2>
          <label className="switch">
            <input type="checkbox" checked={ai} onChange={toggleAi} /> {ai ? "On: outline by clicking, type suggestions, highlights" : "Off: manual drawing only (for comparison)"}
          </label>
          <p className="muted">
            Highlights of unusual areas: <b>{p.layer2}</b> ({p.good} good photos)
          </p>
          <label className="button">
            Upload good photos (defect-free, 10 or more)
            <input type="file" multiple accept="image/*" hidden onChange={(e) => upload(`/projects/${pid}/good`, e.target.files, "good photos")} />
          </label>
          <p className="muted">Defect types: {p.types.join(", ") || "none yet"}</p>
        </div>
      </div>
      {busy && <p>{busy}</p>}
      <div className="grid">
        {p.images.map((i) => (
          <a key={i.id} className={`thumb ${i.done ? "done" : ""}`} href={`#/p/${pid}/${i.id}`} title={i.name}>
            <img src={imageUrl(pid, i.id)} loading="lazy" alt={i.name} />
            <span>
              {i.flagged ? "● " : ""}
              {i.annotations ? `${i.annotations} defect${i.annotations > 1 ? "s" : ""}` : i.done ? "no defect" : ""}
            </span>
          </a>
        ))}
      </div>
    </div>
  );
}
