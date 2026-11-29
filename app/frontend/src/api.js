// Thin wrapper around the backend API (app/backend/main.py); errors carry the server's message.
const json = async (r) => {
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};

export const api = {
  get: (url) => fetch(`/api${url}`).then(json),
  post: (url, body) =>
    fetch(`/api${url}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    }).then(json),
  del: (url) => fetch(`/api${url}`, { method: "DELETE" }).then(json),
  upload: (url, files) => {
    const form = new FormData();
    [...files].forEach((f) => form.append("files", f, f.webkitRelativePath || f.name)); // from a folder: its path inside it
    return fetch(`/api${url}`, { method: "POST", body: form }).then(json);
  },
};

export const imageUrl = (pid, iid) => `/api/projects/${pid}/images/${iid}/file`;
export const goodUrl = (pid, name) => `/api/projects/${pid}/good/${name}`;

// Fixed colour per type position, so a type keeps its colour across photos, and no two types share one: Sasha
// Trubetskoy's distinct colours (the first 10 as before; the very dark navy and black left out for the dark screen),
// then hues spaced by the golden angle for the 20th label on.
const COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#9a6324", "#469990",
  "#ffe119", "#fabed4", "#dcbeff", "#aaffc3", "#ffd8b1", "#fffac8", "#808000", "#a9a9a9", "#800000"];
export const typeColor = (types, t) => {
  const i = Math.max(0, types.indexOf(t));
  return i < COLORS.length ? COLORS[i] : `hsl(${Math.round((i * 137.508) % 360)} 75% 60%)`;
};
