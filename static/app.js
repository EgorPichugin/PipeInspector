"use strict";

const $ = id => document.getElementById(id);
const statusNames = {pending: "Pending review", confirmed: "Confirmed", rejected: "Rejected"};
const projectStates = {queued: "Queued", running: "Analyzing video", error: "Analysis interrupted", ready: "Ready"};
const state = {project: null, finding: null, mode: "frame", serial: 0, timeout: null, manualTime: 0, dirty: false};

function fmt(t) {
  if (!Number.isFinite(Number(t)) || t == null) return "—";
  const ds = Math.max(0, Math.round(Number(t) * 10));
  return Math.floor(ds / 600) + ":" + String(Math.floor(ds / 10) % 60).padStart(2, "0") + "." + ds % 10;
}
function score(v) { return Number(v).toLocaleString("en-GB", {minimumFractionDigits: 2, maximumFractionDigits: 3}); }
function projectURL(id, tail = "") { return "/api/projects/" + encodeURIComponent(id) + tail; }
function findings() { return (state.project && state.project.findings) || []; }
function report(text, error = false) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
  $("notice").classList.toggle("error", error);
}
async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body && (body.detail || body.message || body.error);
    throw new Error(typeof detail === "string" ? detail : "Server returned an error: " + response.status);
  }
  return response.status === 204 ? null : response.json().catch(() => null);
}
function node(tag, cls, value) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (value != null) el.textContent = value;
  return el;
}
function badge(status) {
  const key = Object.hasOwn(statusNames, status) ? status : "pending";
  return node("span", "tag " + key, statusNames[key]);
}
function models(f) {
  const names = [];
  if (f.resnet_score != null) names.push("ResNet " + score(f.resnet_score));
  if (f.yolo_score != null) names.push("YOLO " + score(f.yolo_score));
  return names.join(" · ") || "Added by reviewer";
}
function isPriority(f) { return Math.max(Number(f.resnet_score), Number(f.yolo_score)) >= 0.7; }
function label(f) { return f.source === "manual" ? "Manual finding" : "Displaced joint"; }
function validDistance(input) {
  const value = input.value.trim();
  if (!value) return null;
  if (!/^\d+(?:[.,]\d+)?$/.test(value) || !Number.isFinite(Number(value.replace(",", ".")))) {
    throw new Error("Enter a non-negative distance, for example 4.07.");
  }
  return Number(value.replace(",", "."));
}
function renderTable() {
  const filter = $("filter").value;
  const shown = findings().filter(f => filter === "all" || f.status === filter);
  $("rows").replaceChildren();
  for (const f of shown) {
    const row = node("tr");
    row.setAttribute("aria-selected", String(f.id === state.finding?.id));
    const timeCell = node("td");
    const button = node("button", "row-time", fmt(f.time_s));
    button.type = "button";
    button.title = "Open frame";
    timeCell.append(button);
    const info = node("td");
    info.append(node("span", "desc", label(f)), node("span", "model-note", models(f)));
    if (isPriority(f)) info.append(node("span", "priority", "High priority"));
    const statusCell = node("td");
    statusCell.append(badge(f.status));
    row.append(timeCell, info, node("td", "metric", f.distance_m == null ? "—" : Number(f.distance_m).toLocaleString("en-GB") + " m"), statusCell);
    row.addEventListener("click", () => selectFinding(f));
    $("rows").append(row);
  }
  $("empty").hidden = shown.length !== 0;
  $("empty").textContent = findings().length ? "No findings have this status." :
    state.project?.status === "ready" ? "No candidates were detected. Open the video to review it and add a finding." : "Findings will appear when the analysis finishes.";
}

function fitFrame() {
  const img = $("still"), viewer = img.closest(".viewer");
  if (!img.naturalWidth || !viewer.clientWidth || !viewer.clientHeight) return;
  const width = Math.min(viewer.clientWidth, viewer.clientHeight * img.naturalWidth / img.naturalHeight);
  $("image-wrap").style.setProperty("--render-w", width + "px");
}
function showBox() {
  const b = state.finding?.box;
  const valid = Array.isArray(b) && b.length === 4 && b.every(Number.isFinite) && b[2]>b[0] && b[3]>b[1];
  $("bbox-toggle").disabled = !valid;
  const visible = valid && $("bbox-toggle").checked && !$("still").hidden;
  $("box").hidden = !visible;
  if (visible) {
    const [x1,y1,x2,y2] = b.map(v => Math.max(0, Math.min(1,v)));
    Object.assign($("box").style,{left:x1*100+"%",top:y1*100+"%",width:(x2-x1)*100+"%",height:(y2-y1)*100+"%"});
  }
}
function setMode(mode) {
  state.mode = mode;
  const isFrame = mode === "frame";
  if (isFrame) $("video").pause();
  $("frame-pane").hidden = !isFrame;
  $("video-pane").hidden = isFrame;
  $("frame-tab").setAttribute("aria-pressed", String(isFrame));
  $("video-tab").setAttribute("aria-pressed", String(!isFrame));
  $("media-time").textContent = fmt(isFrame ? state.finding?.time_s : $("video").currentTime);
  if (isFrame) fitFrame();
}
function seekTo(t) {
  const video = $("video");
  if (Number.isFinite(video.duration)) {
    video.currentTime = Math.min(Math.max(0, t),video.duration);
  } else {
    video.dataset.seek = String(t);
  }
}
function allowDiscard() {
  return !state.dirty || window.confirm("Leave without saving changes?");
}
function selectFinding(f, force = false) {
  if (!force && !allowDiscard()) return;
  state.dirty = false;
  state.finding = f;
  renderTable();
  $("review-form").hidden = !f;
  $("jump").disabled = !f;
  $("full-frame").hidden = !f?.frame;
  $("still").hidden = true;
  $("placeholder").hidden = false;
  $("placeholder").textContent = f?.frame ? "Loading original frame…" : "Select a finding or open the video";
  $("still").removeAttribute("src");
  if (f) {
    $("finding-title").textContent = label(f);
    $("decision-badge").replaceChildren(badge(f.status));
    $("scores").textContent = models(f) + (isPriority(f) ? " · High priority (score ≥ 0.7)" : "");
    $("distance").value = f.distance_m == null ? "" : String(f.distance_m).replace(".", ",");
    $("comment").value = f.comment || "";
    if (f.frame) {
      $("still").src = projectURL(state.project.id, "/frames/" + encodeURIComponent(f.frame));
      $("full-frame").href = $("still").src;
    }
    seekTo(f.time_s);
    setMode("frame");
  } else {
    setMode("video");
  }
  showBox();
}
function displayProject(p, selectedId = null) {
  const different = !state.project || p.id !== state.project.id;
  state.project = p;
  $("workspace").hidden = false;
  $("welcome").hidden = true;
  $("project-name").textContent = p.name || "Inspection";
  document.title = (p.name || "Inspection") + " · PipeInspector";
  $("projects").value = p.id;
  if (different) {
    $("video").pause();
    delete $("video").dataset.seek;
    $("video").src = projectURL(p.id, "/video");
    $("filter").value = "all";
  }
  const confirmed = findings().filter(f => f.status === "confirmed").length;
  $("summary").textContent = [p.duration_s != null ? fmt(p.duration_s) + " of video" : "", "Findings: " + findings().length, "Confirmed: " + confirmed].filter(Boolean).join("  ·  ");
  $("export").hidden = p.status !== "ready";
  $("export").href = projectURL(p.id, "/export.csv");
  $("manual").disabled = p.status !== "ready";
  $("job").hidden = p.status === "ready";
  $("job-title").textContent = projectStates[p.status] || p.status;
  $("job-message").textContent = p.message || "";
  const running = ["running","queued"].includes(p.status);
  $("job-progress").hidden = !running;
  const progress = Number(p.progress);
  if (Number.isFinite(progress)) $("job-progress").value = Math.max(0,Math.min(100,progress));
  else $("job-progress").removeAttribute("value");
  $("retry").hidden = p.status !== "error";
  const f = findings().find(v => v.id === selectedId) || findings()[0] || null;
  selectFinding(f,true);
  if (running) {
    const ticket = state.serial;
    state.timeout = setTimeout(() => {
      if (ticket === state.serial) loadProject(p.id, state.finding?.id, true);
    },2000);
  }
}
async function loadProject(id, selectedId = null, quiet = false) {
  clearTimeout(state.timeout);
  const ticket = ++state.serial;
  if (!quiet) report("");
  try {
    const p = await api(projectURL(id));
    if (ticket === state.serial) displayProject(p,selectedId);
  } catch (err) {
    if (ticket === state.serial) {
      report(err.message,true);
      if (quiet && ["running","queued"].includes(state.project?.status)) state.timeout = setTimeout(() => {
        if (ticket === state.serial) loadProject(id,selectedId,true);
      },4000);
    }
  }
}
async function listProjects(preferred) {
  const projects = await api("/api/projects");
  $("projects").replaceChildren();
  for (const p of projects) {
    const opt = node("option","",p.name || p.id);
    opt.value = p.id;
    $("projects").append(opt);
  }
  $("projects").disabled = !projects.length;
  if (projects.length) {
    await loadProject(preferred || projects[0].id);
  } else {
    $("summary").textContent = "No surveys yet";
    $("workspace").hidden = true;
    $("welcome").hidden = false;
  }
}
function jsonOptions(method, body) {
  return {method,headers:{"Content-Type":"application/json"},body:JSON.stringify(body)};
}
function openUpload() {
  $("upload-error").hidden = true;
  $("upload-dialog").showModal();
  api("/api/runtime").then(runtime => {
    $("runtime-msg").textContent = runtime.message || "Install dependencies before running analysis.";
    $("runtime-msg").hidden = runtime.analysis_available !== false;
  }).catch(() => {});
}
$("new-project").onclick = $("welcome-project").onclick = openUpload;
document.querySelectorAll("dialog .close").forEach(el => el.onclick = () => el.closest("dialog").close());
$("file").onchange = () => {
  if (!$("name").value.trim()) $("name").value = ($("file").files[0]?.name || "").replace(/\.mp4$/i,"");
};
$("upload-form").onsubmit = async ev => {
  ev.preventDefault();
  const form = ev.currentTarget, file = $("file").files[0];
  const error = $("upload-error");
  error.hidden = true;
  if (!allowDiscard()) return;
  $("start").disabled = true;
  try {
    if (!file || !file.size) throw new Error("Select a non-empty MP4 file.");
    const input = new FormData(form), name = String(input.get("name")).trim();
    if (!name) throw new Error("Enter a survey name.");
    let masks;
    try { masks = JSON.parse(input.get("masks")); } catch { throw new Error("Check the masking rectangle format."); }
    if (!Array.isArray(masks) || !masks.every(r => Array.isArray(r) && r.length===4 && r.every(Number.isInteger) && r[0]>=0 && r[1]>=0 && r[2]>0 && r[3]>0))
      throw new Error("Each rectangle requires x, y, width and height in pixels.");
    const params = new URLSearchParams({name, masks:JSON.stringify(masks), resnet_threshold:input.get("resnet_threshold"), yolo_threshold:input.get("yolo_threshold")});
    const p = await api("/api/projects?" + params, {method:"POST",headers:{"Content-Type":"video/mp4"},body:file});
    $("upload-dialog").close();
    form.reset();
    state.dirty = false;
    await listProjects(p.id);
  } catch (err) {
    error.textContent = err.message;
    error.hidden = false;
  } finally { $("start").disabled = false; }
};
$("projects").onchange = ev => {
  if (allowDiscard()) {state.dirty = false; loadProject(ev.target.value);}
  else ev.target.value = state.project?.id || "";
};
$("filter").onchange = renderTable;
$("frame-tab").onclick = () => setMode("frame");
$("video-tab").onclick = () => setMode("video");
$("jump").onclick = () => {setMode("video"); seekTo(state.finding.time_s);};
$("bbox-toggle").onchange = showBox;
$("still").onload = () => {
  $("still").hidden = false;
  $("placeholder").hidden = true;
  fitFrame(); showBox();
};
$("still").onerror = () => {
  if (!$("still").getAttribute("src")) return;
  $("still").hidden = true;
  $("placeholder").hidden = false;
  $("placeholder").textContent = "Could not load the frame. Jump to the timestamp in the video.";
  showBox();
};
new ResizeObserver(fitFrame).observe($("frame-pane"));
$("video").onloadedmetadata = () => {
  if (Object.hasOwn($("video").dataset,"seek")) {
    const t = Number($("video").dataset.seek); delete $("video").dataset.seek; seekTo(t);
  }
};
$("video").ontimeupdate = () => {
  if (state.mode === "video") $("media-time").textContent = fmt($("video").currentTime);
};
$("review-form").oninput = () => { state.dirty = true; };
$("review-form").onsubmit = async ev => {
  ev.preventDefault();
  if (!state.finding || !state.project) return;
  const form = ev.currentTarget, pId = state.project.id, fId = state.finding.id;
  const target = ev.submitter?.value || "keep";
  const buttons = form.querySelectorAll("button");
  buttons.forEach(b => b.disabled = true);
  try {
    await api(projectURL(pId,"/findings/"+encodeURIComponent(fId)),jsonOptions("PATCH", {
      status: target === "keep" ? state.finding.status : target,
      distance_m: validDistance($("distance")), comment: $("comment").value.trim()
    }));
    if (state.project?.id === pId) {
      state.dirty = false;
      await loadProject(pId,fId,true); report("Review saved.");
    }
  } catch(err) {report(err.message,true);}
  finally {buttons.forEach(b => b.disabled = false);}
};
$("manual").onclick = () => {
  if (!allowDiscard()) return;
  const video = $("video");
  if (video.readyState < 2) {report("Wait for the frame to load or seek to a position in the video.",true);return;}
  video.pause();
  state.manualTime = video.currentTime;
  $("manual-form").reset(); $("manual-error").hidden = true;
  $("manual-time").textContent = "Original frame at " + fmt(state.manualTime);
  $("manual-dialog").showModal();
};
function snapshot() {
  const video = $("video");
  if (video.readyState < 2 || !video.videoWidth || Math.abs(video.currentTime-state.manualTime)>0.01) return null;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video,0,0);
    return canvas.toDataURL("image/jpeg",0.92);
  } catch {return null;}
}
$("manual-form").onsubmit = async ev => {
  ev.preventDefault();
  const error = $("manual-error"), pId = state.project.id;
  $("manual-save").disabled = true;
  try {
    const body = {time_s:state.manualTime,distance_m:validDistance($("manual-distance")),comment:$("manual-comment").value.trim()};
    const image = snapshot();
    if (image) body.jpeg_data_url = image;
    const before = new Set(findings().map(f => f.id));
    const result = await api(projectURL(pId,"/findings"),jsonOptions("POST",body));
    $("manual-dialog").close();
    state.dirty = false;
    $("filter").value="all";
    if (state.project?.id===pId) {
      await loadProject(pId,result?.id,true);
      const added = findings().find(f => !before.has(f.id));
      if (added && state.finding?.id !== added.id) selectFinding(added,true);
      report("Manual finding saved.");
    }
  } catch(err) {error.textContent=err.message;error.hidden=false;}
  finally {$("manual-save").disabled=false;}
};
$("retry").onclick = async () => {
  $("retry").disabled = true;
  const id = state.project.id;
  try { await api(projectURL(id,"/retry"),{method:"POST"}); await loadProject(id); }
  catch(err) { report(err.message,true); }
  finally { $("retry").disabled=false; }
};
listProjects().catch(err => report(err.message,true));
