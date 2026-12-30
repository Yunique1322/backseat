"""The single-page web UI, inlined as a string.

Kept as one self-contained document (HTML + CSS + JS, no external assets) so it
works fully offline with nothing to fetch.
"""

INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Backseat — Red Team</title>
<style>
  :root{
    --bg:#0d1117; --panel:#161b22; --panel2:#1c2330; --border:#2b3444;
    --text:#e6edf3; --muted:#8b949e; --accent:#2dd4bf; --red:#f85149;
    --amber:#e3b341; --green:#3fb950;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
    font-family:system-ui,Segoe UI,Arial,sans-serif;font-size:14px}
  code,pre,.mono{font-family:ui-monospace,"Cascadia Code",Consolas,monospace}
  header{display:flex;align-items:center;gap:12px;padding:10px 16px;
    background:var(--panel);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:5}
  .brand{font-weight:700;font-size:16px}
  .brand .rt{color:var(--red)}
  .pills{display:flex;gap:6px;flex-wrap:wrap;margin-left:8px}
  .pill{font-size:11px;padding:2px 8px;border-radius:999px;background:var(--panel2);
    border:1px solid var(--border);color:var(--muted)}
  .pill.on{color:var(--green);border-color:#22482f}
  .pill.off{color:var(--muted)}
  .spacer{flex:1}
  header button{margin-left:6px}
  button{background:var(--panel2);color:var(--text);border:1px solid var(--border);
    border-radius:8px;padding:8px 12px;cursor:pointer;font-size:13px}
  button:hover{border-color:var(--accent)}
  button.primary{background:#123; border-color:var(--accent);color:var(--accent)}
  button.danger{border-color:var(--red);color:var(--red)}
  button:disabled{opacity:.4;cursor:not-allowed}
  .toolbar{display:flex;gap:8px;padding:10px 16px;flex-wrap:wrap;
    background:var(--panel);border-bottom:1px solid var(--border)}
  main{display:grid;grid-template-columns:1fr 380px;gap:16px;padding:16px;
    max-width:1200px;margin:0 auto}
  @media(max-width:860px){main{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:12px;
    padding:14px;margin-bottom:16px}
  .card h2{margin:0 0 10px;font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
  .feed .cap{border:1px solid var(--border);border-radius:10px;padding:12px;margin-bottom:12px;background:var(--panel2)}
  .cap .head{display:flex;align-items:center;gap:8px;margin-bottom:8px}
  .cap .idx{font-weight:700;color:var(--accent)}
  .cap .ts{color:var(--muted);font-size:12px}
  .cap .tag{font-size:11px;color:var(--muted);border:1px solid var(--border);border-radius:6px;padding:1px 6px}
  .cap img{max-width:100%;border:1px solid var(--border);border-radius:8px;margin:6px 0;cursor:zoom-in}
  .cap .analysis{white-space:pre-wrap;line-height:1.5;margin-top:6px}
  .cap .note{margin-top:8px;padding:6px 10px;border-left:3px solid var(--amber);background:#221;border-radius:4px;color:#f0e6c8}
  .cap .ocr{margin-top:8px}
  .cap details summary{cursor:pointer;color:var(--muted);font-size:12px}
  .cap pre{white-space:pre-wrap;background:var(--bg);border:1px solid var(--border);
    border-radius:6px;padding:8px;max-height:180px;overflow:auto;font-size:12px}
  .insight{white-space:pre-wrap;line-height:1.55}
  .muted{color:var(--muted)}
  .empty{color:var(--muted);text-align:center;padding:30px 0}
  /* modal */
  .modal{position:fixed;inset:0;background:rgba(0,0,0,.6);display:none;align-items:center;justify-content:center;z-index:20}
  .modal.show{display:flex}
  .modal .box{background:var(--panel);border:1px solid var(--border);border-radius:12px;
    width:min(520px,92vw);max-height:88vh;overflow:auto;padding:18px}
  .modal h3{margin:0 0 12px}
  .row{display:flex;flex-direction:column;gap:4px;margin-bottom:12px}
  .row label{font-size:12px;color:var(--muted)}
  .row input,.row select,.row textarea{background:var(--panel2);color:var(--text);
    border:1px solid var(--border);border-radius:8px;padding:8px;font-size:13px}
  .row.check{flex-direction:row;align-items:center;gap:8px}
  .modal .actions{display:flex;justify-content:flex-end;gap:8px;margin-top:8px}
  .keyset{font-size:11px;color:var(--green)}
  #toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:var(--panel2);
    border:1px solid var(--accent);color:var(--text);padding:10px 16px;border-radius:10px;
    opacity:0;transition:opacity .2s;pointer-events:none;z-index:30}
  #toast.show{opacity:1}
</style>
</head>
<body>
<header>
  <span class="brand">Backseat <span class="rt">Red Team</span></span>
  <div class="pills" id="pills"></div>
  <span class="spacer"></span>
  <button id="btn-report-view" disabled onclick="viewReport()">View report</button>
  <button onclick="openSettings()">Settings</button>
</header>

<div class="toolbar">
  <button class="primary" onclick="act('capture')">Capture (HK-1)</button>
  <button onclick="act('speak')">Speak (HK-2)</button>
  <button onclick="openAnnotate()">Annotate (HK-3)</button>
  <button onclick="act('report')">Generate report</button>
</div>

<main>
  <section>
    <div class="card">
      <h2>Capture feed</h2>
      <div class="feed" id="feed"><div class="empty">No captures yet. Press <b>Capture</b> or your capture hotkey.</div></div>
    </div>
  </section>
  <aside>
    <div class="card">
      <h2>Current insight</h2>
      <div id="insight" class="insight muted">Nothing queued yet.</div>
    </div>
    <div class="card">
      <h2>Engagement summary</h2>
      <div id="summary" class="muted">(builds as the session grows)</div>
    </div>
    <div class="card">
      <h2>Session</h2>
      <div id="sessioninfo" class="mono muted"></div>
    </div>
  </aside>
</main>

<!-- Settings modal -->
<div class="modal" id="settings-modal">
  <div class="box">
    <h3>Settings</h3>
    <div class="row">
      <label>LLM provider</label>
      <select id="s-provider">
        <option value="deepseek">DeepSeek (testing)</option>
        <option value="claude">Claude Opus 5.5 (production)</option>
        <option value="ollama">Ollama (local)</option>
      </select>
    </div>
    <div class="row">
      <label>Claude model</label>
      <input id="s-claude-model" type="text">
    </div>
    <div class="row">
      <label>DeepSeek model</label>
      <input id="s-deepseek-model" type="text">
    </div>
    <div class="row">
      <label>Anthropic API key <span id="s-anthropic-set" class="keyset"></span></label>
      <input id="s-anthropic-key" type="password" placeholder="leave blank to keep existing">
    </div>
    <div class="row">
      <label>DeepSeek API key <span id="s-deepseek-set" class="keyset"></span></label>
      <input id="s-deepseek-key" type="password" placeholder="leave blank to keep existing">
    </div>
    <div class="row">
      <label>OCR engine</label>
      <select id="s-ocr">
        <option value="auto">auto (GPU: PaddleOCR-VL, else Surya)</option>
        <option value="paddleocr_vl">paddleocr_vl</option>
        <option value="surya">surya</option>
        <option value="stub">stub (testing)</option>
      </select>
    </div>
    <div class="row check"><input type="checkbox" id="s-tts"><label for="s-tts">Enable TTS (speak responses)</label></div>
    <div class="row check"><input type="checkbox" id="s-stt"><label for="s-stt">Enable STT (spoken annotations)</label></div>
    <div class="row check"><input type="checkbox" id="s-rag"><label for="s-rag">Enable RAG knowledge base</label></div>
    <div class="actions">
      <button onclick="closeModal('settings-modal')">Cancel</button>
      <button class="primary" onclick="saveSettings()">Save</button>
    </div>
  </div>
</div>

<!-- Annotate modal -->
<div class="modal" id="annotate-modal">
  <div class="box">
    <h3>Annotate last capture</h3>
    <div class="row">
      <label>Typed note</label>
      <textarea id="a-text" rows="3" placeholder="e.g. potential kernel vuln here, come back to this"></textarea>
    </div>
    <div class="actions">
      <button onclick="recordAnnotation()" title="Record from the server's microphone (needs STT)">Record from mic</button>
      <button onclick="closeModal('annotate-modal')">Cancel</button>
      <button class="primary" onclick="submitAnnotation()">Add note</button>
    </div>
  </div>
</div>

<div id="toast"></div>

<script>
async function api(path, method, body){
  const opt = {method: method||"GET", headers:{"Content-Type":"application/json"}};
  if(body) opt.body = JSON.stringify(body);
  const r = await fetch(path, opt);
  if(!r.ok) throw new Error(path+" -> "+r.status);
  return r.headers.get("content-type","").includes("json") ? r.json() : r.text();
}
function toast(msg){
  const t = document.getElementById("toast");
  t.textContent = msg; t.classList.add("show");
  clearTimeout(window._tt); window._tt = setTimeout(()=>t.classList.remove("show"), 2200);
}
async function act(kind){
  try{ await api("/api/"+kind, "POST"); toast(kind[0].toUpperCase()+kind.slice(1)+" triggered"); }
  catch(e){ toast("Error: "+e.message); }
  setTimeout(refresh, 400);
}
function esc(s){ return (s||"").replace(/[&<>]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }

function pill(label, on){ return `<span class="pill ${on?"on":"off"}">${esc(label)}</span>`; }

function render(s){
  const pills = document.getElementById("pills");
  if(!s.running){ pills.innerHTML = pill("no session", false); return; }
  pills.innerHTML = [
    pill(s.provider+" · "+s.model, true),
    pill("OCR: "+s.ocr, s.ocr!=="stub"),
    pill("RAG "+(s.rag?"on":"off"), s.rag),
    pill("PII "+(s.pii_enabled?"on":"OFF"), s.pii_enabled),
    pill("TTS "+(s.tts_enabled?"on":"off"), s.tts_enabled),
    pill("STT "+(s.stt_enabled?"on":"off"), s.stt_enabled),
  ].join("");

  document.getElementById("insight").innerHTML = s.queued
    ? `<span class="muted">#${s.queued.capture_index}</span><br>${esc(s.queued.text)}`
    : `<span class="muted">Nothing queued yet.</span>`;
  document.getElementById("insight").classList.toggle("muted", !s.queued);

  document.getElementById("summary").textContent = s.summary || "(builds as the session grows)";
  document.getElementById("sessioninfo").innerHTML =
    `id: ${esc(s.session_id)}<br>target: ${esc(s.target||"(unset)")}<br>captures: ${s.capture_count}`;

  document.getElementById("btn-report-view").disabled = !s.has_report;

  const feed = document.getElementById("feed");
  if(!s.captures.length){ feed.innerHTML = `<div class="empty">No captures yet. Press <b>Capture</b> or your capture hotkey.</div>`; return; }
  // newest first
  feed.innerHTML = s.captures.slice().reverse().map(c=>{
    const notes = (c.annotations||[]).map(n=>`<div class="note">${esc(n)}</div>`).join("");
    const shot = c.screenshot ? `<img loading="lazy" src="${c.screenshot}" onclick="window.open(this.src)">` : "";
    const analysis = c.analysis ? `<div class="analysis">${esc(c.analysis)}</div>`
                                : `<div class="muted">analyzing…</div>`;
    const spoken = c.spoken ? ` <span class="tag">spoken</span>`:"";
    return `<div class="cap">
      <div class="head"><span class="idx">#${c.index}</span>
        <span class="ts">${esc(c.timestamp)}</span>
        <span class="tag">${esc(c.ocr_engine||"ocr")}</span>
        ${c.dark_inverted?'<span class="tag">inverted</span>':''}${spoken}</div>
      ${shot}
      ${analysis}
      ${notes}
      <div class="ocr"><details><summary>OCR text (detokenized, local)</summary><pre>${esc(c.ocr_preview||"")}</pre></details></div>
    </div>`;
  }).join("");
}

async function refresh(){
  try{ render(await api("/api/state")); }catch(e){ /* server starting */ }
}

// ---- settings ----
async function openSettings(){
  const s = await api("/api/settings");
  document.getElementById("s-provider").value = s.provider;
  document.getElementById("s-claude-model").value = s.claude_model;
  document.getElementById("s-deepseek-model").value = s.deepseek_model;
  document.getElementById("s-ocr").value = s.ocr_engine;
  document.getElementById("s-tts").checked = s.tts_enabled;
  document.getElementById("s-stt").checked = s.stt_enabled;
  document.getElementById("s-rag").checked = s.rag_enabled;
  document.getElementById("s-anthropic-set").textContent = s.anthropic_key_set ? "(set)" : "";
  document.getElementById("s-deepseek-set").textContent = s.deepseek_key_set ? "(set)" : "";
  document.getElementById("s-anthropic-key").value = "";
  document.getElementById("s-deepseek-key").value = "";
  document.getElementById("settings-modal").classList.add("show");
}
async function saveSettings(){
  const body = {
    provider: document.getElementById("s-provider").value,
    claude_model: document.getElementById("s-claude-model").value,
    deepseek_model: document.getElementById("s-deepseek-model").value,
    ocr_engine: document.getElementById("s-ocr").value,
    tts_enabled: document.getElementById("s-tts").checked,
    stt_enabled: document.getElementById("s-stt").checked,
    rag_enabled: document.getElementById("s-rag").checked,
  };
  const ak = document.getElementById("s-anthropic-key").value.trim();
  const dk = document.getElementById("s-deepseek-key").value.trim();
  if(ak) body.anthropic_api_key = ak;
  if(dk) body.deepseek_api_key = dk;
  try{ await api("/api/settings","POST",body); toast("Settings saved"); }
  catch(e){ toast("Error: "+e.message); }
  closeModal("settings-modal"); refresh();
}

// ---- annotate ----
function openAnnotate(){ document.getElementById("a-text").value=""; document.getElementById("annotate-modal").classList.add("show"); }
async function submitAnnotation(){
  const text = document.getElementById("a-text").value.trim();
  if(!text){ toast("Enter a note or use Record"); return; }
  try{ await api("/api/annotate","POST",{text}); toast("Note added to last capture"); }
  catch(e){ toast("Error: "+e.message); }
  closeModal("annotate-modal"); setTimeout(refresh,300);
}
async function recordAnnotation(){
  try{ await api("/api/annotate","POST",{}); toast("Recording from mic…"); }
  catch(e){ toast("Error: "+e.message); }
  closeModal("annotate-modal"); setTimeout(refresh,1200);
}

function viewReport(){ window.open("/api/report/view"); }
function closeModal(id){ document.getElementById(id).classList.remove("show"); }
document.querySelectorAll(".modal").forEach(m=>m.addEventListener("click",e=>{ if(e.target===m) m.classList.remove("show"); }));

refresh();
setInterval(refresh, 1500);
</script>
</body>
</html>
'''
