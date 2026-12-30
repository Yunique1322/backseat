"""Backseat control panel (Streamlit). Start with ``python -m backseat --admin``."""

from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path

import streamlit as st
import yaml

from backseat.admin import status
from backseat.admin.users import DEFAULT_PASSWORD, DEFAULT_USER, ROLES, UserError, UserStore
from backseat.config import Config
from backseat.mcp.folders import UPLOAD_SUFFIXES, discover_vaults
from backseat.workspace import add_upload, publish_report, remove_file

CONFIG_PATH = Path(os.environ.get("BACKSEAT_CONFIG", "config.yaml")).resolve()
ROOT = CONFIG_PATH.parent
CLAUDE_MODELS = ["claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-opus-4-8"]
DEEPSEEK_MODELS = ["deepseek-flash", "deepseek-v4-pro"]
START_COMMAND = f'cd "{ROOT}"\n.venv\\Scripts\\python -m backseat --web'


def flash(message: str) -> None:
    """Show a confirmation after the rerun that follows a change."""
    st.session_state["flash"] = message
    st.rerun()


# -- sign in ---------------------------------------------------------------- #
def sign_in(users: UserStore) -> None:
    _, middle, _ = st.columns([1, 1.4, 1])
    with middle:
        st.title("Backseat")
        with st.form("sign_in"):
            name = st.text_input("Username", key="login_name")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            user = users.verify(name, password)
            if user:
                st.session_state["user"] = user
                st.rerun()
            time.sleep(1)  # slows down password guessing
            st.error("That username and password don't match.")
        if (users.get(DEFAULT_USER) or {}).get("default_password"):
            st.caption(f"First time here? Sign in as **{DEFAULT_USER}** with the password **{DEFAULT_PASSWORD}**.")


# -- pages ------------------------------------------------------------------ #
def overview(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("Overview")
    provider = cfg.llm.provider
    kb = status.knowledge_base(cfg, ROOT)
    app = status.running_app()

    needs_key = provider in status.KEYS and not status.get_key(ROOT, status.KEYS[provider])
    if needs_key:
        st.error(f"Backseat can't analyze captures yet: there is no {status.PROVIDER_NAMES[provider]} key. "
                 + ("Add one under **API keys**." if is_admin else "Ask an admin to add one."))

    a, b, c = st.columns(3)
    a.metric("AI provider", status.PROVIDER_NAMES[provider], border=True)
    b.metric("Model", status.active_model(cfg), border=True)
    c.metric("API key", "Not needed" if provider not in status.KEYS else "Missing" if needs_key else "Saved", border=True)
    a, b, c = st.columns(3)
    a.metric("Capture app", "Running" if app else "Not running", border=True)
    b.metric("Knowledge base", {"direct": "Working", "empty": "Empty", "off": "Off", "mcp_unwired": "Not connected"}[kb["state"]], border=True)
    c.metric("Saved sessions", len(status.sessions(cfg, ROOT)), border=True)

    if app:
        st.link_button("Open the capture app", "http://127.0.0.1:8765", type="primary")
        if (app.get("provider"), app.get("model")) != (provider, status.active_model(cfg)):
            st.warning(f"The capture app is still using {app.get('model')}. Restart it to pick up the saved settings.")
    else:
        st.subheader("Start capturing")
        st.write("Run this in PowerShell. It opens at http://127.0.0.1:8765.")
        st.code(START_COMMAND, language="powershell")

    st.subheader("Hotkeys")
    hk = cfg.hotkeys
    st.table({"Action": ["Capture the screen", "Read the reply aloud", "Record a voice note", "Create the report"],
              "Keys": [k.replace("<", "").replace(">", "") for k in (hk.capture, hk.speak, hk.annotate, hk.report)]})


def api_keys(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("API keys")
    st.write(f"Keys are saved in plain text in `{ROOT / '.env'}` on this PC. Git ignores that file.")
    for provider, env in status.KEYS.items():
        key = status.get_key(ROOT, env)
        with st.container(border=True):
            active = " (in use)" if cfg.llm.provider == provider else ""
            st.subheader(status.PROVIDER_NAMES[provider] + active)
            st.write(f"Saved, ending in `{key[-4:]}`" if len(key) > 8 else "Saved" if key else "No key saved")
            with st.form(f"key_{provider}", clear_on_submit=True, border=False):
                new = st.text_input("Replace key" if key else "Key", type="password", key=f"new_{provider}")
                if st.form_submit_button("Save key", type="primary"):
                    if new.strip():
                        status.save_key(ROOT, env, new)
                        flash(f"{status.PROVIDER_NAMES[provider]} key saved. Restart the capture app if it's running.")
                    st.error("Paste a key first.")
            if key:
                check, remove, _ = st.columns([1, 1, 3])
                if check.button("Check key", key=f"check_{provider}", width="stretch"):
                    with st.spinner("Checking"):
                        ok, message = status.check_key(cfg, provider, key)
                    (st.success if ok else st.error)(message)
                if remove.button("Remove key", key=f"remove_{provider}", width="stretch"):
                    status.save_key(ROOT, env, "")
                    flash(f"{status.PROVIDER_NAMES[provider]} key removed.")


def _choice(label: str, options: list[str], current: str, **kw) -> str:
    options = options if current in options else [current, *options]
    return st.selectbox(label, options, index=options.index(current), **kw)


def settings(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("Settings")
    if not is_admin:
        st.info("Only admins can change settings.")
    off = {"disabled": not is_admin}
    with st.form("settings"):
        st.subheader("AI model")
        provider = _choice("Provider", list(status.PROVIDER_NAMES), cfg.llm.provider,
                           format_func=lambda p: status.PROVIDER_NAMES.get(p, p), key="set_provider", **off)
        a, b, c = st.columns(3)
        with a:
            claude = _choice("Claude model", CLAUDE_MODELS, cfg.llm.claude.model, accept_new_options=True, key="set_claude", **off)
            effort = _choice("Claude effort", ["low", "medium", "high", "xhigh", "max"], cfg.llm.claude.effort,
                             help="Higher thinks longer and costs more.", key="set_effort", **off)
        with b:
            deepseek = _choice("DeepSeek model", DEEPSEEK_MODELS, cfg.llm.deepseek.model, accept_new_options=True, key="set_deepseek", **off)
        with c:
            ollama = st.text_input("Ollama model", cfg.llm.ollama.model, key="set_ollama", **off)
            ollama_url = st.text_input("Ollama address", cfg.llm.ollama.base_url, key="set_ollama_url", **off)

        st.subheader("Screen reading and voice")
        a, b, c = st.columns(3)
        with a:
            ocr = _choice("Screen reader (OCR)", ["auto", "paddleocr_vl", "surya"], cfg.ocr.engine, key="set_ocr", **off)
        with b:
            stt_device = _choice("Speech-to-text runs on", ["auto", "cuda", "cpu"], cfg.stt.device,
                                 format_func=lambda d: {"auto": "GPU if available", "cuda": "GPU", "cpu": "CPU"}.get(d, d),
                                 key="set_stt_device", **off)
        with c:
            stt_model = st.text_input("Speech-to-text model", cfg.stt.model, key="set_stt_model", **off)
        tts = st.toggle("Read replies aloud", cfg.tts.enabled, key="set_tts", **off)
        stt = st.toggle("Voice notes", cfg.stt.enabled, key="set_stt", **off)
        rag = st.toggle("Knowledge base lookups", cfg.rag.enabled, key="set_rag", **off)

        if st.form_submit_button("Save settings", type="primary", **off) and is_admin:
            cfg.llm.provider, cfg.llm.claude.model, cfg.llm.claude.effort = provider, claude.strip(), effort
            cfg.llm.deepseek.model, cfg.llm.ollama.model = deepseek.strip(), ollama.strip()
            cfg.llm.ollama.base_url, cfg.ocr.engine = ollama_url.strip(), ocr
            cfg.stt.device, cfg.stt.model = stt_device, stt_model.strip()
            cfg.tts.enabled, cfg.stt.enabled, cfg.rag.enabled = tts, stt, rag
            cfg.save(CONFIG_PATH)
            flash("Settings saved. Restart the capture app if it's running.")

    with st.expander("Full configuration"):
        st.caption(str(CONFIG_PATH))
        st.code(yaml.safe_dump(cfg.to_yaml_dict(), sort_keys=False), language="yaml")


@st.cache_resource(show_spinner="Loading the search model")
def _embedder(backend: str, model: str):
    from backseat.context.vector_store import build_embedding_fn

    return build_embedding_fn(backend, model)


def sync_index(cfg: Config) -> dict:
    """Index new, changed and removed notes and uploads."""
    from backseat.context.vector_store import VectorStore
    from backseat.mcp.retrieval import RAGRetriever

    fn, dim = _embedder(cfg.context.embeddings.backend, cfg.context.embeddings.model)
    store = VectorStore(fn, dim, persist_dir=ROOT / cfg.paths.vector_dir / "corpus")
    store.load()
    bar = st.progress(0.0, "Indexing. A large amount of text can take a few minutes the first time.")
    retriever = RAGRetriever(store, vaults=cfg.rag.obsidian_vaults, library=(ROOT / cfg.paths.library_dir).resolve())
    return retriever.sync_folders(bar.progress)


def files(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("Files")
    library, workspace = ROOT / cfg.paths.library_dir, ROOT / cfg.paths.workspace_dir

    st.subheader("Uploads (read-only)")
    st.write(f"Backseat searches these files but never changes them. They're in `{library}`.")
    if is_admin:
        if cfg.llm.provider != "ollama":
            st.info(f"Passages that match a capture are sent to {status.destination(cfg)}.")
        with st.form("upload", clear_on_submit=True):
            picked = st.file_uploader("Add files", type=sorted(s[1:] for s in UPLOAD_SUFFIXES),
                                      accept_multiple_files=True, key="uploads")
            submitted = st.form_submit_button("Upload", type="primary")
        if submitted and picked:
            saved, problems = [], []
            for f in picked:
                try:
                    saved.append(add_upload(library, f.name, f.getvalue()).name)
                except FileExistsError:
                    problems.append(f"{f.name} is already uploaded. Delete it first to replace it.")
                except (OSError, ValueError) as exc:
                    problems.append(f"{f.name} wasn't saved: {exc}")
            if saved:
                sync_index(cfg)
            if not problems:
                flash(f"Uploaded {', '.join(saved)}.")
            if saved:
                st.success(f"Uploaded {', '.join(saved)}.")
            for p in problems:
                st.error(p)

    passages = status.knowledge_base(cfg, ROOT)["uploads"]
    rows = [{**r, "Searchable passages": passages[r["File"]]} for r in status.folder_files(library)]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        if any(not r["Searchable passages"] for r in rows):
            st.caption("Files with 0 passages have no readable text, such as scanned PDFs, or haven't been indexed yet.")
        if is_admin:
            file_actions(cfg, library, [r["File"] for r in rows], "upload")
    else:
        st.write("No uploads yet.")

    st.subheader("Workspace")
    st.write(f"Backseat writes here: a context file for each session, and finished reports. It's in `{workspace}`.")
    rows = status.folder_files(workspace)
    shown = [r for r in rows if "/screenshots/" not in r["File"]]
    if shown:
        st.dataframe([{k: r[k] for k in ("File", "Size", "Changed")} for r in shown], hide_index=True, width="stretch")
        if is_admin:
            file_actions(cfg, workspace, [r["File"] for r in shown], "workspace")
    else:
        st.write("Nothing here yet. A context file appears after your first capture.")

    if is_admin:
        create_report(cfg, workspace)


def file_actions(cfg: Config, folder: Path, names: list[str], kind: str) -> None:
    name = st.selectbox("File", names, key=f"{kind}_file")
    path = folder / name
    a, b, _ = st.columns([1, 1, 3])
    if name.startswith("reports/"):  # include the screenshots the report links to
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for f in path.parent.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(path.parent.parent))
        a.download_button("Download", buffer.getvalue(), f"{path.parent.name}.zip", key=f"{kind}_download", width="stretch")
    else:
        a.download_button("Download", path.read_bytes(), path.name, key=f"{kind}_download", width="stretch")
    if b.button("Delete", key=f"{kind}_delete", width="stretch"):
        remove_file(folder, name)
        if kind == "upload":
            sync_index(cfg)
        flash(f"Deleted {name}.")
    if path.suffix.lower() != ".pdf":
        with st.expander("Preview"):
            # Plain text on purpose: rendering could load images linked by captured content.
            st.code(path.read_text(encoding="utf-8", errors="replace")[:20000], language=None, wrap_lines=True)


def create_report(cfg: Config, workspace: Path) -> None:
    names = [r["Session"] for r in status.sessions(cfg, ROOT) if r["Captures"]]
    if not names:
        return
    st.subheader("Create a report")
    name = st.selectbox("Session", names, key="report_session")
    if st.button("Create report", type="primary", key="create_report"):
        from backseat.report.generator import ReportGenerator
        from backseat.session.store import SessionStore

        store = SessionStore(ROOT / cfg.paths.sessions_dir)
        with st.spinner("Writing the report"):
            session = store.load(name)
            publish_report(workspace, session, ReportGenerator(cfg).generate(session, store.session_dir))
        flash(f"Report created in reports/{name}.")


def obsidian(cfg: Config, kb: dict, is_admin: bool) -> None:
    st.subheader("Obsidian")
    st.write("Backseat reads the vaults you choose straight from their folders and never changes them. "
             "The capture app picks up edits by itself.")
    if kb["vaults"]:
        st.dataframe(kb["vaults"], hide_index=True, width="stretch")
    if not is_admin:
        return
    if cfg.llm.provider != "ollama":
        st.info(f"Passages that match a capture are sent to {status.destination(cfg)}, so choose only vaults you're happy to share.")
    chosen = cfg.rag.obsidian_vaults
    options = list(dict.fromkeys([*chosen, *map(str, discover_vaults())]))
    with st.form("obsidian"):
        picked = st.multiselect("Vaults", options, default=chosen, key="vaults", accept_new_options=True,
                                placeholder="Choose vaults, or paste a folder path")
        submitted = st.form_submit_button("Save and sync", type="primary")
    if submitted:
        missing = [v for v in picked if not Path(v).is_dir()]
        if missing:
            st.error(f"There's no folder at {missing[0]}.")
            return
        cfg.rag.obsidian_vaults = picked
        cfg.save(CONFIG_PATH)
        result = sync_index(cfg)
        flash(f"Synced. {result['files']:,} notes updated, {result['added']:,} passages added, "
              f"{result['removed']:,} removed. Restart the capture app if you changed which vaults it uses.")


def knowledge(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("Knowledge base")
    kb = status.knowledge_base(cfg, ROOT)
    a, b, c = st.columns(3)
    a.metric("Connected through MCP", "No", border=True)
    b.metric("Lookups", {"direct": "Working", "empty": "Empty", "off": "Turned off", "mcp_unwired": "Not working"}[kb["state"]], border=True)
    c.metric("Indexed passages", f"{kb['passages']:,}", border=True)

    if kb["state"] == "direct":
        st.success("Each capture is searched against the index on this PC, and the best matches are added to the AI request.")
    elif kb["state"] == "empty":
        st.warning("Lookups are on, but the knowledge base is empty, so the AI answers without it.")
    elif kb["state"] == "off":
        st.info("Lookups are turned off in Settings.")
    else:
        st.error("`use_mcp` is on in the config. That stops the direct search, and MCP isn't connected to the AI, so no lookups happen.")
        if is_admin and st.button("Use direct search instead", type="primary"):
            cfg.rag.use_mcp = False
            cfg.save(CONFIG_PATH)
            flash("Switched to direct search. Restart the capture app if it's running.")

    obsidian(cfg, kb, is_admin)

    st.subheader("Other sources")
    st.dataframe(kb["sources"], hide_index=True, width="stretch")
    st.subheader("Add other material")
    st.write("The easiest way is to upload it on the **Files** page. For a large collection, "
             f"put text, Markdown, JSON, CSV or HTML files in a folder named after the source, such as "
             f"`{ROOT / cfg.paths.corpus_dir / 'notes'}`. Then build the index:")
    st.code(f'cd "{ROOT}"\n.venv\\Scripts\\python scripts\\index_corpus.py', language="powershell")
    st.subheader("About MCP")
    st.write("Backseat includes an MCP server that other tools, such as Claude Code, could use to search this knowledge base. "
             "Backseat itself doesn't use it. The `mcp` package it needs is "
             + ("installed." if kb["mcp_installed"] else "not installed."))


@st.cache_data(ttl=600, show_spinner="Measuring model folders")
def _model_caches() -> list[dict]:
    return status.model_caches()


def storage(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("Storage and privacy")
    st.subheader("What the AI provider receives")
    if cfg.llm.provider == "ollama":
        st.write(f"The AI runs through Ollama at `{status.destination(cfg)}`.")
    else:
        st.write(f"Requests go to `{status.destination(cfg)}`.")
    st.table(status.leaves_pc(cfg))
    if cfg.pii.enabled:
        st.caption("Placeholders cover values with a recognizable pattern, such as IP addresses. "
                   "Short hostnames, usernames and passwords inside commands can be missed.")
    else:
        st.error("Masking is turned off in the config, so screen text is sent with real values.")

    st.subheader("What is stored on this PC")
    st.write(f"Locations are inside `{ROOT}`.")
    st.table(status.storage(cfg, ROOT, CONFIG_PATH))
    st.caption("None of these files are encrypted, and Backseat never deletes them.")

    st.subheader("Sessions")
    rows = status.sessions(cfg, ROOT)
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.write("No sessions yet. One is created each time the capture app starts.")

    st.subheader("Downloaded AI models")
    st.dataframe(_model_caches(), hide_index=True, width="stretch")
    st.caption("Other apps on this PC may share these folders.")


def manage_users(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("Users")
    st.subheader("Create user")
    with st.form("create_user", clear_on_submit=False):
        name = st.text_input("Username", key="new_name")
        a, b = st.columns(2)
        password = a.text_input("Password", type="password", key="new_password", help="At least 8 characters.")
        again = b.text_input("Repeat password", type="password", key="new_password_again")
        role = st.radio("Role", ROLES, key="new_role", horizontal=True, format_func=str.capitalize,
                        help="Admins can change keys, settings and users. Viewers can only look.")
        if st.form_submit_button("Create user", type="primary"):
            try:
                if password != again:
                    raise UserError("The two passwords don't match.")
                created = users.create(name, password, role)
            except UserError as exc:
                st.error(str(exc))
            else:
                for k in ("new_name", "new_password", "new_password_again", "new_role"):
                    del st.session_state[k]
                flash(f"Created {created}.")

    everyone = users.all()
    st.subheader("Existing users")
    st.dataframe([{"Username": n, "Role": u["role"].capitalize(), "Created": u["created"][:10]} for n, u in everyone.items()],
                 hide_index=True, width="stretch")

    others = [n for n in everyone if n != st.session_state["user"]]
    if others:
        st.subheader("Change a user")
        who = st.selectbox("User", others, key="edit_user")
        with st.form("reset_password", clear_on_submit=True):
            new = st.text_input("New password", type="password", key="reset_value")
            if st.form_submit_button("Set password"):
                try:
                    users.set_password(who, new)
                except UserError as exc:
                    st.error(str(exc))
                else:
                    flash(f"Password changed for {who}.")
        if st.button(f"Delete {who}", key="delete_user"):
            try:
                users.delete(who)
            except UserError as exc:
                st.error(str(exc))
            else:
                flash(f"Deleted {who}.")


def account(cfg: Config, users: UserStore, is_admin: bool) -> None:
    st.title("My account")
    me = st.session_state["user"]
    st.write(f"Signed in as **{me}** ({'admin' if is_admin else 'viewer'}).")
    with st.form("change_password", clear_on_submit=True):
        old = st.text_input("Current password", type="password", key="old_password")
        new = st.text_input("New password", type="password", key="my_password", help="At least 8 characters.")
        again = st.text_input("Repeat new password", type="password", key="my_password_again")
        if st.form_submit_button("Change password", type="primary"):
            try:
                if not users.verify(me, old):
                    raise UserError("The current password isn't right.")
                if new != again:
                    raise UserError("The two new passwords don't match.")
                users.set_password(me, new)
            except UserError as exc:
                st.error(str(exc))
            else:
                flash("Password changed.")


# -- layout ----------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Backseat", layout="wide")
    cfg = Config.load(CONFIG_PATH)
    users = UserStore(ROOT / cfg.paths.data_dir / "users.json")

    me = users.get(st.session_state.get("user", ""))  # re-read, so deleted users are signed out
    if me is None:
        st.session_state.pop("user", None)
        sign_in(users)
        return

    is_admin = me["role"] == "admin"
    pages = {"Overview": overview, "Settings": settings, "Knowledge base": knowledge, "Files": files,
             "Storage and privacy": storage, "My account": account}
    if is_admin:
        pages = {"Overview": overview, "API keys": api_keys, **pages, "Users": manage_users}

    with st.sidebar:
        st.header("Backseat")
        page = st.radio("Page", list(pages), key="page", label_visibility="collapsed")
        st.divider()
        st.caption(f"Signed in as {st.session_state['user']}")
        if st.button("Sign out", key="sign_out"):
            st.session_state.clear()
            st.rerun()

    if message := st.session_state.pop("flash", None):
        st.success(message)
    if me.get("default_password"):
        st.warning("You're using the default password. Change it under **My account**.")
    pages[page](cfg, users, is_admin)


main()
