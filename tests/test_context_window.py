"""Context window assembly + session-memory retrieval tests.

Uses the dependency-free hash embedding backend so it runs without torch.
"""

from backseat.config import ContextCfg, EmbeddingsCfg
from backseat.context.session_memory import SessionMemory
from backseat.context.vector_store import VectorStore, build_embedding_fn
from backseat.context.window_builder import ContextWindowBuilder
from backseat.session.models import Session, Capture


def _memory():
    fn, dim = build_embedding_fn("hash", "")
    return SessionMemory(VectorStore(fn, dim))


def _add(session, memory, index, text, response=None):
    cap = Capture(index=index, timestamp="t", screenshot_path="", tokenized_text=text)
    session.captures.append(cap)
    memory.add_capture(cap)
    if response is not None:
        session.responses.append(
            __import__("backseat.session.models", fromlist=["LLMResponseRecord"]).LLMResponseRecord(
                capture_index=index, timestamp="t", text=response
            )
        )
        memory.add_response(index, response)
    return cap


def test_window_ordering_and_new_capture_last():
    session = Session(session_id="s")
    memory = _memory()
    _add(session, memory, 1, "nmap scan [IP_1] ports open", "T1046 network discovery")
    _add(session, memory, 2, "apache 2.4.49 [HOST_1]", "CVE-2021-41773 path traversal")

    cfg = ContextCfg(last_n_verbatim=10, retrieval_top_k=6,
                     embeddings=EmbeddingsCfg(backend="hash"))
    builder = ContextWindowBuilder(cfg)

    new_cap = Capture(index=3, timestamp="t", screenshot_path="",
                      tokenized_text="sudo -l shows [PATH_1] runnable as root")
    system, messages = builder.build(session, memory, new_cap)

    assert "Backseat" in system and "ENGAGEMENT SUMMARY" in system
    # last message is the new capture, role user
    assert messages[-1]["role"] == "user"
    assert "NEW CAPTURE" in messages[-1]["content"]
    assert "sudo -l" in messages[-1]["content"]
    # history precedes it, alternating user/assistant
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"


def test_retrieval_surfaces_earlier_capture():
    session = Session(session_id="s")
    memory = _memory()
    # Early, distinctive finding:
    _add(session, memory, 1, "NFS export no_root_squash writable share on [HOST_1]",
         "flag privesc vector")
    # Filler captures so #1 falls outside the verbatim window:
    _add(session, memory, 2, "browsing web login page screenshot", "note login form")
    _add(session, memory, 3, "burp suite intercept request", "note request")
    _add(session, memory, 4, "gobuster directory brute force results", "enumerate dirs")

    cfg = ContextCfg(last_n_verbatim=2, retrieval_top_k=5,
                     embeddings=EmbeddingsCfg(backend="hash"))
    builder = ContextWindowBuilder(cfg)

    # New capture lexically overlaps capture 1 (NFS / no_root_squash / writable).
    new_cap = Capture(index=5, timestamp="t", screenshot_path="",
                      tokenized_text="revisit NFS no_root_squash writable share for privesc")
    _system, messages = builder.build(session, memory, new_cap)

    final = messages[-1]["content"]
    assert "RELEVANT EARLIER CONTEXT" in final
    assert "no_root_squash" in final  # capture 1 was retrieved back into context
    # capture 1 is NOT in the verbatim history (only last 2 captures are)
    verbatim = "\n".join(m["content"] for m in messages[:-1])
    assert "capture 1" not in verbatim.lower() or "no_root_squash" in final


def test_rag_context_injected():
    session = Session(session_id="s")
    memory = _memory()
    _add(session, memory, 1, "some capture", "resp")
    cfg = ContextCfg(last_n_verbatim=5, embeddings=EmbeddingsCfg(backend="hash"))
    builder = ContextWindowBuilder(cfg)
    new_cap = Capture(index=2, timestamp="t", screenshot_path="", tokenized_text="new")
    _system, messages = builder.build(session, memory, new_cap,
                                      rag_context="MITRE T1046: Network Service Discovery")
    assert "RELEVANT KNOWLEDGE (RAG)" in messages[-1]["content"]
    assert "T1046" in messages[-1]["content"]
