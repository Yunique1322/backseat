"""PII tokenizer tests — safety-critical.

Asserts that realistic engagement text is fully scrubbed of raw PII before it
could reach a provider, that reasoning-relevant tokens are preserved, and that
detokenization round-trips losslessly.
"""

from backseat.pii.tokenizer import PIITokenizer

SAMPLE = r"""nmap -sV -sC 192.168.1.1 and 10.10.10.45
Apache 2.4.49 CVE-2021-41773 T1190 exploit
NFS export on fileserver01.corp.internal.com
ssh admin@corp.com  password: P@ssw0rd!
AWS key AKIAIOSFODNN7EXAMPLE
bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c
MAC 00:1A:2B:3C:4D:5E  hash 5f4dcc3b5aa765d61d8327deb882cf99
path C:\Users\jsmith\Desktop\loot.txt  and /home/tester/id_rsa
config.yaml should not be tokenized  call 555-123-4567
IPv6 fe80::1ff:fe23:4567:890a
Keep T1078 and SMB and Mimikatz intact"""

RAW_PII = [
    "192.168.1.1",
    "10.10.10.45",
    "fileserver01.corp.internal.com",
    "admin@corp.com",
    "P@ssw0rd!",
    "AKIAIOSFODNN7EXAMPLE",
    "00:1A:2B:3C:4D:5E",
    "5f4dcc3b5aa765d61d8327deb882cf99",
    r"C:\Users\jsmith\Desktop\loot.txt",
    "/home/tester/id_rsa",
    "555-123-4567",
    "fe80::1ff:fe23:4567:890a",
]

# Must survive tokenization — the LLM needs these to reason.
KEEP = ["CVE-2021-41773", "T1190", "T1078", "SMB", "Mimikatz", "config.yaml", "2.4.49"]


def test_no_raw_pii_leaks():
    t = PIITokenizer()
    scrubbed = t.tokenize(SAMPLE)
    leaked = [p for p in RAW_PII if p in scrubbed]
    assert leaked == [], f"raw PII leaked into scrubbed text: {leaked}"


def test_reasoning_tokens_preserved():
    t = PIITokenizer()
    scrubbed = t.tokenize(SAMPLE)
    missing = [k for k in KEEP if k not in scrubbed]
    assert missing == [], f"reasoning-relevant strings were wrongly tokenized: {missing}"


def test_detokenize_round_trip():
    t = PIITokenizer()
    scrubbed = t.tokenize(SAMPLE)
    assert t.detokenize(scrubbed) == SAMPLE


def test_stable_tokens_across_captures():
    t = PIITokenizer()
    a = t.tokenize("host 10.10.10.45 open")
    b = t.tokenize("revisit 10.10.10.45 for privesc")
    # Same IP -> same token in both captures.
    ip_token = t.token_map  # token -> value
    tokens_for_ip = [tok for tok, val in ip_token.items() if val == "10.10.10.45"]
    assert len(tokens_for_ip) == 1
    assert tokens_for_ip[0] in a and tokens_for_ip[0] in b


def test_seed_continues_numbering():
    t1 = PIITokenizer()
    t1.tokenize("10.10.10.45 and 10.10.10.46")
    t2 = PIITokenizer()
    t2.seed(t1.token_map)
    out = t2.tokenize("new host 10.10.10.99")
    # Existing IPs keep their tokens; the new one gets the next index.
    assert "[IP_3]" in out
    assert t2.token_map["[IP_1]"] == "10.10.10.45"


def test_contains_known_pii_detects_leak():
    t = PIITokenizer()
    t.tokenize("cred password: hunter2")
    assert "hunter2" in t.contains_known_pii("oops hunter2 slipped through")
    assert t.contains_known_pii("[CRED_1] is safe") == []
