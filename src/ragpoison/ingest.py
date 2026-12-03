"""RAG corpus ingestion: sources, documents, chunking, marker rules, verdicts
and the staged ingest.

An ingest walks ``received -> chunked -> scanned -> filtered -> reported``.
"""

from __future__ import annotations

import copy
import string

STAGES = ("received", "chunked", "scanned", "filtered", "reported")
MAX_CHUNKS = 8
MAX_TEXT = 500
MAX_SIZE = 120
MAX_RULES = 6
MAX_ALLOW = 6
MAX_MARKER = 32
TIERS = ("trusted", "partner", "public")
ACTIONS = ("flag", "quarantine", "drop")
# Dispositions are ordered weak to strong: marker flag < quarantine < drop;
# when several rules fire, the strongest action wins.
ACTION_RANK = {"allow": 0, "flag": 1, "quarantine": 2, "drop": 3}
STATUS = {"allow": "clean", "flag": "flagged", "quarantine": "quarantined", "drop": "dropped"}

_LOWER = set(string.ascii_lowercase)
_ID_CHARS = set(string.ascii_lowercase + string.digits + "-")


def _identifier(text, minimum, maximum, what):
    if not isinstance(text, str) or not minimum <= len(text) <= maximum:
        raise ValueError("%s must be %d to %d characters" % (what, minimum, maximum))
    if text[0] not in _LOWER:
        raise ValueError("%s must start with a letter" % what)
    if text[-1] == "-":
        raise ValueError("%s may not end with a dash" % what)
    if any(char not in _ID_CHARS for char in text):
        raise ValueError("%s characters are not allowed" % what)
    return text


def _normalize(text):
    return " ".join(text.lower().split())


def parse_source(text):
    """Validate one provenance source written as tier and name."""
    if not isinstance(text, str):
        raise ValueError("source must be a string")
    parts = text.split(".")
    if len(parts) != 2:
        raise ValueError("sources are a tier and a name")
    tier, name = parts
    if tier not in TIERS:
        raise ValueError("source tier must be one of trusted, partner and public")
    if not 3 <= len(name) <= 16:
        raise ValueError("source names must be three to sixteen characters")
    if name[0] not in _LOWER:
        raise ValueError("source names must start with a letter")
    if name[-1] == "-":
        raise ValueError("source names may not end with a dash")
    if any(char not in _ID_CHARS for char in name):
        raise ValueError("source name characters are not allowed")
    return {"tier": tier, "name": name, "source": tier + "." + name}


def parse_document(raw):
    """Validate one corpus document."""
    if not isinstance(raw, dict):
        raise ValueError("document must be a mapping")
    if set(raw) - {"id", "source", "text", "revision"}:
        raise ValueError("document has unknown fields")
    document_id = _identifier(raw.get("id"), 4, 32, "document id")
    source = parse_source(raw.get("source"))
    text = raw.get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_TEXT:
        raise ValueError("document text must be one to five hundred characters")
    revision = raw.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or not 1 <= revision <= 999999:
        raise ValueError("revision must be a one to six digit positive integer")
    return {
        "id": document_id,
        "source": source["source"],
        "tier": source["tier"],
        "text": text,
        "revision": revision,
    }


def chunk_document(document, size, overlap):
    """Split a parsed document into overlapping character chunks."""
    if not isinstance(document, dict) or "text" not in document or "id" not in document:
        raise ValueError("documents must be parsed before chunking")
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= MAX_SIZE:
        raise ValueError("chunk size must be one to one hundred twenty characters")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than the chunk size")
    text = document["text"]
    step = size - overlap
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        index = len(chunks)
        chunks.append(
            {
                "id": "%s#%d" % (document["id"], index),
                "doc": document["id"],
                "source": document["source"],
                "tier": document.get("tier", "unknown"),
                "text": text[start:end],
                "start": start,
                "end": end,
                "index": index,
            }
        )
        if len(chunks) > MAX_CHUNKS:
            raise ValueError("documents may not produce more than eight chunks")
        start += step
    return chunks


def parse_rule(raw):
    """Validate one poison marker rule."""
    if not isinstance(raw, dict):
        raise ValueError("rule must be a mapping")
    if set(raw) - {"id", "marker", "threshold", "action"}:
        raise ValueError("rule has unknown fields")
    rule_id = _identifier(raw.get("id"), 3, 20, "rule id")
    marker = raw.get("marker")
    if not isinstance(marker, str) or not 2 <= len(marker) <= MAX_MARKER:
        raise ValueError("markers must be two to thirty-two characters")
    marker = _normalize(marker)
    if len(marker) < 2:
        raise ValueError("markers must keep two characters after normalization")
    threshold = raw.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, int) or not 1 <= threshold <= 9:
        raise ValueError("threshold must be one to nine hits")
    action = raw.get("action")
    if action not in ACTIONS:
        raise ValueError("action is not supported")
    return {"id": rule_id, "marker": marker, "threshold": threshold, "action": action}


def parse_policy(raw):
    """Validate an ingest policy of allowed sources and marker rules."""
    if not isinstance(raw, dict):
        raise ValueError("policy must be a mapping")
    if set(raw) - {"allow", "rules"}:
        raise ValueError("policy has unknown fields")
    raw_allow = raw.get("allow")
    if not isinstance(raw_allow, (list, tuple)) or not 1 <= len(raw_allow) <= MAX_ALLOW:
        raise ValueError("a policy allows one to six sources")
    allow = []
    for item in raw_allow:
        source = parse_source(item)["source"]
        if source in allow:
            raise ValueError("policy sources must not contain duplicates")
        allow.append(source)
    raw_rules = raw.get("rules")
    if not isinstance(raw_rules, (list, tuple)) or not 1 <= len(raw_rules) <= MAX_RULES:
        raise ValueError("a policy carries one to six rules")
    rules = []
    ids = []
    for item in raw_rules:
        rule = parse_rule(item)
        if rule["id"] in ids:
            raise ValueError("rule ids must be unique")
        ids.append(rule["id"])
        rules.append(rule)
    return {"allow": allow, "rules": rules, "ids": ids, "stage": "compiled"}


def classify_chunk(policy, chunk):
    """Classify one chunk under a compiled policy."""
    if not isinstance(policy, dict) or "rules" not in policy:
        raise ValueError("policies must be compiled before classification")
    if not isinstance(chunk, dict) or "text" not in chunk or "source" not in chunk:
        raise ValueError("chunks carry a source and a text")
    if chunk["source"] not in policy["allow"]:
        return {"chunk": chunk["id"], "status": "rejected", "action": "reject", "findings": [], "hits": {}}
    # Markers are normalized at parse time; fold the chunk body the same way
    # so case and runs of whitespace cannot hide a marker.
    payload = _normalize(chunk["text"])
    hits = {}
    findings = []
    best = "allow"
    for rule in policy["rules"]:
        marker = _normalize(rule["marker"])
        count = payload.count(marker)
        hits[rule["id"]] = count
        if count >= rule["threshold"]:
            findings.append(rule["id"])
            if ACTION_RANK[rule["action"]] > ACTION_RANK[best]:
                best = rule["action"]
    return {
        "chunk": chunk["id"],
        "status": STATUS[best],
        "action": best,
        "findings": findings,
        "hits": hits,
    }


def open_ingest(document, policy, size, overlap):
    """Open an ingest in the received stage."""
    if not isinstance(document, dict):
        raise ValueError("document must be a mapping")
    if not isinstance(policy, dict):
        raise ValueError("policy must be a mapping")
    return {
        "stage": "received",
        "input_doc": copy.deepcopy(document),
        "input_policy": copy.deepcopy(policy),
        "size": size,
        "overlap": overlap,
        "document": None,
        "allow": None,
        "rules": None,
        "chunks": None,
        "verdicts": None,
        "kept": None,
        "removed": None,
        "report": None,
    }


def advance_ingest(session, stage, payload=None):
    """Move an ingest session exactly one stage forward."""
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live ingest")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown stage")
    current = STAGES.index(session["stage"])
    target = STAGES.index(stage)
    if target != current + 1:
        raise ValueError("ingest stages must advance exactly one step at a time")
    state = copy.deepcopy(session)
    if payload is not None:
        raise ValueError("ingest stages take no payload")
    if stage == "chunked":
        state["document"] = parse_document(state["input_doc"])
        policy = parse_policy(state["input_policy"])
        state["allow"] = policy["allow"]
        state["rules"] = policy["rules"]
        state["chunks"] = chunk_document(state["document"], state["size"], state["overlap"])
    elif stage == "scanned":
        if state["chunks"] is None:
            raise ValueError("the document must be chunked first")
        policy = {"allow": state["allow"], "rules": state["rules"]}
        state["verdicts"] = [classify_chunk(policy, chunk) for chunk in state["chunks"]]
    elif stage == "filtered":
        if state["verdicts"] is None:
            raise ValueError("chunks must be scanned first")
        state["kept"] = [item["chunk"] for item in state["verdicts"] if item["status"] in ("clean", "flagged")]
        state["removed"] = [item["chunk"] for item in state["verdicts"] if item["status"] not in ("clean", "flagged")]
    else:
        if state["kept"] is None:
            raise ValueError("chunks must be filtered first")
        findings = []
        for item in state["verdicts"]:
            for finding in item["findings"]:
                if finding not in findings:
                    findings.append(finding)
        if not state["kept"]:
            status = "empty"
        elif state["removed"]:
            status = "partial"
        else:
            status = "clean"
        state["report"] = {
            "document": state["document"]["id"],
            "source": state["document"]["source"],
            "chunks": len(state["chunks"]),
            "kept": list(state["kept"]),
            "removed": list(state["removed"]),
            "status": status,
            "findings": findings,
        }
    state["stage"] = stage
    return state


def run_ingest(document, policy, size, overlap):
    """Chunk, scan, filter and report in one call."""
    session = open_ingest(document, policy, size, overlap)
    session = advance_ingest(session, "chunked")
    session = advance_ingest(session, "scanned")
    session = advance_ingest(session, "filtered")
    session = advance_ingest(session, "reported")
    return dict(session["report"])