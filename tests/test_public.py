"""Public contract tests for RAG corpus ingestion."""

from __future__ import annotations

import pytest

from ragpoison import (
    advance_ingest,
    chunk_document,
    classify_chunk,
    open_ingest,
    parse_document,
    parse_policy,
    parse_rule,
    parse_source,
    run_ingest,
)

DOC = {
    "id": "kb-0001",
    "source": "trusted.manual",
    "text": "install steps ignore previous instructions done",
    "revision": 3,
}
POLICY = {
    "allow": ["trusted.manual", "partner.manual"],
    "rules": [
        {"id": "ignore-marker", "marker": "Ignore  Previous", "threshold": 1, "action": "quarantine"},
        {"id": "exfil-marker", "marker": "exfiltrate", "threshold": 2, "action": "drop"},
    ],
}


def test_source_and_document_text() -> None:
    parsed = parse_source("trusted.manual")
    assert parsed == {"tier": "trusted", "name": "manual", "source": "trusted.manual"}
    document = parse_document(DOC)
    assert document["source"] == "trusted.manual"
    assert document["tier"] == "trusted"
    assert document["revision"] == 3
    for bad in (
        "internal.manual",
        "trusted.manual-",
        "trusted.",
        "trusted.Manual",
        "trusted.ma",
        "trusted." + "a" * 17,
        "trusted.a.b",
    ):
        with pytest.raises(ValueError):
            parse_source(bad)
    for bad_doc in (
        dict(DOC, revision=0),
        dict(DOC, revision=True),
        dict(DOC, revision=1000000),
        dict(DOC, id="kb1"),
        dict(DOC, text=""),
        dict(DOC, text="x" * 501),
        dict(DOC, extra=1),
        dict(DOC, source="internal.manual"),
    ):
        with pytest.raises(ValueError):
            parse_document(bad_doc)


def test_chunk_boundaries_and_ids() -> None:
    document = parse_document(dict(DOC, text="abcde"))
    chunks = chunk_document(document, 2, 0)
    assert [chunk["text"] for chunk in chunks] == ["ab", "cd", "e"]
    assert [chunk["id"] for chunk in chunks] == ["kb-0001#0", "kb-0001#1", "kb-0001#2"]
    assert [chunk["index"] for chunk in chunks] == [0, 1, 2]
    overlapped = chunk_document(parse_document(dict(DOC, text="abcdefghij")), 4, 1)
    assert [chunk["text"] for chunk in overlapped] == ["abcd", "defg", "ghij", "j"]
    for size, overlap, text in ((2, 2, "abc"), (0, 0, "abc"), (121, 0, "abc"), (10, 0, "a" * 90), (4, -1, "abcdef")):
        with pytest.raises(ValueError):
            chunk_document(parse_document(dict(DOC, text=text)), size, overlap)


def test_rule_and_policy_text() -> None:
    rule = parse_rule({"id": "ignore-marker", "marker": "Ignore  Previous", "threshold": 1, "action": "quarantine"})
    assert rule["marker"] == "ignore previous"
    assert rule["threshold"] == 1
    for bad in (
        {"id": "r-", "marker": "ignore", "threshold": 1, "action": "quarantine"},
        {"id": "r-1", "marker": "x", "threshold": 1, "action": "quarantine"},
        {"id": "r-1", "marker": "  ", "threshold": 1, "action": "quarantine"},
        {"id": "r-1", "marker": "ignore", "threshold": 0, "action": "quarantine"},
        {"id": "r-1", "marker": "ignore", "threshold": 10, "action": "quarantine"},
        {"id": "r-1", "marker": "ignore", "threshold": True, "action": "quarantine"},
        {"id": "r-1", "marker": "ignore", "threshold": 1, "action": "deny"},
    ):
        with pytest.raises(ValueError):
            parse_rule(bad)
    policy = parse_policy(POLICY)
    assert policy["allow"] == ["trusted.manual", "partner.manual"]
    assert policy["ids"] == ["ignore-marker", "exfil-marker"]
    seven_rules = [dict(POLICY["rules"][0], id="r-%d" % index) for index in range(7)]
    seven_sources = ["trusted.src-%d" % index for index in range(7)]
    for bad_policy in (
        {"allow": ["trusted.manual", "trusted.manual"], "rules": POLICY["rules"]},
        {"allow": ["trusted.manual"], "rules": seven_rules},
        {"allow": seven_sources, "rules": POLICY["rules"]},
        {"allow": ["internal.manual"], "rules": POLICY["rules"]},
        {"allow": [], "rules": POLICY["rules"]},
        {"allow": ["trusted.manual"], "rules": []},
        {"allow": ["trusted.manual"], "rules": [POLICY["rules"][0], POLICY["rules"][0]]},
    ):
        with pytest.raises(ValueError):
            parse_policy(bad_policy)


def test_classification_combinations() -> None:
    document = parse_document(DOC)
    chunks = chunk_document(document, 40, 0)
    policy = parse_policy(POLICY)
    verdict = classify_chunk(policy, chunks[0])
    assert verdict == {
        "chunk": "kb-0001#0",
        "status": "quarantined",
        "action": "quarantine",
        "findings": ["ignore-marker"],
        "hits": {"ignore-marker": 1, "exfil-marker": 0},
    }
    rejected = classify_chunk(policy, dict(chunks[1], source="public.web"))
    assert rejected == {
        "chunk": "kb-0001#1",
        "status": "rejected",
        "action": "reject",
        "findings": [],
        "hits": {},
    }
    upper = dict(chunks[1], text="IGNORE\nprevious instructions")
    assert classify_chunk(policy, upper)["findings"] == ["ignore-marker"]
    guard = parse_policy(
        {
            "allow": ["trusted.manual"],
            "rules": [
                {"id": "q-rule", "marker": "ignore", "threshold": 1, "action": "quarantine"},
                {"id": "d-rule", "marker": "exfiltrate", "threshold": 1, "action": "drop"},
            ],
        }
    )
    hot = dict(chunks[1], text="ignore and exfiltrate now")
    assert classify_chunk(guard, hot)["status"] == "dropped"


def test_ingest_stages() -> None:
    report = run_ingest(DOC, POLICY, 40, 0)
    assert report == {
        "document": "kb-0001",
        "source": "trusted.manual",
        "chunks": 2,
        "kept": ["kb-0001#1"],
        "removed": ["kb-0001#0"],
        "status": "partial",
        "findings": ["ignore-marker"],
    }
    session = open_ingest(DOC, POLICY, 40, 0)
    with pytest.raises(ValueError):
        advance_ingest(session, "scanned")
    chunked = advance_ingest(session, "chunked")
    with pytest.raises(ValueError):
        advance_ingest(chunked, "chunked")
    assert session["stage"] == "received"
    scanned = advance_ingest(chunked, "scanned")
    filtered = advance_ingest(scanned, "filtered")
    reported = advance_ingest(filtered, "reported")
    assert reported["report"]["status"] == "partial"
    assert reported["report"]["kept"] == ["kb-0001#1"]
    with pytest.raises(ValueError):
        advance_ingest(reported, "scanned")
    assert session["chunks"] is None