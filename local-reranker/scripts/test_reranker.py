"""Verification and latency smoke script for the local FastEmbed reranker sidecar."""

from __future__ import annotations

import json
import os
import time
import urllib.request

BASE_URL = os.getenv("LOCAL_RERANKER_URL", "http://127.0.0.1:8001").rstrip("/")


def http_json(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main() -> None:
    status, health = http_json("GET", "/health")
    assert status == 200 and health["model_loaded"] is True, f"Unhealthy sidecar: {health}"
    print("HEALTH:", json.dumps(health))

    long_rows = "\n".join(
        f"- Cost line {i}: 2025 Department Departmental Group={100 + i} | 2024 Restated={90 + i}"
        for i in range(1, 55)
    )
    long_table = (
        "[Financial Table | Page 144 | Consolidated Statement of Financial Position (In £m)]\n"
        "Headers: Line Item | 2025 Department Departmental Group | 2024 Restated\n"
        f"{long_rows}\n"
        "- Total assets: 2025 Department Departmental Group=28,873 | 2024 Restated=30,169\n"
        "- Total current liabilities: 2025 Department Departmental Group=(181,784) | 2024 Restated=(179,934)"
    )

    payload = {
        "query": "What were the total assets of the Departmental Group as at 31 March 2025?",
        "documents": [
            {"id": "d-noise", "content": "The department maintained regional offices and IT support desks."},
            {"id": "d-narr", "content": "Annual accounts summarize administrative governance across fiscal cycles."},
            {"id": "d-long-table", "content": long_table},
            {"id": "d-liab", "content": "Total current liabilities for 2025 were £(181,784)m."},
        ],
    }

    t0 = time.perf_counter()
    r_status, rerank = http_json("POST", "/rerank", payload)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assert r_status == 200 and rerank["success"] is True
    assert len(rerank["results"]) == 4

    scores = [item["score"] for item in rerank["results"]]
    raw_scores = [item["raw_score"] for item in rerank["results"]]
    assert scores == sorted(scores, reverse=True), "Normalized scores must stay sorted descending"
    assert raw_scores == sorted(raw_scores, reverse=True), "Raw logits must stay sorted descending"
    assert rerank["results"][0]["id"] == "d-long-table", f"Expected financial table top rank, got {rerank['results']}"

    print(
        "RERANK_OK:",
        json.dumps(
            {
                "elapsed_ms": elapsed_ms,
                "server_duration_ms": rerank["duration_ms"],
                "top_id": rerank["results"][0]["id"],
                "ranks": [
                    {"id": item["id"], "rank": item["rank"], "score": item["score"], "raw_score": item["raw_score"]}
                    for item in rerank["results"]
                ],
            }
        ),
    )


if __name__ == "__main__":
    main()
