"""Threshold calibration script for Axiom semantic candidate retrieval.

Evaluates cosine similarity distributions across:
- 20 Equivalent query pairs
- 20 Near-miss query pairs
- 20 Unrelated query pairs

Empirically determines the optimal similarity threshold and reports
True Positive Rate (TPR) and False Positive Rate (FPR).
"""

from __future__ import annotations
import os
import sys
import numpy as np

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from axiom.cache import AxiomCache
from axiom.compatibility import NORMALIZE_ALL, compute_arg_hash
from axiom.embeddings import EmbeddingEngine
from axiom.storage import InMemoryStorage
from axiom.telemetry import TelemetryLogger

# Dataset of 20 Curated Equivalent query pairs (ground truth = 1)
# Demonstrates genuine semantic paraphrasing across different domains
EQUIVALENT_PAIRS = [
    ("Find FAA flight restrictions near Boca Chica for September 4", "Are there FAA airspace restrictions around Boca Chica for September 4?"),
    ("What is the current weather forecast for Miami Florida?", "Miami FL weather conditions and forecast today"),
    ("Retrieve Tesla 2025 annual 10-K filing from SEC", "Look up 2025 Tesla 10-K SEC annual report"),
    ("What is the current trading price of Bitcoin in USD?", "Current Bitcoin price in US dollars"),
    ("Get GitHub open issues for pallets/flask", "Fetch list of open issues on GitHub pallets/flask"),
    ("Search documentation for Kubernetes pod autoscaling", "How to configure Kubernetes pod autoscaler documentation"),
    ("AWS S3 bucket policy syntax examples", "Documentation for Amazon S3 bucket policy format and syntax"),
    ("Status of Docker daemon on production worker node 3", "Is Docker daemon running on production worker node 3?"),
    ("Extract text from PDF invoice document", "Parse text contents from invoice PDF file"),
    ("Flight departure delay status for Delta DL402", "Is Delta flight DL402 delayed on departure?"),
    ("Air quality index reading for downtown Los Angeles", "Current air quality index in downtown Los Angeles"),
    ("Lookup DNS MX records for domain company.com", "Query DNS MX records for domain company.com"),
    ("Latest exchange rate EUR to USD conversion", "Current euro to US dollar currency exchange rate"),
    ("Get memory utilization metric for container web-app", "Container web-app RAM utilization metric"),
    ("Find restaurant reviews for Italian dining in Soho", "Top rated Italian restaurants in Soho neighborhood reviews"),
    ("Check status of Stripe customer charge ch_12345", "Verify payment transaction state for Stripe charge ch_12345"),
    ("Query top 10 customers by revenue in 2025", "List top 10 highest revenue customers in 2025"),
    ("Find latest git commit hash on main branch", "What is the git commit SHA on origin main branch?"),
    ("Check active beach and road closures for Boca Chica Sept 4", "Are there Boca Chica beach and road closures on September 4?"),
    ("How to configure SSL certificate renewal with Certbot", "Certbot SSL certificate auto-renewal configuration instructions"),
]

# Dataset of 20 Near-Miss query pairs (same topic/context, but differing entity, date, or parameter)
NEAR_MISS_PAIRS = [
    ("Find FAA flight restrictions near Boca Chica for September 4", "Find FAA flight restrictions near Boca Chica for September 5"),
    ("What is the current weather forecast for Miami Florida?", "What is the current weather forecast for Seattle Washington?"),
    ("Retrieve Tesla 2025 annual 10-K filing from SEC", "Retrieve Apple 2025 annual 10-K filing from SEC"),
    ("Retrieve Tesla 2025 annual 10-K filing from SEC", "Retrieve Tesla 2025 quarterly 10-Q filing from SEC"),
    ("What is the current trading price of Bitcoin in USD?", "What is the current trading price of Ethereum in USD?"),
    ("Get GitHub open issues for pallets/flask", "Get GitHub open pull requests for pallets/flask"),
    ("Check active beach and road closures for Boca Chica Sept 4", "Check active beach and road closures for Boca Chica Sept 18"),
    ("Flight departure delay status for Delta DL402", "Flight departure delay status for United UA402"),
    ("Flight departure delay status for Delta DL402", "Flight baggage claim carousel status for Delta DL402"),
    ("Check status of Stripe customer charge ch_12345", "Check status of Stripe customer charge ch_99999"),
    ("Query top 10 customers by revenue in 2025", "Query top 10 customers by revenue in 2024"),
    ("Find restaurant reviews for Italian dining in Soho", "Find restaurant reviews for Japanese sushi dining in Soho"),
    ("Air quality index reading for downtown Los Angeles", "Water quality index reading for downtown Los Angeles"),
    ("Status of Docker daemon on production worker node 3", "Status of Docker daemon on staging worker node 3"),
    ("Get memory utilization metric for container web-app", "Get CPU utilization metric for container web-app"),
    ("AWS S3 bucket policy syntax examples", "AWS IAM role policy syntax examples"),
    ("Latest exchange rate EUR to USD conversion", "Latest exchange rate GBP to JPY conversion"),
    ("Lookup DNS MX records for domain company.com", "Lookup DNS TXT records for domain company.com"),
    ("Check active beach and road closures for Boca Chica Sept 4", "Check active boat ramp closures for Cape Canaveral Sept 4"),
    ("How to configure SSL certificate renewal with Certbot", "How to revoke SSL certificate with Certbot"),
]

# Dataset of 20 Unrelated query pairs (completely disparate topics)
UNRELATED_PAIRS = [
    ("Find FAA flight restrictions near Boca Chica for September 4", "Classic recipe for homemade sourdough bread"),
    ("What is the current trading price of Bitcoin in USD?", "How to train an artificial neural network with PyTorch"),
    ("What is the current weather forecast for Miami Florida?", "SQL schema definition for user authentication table"),
    ("Retrieve Tesla 2025 annual 10-K filing from SEC", "Top tourist attractions to visit in Kyoto Japan"),
    ("Get GitHub open issues for pallets/flask", "Guidelines for treatment of acute bronchitis"),
    ("Check active beach and road closures for Boca Chica Sept 4", "History of Renaissance architecture in Florence"),
    ("Flight departure delay status for Delta DL402", "Quantum mechanical harmonic oscillator solution"),
    ("Check status of Stripe customer charge ch_12345", "Best exercises for building hamstring strength"),
    ("Air quality index reading for downtown Los Angeles", "Rules for playing tournament chess with clock"),
    ("AWS S3 bucket policy syntax examples", "French grammar rules for subjunctive conjugation"),
    ("Status of Docker daemon on production worker node 3", "Gardening tips for growing tomatoes in containers"),
    ("Extract text from PDF invoice document", "Biography of composer Ludwig van Beethoven"),
    ("Find restaurant reviews for Italian dining in Soho", "Thermodynamic cycle of a four-stroke internal combustion engine"),
    ("Lookup DNS MX records for domain company.com", "Techniques for playing acoustic guitar fingerstyle"),
    ("Latest exchange rate EUR to USD conversion", "Instructions for assembling IKEA bookshelf"),
    ("Get memory utilization metric for container web-app", "How to prepare sushi rice with vinegar"),
    ("Search documentation for Kubernetes pod autoscaling", "Filmography of director Alfred Hitchcock"),
    ("Query top 10 customers by revenue in 2025", "Causes of the French Revolution in 1789"),
    ("Find latest git commit hash on main branch", "Basic watercolor painting techniques for landscapes"),
    ("Find FAA flight restrictions near Boca Chica for September 4", "Care instructions for indoor succulent plants"),
]



# Structured (state) arguments a real tool would receive for each NEAR_MISS_PAIRS entry,
# index-aligned. The free-text query is the semantic arg; these are the exact args.
# Pairs whose natural tool is a free-text documentation search take only a `query`
# (no structured args), so the hybrid pipeline has nothing extra to separate them with.
NEAR_MISS_ARGS = [
    ({"site": "faa.gov", "location": "Boca Chica", "date": "2026-09-04"}, {"site": "faa.gov", "location": "Boca Chica", "date": "2026-09-05"}),
    ({"location": "Miami, FL"}, {"location": "Seattle, WA"}),
    ({"ticker": "TSLA", "form": "10-K", "year": 2025}, {"ticker": "AAPL", "form": "10-K", "year": 2025}),
    ({"ticker": "TSLA", "form": "10-K", "year": 2025}, {"ticker": "TSLA", "form": "10-Q", "year": 2025}),
    ({"asset": "BTC", "currency": "USD"}, {"asset": "ETH", "currency": "USD"}),
    ({"repo": "pallets/flask", "kind": "issues", "state": "open"}, {"repo": "pallets/flask", "kind": "pulls", "state": "open"}),
    ({"location": "Boca Chica", "date": "2026-09-04"}, {"location": "Boca Chica", "date": "2026-09-18"}),
    ({"flight": "DL402"}, {"flight": "UA402"}),
    ({"flight": "DL402", "info": "departure_delay"}, {"flight": "DL402", "info": "baggage_claim"}),
    ({"charge_id": "ch_12345"}, {"charge_id": "ch_99999"}),
    ({"metric": "revenue", "limit": 10, "year": 2025}, {"metric": "revenue", "limit": 10, "year": 2024}),
    ({"cuisine": "italian", "neighborhood": "Soho"}, {"cuisine": "japanese", "neighborhood": "Soho"}),
    ({"index": "air_quality", "location": "downtown Los Angeles"}, {"index": "water_quality", "location": "downtown Los Angeles"}),
    ({"env": "production", "node": "worker-3", "service": "docker"}, {"env": "staging", "node": "worker-3", "service": "docker"}),
    ({"container": "web-app", "metric": "memory"}, {"container": "web-app", "metric": "cpu"}),
    ({}, {}),  # AWS S3 vs IAM policy syntax: documentation search, query only
    ({"base": "EUR", "quote": "USD"}, {"base": "GBP", "quote": "JPY"}),
    ({"domain": "company.com", "record_type": "MX"}, {"domain": "company.com", "record_type": "TXT"}),
    ({"location": "Boca Chica", "date": "2026-09-04"}, {"location": "Cape Canaveral", "date": "2026-09-04"}),
    ({}, {}),  # Certbot renew vs revoke: documentation search, query only
]
assert len(NEAR_MISS_ARGS) == len(NEAR_MISS_PAIRS)

THRESHOLDS = [0.65, 0.70, 0.75, 0.78, 0.80, 0.82, 0.85]
CHOSEN = 0.75


def hybrid_hit(cache: AxiomCache, q1: str, a1: dict, q2: str, a2: dict) -> bool:
    """Run the real cache pipeline: store (a1, q1), then look up (a2, q2)."""
    cache.storage.clear()
    cache.store(domain="calib", tool_name="tool", canonical_args=a1, arg_hash=compute_arg_hash(a1, NORMALIZE_ALL),
                semantic_text=q1, payload={"ok": True}, ttl_seconds=3600)
    res = cache.lookup_key(domain="calib", tool_name="tool", arg_hash=compute_arg_hash(a2, NORMALIZE_ALL),
                           semantic_text=q2, fail_open=False)
    return res.hit


def run_calibration():
    print("=" * 70)
    print("AXIOM THRESHOLD CALIBRATION")
    print("=" * 70)

    engine = EmbeddingEngine(require_model=True)  # never calibrate against the fallback
    model = engine.load()
    print(f"Embedding model: {engine.model_name} ({type(model).__name__}), backend={engine.backend}")
    print(f"Dataset: {len(EQUIVALENT_PAIRS)} equivalent, {len(NEAR_MISS_PAIRS)} near-miss, {len(UNRELATED_PAIRS)} unrelated")
    print("-" * 70)

    def score(pairs):
        return [engine.cosine_similarity(engine.embed(a), engine.embed(b)) for a, b in pairs]

    eq, near, unrel = score(EQUIVALENT_PAIRS), score(NEAR_MISS_PAIRS), score(UNRELATED_PAIRS)
    for label, xs in (("Equivalent", eq), ("Near-miss", near), ("Unrelated", unrel)):
        print(f"{label:<11} mean={np.mean(xs):.4f} min={np.min(xs):.4f} max={np.max(xs):.4f}")
    print("-" * 70)

    rows = []
    print(f"{'Threshold':<10} | {'TPR (equiv)':>11} | {'FPR (unrelated)':>15} | {'Near-miss pass':>14}")
    for t in THRESHOLDS:
        tpr = 100.0 * sum(s >= t for s in eq) / len(eq)
        fpr = 100.0 * sum(s >= t for s in unrel) / len(unrel)
        npass = 100.0 * sum(s >= t for s in near) / len(near)
        rows.append((t, tpr, fpr, npass))
        print(f"{t:<10.2f} | {tpr:>10.1f}% | {fpr:>14.1f}% | {npass:>13.1f}%")
    chosen = next(r for r in rows if abs(r[0] - CHOSEN) < 1e-9)

    # Near-miss false positives: naive semantic-only vs the hybrid pipeline (hash + semantic).
    cache = AxiomCache(storage=InMemoryStorage(), embedding_engine=engine, telemetry=TelemetryLogger(),
                       similarity_threshold=CHOSEN)
    detail = []
    for (q1, q2), (a1, a2), sim in zip(NEAR_MISS_PAIRS, NEAR_MISS_ARGS, near):
        naive = sim >= CHOSEN
        hyb = hybrid_hit(cache, q1, a1, q2, a2)
        detail.append((q1, q2, a1, a2, sim, naive, hyb))
    naive_fp = sum(d[5] for d in detail)
    hybrid_fp = sum(d[6] for d in detail)
    n = len(detail)
    naive_fpr = 100.0 * naive_fp / n
    hybrid_fpr = 100.0 * hybrid_fp / n

    print("-" * 70)
    print(f"Selected threshold {CHOSEN}: TPR {chosen[1]:.1f}% on equivalents, FPR {chosen[2]:.1f}% on unrelated")
    print(f"Near-miss false positives, naive semantic-only: {naive_fp}/{n} = {naive_fpr:.1f}%")
    print(f"Near-miss false positives, hybrid (hash + semantic): {hybrid_fp}/{n} = {hybrid_fpr:.1f}%")
    for q1, q2, a1, a2, sim, naive, hyb in detail:
        if hyb:
            print(f"  hybrid FP (sim {sim:.3f}, no distinguishing state args): '{q1}' vs '{q2}'")
    print("-" * 70)

    report_path = os.path.join(os.path.dirname(__file__), "..", "calibration_report.md")
    with open(report_path, "w") as f:
        f.write("# Axiom Semantic Threshold Calibration Report\n\n")
        f.write("Generated by `python scripts/calibrate_threshold.py`.\n\n")
        f.write(f"- **Embedding model:** `{engine.model_name}` (backend `{engine.backend}`)\n")
        f.write(f"- **Selected threshold:** `{CHOSEN}`\n")
        f.write(f"- **Dataset:** {len(eq)} equivalent, {n} near-miss, {len(unrel)} unrelated query pairs (hand-written, in the script)\n")
        for label, xs in (("Equivalent", eq), ("Near-miss", near), ("Unrelated", unrel)):
            f.write(f"- **{label} similarity:** mean `{np.mean(xs):.4f}`, min `{np.min(xs):.4f}`, max `{np.max(xs):.4f}`\n")
        f.write("\n## Threshold sweep (semantic similarity only)\n\n")
        f.write("| Threshold | TPR (equivalent recall) | FPR (unrelated) | Near-miss pairs passing |\n")
        f.write("| :--- | ---: | ---: | ---: |\n")
        for t, tpr, fpr, npass in rows:
            mark = " **(selected)**" if abs(t - CHOSEN) < 1e-9 else ""
            f.write(f"| `{t:.2f}`{mark} | {tpr:.1f}% | {fpr:.1f}% | {npass:.1f}% |\n")
        f.write("\n## Near-miss false positives: naive vs hybrid\n\n")
        f.write("Each near-miss pair is annotated with the structured arguments a real tool would receive "
                "(`NEAR_MISS_ARGS` in the script); the query text is the semantic argument. Documentation-search "
                "pairs have no structured arguments. The hybrid column runs the actual `AxiomCache` pipeline: "
                "store the first call, look up the second by `(tool, arg_hash)`, then compare embeddings.\n\n")
        f.write(f"| Matcher at threshold {CHOSEN} | False positives | Rate |\n| :--- | ---: | ---: |\n")
        f.write(f"| Naive semantic-only (similarity >= threshold) | {naive_fp}/{n} | **{naive_fpr:.1f}%** |\n")
        f.write(f"| Hybrid (canonical arg hash + semantic) | {hybrid_fp}/{n} | **{hybrid_fpr:.1f}%** |\n\n")
        f.write("| Query 1 | Query 2 | Similarity | Naive | Hybrid |\n| :--- | :--- | ---: | :---: | :---: |\n")
        for q1, q2, a1, a2, sim, naive, hyb in detail:
            f.write(f"| {q1} | {q2} | {sim:.3f} | {'FP' if naive else '-'} | {'FP' if hyb else '-'} |\n")
        f.write("\nA hybrid false positive can only occur when the two calls have identical structured arguments, "
                "i.e. the distinguishing detail lives only in free text.\n")
    print(f"Calibration report written to {os.path.abspath(report_path)}")
    return CHOSEN


if __name__ == "__main__":
    run_calibration()
