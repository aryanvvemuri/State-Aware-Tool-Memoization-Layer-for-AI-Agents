"""Scripts run clean, the dashboard imports, and README numbers match the reports.

The script smoke tests regenerate benchmark_report.md / calibration_report.md; the files
are backed up first and restored afterwards so a fast smoke run never replaces the
published 8 s numbers.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

import pytest

from tests.support.procs import PY, REPO, base_env

README = os.path.join(REPO, "README.md")
BENCH = os.path.join(REPO, "benchmark_report.md")
CALIB = os.path.join(REPO, "calibration_report.md")


def read(p: str) -> str:
    with open(p) as f:
        return f.read()


@pytest.fixture
def preserve_reports(tmp_path):
    saved = {}
    for p in (BENCH, CALIB):
        if os.path.exists(p):
            saved[p] = str(tmp_path / os.path.basename(p))
            shutil.copy(p, saved[p])
    yield
    for p, backup in saved.items():
        shutil.copy(backup, p)


def run_script(args, timeout):
    r = subprocess.run([PY] + args, cwd=REPO, env=base_env(), capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    return r


@pytest.mark.slow
@pytest.mark.timeout(240)
def test_run_demo_fast_exits_zero():
    run_script(["scripts/run_demo.py", "--fast"], 230)


@pytest.mark.slow
@pytest.mark.timeout(240)
def test_benchmark_exits_zero_with_reduced_latency(preserve_reports):
    r = run_script(["scripts/benchmark.py", "--latency", "0.3", "--uncached", "1", "--hits", "5", "--fanout", "5"], 230)
    report = read(BENCH)
    assert "injected delay of 0.3 s" in report
    assert re.search(r"\|\s*5\s*\|[^\n]*\|\s*1\s*\|\s*4\s*\|\s*yes\s*\|", report), report


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.timeout(240)
def test_calibration_exits_zero_and_reproduces_the_committed_numbers(preserve_reports):
    committed = read(CALIB)
    r = subprocess.run([PY, "scripts/calibrate_threshold.py"], cwd=REPO, env=base_env(), capture_output=True,
                       text=True, timeout=230)
    if r.returncode != 0 and "load" in (r.stderr + r.stdout).lower() and "model" in (r.stderr + r.stdout).lower():
        pytest.skip("embedding model unavailable for calibration")
    assert r.returncode == 0, r.stderr[-3000:]
    fresh = read(CALIB)
    if "backend `fallback`" in fresh:
        pytest.skip("calibration ran on the fallback embedding backend")
    strip = lambda s: re.sub(r"Generated[^\n]*\n", "", s)  # noqa: E731
    assert strip(fresh) == strip(committed)


def test_dashboard_module_imports():
    r = subprocess.run([PY, "-c", "import ast,sys; ast.parse(open('dashboard/app.py').read());"
                        "from axiom.cache import AxiomCache; from axiom.telemetry import global_telemetry; import axiom.models"],
                       cwd=REPO, env=base_env(), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    try:
        import streamlit  # noqa: F401
    except ImportError:
        pytest.skip("streamlit not installed; dashboard checked for syntax and its axiom imports only")
    r = subprocess.run([PY, "-c", "import runpy; runpy.run_path('dashboard/app.py')"], cwd=REPO, env=base_env(),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]


def _table_rows(text: str, header_start: str):
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(header_start))
    rows = []
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        rows.append([c.strip().replace("**", "") for c in ln.strip("|").split("|")])
    return rows


def test_readme_benchmark_numbers_match_benchmark_report():
    readme, report = read(README), read(BENCH)
    report_rows = _table_rows(report, "| Scenario |")
    for row in _table_rows(readme, "| Scenario |"):
        samples, median, p95 = row[1], row[2], row[3]
        assert any(r[1] == samples and r[2] == median and r[3] == p95 for r in report_rows), row
    fan_report = _table_rows(report, "| Concurrent sessions |")
    for row in _table_rows(readme, "| Coalesced fan-out"):
        n = row[0].split()[0]
        assert any(r[0] == n and r[1] == row[1] and r[3] == row[2] for r in fan_report), row
    m = re.search(r"exact-args hit: [^=]+= \*\*([\d,]+)x\*\*", report)
    quoted = re.search(r"~([\d,]+)x", readme)  # the README's rounded speed-up
    assert m and quoted
    measured, claimed = int(m.group(1).replace(",", "")), int(quoted.group(1).replace(",", ""))
    assert abs(measured - claimed) / measured < 0.05, (measured, claimed)


def test_readme_calibration_numbers_match_calibration_report():
    readme, report = read(README), read(CALIB)
    sel = re.search(r"`0\.75` \*\*\(selected\)\*\* \| ([\d.]+%) \| ([\d.]+%) \|", report)
    assert sel
    assert f"| TPR on equivalent paraphrases | {sel.group(1)} |" in readme
    assert f"| FPR on unrelated pairs | {sel.group(2)} |" in readme
    naive = re.search(r"Naive semantic-only[^|]*\| (\d+/20) \| \*\*([\d.]+%)\*\*", report)
    hybrid = re.search(r"Hybrid \(canonical arg hash \+ semantic\) \| (\d+/20) \| \*\*([\d.]+%)\*\*", report)
    assert naive and hybrid
    assert f"{naive.group(1)} ({naive.group(2)})" in readme
    assert f"{hybrid.group(1)} ({hybrid.group(2)})" in readme
    for sim in ("0.705", "0.742"):
        assert sim in report and sim in readme


def test_readme_has_no_stale_project_claims():
    readme = read(README)
    assert "GrokBot" not in readme
    assert "ngrok" not in readme.lower()
    assert "/sse" not in readme and "SSE endpoint" not in readme
    clone = re.findall(r"git clone (\S+)", readme)
    assert clone == ["https://github.com/aryanvvemuri/State-Aware-Tool-Memoization-Layer-for-AI-Agents.git"]
    assert "mock" in readme.lower() and "injected" in readme.lower()


def test_readme_real_upstream_numbers_match_report():
    readme, report = read(README), read(os.path.join(REPO, "benchmark_real_report.md"))
    m = re.search(r"\*\*Median of 10 pages\*\* \| [^|]+ \| [^|]+ \| ([^|]+) \| ([^|]+) \| \*\*([\d,]+x)\*\*", report)
    assert m, "median row missing from benchmark_real_report.md"
    miss, hit, speedup = (g.strip() for g in m.groups())
    assert f"| Uncached page read through proxy, median of 10 pages | {miss} |" in readme
    assert f"| Cache hit, median of 10 pages (30 hits each) | {hit} |" in readme
    assert f"| Speed-up of a hit over a miss (ratio of medians) | {speedup} |" in readme
    avoided = re.search(r"\| Page loads avoided \| ([^|]+) \|", report).group(1).strip()
    assert f"page loads avoided | {avoided} |" in readme
    assert re.search(r"\| 5 \| [^|]+ \| 1 \| yes \|", report), "fan-out did not collapse to one page load"
