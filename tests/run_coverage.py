"""Measure product line coverage; each test module runs in its own process so a native crash loses only that module.

usage: python tests/run_coverage.py [--jobs N] [--min 95] [module ...]
Results: .cache/coverage/ (summary.json, coverage.json, html/). Exit 1 if a module failed or line coverage < --min.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache/coverage"
RC = str(ROOT / ".coveragerc")


def trace_qt_threads():
    """coverage only hooks threading.Thread; give QThread/QRunnable.run the same tracer."""
    import threading
    from PyQt5 import QtCore

    def shim(base):
        class Traced(base):
            def __init_subclass__(cls, **kw):
                super().__init_subclass__(**kw)
                run = cls.__dict__.get("run")
                if run:
                    def traced(self, _run=run):
                        if threading.current_thread() is not threading.main_thread() and sys.gettrace() is None:
                            sys.settrace(threading.gettrace())
                        return _run(self)
                    cls.run = traced
        Traced.__name__ = Traced.__qualname__ = base.__name__
        return Traced
    QtCore.QThread, QtCore.QRunnable = shim(QtCore.QThread), shim(QtCore.QRunnable)


def child(module, out):
    import coverage
    trace_qt_threads()
    record = {"ran": [], "bad": {}}

    class Result(unittest.TextTestResult):
        def startTest(self, test):
            super().startTest(test)
            record["ran"].append(test.id())

        def stopTest(self, test):
            super().stopTest(test)
            Path(out).write_text(json.dumps(record), "utf-8")  # survives a later native crash
            if cov := coverage.Coverage.current():
                cov.save()  # so does the coverage of tests already run (Qt teardown can crash)

        def addError(self, test, err):
            super().addError(test, err)
            record["bad"][test.id()] = "ERROR " + repr(err[1])[:300]

        def addFailure(self, test, err):
            super().addFailure(test, err)
            record["bad"][test.id()] = "FAIL " + repr(err[1])[:300]

        def addSubTest(self, test, sub, err):
            super().addSubTest(test, sub, err)
            if err:
                record["bad"][sub.id()] = "SUBFAIL " + repr(err[1])[:300]

    suite = unittest.defaultTestLoader.loadTestsFromName(module)
    result = unittest.TextTestRunner(resultclass=Result, verbosity=2, stream=sys.stdout).run(suite)
    Path(out).write_text(json.dumps(record), "utf-8")
    sys.exit(0 if result.wasSuccessful() else 1)


def run(module):
    result, cache = OUT / "runs" / f"{module}.json", tempfile.mkdtemp(prefix="mc-cov-")
    env = {k: v for k, v in os.environ.items() if not k.startswith("METEOR")}
    env.update(PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("src", ".", "tests/frontend", "tests/backend")),
               QT_QPA_PLATFORM="offscreen", PYTHONFAULTHANDLER="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1", METEORCRAFT_TEST_CACHE_ROOT=cache, COVERAGE_RCFILE=RC)
    start = time.time()
    with open(OUT / "runs" / f"{module}.log", "wb") as log:
        process = subprocess.Popen([sys.executable, "-u", "-m", "coverage", "run", "--rcfile=" + RC, __file__, "--child", module, str(result)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
            code = "timeout"
    shutil.rmtree(cache, ignore_errors=True)
    record = {"module": module, "code": code, "seconds": round(time.time() - start, 1)}
    if result.exists():
        record.update(json.loads(result.read_text("utf-8")))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--min", type=float, default=95.0)
    parser.add_argument("modules", nargs="*")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "runs").mkdir(parents=True)
    modules = args.modules or sorted(f"tests.{p.parent.name}.{p.stem}" for p in ROOT.glob("tests/*/test_*.py"))
    with ThreadPoolExecutor(args.jobs) as pool:
        records = list(pool.map(run, modules))
    (OUT / "summary.json").write_text(json.dumps(records, indent=1), "utf-8")
    unclean = [r for r in records if r["code"] != 0]
    for r in unclean:
        print(r["module"], "exit", r["code"], *(f"\n    {t} {why[:200]}" for t, why in r.get("bad", {}).items()))
    coverage = [sys.executable, "-m", "coverage"]
    subprocess.run(coverage + ["combine", "--rcfile=" + RC], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(coverage + ["json", "--rcfile=" + RC, "-o", str(OUT / "coverage.json")], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(coverage + ["html", "--rcfile=" + RC, "-d", str(OUT / "html")], cwd=ROOT, check=True, capture_output=True)
    totals = json.loads((OUT / "coverage.json").read_text("utf-8"))["totals"]
    line = 100 * totals["covered_lines"] / max(totals["num_statements"], 1)
    branch = 100 * totals["covered_branches"] / max(totals["num_branches"], 1)
    print(f"{len(records)} modules, {sum(len(r.get('ran', [])) for r in records)} tests, {len(unclean)} unclean | "
          f"line {line:.1f}% ({totals['covered_lines']}/{totals['num_statements']}) | branch {branch:.1f}%")
    sys.exit(1 if unclean or line < args.min else 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
