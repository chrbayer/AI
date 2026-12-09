#!/usr/bin/env python3
"""C/C++ coding eval: ask a model (OpenAI-compatible /v1/chat/completions) to solve the
tasks in tasks/, build and test what it returns, score it. See README.md.

  run_eval.py --url http://127.0.0.1:8001 --model flash --label flash-high --runs 3
  run_eval.py --selftest          # every reference solution must score full marks
"""
import argparse, lzma, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
COMMON = HERE / "common"

SYSTEM = """You are an expert C and C++ engineer. Solve the task exactly as specified.

Answer format:
- Give the complete content of every file you create or change, each in its own fenced
  code block, directly preceded by a line of the form `File: <path>`.
- For a long file you only change in places, you may instead give one or more edit blocks
  for it (after the `File: <path>` line, inside the fenced block):
  <<<<<<< SEARCH
  exact lines from the current file
  =======
  replacement lines
  >>>>>>> REPLACE
  Each SEARCH text must match the current file exactly and only once.
- Do not output files you do not change. Keep explanations short."""

REVIEW_FORMAT = """Answer with a JSON array in a ```json fenced block, one object per real defect:
{"line": <line number where the defect is>, "issue": "<one sentence>"}.
Report only genuine bugs (crashes, undefined behaviour, wrong results, leaks, races),
not style. Line numbers refer to the numbered listing above."""


# ── model call ────────────────────────────────────────────────────────────────

def chat(url, model, messages, max_tokens, timeout, extra):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    body.update(extra)
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = first_content = None
    content, reasoning, usage, timings, finish = [], [], {}, {}, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                rc = d.get("reasoning_content") or d.get("reasoning") or ""
                c = d.get("content") or ""
                if (rc or c) and first is None:
                    first = time.perf_counter() - t0
                if c and first_content is None:
                    first_content = time.perf_counter() - t0
                reasoning.append(rc)
                content.append(c)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    total = time.perf_counter() - t0
    return {"content": "".join(content), "reasoning": "".join(reasoning), "usage": usage,
            "timings": timings, "finish": finish, "t_total": round(total, 2),
            "t_first": round(first, 2) if first is not None else None,
            "t_first_content": round(first_content, 2) if first_content is not None else None}


# ── answer parsing ────────────────────────────────────────────────────────────

FENCE = re.compile(r"^(`{3,}|~{3,})[^\n]*\n(.*?)^\1[ \t]*$", re.S | re.M)
FILE_INSIDE = re.compile(r"[ \t]*(?://|/\*|#)?[ \t]*File:\s*`?([\w./+-]+)`?[ \t]*(?:\*/)?[ \t]*\n", re.I)
FILE_LINE = re.compile(r"(?:^|\n)[ \t>*#_`]*File:\s*`?([\w./+-]+)`?[*_ ]*\s*\n\s*$", re.I)


NAME_LINE = re.compile(r"(?:^|\n)[ \t>*#_`]*([\w./+-]+\.(?:c|h|cc|cpp|hpp|hh))[`*_ \t:]*\s*\n\s*$")
FILE_ANY = re.compile(r"^[ \t>*#_`]*File:\s*`?([\w./+-]+)`?.*$", re.I | re.M)


def extract_files(text, expected, notes=None):
    """{path: body} for every fenced block preceded by `File: path`; a lone block is
    taken for the one expected file when the model forgot the File: line. Deviations
    from the asked format that are still unambiguous are accepted and listed in notes."""
    notes = [] if notes is None else notes
    files = {}
    blocks = list(FENCE.finditer(text))
    prev_end, prev_path = None, None   # the block before, when it held edits for a file
    for m in blocks:
        body = m.group(2)
        follows = prev_end is not None and not text[prev_end:m.start()].strip()
        last, prev_end, prev_path = prev_path, m.end(), None
        before = text[max(0, m.start() - 300):m.start()]
        fm = FILE_LINE.search(before)
        inner = FILE_INSIDE.match(body)
        path = None
        if fm:
            path = fm.group(1)
        if inner:   # "File: x" written as the first line inside the block
            body = body[inner.end():]
            path = path or inner.group(1)
            notes.append("File: line inside the code block")
        if not path:
            nm = NAME_LINE.search(before)   # a heading or bold line naming an expected file
            if nm and nm.group(1).lstrip("./") in expected:
                path = nm.group(1)
                notes.append(f"file named by a heading ({nm.group(1)}) instead of File:")
        if not path and follows and last and EDIT.search(body):
            # more edit blocks right after a file's, in a fence of their own
            path = last
            notes.append(f"edit blocks for {last} continued in a fence without File:")
        if not path:
            continue
        path = path.lstrip("./")
        # several edit blocks for one file, each in its own fence: apply them all
        if path in files and EDIT.search(body) and EDIT.search(files[path]):
            files[path] += "\n" + body
        else:
            files[path] = body
        if EDIT.search(body):
            prev_path = path
    # edit blocks written without any fence: "File: x" followed by SEARCH/REPLACE blocks
    heads = list(FILE_ANY.finditer(text))
    loose: dict = {}
    for i, h in enumerate(heads):
        path = h.group(1).lstrip("./")
        if path in files or path not in expected:
            continue
        seg = text[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        loose.setdefault(path, []).extend(e.group(0) for e in EDIT.finditer(seg))
    for path, edits in loose.items():
        if edits:
            files[path] = "\n".join(edits)
            notes.append(f"edit blocks for {path} without a code fence")
    if not files and len(expected) == 1:
        code = [m for m in blocks if not m.group(0).startswith(("```json", "```text", "```sh", "```bash"))]
        if code:
            files[expected[0]] = max(code, key=lambda m: len(m.group(2))).group(2)
            notes.append("code block without a file name")
    return files


EDIT = re.compile(r"<{5,9} SEARCH[ \t]*\n(.*?)\n?={5,9}[ \t]*\n(.*?)\n?>{5,9} REPLACE", re.S)


def apply_edits(original, body, notes=None):
    """Apply SEARCH/REPLACE blocks; (new_text, error)."""
    notes = [] if notes is None else notes
    out = original
    for m in EDIT.finditer(body):
        search, repl = m.group(1), m.group(2)
        n = out.count(search)
        if n == 1:
            out = out.replace(search, repl, 1)
            continue
        # tolerate trailing-whitespace differences, then indentation differences
        lines = search.split("\n")
        hits = []
        for pat in (r"[ \t]*\n".join(re.escape(l.rstrip()) for l in lines),
                    r"[ \t]*\n[ \t]*".join(re.escape(l.strip()) for l in lines)):
            hits = list(re.finditer(pat, out))
            if len(hits) == 1:
                break
        if len(hits) != 1:
            return None, f"SEARCH block matches {n or len(hits)} times: {search[:60]!r}"
        if pat != r"[ \t]*\n".join(re.escape(l.rstrip()) for l in lines):
            notes.append("SEARCH text differs from the file in indentation")
        out = out[:hits[0].start()] + repl + out[hits[0].end():]
    return out, None


def extract_review(text):
    for m in reversed(list(FENCE.finditer(text))):
        try:
            v = json.loads(m.group(2))
            if isinstance(v, list):
                return v
        except json.JSONDecodeError:
            pass
    m = re.search(r"\[\s*\{.*\}\s*\]", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ── building and testing ──────────────────────────────────────────────────────

def sh(cmd, cwd, timeout=300, env=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, **(env or {})}, errors="replace")
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return -999, (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "TIMEOUT"


def compilers(lang):
    return (["gcc", "clang"], "c") if lang == "c" else (["g++", "clang++"], "c++")


def incs(spec, root):
    out = ["-I", str(root), "-I", str(COMMON)]
    for d in spec.get("include", []):
        out += ["-I", str(root / d)]
    return out


def build(spec, work, cc, flags, out, sources):
    std = ["-std=" + spec["std"]] + spec.get("defines", [])
    inc = incs(spec, work) + ["-I", str(work / "tests")]
    libs = spec.get("libs", []) + ["-lpthread", "-lm"]
    cmd = [cc] + std + flags + inc + [str(work / s) for s in sources] + ["-o", str(out)] + libs
    return sh(cmd, work, timeout=600)


SAN_MARKERS = ("ERROR: AddressSanitizer", "ERROR: LeakSanitizer", "runtime error:",
               "WARNING: ThreadSanitizer", "ERROR: ThreadSanitizer")


def run_tests(binary, work, timeout, env=None):
    rc, out, err = sh([str(binary)], work, timeout=timeout, env=env)
    m = re.search(r"^RESULT (\d+)/(\d+)", out, re.M)
    passed, total = (int(m.group(1)), int(m.group(2))) if m else (0, None)
    failed = re.findall(r"^FAIL (\S+)", out, re.M)
    san = sorted({k for k in SAN_MARKERS if k in err})
    return {"rc": rc, "passed": passed, "total": total, "failed": failed, "sanitizer": san,
            "stderr_tail": err[-1500:] if (san or rc not in (0, 1)) else ""}


_BASELINES = {}


def finding_ids(notes):
    out = {}
    for n in notes:
        m = re.search(r"\[([^\]]+)\]$", n)
        k = m.group(1) if m else n
        out[k] = out.get(k, 0) + 1
    return out


def static_baseline(spec, task_dir, work):
    """Findings per check in the shipped files a context task asks to change, or None."""
    if spec["kind"] != "context":
        return None
    key = task_dir.name
    if key not in _BASELINES:
        orig = work.parent / (work.name + "-orig")
        if orig.exists():
            shutil.rmtree(orig)
        shutil.copytree(task_dir / "files", orig)
        shutil.copytree(task_dir / "tests", orig / "tests")
        _BASELINES[key] = finding_ids(count_static(spec, orig, spec["model_files"], limit=None)[1])
        shutil.rmtree(orig, ignore_errors=True)
    return _BASELINES[key]


def count_static(spec, work, files, limit=20):
    srcs = [f for f in files if f.endswith((".c", ".cpp", ".cc", ".hpp", ".h"))]
    if not srcs:
        return 0, []
    lang = "c" if spec["lang"] == "c" else "c++"
    notes = []
    checks = ("-*,clang-analyzer-*,bugprone-*,-bugprone-easily-swappable-parameters,"
              "-bugprone-reserved-identifier,-bugprone-signed-bitwise,-bugprone-multi-level-implicit-pointer-conversion,-clang-analyzer-security.insecureAPI.*,cert-err33-c,concurrency-mt-unsafe")
    for f in srcs:
        hdr = f.endswith((".h", ".hpp"))
        args = ["clang-tidy", "--quiet", "--checks=" + checks, str(work / f), "--",
                "-x", "c-header" if hdr and lang == "c" else ("c++-header" if hdr else lang),
                "-std=" + spec["std"]] + spec.get("defines", []) + incs(spec, work)
        _, out, _ = sh(args, work, timeout=300)
        notes += [l.split(str(work) + "/")[-1] for l in out.splitlines() if ": warning:" in l]
    _, _, err = sh(["cppcheck", "--quiet", "--enable=warning,performance,portability",
                    "--inline-suppr", "--suppress=missingIncludeSystem", "--language=" + lang,
                    "--template={file}:{line}: {severity}: {message} [{id}]"] + [str(work / f) for f in srcs], work)
    notes += [l.split(str(work) + "/")[-1] for l in err.splitlines() if re.search(r":\d+: (warning|error|performance|portability)", l)]
    return len(notes), notes[:limit] if limit else notes


def bench(spec, work, base_dir):
    """Run tests/bench.* against the model's code and against files/ (the original)."""
    b = spec["perf"]
    res = {}
    for which, root in (("model", work), ("baseline", base_dir)):
        exe = work / f"bench_{which}"
        cc = "g++" if spec["lang"] != "c" else "gcc"
        srcs = [str(root / s) for s in spec["sources"]] + [str(work / "tests" / b["bench"])]
        rc, _, err = sh([cc, "-std=" + spec["std"], "-O2", "-DNDEBUG", "-I", str(root), "-I", str(COMMON)]
                        + srcs + ["-o", str(exe), "-lpthread"], work, timeout=600)
        if rc:
            return {"error": f"{which} bench build failed: {err[-400:]}"}
        times = []
        for _ in range(b.get("repeat", 3)):
            rc, out, _ = sh([str(exe)], work, timeout=b.get("timeout", 120))
            m = re.search(r"^TIME ([\d.]+)", out, re.M)
            ok = re.search(r"^CHECK (\S+)", out, re.M)
            if rc or not m:
                return {"error": f"{which} bench run failed rc={rc}"}
            times.append(float(m.group(1)))
            res[which + "_check"] = ok.group(1) if ok else None
        res[which] = min(times)
    if res.get("model_check") != res.get("baseline_check"):
        return {**res, "error": "model result differs from baseline"}
    res["speedup"] = round(res["baseline"] / max(res["model"], 1e-9), 2)
    return res


def grade_code(spec, task_dir, files, work, notes=None):
    r: dict = {"files": sorted(files)}
    # unexpected files are ignored; only the task's model_files count
    for f in spec["model_files"]:
        if f not in files:
            r["missing"] = r.get("missing", []) + [f]
    if r.get("missing") and len(r["missing"]) == len(spec["model_files"]):
        r["score"] = 0
        r["parts"] = {"correctness": 0}
        return r
    shutil.copytree(task_dir / "files", work, dirs_exist_ok=True) if (task_dir / "files").exists() else work.mkdir(parents=True, exist_ok=True)
    shutil.copytree(task_dir / "tests", work / "tests", dirs_exist_ok=True)
    for f, body in files.items():
        if f not in spec["model_files"]:
            continue
        dst = work / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if EDIT.search(body):
            orig = dst.read_text() if dst.exists() else ""
            new, err = apply_edits(orig, body, notes)
            if err:
                r["edit_error"] = err
                r["score"] = 0
                r["parts"] = {"correctness": 0}
                return r
            body = new or ""
        dst.write_text(body if body.endswith("\n") else body + "\n")
    ccs, _ = compilers(spec["lang"])
    model_srcs = [f for f in spec["model_files"] if f.endswith((".c", ".cpp", ".cc"))]
    # hygiene: the model's own sources (or a translation unit including its header) under -Wall -Wextra
    hyg = {}
    for cc in ccs:
        units = model_srcs or [spec["tests"][0]]
        paths = [str(work / u) if u in model_srcs else str(work / "tests" / u) for u in units]
        rc, _, err = sh([cc, "-std=" + spec["std"], "-Wall", "-Wextra", "-fsyntax-only"]
                        + spec.get("defines", []) + incs(spec, work) + ["-I", str(work / "tests")] + paths, work)
        warns = [l for l in err.splitlines() if ": warning:" in l
                 and any(f"/{mf}:" in l for mf in spec["model_files"])]
        hyg[cc] = {"ok": rc == 0, "warnings": len(warns), "first": warns[:3]}
    r["hygiene"] = hyg
    test_srcs = spec["sources"] + ["tests/" + t for t in spec["tests"]]
    timeout = spec.get("timeout", 120)
    rc, _, err = build(spec, work, ccs[0], ["-O1", "-g"], work / "t_plain", test_srcs)
    if rc:
        r["build_error"] = err[-1500:]
        r["score"] = 0
        r["parts"] = {"correctness": 0}
        return r
    t = run_tests(work / "t_plain", work, timeout)
    r["tests"] = t
    frac = (t["passed"] / t["total"]) if t["total"] else 0.0
    san_ok, san = True, {}
    rc, _, err = build(spec, work, ccs[1], ["-O1", "-g", "-fno-omit-frame-pointer",
                                             "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"],
                       work / "t_asan", test_srcs)
    if rc:
        san["asan"] = {"build_error": err[-600:]}
        san_ok = False
    else:
        a = run_tests(work / "t_asan", work, timeout * 3, env={"ASAN_OPTIONS": "detect_leaks=1:allocator_may_return_null=1"})
        san["asan"] = a
        san_ok &= not a["sanitizer"] and a["passed"] == t["passed"]
    if spec.get("tsan"):
        rc, _, err = build(spec, work, ccs[1], ["-O1", "-g", "-fsanitize=thread"], work / "t_tsan", test_srcs)
        if rc:
            san["tsan"] = {"build_error": err[-600:]}
            san_ok = False
        else:
            ts = run_tests(work / "t_tsan", work, timeout * 5)
            san["tsan"] = ts
            san_ok &= not ts["sanitizer"]
    r["sanitizers"] = san
    n_static, notes = count_static(spec, work, [f for f in spec["model_files"] if f in files])
    base = static_baseline(spec, task_dir, work)
    if base is not None:
        # existing code (context tasks): only findings the change added count
        mine = finding_ids(notes_all := count_static(spec, work, [f for f in spec["model_files"] if f in files], limit=None)[1])
        n_static = sum(max(0, n - base.get(k, 0)) for k, n in mine.items())
        notes = [n for n in notes_all if base.get(re.sub(r".*\[(.*)\]$", r"\1", n), 0) < mine.get(re.sub(r".*\[(.*)\]$", r"\1", n), 0)][:20]
    r["static"] = {"count": n_static, "notes": notes}
    extra_w = 10 if (spec.get("perf") or spec.get("forbid")) else 0
    parts = {"correctness": round((70 - extra_w) * frac, 1),
             "sanitizers": 15 if (san_ok and frac > 0) else 0,
             "hygiene": sum(5 for h in hyg.values() if h["ok"] and h["warnings"] == 0) if frac > 0 else 0,
             "static": max(0, 5 - n_static) if frac > 0 else 0}
    if spec.get("forbid"):
        hits = []
        for f in spec["model_files"]:
            if (work / f).exists():
                src = strip_comments((work / f).read_text())
                for pat in spec["forbid"]:
                    hits += [f"{f}: {m.group(0)}" for m in re.finditer(pat, src)]
        r["forbidden"] = hits
        parts["constraints"] = 10 if (not hits and frac > 0) else 0
    if spec.get("perf"):
        if frac == 1.0:
            b = bench(spec, work, task_dir / "files")
            r["bench"] = b
            sp = b.get("speedup", 0) if not b.get("error") else 0
            import math
            target = spec["perf"].get("target", 20)
            parts["performance"] = round(min(10, max(0, 10 * math.log(max(sp, 1)) / math.log(target))), 1)
        else:
            parts["performance"] = 0
    r["parts"] = parts
    r["score"] = round(sum(parts.values()), 1)
    return r


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return re.sub(r'"(?:\\.|[^"\\\n])*"', '""', src)


def grade_review(spec, task_dir, text):
    bugs = json.loads((task_dir / "tests" / "bugs.json").read_text())
    items = extract_review(text)
    if items is None:
        return {"score": 0, "error": "no JSON list found", "parts": {"review": 0}}
    tol = spec.get("line_tolerance", 2)
    optional = [b for b in bugs if b.get("optional")]   # real but minor: neither counted nor penalised
    bugs = [b for b in bugs if not b.get("optional")]
    found, fp, dup = set(), [], 0
    for it in items:
        try:
            line = int(it.get("line"))
        except (TypeError, ValueError, AttributeError):
            fp.append(it)
            continue
        hit = [b["id"] for b in bugs if b["lines"][0] - tol <= line <= b["lines"][1] + tol
               or any(a - tol <= line <= a + tol for a in b.get("alt_lines", []))]
        if not hit:
            if any(b["lines"][0] - tol <= line <= b["lines"][1] + tol for b in optional):
                dup += 1
            else:
                fp.append(it)
        elif all(h in found for h in hit):
            dup += 1
        else:
            found.add(next(h for h in hit if h not in found))
    recall = len(found) / len(bugs)
    score = max(0.0, 100 * recall - spec.get("fp_penalty", 5) * len(fp))
    return {"score": round(score, 1), "parts": {"review": round(score, 1)},
            "found": sorted(found), "missed": sorted(b["id"] for b in bugs if b["id"] not in found),
            "false_positives": fp, "duplicates": dup, "reported": len(items)}


# ── tasks ─────────────────────────────────────────────────────────────────────

def load_tasks(pattern=None):
    out = []
    for d in sorted(TASKS.iterdir()):
        if d.is_dir() and (d / "task.json").exists() and (not pattern or re.search(pattern, d.name)):
            spec = json.loads((d / "task.json").read_text())
            out.append((d, spec))
    return out


def prompt_for(task_dir, spec):
    parts = [(task_dir / "task.md").read_text().strip()]
    fdir = task_dir / "files"
    shown = spec.get("show", None)
    if fdir.exists():
        for f in sorted(p for p in fdir.rglob("*") if p.is_file()):
            rel = str(f.relative_to(fdir))
            if shown is not None and rel not in shown:
                continue
            body = f.read_text()
            lang = "c" if rel.endswith((".c", ".h")) else ("cpp" if rel.endswith((".cpp", ".hpp", ".cc")) else "")
            if spec["kind"] == "review":
                body = "\n".join(f"{i:4d}| {l}" for i, l in enumerate(body.split("\n"), 1))
            parts.append(f"File: {rel}\n```{lang}\n{body.rstrip()}\n```")
    if spec["kind"] == "review":
        parts.append(REVIEW_FORMAT)
    return "\n\n".join(parts)


def grade(task_dir, spec, text, workroot):
    if spec["kind"] == "review":
        return grade_review(spec, task_dir, text)
    notes = []
    files = extract_files(text, spec["model_files"], notes)
    work = workroot / task_dir.name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    g = grade_code(spec, task_dir, files, work, notes)
    if notes:
        g["format_notes"] = sorted(set(notes))
    return g


def selftest(pattern, keep):
    ok = True
    root = Path(tempfile.mkdtemp(prefix="cpp-eval-self-"))
    for d, spec in load_tasks(pattern):
        ref = d / "reference"
        if spec["kind"] == "review":
            text = "```json\n" + json.dumps([{"line": b["lines"][0], "issue": b["id"]} for b in
                                              json.loads((d / "tests" / "bugs.json").read_text())]) + "\n```"
        else:
            text = "\n\n".join(f"File: {f}\n```\n{(ref / f).read_text()}\n```" for f in spec["model_files"])
        g = grade(d, spec, text, root / "ref")
        # what makes a task valid: the reference passes every test cleanly; hygiene and
        # static findings depend on the compiler versions and are only shown
        p = g.get("parts", {})
        if spec["kind"] == "review":
            good = p.get("review") == 100
        else:
            good = (g.get("tests", {}).get("passed") == g.get("tests", {}).get("total")
                    and p.get("sanitizers") == 15 and p.get("constraints", 10) == 10
                    and p.get("performance", 10) > 0)
        line = f"{d.name:28s} reference {g['score']:5.1f} {json.dumps(g.get('parts'))}"
        if g.get("bench"):
            line += f" speedup {g['bench'].get('speedup')}"
        # the shipped buggy/legacy files must not pass on their own
        if spec["kind"] in ("fix", "context", "refactor") and (d / "files").exists():
            text = "\n\n".join(f"File: {f}\n```\n{(d / 'files' / f).read_text()}\n```" for f in spec["model_files"])
            b = grade(d, spec, text, root / "orig")
            bad_tests = b.get("tests", {}).get("passed", 0) < (b.get("tests", {}).get("total") or 1) or b["parts"].get("sanitizers", 0) == 0
            line += f" | original {b['score']:5.1f}{'' if bad_tests else '  <-- ORIGINAL PASSES'}"
            good &= bad_tests
        if not good:
            ok = False
            line += "  FAILED"
            line += "\n" + json.dumps(g, indent=1)[:3000]
        print(line, flush=True)
    if not keep:
        shutil.rmtree(root, ignore_errors=True)
    else:
        print("work dir:", root)
    return ok


def regrade(paths):
    """Grade the stored answers again with the current grader; the file is rewritten
    in place, the previous version kept as <file>.bak."""
    tasks = {d.name: (d, spec) for d, spec in load_tasks(None)}
    for p in map(Path, paths):
        xz = p.suffix == ".xz"
        res = json.loads(lzma.decompress(p.read_bytes()) if xz else p.read_text())
        root = Path(tempfile.mkdtemp(prefix="cpp-eval-regrade-"))
        for name, entries in res["tasks"].items():
            if name not in tasks:
                print(f"{p.name}: task {name} no longer exists, kept as is")
                continue
            d, spec = tasks[name]
            for e in entries:
                g = grade(d, spec, e.get("answer") or "", root / f"run{e['run']}")
                if g["score"] != e["score"]:
                    print(f"{p.name}: run {e['run']} {name:26s} {e['score']:5.1f} -> {g['score']:5.1f}")
                e["score"], e["grade"], e["kind"] = g["score"], g, spec["kind"]
        res["regraded"] = time.strftime("%Y-%m-%d %H:%M:%S")
        shutil.copy(p, p.with_suffix(p.suffix + ".bak"))
        data = json.dumps(res, ensure_ascii=False, indent=1)
        if xz:
            p.write_bytes(lzma.compress(data.encode(), preset=9))
        else:
            p.write_text(data)
        shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="local")
    ap.add_argument("--label", help="name for this configuration in the results (default: model)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tasks", help="regex on task directory names")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per request")
    ap.add_argument("--effort", help="send reasoning_effort with every request (default: the server's)")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--note", default="", help="free text stored with the results (build, settings)")
    ap.add_argument("--out", help="result file (default: results/<label>-<timestamp>.json)")
    ap.add_argument("--work", help="keep build directories here")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--regrade", nargs="+", metavar="RESULT.json",
                    help="grade the stored answers of result files again (after a fix to the grader)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.tasks, a.keep) else 1)
    if a.regrade:
        regrade(a.regrade)
        return
    label = a.label or a.model
    out = Path(a.out) if a.out else HERE / "results" / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    workroot = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="cpp-eval-"))
    extra = json.loads(a.extra)
    if a.effort:
        extra["reasoning_effort"] = a.effort
    result = {"label": label, "model": a.model, "url": a.url, "runs": a.runs, "effort": a.effort,
              "extra": extra, "note": a.note, "max_tokens": a.max_tokens,
              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "tasks": {}}
    tasks = load_tasks(a.tasks)
    for run in range(a.runs):
        for d, spec in tasks:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_for(d, spec)}]
            try:
                resp = chat(a.url, a.model, msgs, a.max_tokens, a.timeout, extra)
            except Exception as e:  # noqa: BLE001 — a failed request scores 0 and is recorded
                resp = {"content": "", "reasoning": "", "error": repr(e), "usage": {}, "timings": {},
                        "t_total": None, "t_first": None, "t_first_content": None, "finish": None}
            g = grade(d, spec, resp["content"], workroot / f"run{run}")
            entry = {"run": run, "kind": spec["kind"], "score": g["score"], "grade": g,
                     **{k: resp.get(k) for k in ("t_total", "t_first", "t_first_content", "finish", "usage", "timings", "error")},
                     "reasoning_chars": len(resp.get("reasoning") or ""), "content_chars": len(resp["content"]),
                     "answer": resp["content"], "reasoning_text": resp.get("reasoning") or ""}
            result["tasks"].setdefault(d.name, []).append(entry)
            u = resp.get("usage") or {}
            print(f"run {run} {d.name:26s} score {g['score']:5.1f}  {resp.get('t_total')} s  "
                  f"{u.get('completion_tokens', '?')} tok  {json.dumps(g.get('parts'))}", flush=True)
            result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    if not a.work:
        shutil.rmtree(workroot, ignore_errors=True)
    print("results:", out)


if __name__ == "__main__":
    main()
