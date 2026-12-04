# C/C++ coding test

A repeatable test of how well a model writes, fixes, reviews and changes C and C++ code,
and how fast it gets there. Every answer is built and tested by machine. The test talks to
any OpenAI-compatible `/v1/chat/completions` endpoint, so it compares any two models,
backends or versions on equal terms.

```
llmctl eval qwen4-moe                  # start the model, 13 tasks × 3 runs, stop it
llmctl eval flash --reasoning low      # another model or setting
llmctl eval report ~/.local/share/llmctl/evals/cpp/*.json
llmctl eval selftest                   # every reference solution must pass its own tests

# without llmctl, against any server:
python3 run_eval.py --url http://127.0.0.1:8001 --model NAME --label NAME-high --runs 3
python3 report.py results/*.json
```

Requirements: gcc, g++, clang, clang++ (with the sanitizer runtimes), clang-tidy, cppcheck.

## Tasks

| # | kind | task | language | what it tests |
|---|---|---|---|---|
| 01 | impl | strict UTF-8 decoder/encoder | C17 | edge cases from a written spec: overlongs, surrogates, truncation, bounds |
| 02 | impl | lock-free SPSC ring buffer | C++20 | atomics and memory orders, object lifetimes, move-only types; TSan |
| 03 | impl | arena allocator with marks | C17 | alignment arithmetic, overflow checks, no leaks |
| 04 | impl | INI parser | C++17 | following a detailed spec with many small rules, error reporting |
| 05 | fix | hash map (5 bugs) | C | off-by-one, buffer overflow, wrong bucket after resize, leak, early stop |
| 06 | fix | thread pool (races, hangs) | C++20 | data races, lost wake-ups, shutdown, exceptions in tasks; TSan |
| 07 | fix | image buffer from untrusted input | C | integer overflow, wrap-around bounds checks, UB in shifts, truncated input |
| 08 | refactor | legacy class to modern C++ | C++20 | rule of five, RAII, move semantics; no `new`/`delete`/C strings allowed |
| 09 | review | string buffer + config reader | C | find 8 planted defects; false alarms cost points |
| 10 | review | inventory service | C++20 | find 7 planted defects (dangling, invalidation, races, UB) |
| 11 | perf | top-k word count | C++20 | make an O(n·u) function fast, identical results; speedup measured |
| 12 | context | cJSON: error line/column | C99 | a feature in a 3,100-line library (~28K tokens), edit blocks |
| 13 | context | Lua 5.4: `string.split`/`strip` | C99 | a feature in Lua's string library, ~70K tokens of source shown |

Each task directory holds `task.md` (what the model reads), `files/` (code it is given),
`tests/` (hidden tests, benchmark, bug list), `reference/` (a solution) and `task.json`
(build settings and scoring options).

## What the model sees

A fixed system prompt (in `run_eval.py`) asks for every changed file in full, in a fenced
block preceded by `File: <path>`, or as SEARCH/REPLACE edit blocks for long files. The
user message is `task.md` followed by the files of `files/`; for reviews the listing is
numbered and the answer is a JSON list of `{line, issue}`. Sampling and reasoning are the
server's (llmctl starts the model with `--reasoning high` unless told otherwise); the
model gets up to 32,768 output tokens per task.

## Scoring (0–100 per task and run)

Code tasks, in this order — a step that fails scores 0 for what depends on it:

| part | points | how |
|---|---:|---|
| correctness | 70 (60 for tasks with a constraint or a benchmark) | share of hidden tests passed; tests are built with gcc, each runs in its own process with a 30 s limit |
| sanitizers | 15 | the same tests built with clang under AddressSanitizer + UndefinedBehaviorSanitizer (and LeakSanitizer), plus ThreadSanitizer for tasks with threads: no report, same tests passing |
| hygiene | 10 | 5 each for gcc and clang compiling the model's files with `-Wall -Wextra` and no warning |
| static analysis | 5 | minus 1 per clang-tidy (`clang-analyzer-*`, `bugprone-*`, a few noisy checks off) or cppcheck (warning, performance, portability) finding; for the context tasks only findings beyond those already in the original code count |
| constraints | 10 | task 02: no locks; task 08: no manual memory management or C string functions (checked on the source, comments and strings removed) |
| performance | 10 | task 11: 10 × log(speedup) / log(30), speedup over the original at -O2, best of 3 runs; only when every test passes |

Reviews: 100 × share of the planted defects found (a reported line within ±2 lines of the
defect counts), minus 5 per false alarm. A few real but minor issues are listed as
optional; reporting them neither scores nor costs.

The answer is not judged on prose; a missing or unparsable file scores 0.

## Speed

`run_eval.py` streams every answer and records the time to the first token (reasoning
included), to the first answer token, the total time, the output tokens (thinking
included) and the server's own timings where it sends them (llama.cpp). `report.py`
turns that into time per task, decode speed, first-token time for small and for the
large-context tasks, and points scored per hour of machine time.

## Results

`run_eval.py` writes one JSON file per configuration, with every answer, its reasoning
text, the build and test output and the scores, so a result can be re-examined later.
Results worth keeping go into `results/` with a short note in `results/README.md`.
Results only compare fairly with the same task set: changing a task changes the scale.

## Adding a task

A new directory `NN-name/` with the files above. `task.json` keys:
`kind` (impl, fix, refactor, review, perf, context), `lang` (c, c++), `std`,
`model_files` (what the model must deliver), `sources` (what is compiled with the tests),
`tests`, and optionally `tsan`, `timeout` (per test, seconds), `forbid` (regexes),
`perf` (`bench`, `repeat`, `timeout`, `target`), `include`, `defines`. Tests use
`common/check.h`. Then `llmctl eval selftest` must pass: the reference scores full
marks on tests and sanitizers, and for fix/refactor/context tasks the shipped code must
fail.
