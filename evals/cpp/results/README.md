# Results

One xz-compressed file per configuration, written by `run_eval.py` and kept with
every answer, its reasoning and the grading output. `report.py` and
`run_eval.py --regrade` read them as they are:

    python3 ../report.py *.json.xz

## 2026-12-09: qwen4 on halogen, and a grader fix

`qwen4-halogen`: Qwen4-35B-A3B as halogen's own ht4 checkpoint (about 4 bits a
weight, 18.4 GB) on halogen-flash-server 0.22.4, 256K ctx, its draft head v2;
3 runs at `--reasoning high`, the same tasks.

The grader dropped SEARCH/REPLACE blocks that continued a file's edits in a
second and third fence without a `File:` line of their own: only the first
fence was applied, the function the tests call was missing, and the build
failed. That was the whole of qwen4's weakness on cJSON; flash wrote one fence
per file. Every result here has been scored again (`--regrade`); flash's scores
did not move.

| | qwen4-halogen high | qwen4-moe high | flash high | qwen4-moe low | flash low |
|---|---:|---:|---:|---:|---:|
| score (0–100) | 87.1 | 80.0 (was 75.2) | **95.9** | 83.7 (was 78.8) | 71.1 |
| every hidden test passes | 73 % | 64 % | **97 %** | 64 % | 36 % |
| builds and runs the tests | 94 % | 82 % | 97 % | 91 % | 73 % |
| sanitizers clean | 91 % | 82 % | 97 % | 82 % | 73 % |
| review: bugs found / false alarms | 6.2 / 0.0 | 6.7 / 0.0 | 7.3 / 0.3 | 6.5 / 0.0 | 6.0 / 0.5 |
| cJSON (28K context) | 96 | 96 | 100 | 100 | 89 |
| time per task | **110 s** | 237 s | 419 s | 80 s | 61 s |
| output tokens per task | 13,300 | 11,400 | 26,700 | 3,500 | 4,500 |
| decode | **128 t/s** | 51 t/s | 64 t/s | 52 t/s | 82 t/s |
| prefill, 28K/70K context tasks | **3,460 t/s** | 820 t/s | 1,870 t/s | 816 t/s | 1,660 t/s |
| scored points per hour | 2,860 | 1,220 | 820 | 3,780 | 4,180 |

- halogen's 4-bit Qwen4 costs no measurable quality against llama.cpp's Q8_0:
  87 against 80, inside the spread of three runs (a task scores 100 in one run
  and 0 in the next on both, mostly from code that does not compile).
- It runs 2.2 times as fast per task: decode 2.5×, prefill 4×.
- flash remains ahead on every hidden test passing (97 % against 73 %),
  optimising (96 against 52), C++ review (100 against 86) and the INI parser
  (100 against 66). qwen4's answers fail to build in 6 % of the code tasks on
  halogen and 18 % on llama.cpp.

## 2026-12-05: qwen4-moe against flash

Scores as first graded; see 2026-12-09 for the corrected ones.

The question was whether Qwen4-35B-A3B can replace the much larger
Qwen3.8-Flash-Next for C/C++ work. 13 tasks, 3 runs at `--reasoning high`, 1 run at
`low`, on this machine (Strix Halo, 128 GB):

- `qwen4-moe`: unsloth Q8_0 on llama.cpp Vulkan b12977 (v1.1.1), 256K ctx,
  n-gram table from the SSD, MTP n-max 2.
- `flash`: Flash-Next 4-bit `.hgn` on halogen-flash-server 0.21, 256K ctx, MTP.

| | qwen4-moe high | flash high | qwen4-moe low | flash low |
|---|---:|---:|---:|---:|
| score (0–100) | 75.2 | **95.9** | 78.8 | 71.1 |
| every hidden test passes | 58 % | **97 %** | 55 % | 36 % |
| sanitizers clean | 82 % | 97 % | 82 % | 73 % |
| review: bugs found / false alarms | 6.7 / 0.0 | 7.3 / 0.3 | 6.5 / 0.0 | 6.0 / 0.5 |
| time per task | 237 s | 419 s | 80 s | 61 s |
| output tokens per task | 11,400 | 26,700 | 3,500 | 4,500 |
| decode | 51 t/s | 64 t/s | 52 t/s | 82 t/s |
| prefill, 26K/70K context tasks | 820 t/s | 1,870 t/s | 816 t/s | 1,660 t/s |

- flash is ahead where it counts: large contexts (cJSON 100 against 34 — a
  grader fault, see 2026-12-09: 96 when scored again; Lua 100 against 83),
  optimising (96 against 25; qwen4 twice spent all 32,768 tokens
  thinking), C++ review and modernising.
- qwen4-moe is as good at fixing bugs and reviewing C, with no false alarm, but
  fails to compile more often (`sizeof` on a type, `std::string` for `const
  char*`, a constructor defaulted twice), so a task scores 100 in one run and 0
  in the next. More thinking does not help it: low scores as much as high in a
  sixth of the time.
- flash spends twice the tokens at high; that, not its speed, makes it slower
  per task.
- 12 of 156 answers deviated from the asked answer format (9 of them qwen4
  high); the grader accepts what is unambiguous and lists it as `format_notes`.
  The scores above are after `--regrade` with that grader.
- Two of flash's Lua runs found their 70K prompt in halogen's prompt cache; the
  prefill figures leave those out.
