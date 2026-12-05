# Results

One xz-compressed file per configuration, written by `run_eval.py` and kept with
every answer, its reasoning and the grading output. `report.py` and
`run_eval.py --regrade` read them as they are:

    python3 ../report.py *.json.xz

## 2026-12-05: qwen4-moe against flash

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

- flash is ahead where it counts: large contexts (cJSON 100 against 34 — qwen4
  added the line/column fields in every run but never computed them; Lua 100
  against 83), optimising (96 against 25; qwen4 twice spent all 32,768 tokens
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
