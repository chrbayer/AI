# llmctl — LLM Server Manager

One command for a local AI machine (AMD Strix Halo): language models on
llama.cpp, halogen, gufo and Loom behind OpenAI- and Anthropic-compatible proxies (for
Claude Code and other clients), speech in and out, and pictures, video, music and
3D on ComfyUI with an image API, and a web page for editing photos from the
phone ([`llmctl darkroom`](#darkroom-photos-from-the-phone-llmctl-darkroom)). It starts, stops
and combines them in slots and presets, checks that they fit in memory,
downloads models, measures them, and tells what has a newer version.

## Installation & directories

```bash
sudo make install          # program to /usr/local (bin/llmctl, lib/llmctl, share/llmctl)
sudo make install-link     # instead: /usr/local/bin/llmctl → this checkout, edits apply at once
sudo make uninstall

pip install flask requests pillow # for proxy.py and the image API
pip install cryptography   # optional: notifications from the Darkroom page
pip install waitress       # optional, recommended for production proxy
```

The program is read-only; everything you own or the servers produce lives in
your home directory:

| Where | What | Override |
| --- | --- | --- |
| `~/.config/llmctl/` | `models.conf`, `presets.conf`, `tokens`, `tls/`, `darkroom_tunnel_key` | `LLMCTL_CONFIG_DIR` (tokens/tls also `LLM_CONF_DIR`, `LLM_TOKEN_FILE`) |
| `~/.local/share/llmctl/models/` | the GGUF files (`$MODELS_DIR` in `models.conf`), ComfyUI's models in `comfyui/` | `LLMCTL_MODELS_DIR`, or set `MODELS_DIR` in `models.conf` |
| `~/.local/share/llmctl/` | `llama.cpp/` (prebuilt llama-server, see below), `loom/<version>/` (AMD's Loom, one Python environment each), `benchmarks/`, `claude/<model>[-<slot>]` (Claude Code profiles set by `env`), `comfyui/` (ComfyUI's checkout in `app/`, its workflows, input and output), `tts/` (voices; a voice-design venv only without ComfyUI), `darkroom/` (the Darkroom page's jobs, own templates, push subscriptions and VAPID key) | `LLMCTL_DATA_DIR` |
| `~/.local/state/llmctl/` | `logs/`, `pids/`, `slots/` | `LLMCTL_STATE_DIR` |

**llama-server** itself: `llmctl download llama` installs prebuilt builds at
llama.cpp's newest stable release (a `vX.Y.Z` tag, not every nightly) into
`~/.local/share/llmctl/llama.cpp/` — `vulkan/` from ggml-org (its
`ubuntu-vulkan-x64` package of the build made of the release's own commit; it
needs only the system's Vulkan loader) and `rocm/` from
[lemonade-sdk/llamacpp-rocm](https://github.com/lemonade-sdk/llamacpp-rocm)
(the package for this GPU's target, read from KFD — gfx1151 here — with its
ROCm runtime inside, so no system ROCm; the build is lemonade's oldest one at or
past the release commit). Each sits in `<kind>/<build>/`, `<kind>/current`
points at the one in use. A new build becomes current only after `--version`
names its commit and it loads the smallest llama.cpp model on disk and answers
`/health`; the one before stays for a rollback. `llmctl update llama` moves on
when a new release is out, `--check` tells first, `outdated` lists both.
`--master` (`download llama --master`, `update llama --master`) takes the
newest builds instead: ggml-org's newest bNNNNN with a Vulkan package and
lemonade's newest for the GPU target. Use
them in `models.conf`:

```bash
LLAMA_DEFAULT_BIN="$HOME/.local/share/llmctl/llama.cpp/vulkan/current/llama-server"
LLAMA_ROCM_BIN="$HOME/.local/share/llmctl/llama.cpp/rocm/current/llama-server"
```

Builds of your own (`/usr/local/bin`, `/opt`) are never touched. ggml-org's own
ROCm package is not used: it takes ROCm from the system.

`examples/` holds a complete `models.conf` and `presets.conf`. Copy them to edit
freely, or link them to a checkout so changes — including `preset-save` — stay
under version control:

```bash
mkdir -p ~/.config/llmctl
cp /usr/local/share/llmctl/examples/*.conf ~/.config/llmctl/
# or
ln -s ~/AI/examples/{models,presets}.conf ~/.config/llmctl/
```

A command cannot change the environment of the shell that runs it, so `env` and
`clear` print shell code to evaluate. Once in `~/.zshrc` (or `~/.bashrc`)

```bash
eval "$(llmctl shell-init)"
```

and `llmctl env <name> [slot]` / `llmctl clear` apply to the current shell
directly — that is the form used below. Without it: `eval "$(llmctl env qwen 1)"`.

```bash
llmctl download <model-name>
llmctl download all           # all models
llmctl download all --check   # only tell what is missing, with sizes
```

`--check` fetches nothing and creates nothing. For each model it lists what a
download would bring — files from Hugging Face (asked of `hf download
--dry-run`), a halogen container image not pulled yet, and for ComfyUI the
checkout and venv, custom nodes not at their commit and every model a
workflow names that is not there (`download comfy klein --check`, too). It
ends with a verdict, and its exit status says the same: 0 nothing to
download, 1 something, 2 could not tell.

## Usage

```bash
llmctl list                            # Show available models
llmctl start <name> [slot] [--proxy] # Start server in background (any slot, default 1)
llmctl presets                         # Show the defined presets
llmctl preset <name>                   # Bring the machine to a whole configuration (see below)
llmctl preset-save <name>              # Record what is running now as a preset
llmctl stop [slot]                     # Stop slot, or all if omitted
llmctl service enable <preset>         # Run a preset at login, restart dead slots
llmctl status                          # Running state, model and key parameters (all slots)
llmctl cache-stats [slot]              # Prompt-cache hit rate, read from the server log
llmctl logs [slot] [-f] [--proxy|--tls] # A slot's log (last 50 lines, -n N); no slot: all logs
llmctl clear-kv [slot]                 # Drop the KV cache without restarting
llmctl probe-reasoning [model]         # What each model's chat template supports
llmctl bench [--full] <model|all>      # Run benchmark (default: default ROCm + Vulkan)
llmctl bench --full all                # Full test: all 8 ROCm combos + Vulkan
llmctl bench flash                     # halogen: prefill + decode of the running slot
llmctl eval <model> [--reasoning low]  # C/C++ coding test: quality and speed (see below)
llmctl eval report <result.json>...    # Compare results as tables
llmctl env <name> [slot]               # Set Claude Code env vars
llmctl clear                           # Clear env vars
llmctl download <model>                # Download model(s); --check: only say what is missing
llmctl prune [--dry-run]               # Models nothing names any more; deletes after a typed yes
llmctl outdated [--quick]              # What has a newer version (images, builds, ComfyUI, models)
llmctl darkroom enable|disable|status|key # Photo editing from the phone: a user service with its own tunnel
llmctl version                         # Print the version
```

`make install` also installs completion for bash and zsh: commands, model
and preset names, slots, voices and option values complete with Tab. zsh picks
it up from `/usr/local/share/zsh/site-functions` once `compinit` runs (a new
shell; `rm ~/.zcompdump*` if an old cache hides it), bash through the
bash-completion package.

### `start` options

| Option | Effect |
| --- | --- |
| `--proxy` | also start `proxy.py` (see below) |
| `--reasoning off\|on\|low\|medium\|high\|max\|N` | one switch for every model; `N` is a token budget |
| `--no-reasoning`, `--reasoning-budget N` | aliases for the above |
| `--parallel N` | server slots (default 1) |
| `--ctx N` | override the model's default context size |
| `--cache-ram N` | prompt-cache host-RAM cap in MiB (0 = disable, -1 = no limit; default 8192) |
| `--similarity F` | prefix share (0..1) a slot must already hold to be reused — llama-server's `--slot-prompt-similarity` (default 0.1; 0 = pure LRU slot pick) |
| `--spec on\|off`, `--no-spec` | speculative decoding; on by default for every model that declares a draft (`qwen`, `gemma`, `llama3.3`, `diamond`, `magnum`) |
| `--temp F`, `--top-p F` | override the samplers `models.conf` sets for this model. Passed last, so they also win over the non-thinking sampler set that `--reasoning off` brings with it — the same model can run at `--temp 0.1` for code and at its own 0.6 for prose |
| `--mmproj` | load the model's multimodal projector (vision), where `models.conf` defines one |
| `--host ADDR` | bind address (default 127.0.0.1; `0.0.0.0` exposes the server on the LAN) |
| `--gpu-priority low\|medium\|high\|realtime` | Vulkan queue priority (needs the patched ggml-vulkan) |
| `--verbose` | `-lv 4`, reveals ggml/backend + buffer-size startup logs |
| `--clear-logs` | truncate this slot's server/proxy log before starting |
| `--tunnel` | reach the slot from outside through a reverse SSH tunnel: the proxy in token mode, hardening (see [LLM slots from the internet](#llm-slots-from-the-internet---tunnel)) |
| `--max-predict N` | cap tokens per generation (-1 = no limit; `--tunnel` defaults to 8192) |
| `--print-cmd` | build and validate everything, print the llama-server command, start nothing (this is how `preset` compares a slot against what it should run) |
| `--output DIR` | ComfyUI only: where generated images go (default `~/.local/share/llmctl/comfyui/output`) |

### The proxy is opt-in

`start` runs only llama-server. Pass `--proxy` to also start `proxy.py`, which
rewrites time/date stamps in prompts so the prompt cache stays warm — worth it
for clients that stamp every request, pointless for those that don't. (A
[halogen](#the-halogen-backend) model is the exception: its proxy always runs.)

It waits as long for the server as llama-server's own `--timeout` (600 s), so a
long prefill is not cut off halfway. With `--tunnel` it also fetches image URLs
itself — public hosts only, redirects included — and passes them on inline:
llama-server would otherwise fetch any URL a token holder names, `127.0.0.1` and
the LAN included. That covers the proxied path; the direct one is not.

It also checks the model a request names. Ports belong to slots, not models, so
a client set up for `qwen` on `:8081` reaches flash once `preset flash` runs
there — and without the check it would get flash's answers without a word. A
request naming a model from models.conf (its name, client name or alias) that
the slot does not serve gets a 400, *wrong port: :8081 serves
'halogen-qwen3.8-flash-next' (llmctl model 'flash'), the request asks for
'qwen'*, in the client's own API shape. Entries that share a name count as one
(`qwen` and `qwen-gufo`: same weights, same alias). A name llmctl does not know,
or none, passes as before; so a client's model ids should be llmctl names for
the check to see them. The direct path is not checked.

`env` follows suit: it points at the proxy when one is listening for that slot,
at llama-server otherwise. `--proxy` / `--direct` force the choice, e.g. when
setting the env before starting the slot.

```bash
llmctl start qwen 1 --proxy            # server :8001 + proxy :8081
llmctl env qwen 1                      # → :8081 (proxy detected)
llmctl env qwen 1 --direct             # → :8001 (bypass the proxy)
```

Logs are written to `~/.local/state/llmctl/logs/server-<slot>.log` and `proxy-<slot>.log`.

### Slots

A slot is just a number. Nothing enumerates slots and none is preallocated: the
ports follow from the number (`:800N` for the server, `:808N` for the proxy),
and commands that work on "all slots" find them from the PID files in
`~/.local/state/llmctl/pids/` plus whatever is listening on those ports. Start
slot 7 without ever having used 4, 5 or 6.

The only limit is where the port ranges meet, so it moves with the bases:

| | Range | Bound by | Override |
| --- | --- | --- | --- |
| server / proxy | slots 1–79 | `:8080` is where the proxy ports start | `LLMCTL_PORT_BASE_SERVER`, `LLMCTL_PORT_BASE_PROXY` |
| `--tunnel` | as above | ports on the server: the slot's port + 10000 | `LLMCTL_TUNNEL_PORT_OFFSET` |

Both are checked before anything starts, and `llmctl help` prints the ranges that
are actually in effect.

### Running two models in parallel

```bash
llmctl start qwen 1 --proxy    # slot 1 → server :8001, proxy :8081
llmctl start gemma 2           # slot 2 → server :8002 (no proxy)

# In terminal A:
llmctl env qwen 1
claude

# In terminal B:
llmctl env gemma 2
claude

llmctl stop 1                  # stop only slot 1
llmctl stop                    # stop everything
```

### Presets

A preset is a whole configuration under one name: which models run, on which
slot, with which flags. `presets.conf` holds them, in the same shape as
`models.conf`:

```bash
_preset_name="c4f"
_preset_label="Llama-3.3-70B with Qwen3-VL-8B next to it for images"
_preset_entries=(
    "llama3.3 2 --parallel 5 --ctx 61440 --similarity 0.92"
    "qwen-vl  3 --mmproj"
)
add_preset
```

Each entry is exactly what would follow `llmctl start` — model, slot, then any
`start` flag. They are passed on untouched, so a preset can do whatever `start`
can do and there is no second option dialect to keep in sync.

```bash
llmctl presets                   # what is defined, and what each one starts
llmctl preset c4f                # bring the machine to that configuration
llmctl preset c4f --dry-run      # show the plan, change nothing
llmctl preset c4f --force        # reload everything, even what already matches
```

Some start options say how a slot is run and reached rather than what the model
does, and those apply to a whole configuration equally. They are given on the
command instead of in the file, and appended to every entry:

```bash
llmctl preset wrs --host 0.0.0.0               # the whole set on the LAN
llmctl preset wrs --clear-logs --verbose       # a fresh, loud run of the same set
```

`--proxy`, `--host ADDR`, `--clear-logs`, `--verbose`,
`--gpu-priority L` and `--output DIR` are the set. Each entry gets those that
mean something to its backend: a ComfyUI entry takes `--output` (where its
images go) but no proxy, public front or GPU priority, and `--output` reaches
ComfyUI entries only — a preset without one refuses it. They come after the entry's own flags, so a
`--host` given here overrides one written into the entry. Everything that shapes
the model itself — `--ctx`, `--reasoning`, `--temp`, `--parallel`, `--cache-ram`,
`--spec` — belongs to its entry in `presets.conf` and is refused here, since it
would mean something different for each model in the set. The same options also
take part in the comparison, so `preset wrs` and `preset wrs --host 0.0.0.0`
describe two different configurations and each will restart what the other left.
`--clear-logs` is the exception that cannot reach a slot which keeps running; the
plan says so when that happens.

`preset` does not start blindly — it brings the machine to the named
configuration, keeping whatever already fits:

| Slot state | What happens |
| --- | --- |
| runs exactly what the preset asks for | kept, untouched |
| runs the same model with different flags, or a different model | stopped, started again as the preset wants it |
| empty | started |
| runs something the preset does not name | stopped — a preset describes the whole machine |
| model matches, only the proxy is missing or surplus | just the proxy is started or stopped, the weights stay loaded |

"Exactly" is meant literally: the target command is compared flag by flag against
the running process's own argv (`/proc/<pid>/cmdline`), so a differing `--ctx` or
`--parallel` counts as a mismatch. The comparison uses `start --print-cmd`, which
builds and validates the whole command and starts nothing — so `start` stays the
single authority on what an entry means.

```
Preset 'c4f' — Llama-3.3-70B with Qwen3-VL-8B next to it for images

  slot 1  -              Gemma-4-31B-it Unc       stop — not part of this preset
  slot 2  llama3.3       Llama-3.3-70B Abl        already running like this — keep
  slot 3  qwen-vl        Qwen3-VL-8B Unc          already running like this — keep
```

Everything that has to go is stopped before the first new model loads — the new
weights need the GPU memory the old ones hold. The models are then started one after
another, and each one is waited for until llama-server writes its own
`listening on http://…:800N` line — the line it prints after `model loaded`. That
serializes GPU memory allocation, and it makes the command return only once the last
model is actually ready to answer. The wait ends early if the server reports an
error (a severity `E` line) or exits, and gives up after `--wait N` seconds
(default 300). The limit is there for a server that hangs, not for one that is
merely slow: the dense 27B and the 35B MoE measured here took 2:11 and 3:15 to
load, so a big set stays well inside it.
If one does not come up, the slots *this run* started are stopped again; slots
that were already running and matched are left alone.

Before it loads anything, a preset adds up the GPU memory its set needs and
prints the balance under the plan, `--dry-run` included:

```
GPU memory (GTT pool 104.0 GiB, 0.0 GiB used outside llmctl, 2.0 GiB kept free):
  slot 2   llama3.3        54.9 GiB  (weights only — not measured yet)
  slot 3   qwen-vl         10.3 GiB  (measured)
  total                    65.2 GiB  of 102.0 GiB available
```

The numbers are measured, not modelled: KV cache per context and slot, hybrid
and sliding-window layers, cache types, drafts and projectors make a formula
unreliable. Once a slot has loaded, what its server holds on the GPU (from its
DRM fdinfo; for halogen, which runs alone, the GTT total) is written to
`~/.local/state/llmctl/footprints.tsv` under its exact start command. `preset`
records it after each load; `status` records it only for a command not yet
measured, once the server has loaded — later the value grows with use (gufo's
weights in RAM by several GiB) and would make the check stricter than the start
needs. A command never measured
counts with the size of the files it loads — a lower bound, and marked as one;
halogen counts ~98 GiB until measured. The budget is the GTT pool minus what
other programs hold on the GPU and 2 GiB of headroom. When the set does not fit,
`preset` warns and loads anyway: an estimate can be off, and a model that fails
to load is stopped, while the slots that came up before it keep running
(running the preset again starts only what is missing). With ComfyUI in the set it also says which
workflows fit into what is left, by the size of their weights (ComfyUI's models
are unloaded before each LLM start, see [the comfyui backend](#the-comfyui-backend)).

On this machine that memory is GTT: the BIOS reserves only 1 GiB of VRAM, and
the GPU takes up to 104 GiB (`ttm.pages_limit=27262976`) out of the 124.4 GiB the
system has — the same pool the system and the host-RAM prompt caches live in.

### A preset as a service

```bash
llmctl service enable voice     # at every login: llmctl preset voice
llmctl service start            # now, without logging in again
llmctl service status           # preset, state, next repair, last log lines
llmctl service stop             # stop the slots the service holds
llmctl service disable          # no more at login; what runs keeps running
```

`enable` writes three systemd user units to `~/.config/systemd/user/`:
`llmctl.service` runs the preset (and stops its slots at logout),
`llmctl-repair.timer` looks every two minutes for a slot whose server died and
starts it again. The repair is `llmctl preset <name> --repair`, which only
restarts slots this preset still holds: `start`, `stop` and another preset
take a slot away from it, so a machine switched to something else by hand is
never switched back behind your back. It stops nothing.

- The servers run inside the service (systemd's cgroup for it), the repaired
  ones too — the timer asks for them through `systemctl reload`, not as a
  process of its own that systemd would clean up after.
- A user service starts at login. For boot, before anyone logs in:
  `loginctl enable-linger $USER`.
- `enable` records the `PATH` and any `LLMCTL_*_DIR` of the shell it runs in,
  since a service does not see your shell's environment; run it again after
  changing those.
- Use `llmctl service start|stop` rather than `systemctl` — an alias such as
  `systemctl='sudo systemctl'` would send `--user` to root's service manager.

### Recording what runs as a preset

`preset-save` is the other direction: it reads the running slots and writes them
back into `presets.conf`.

```bash
llmctl preset-save c4f                        # append what runs now as preset "c4f"
llmctl preset-save c4f --dry-run              # print the block, write nothing
llmctl preset-save c4f --force                # replace an existing preset of that name
llmctl preset-save c4f --label "for images" # description for the listing
```

The flags are derived from the running process — `--ctx` only when it differs
from the model's default, `--spec off` only when a model that could speculate
does not, `--reasoning` read back through the level map of that model's template,
`--proxy` when a proxy is up, `--gpu-priority` from the process environment.
Samplers are the one thing that cannot be read off directly — `models.conf` sets
them for every model — so the capture tries the smallest set of `--temp`/`--top-p`
that reproduces the command, and writes none when the model's own values are in
force. None
of that is trusted on derivation alone: each entry is fed back through
`start --print-cmd` and has to reproduce the server's own argv flag for flag.
Only then is it written. A slot that cannot be expressed in `start` options — a
model missing from `models.conf`, or a server started by hand — stops the whole
save with a diff showing where it parts ways, and nothing is written.

Two harmless normalizations follow from that: a flag that only restates a default
is dropped, and where a model maps two levels onto the same template value (qwen
sends both `high` and `max` as `xhigh`) the first of them is written. Both
produce the identical command, which is what the verification checks.

`status` names the preset a slot came from; `stop` clears that marker, as does
starting something else on the slot by hand.

```
Slot 2: llama-server (PID: 1826416) on :8002  [Preset: c4f]
```

Every slot stays an ordinary slot, so `llmctl env <model> <slot>` picks
one of the running models per shell as before.

### Reasoning

One switch for every model:

```bash
llmctl start <name> [slot] --reasoning off          # no thinking
llmctl start <name> [slot] --reasoning on           # thinking, template default depth
llmctl start <name> [slot] --reasoning high         # low | medium | high | max
llmctl start <name> [slot] --reasoning 2048         # thinking, capped at N tokens (-1 = uncapped)
```

`--no-reasoning` and `--reasoning-budget N` still work as aliases.

What reaches llama-server depends on the model, because the mechanism is the chat
template rather than the server: `--reasoning` sets the template kwarg
`enable_thinking`, `--reasoning-effort` sets the template variables
`reasoning_effort` / `reasoning_strength`. So each entry in `models.conf` declares
what its template actually reads:

| `reasoning` | Meaning | `--reasoning` accepts |
| --- | --- | --- |
| `none` | no thinking in the template at all | `off` (as a no-op) |
| `toggle` | template reads `enable_thinking` | `off`, `on`, budget |
| `effort` | plus `reasoning_effort` / `reasoning_strength` | `off`, `on`, level, budget |
| `locked-off` | template hard-codes thinking closed | `off` (as a no-op) |
| `unknown` | not verified yet — flags pass through, `start` says so | everything |

Level names differ per model, so `reasoning_levels` maps the unified scale onto
what the template accepts — templates raise on names they do not know (stock
Qwen3.8 knows only `low`, `medium`, `xhigh`). `muse` therefore maps `max` → `xhigh`
while keeping `high` → `high`; `qwen` has no `high` at all and folds both onto
`xhigh`. Asking for something a model cannot do fails immediately, before any
port opens or any weight is read:

```
$ llmctl start qwen 1 --reasoning low
Error: model 'qwen' supports on/off and a token budget, but no reasoning levels.
       Use --reasoning on, off, or a token budget (e.g. --reasoning 2048).
```

**A client can override all of this per request.** `--reasoning` is a default, not
a lock: `chat_template_kwargs: {"enable_thinking": true}` in a request beats
`--reasoning off --reasoning-budget 0` and reopens `<think>`. A bare
`reasoning_effort` field does not, nor does an Anthropic `thinking` block — only
`chat_template_kwargs`, because it goes straight into the template. llama.cpp's
own web UI sends it whenever its **Reasoning** dropdown is on a level rather than
on `Default`, which is the usual reason a slot started with `--reasoning off`
still thinks. `Off` there works too; only `Default` leaves the decision to the
server. Check what the server really builds with `/apply-template`, which renders
the prompt without generating:

```
$ curl -s localhost:8001/apply-template -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hi"}]}' | jq -r .prompt | tail -6
<|im_start|>assistant
<think>

</think>

```

`probe-reasoning` reads the chat template every downloaded model actually runs
with and shows what it really supports next to what `models.conf` claims — the
same signal llama.cpp probes at load time. Where `extra_args` override the baked
template with `--chat-template-file`, it reads that file instead and names it:

```
$ llmctl probe-reasoning
  MODEL       CONFIGURED  TEMPLATE    READS
  qwen        toggle      toggle      enable_thinking
  qwen        effort      effort      enable_thinking, reasoning_effort  [qwen3.8-unc.jinja]
  muse        effort      effort      reasoning_effort
  minimax     unknown     -           not downloaded
```

It needs the `gguf` python module — either installed, or a llama.cpp checkout
(`LLAMA_SRC`, default `~/src/llama.cpp`).

### Speculative decoding

Generation on this box is bound by memory bandwidth, not compute. Every token
drags the whole model through memory once, so the token rate is simply
*bandwidth ÷ file size* — two measured points, both landing on ~220 GB/s:

```
Q8 27B   35.3 GB × 6.29 t/s = 222 GB/s
Q6_K 27B 27.5 GB × 7.98 t/s = 219 GB/s
```

Meanwhile `pp512` runs at 281 t/s against `tg128`'s 6.3 — about 45× more compute
sitting idle. Speculative decoding spends that idle compute: a cheap draft head
proposes N tokens and the big model verifies all of them in **one** pass, for
roughly the price of a single token.

Qwen3.8 ships its own draft head — the multi-token-prediction layer in `blk.64`,
which llama.cpp otherwise skips at load ("unused tensor ... ignoring"). No second
model, no extra download. `models.conf` declares it per model:

```bash
_model_spec_args=(--spec-type draft-mtp --spec-draft-n-max 4)
```

It is on by default wherever it is declared; `--spec off` (or `--no-spec`) turns
it off, `--spec on` errors out on a model that has no draft head. Measured on
qwen at its production context size:

| | tokens/s | acceptance | GPU memory |
| --- | --- | --- | --- |
| off | 7.22 | — | 33.4 GB |
| on | **15.48** | 58 % | 36.9 GB |

That is 2.14× for 3.5 GB. The output distribution is unchanged by construction:
the big model verifies every token, it only does so in batches.

How deep to draft is the one thing worth tuning, and the answer depends on the
draft head's precision rather than on taste. Both quants of this model, swept:

| n-max | Q6_K head | Q8_K_P head |
| --- | --- | --- |
| 3 | **14.85** (47 %) | 14.36 (61 %) |
| 4 | 14.60 (38 %) | **15.48** (58 %) |
| 5 | — | 15.20 (51 %) |
| 6 | 13.06 (28 %) | 14.87 (46 %) |
| 8 | — | 10.95 (34 %) |

Drafting deeper stacks guesses on guesses, so acceptance decays with every step
— the question is only whether the saved verification pass outweighs it. The Q6
head starts at 47 % and cannot afford a fourth step; the Q8 head starts at 61 %
and can. This is why the entry runs the larger Q8 file even though it is 4 GB
more to read per token: on raw bandwidth Q8 is the slower choice (7.22 against
8.07 t/s), but the better head buys back more than it costs.

Qwen3.8 and Qwen4 carry such a head. Qwen3.6 (`qwen-moe`) is an MTP-capable
architecture in llama.cpp but its GGUF contains no `nextn` tensors, and
llama/gemma4/muse-glimmer are not MTP architectures at all.

The 70B-class models get there the other way, with `--spec-type draft-simple` and a
separate small model of the same family. They are the slowest models here and gain
the most:

| | without | with | acceptance |
| --- | --- | --- | --- |
| `llama3.3` (Q6_K, 57.9 GB) | 3.85 | **7.59** | 31 % |
| `diamond` (Q5_K_M, 49.9 GB) | 4.49 | **8.78** | 34 % |
| `magnum` (Q6_K, 64.4 GB) | 3.49 | **6.93** | 32 % |
| `gemma` (Q8_0, 32.6 GB) | 6.62 | **11.91** | 36 % |

`gemma` drafts from a gemma-4-E2B, `llama3.3` and `diamond` share one Llama-3.2-1B
whose tokenizer is identical to theirs (checked by hashing all 128256 tokens), and
`magnum` — a Qwen2.5-72B fulltune, not a Llama derivative — drafts from a
Qwen2.5-1.5B-Instruct. That last pair is the one case here where the vocabularies
are not identical, 152064 against 151936. llama.cpp allows a difference of at most
`SPEC_VOCAB_MAX_SIZE_DIFFERENCE` = 128 and then compares the token texts from id 5
up, so this pair fits with nothing to spare — a draft one step further from the
target would be refused at load.

The draft's quant is its own tradeoff, since its cost is bandwidth and its benefit
is accuracy. `magnum` was measured across the whole ladder, mean of German and
English prose:

| draft | Q2_K | Q3_K_M | Q4_K_M | Q5_K_M | Q6_K | Q8_0 |
| --- | --- | --- | --- | --- | --- | --- |
| size | 0.63 GB | 0.77 GB | 0.92 GB | 1.05 GB | 1.19 GB | 1.53 GB |
| t/s | 5.27 | 5.88 | **6.35** | 6.15 | 5.89 | 5.70 |
| acceptance | 18 % | 24 % | 27 % | 27 % | 25 % | 24 % |

The peak sits in the middle and both ends fall away for different reasons: below
Q4_K_M the draft stops guessing well (acceptance drops to 18 %), above it the extra
bandwidth per proposal is no longer repaid. `llama3.3` peaked one step higher, at
Q6_K (7.59) over Q8_0 (7.32) and Q4_K_M (7.51) — so the optimum is per model, not a
constant, and worth measuring rather than assuming.

Draft depth was swept the same way and lands on the same `--spec-draft-n-max 4` the
other 70B use, again as an interior peak:

| n-max | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- |
| t/s | 5.88 | 6.18 | **6.35** | 5.86 | 5.45 |
| acceptance | 44 % | 37 % | 32 % | 23 % | 20 % |

Acceptance only ever falls as the draft lengthens, because a short proposal is
likelier to be taken whole. Up to 4 the longer accepted runs still outweigh that
decay; past it they no longer do, and the rejected tail is decoded for nothing.

That `llama3.3` figure is measured on **German** prose, which is what the model is
kept for. The same prompt in English accepts 54 % and reaches 10.34 t/s — language
alone nearly doubles the gain, so an English benchmark would badly overstate what
this box does in practice.

Size ratio is what decides it, not the quant level. Muse-Glimmer 1.0 had neither an
MTP head nor a small sibling, so the only draft was a coarser copy of itself — Q2_K at
10.7 GB against 29.6 GB, a ratio of 1:2.8 where the working cases sit at 1:10 to 1:44.
It lost: 7.73 t/s plain against 7.47 (n-max 2) and 7.13 (n-max 3), despite 58 %
acceptance. Muse-Glimmer 1.5 comes with a DFlash2 drafter of its own (1.6 GB, 1:19),
and `muse` uses it, 7 tokens at a time:

| drafted tokens | prose | code | a picture described |
| --- | --- | --- | --- |
| none | 7.9 t/s | 7.9 | 7.9 |
| 3 | 10.8 | 18.7 | **17.0** |
| **7** | **10.9** | **22.5** | 12.2 |
| 15 | 9.8 | 21.7 | 9.6 |

(Q8_0, llama.cpp v1.3.0, Vulkan, one run each, 2027-01-01.) This drafter takes pictures
too, unlike `draft-simple` below.

**Never a separate draft model on an MoE.** Measured on `qwen-moe`: 44.58 t/s plain
against 4.55 t/s with a draft, a tenfold loss. An MoE reads only its active experts
per token, so it is already fast and a draft costs more than the tokens it saves;
batch-verifying N tokens then routes each to its own experts, widening the read
instead of sharing it. `qwen-moe` and `gemma-moe` declare no `spec_args`, which
makes `--spec on` refuse outright. The model's own MTP head is another matter: it
is one small layer, not a second model, and on `qwen4-moe` two drafted tokens lift
decoding from 43.6 to 47.1 t/s on prose and 55.6 on code (three: 40.4 / 52.2),
for ~10 % slower prefill.

**Never on a vision turn.** `qwen-vl` gains on text — 25.4 t/s plain against 34-39
with a Qwen3-0.6B draft, whose vocabulary is identical, so roughly 1.3-1.5x. Any
request carrying an image then fails outright:

```
HTTP 500  decode() failed: failed to process speculative batch
```

The server hands the draft only the text tokens (`get_text_tokens()` in
server-context.cpp drops the image placeholders), so the two contexts drift apart
the moment an image is in the prompt — the draft's KV cache stands at position 4
while the target continues at 52, past 48 image tokens, and the batch is refused
because positions must stay consecutive. It is not a quality tradeoff that costs
acceptance, it is a hard failure, and it is independent of the draft's quant.
`qwen-vl` therefore declares no `spec_args`: a gain on text turns is not worth
losing the one thing the model is kept for.

Diamond gains less because Magnum is heavily retrained, so a stock draft predicts
it worse. Acceptance also depends on the text: prose and dialogue run 15-20 points
below technical writing, the widest spread in these measurements — wider than
between any two draft models.

An abliterated draft was measured against both targets and lost 5 of 6 runs, which
is worth recording because the opposite sounds obvious. A refusal only ever affects
the first token of an answer, and speculation never re-decides it: the draft is
always fed the accepted prefix, so once the target has declined to refuse, a stock
draft follows the context like any other.

Unlike an MTP head, that draft is a second file from a second repo, so
`_model_hf_draft` holds `"<repo> <include-pattern>"` and `download` fetches it
after the model. Its destination is not configured — it is the directory of the
`--model-draft` path in `_model_spec_args`, so the two cannot drift apart.

### The server outlives its shell

`start` detaches everything it launches — the server, the proxy under `--proxy`,
the tunnel under `--tunnel` — through `_spawn_detached`. Each runs in its own
session with no controlling terminal, so closing the terminal you started it from
no longer sends it SIGHUP and it survives that shell exiting.

`stop` and `status` are unaffected: they go by the PID file, which the child
writes itself just before exec rather than the caller taking `$!`. Under job
control `setsid` finds itself a process group leader and forks instead of
exec-ing, so `$!` would name the wrapper and the PID file would point at a
process that has already gone.

### A server that dies while starting

`start` watches the new server for 20 s (`LLMCTL_START_WATCH`, in seconds; 0
turns it off). One that exits in that time — a model or vision projector it
cannot load, memory it cannot get — makes `start` fail with the lines of its log
that say why, and the slot is cleared, rather than "Server running" over a
process that is gone and that only `status` or the log would show. One that
answers in that time is reported up; one still loading is left to load. `preset`
already waits for each slot and rolls back a half-started preset; it now hears
of such a failure at once instead of after its wait.

### What `status` reports

Besides the PIDs and ports, `status` names the model each slot serves and the
parameters that decide how it behaves:

```
Slot 1: llama-server (PID: 330778) on :8001
         Model:     Qwen3.6-35B-A3B MoE Unc (qwen-moe)
         Params:    ctx 65536, parallel 1, prompt-cache off, host 0.0.0.0
         Reasoning: off
         Spec:      off
         Log: tail -f ~/.local/state/llmctl/logs/server-1.log
```

It reads that from `/proc/<pid>/cmdline`, the argv of the process that is
actually running, not from the config `start` wrote to the log — so it stays
right for a slot that was started by hand, and it cannot describe an older run
whose log is still lying around. The label comes from the `models.conf` entry
whose model file matches; a file no entry knows is shown by its own name.
`Params` lists only what departs from the defaults, apart from `ctx` and
`parallel`, which are always named.

### Idle CPU (`--poll 0`)

llama.cpp's worker threads busy-wait on GPU completions by default, which shows up
as 700-1400 % CPU while the GPU does the actual work — enough to make the machine
feel loaded when it is only waiting. `--poll 0` is in `_common`, measured across
every model with and without speculation:

| | tokens/s | CPU |
| --- | --- | --- |
| polling | 3.85 - 44.54 | 733 - 1400 % |
| `--poll 0` | within 2 % of it | 22 - 49 % |

Throughput moves by at most 2 % and usually by nothing; two of the ten runs came
out marginally faster, which is the size of the noise. Waiting is worst *without*
speculation, since each token leaves the CPU idle longer.

### Clearing the KV cache

llama-server keeps each conversation in a server slot; a new prompt reuses the
longest common prefix that is still there. To start from nothing without
restarting the model:

```bash
llmctl clear-kv            # every running slot
llmctl clear-kv 2          # only slot 2
```

The underlying endpoint is llama-server's own, and the proxy forwards it
unchanged:

```bash
curl -X POST 'http://localhost:8001/slots/0?action=erase'   # server slot 0
curl -X POST 'http://localhost:8081/slots/0?action=erase'   # same, via the proxy
```

Slot ids run from 0 to `--parallel N` minus one — `clear-kv` reads the count from
`/props` and walks all of them. The action needs `--slot-save-path`, which `start`
always passes (`~/.local/state/llmctl/slots/`).

Two limits worth knowing:

- **It never interrupts a running generation.** The server defers the erase until
  the slot falls idle, so the call can block for as long as the generation takes.
- **It does not touch the host-RAM prompt cache** (`--cache-ram`, 8192 MiB by
  default), and no endpoint does. Measured on a cleared slot: of a 53-token
  prompt sent again afterwards, 52 tokens came straight back from host RAM. For a
  hard reset, start the slot with `--cache-ram 0`.

### C/C++ coding test (`llmctl eval`)

`evals/cpp/` is a repeatable test of how well a model writes, fixes, reviews and
changes C and C++ code and how fast: 13 tasks, from a UTF-8 decoder and a lock-free
ring buffer to a feature in Lua's 70K-token string library. Every answer is built
and run against hidden tests by gcc, under clang's sanitizers and through clang-tidy
and cppcheck, so the score is measured, not judged. Tasks, scoring and how to add
one are in [evals/cpp/README.md](evals/cpp/README.md).

```bash
llmctl eval qwen4-moe                       # start it, 13 tasks × 3 runs, stop it
llmctl eval flash --reasoning low --runs 1  # another model or setting
llmctl eval report ~/.local/share/llmctl/evals/cpp/*.json
```

Results land in `~/.local/share/llmctl/evals/cpp/`, one file per run with every
answer, so a fix to the grader can score them again (`run_eval.py --regrade`).
The results so far (in `evals/cpp/results/`, scored again 2026-12-09 after a
grader fix that lifted qwen4's cJSON runs from 34 to 96):

| | `qwen4-halogen` high | `qwen4-moe` high | `flash` high | `qwen4-moe` low | `flash` low |
| --- | ---: | ---: | ---: | ---: | ---: |
| score (0–100) | 87 | 80 | **96** | 84 | 71 |
| every hidden test passes | 73 % | 64 % | **97 %** | 64 % | 36 % |
| time per task | **110 s** | 237 s | 419 s | 80 s | 61 s |
| decode / prefill (context tasks) | **128 / 3460 t/s** | 51 / 820 t/s | 64 / 1870 t/s | 52 / 816 t/s | 82 / 1660 t/s |

`flash` stays the coding model: Qwen4 fixes bugs and reviews C as well and holds
up on cJSON's 28K context, but falls behind on optimising and C++, and more of
its answers do not compile. On halogen it scores as well as on llama.cpp
(within the spread of three runs) in half the time.

## The halogen backend

A models.conf entry with `_model_backend="halogen"` runs
[halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server)
instead of llama-server: a closed-source engine for one model family
(Qwen3.8-Flash-Next, 125B MoE) on Strix Halo, shipped as a container and
reading its own `.hgn` weights. Since 0.21 the same image also runs the dense
[Qwen3.8-27B](#qwen38-27b-on-halogen-qwen-halogen), since 0.22
[Qwen4-35B-A3B](#qwen4-35b-a3b-on-halogen-qwen4-halogen). The slot model stays the same — `start`, `stop`,
`status`, `env`, `preset`, `preset-save` all work — with these differences:

- **It runs in podman.** The server PID is the `podman run` client (its argv is
  the full command, which is what `preset` compares), the container's output is
  the server log, and the container is named `llmctl-halogen-<slot>`. `stop` uses
  `podman stop`, which waits for the container to exit and removes it.
- **Other slots beside it, when they fit.** It pins ~62 GiB of weights and
  reserves ~20 GiB of KV pool and working memory, ~82 GiB in all, which leaves
  ~20 GiB of the GTT pool for other slots — the voice slots (~11 GiB) or
  embeddings and a reranker (~14 GiB), not a second big LLM. While halogen runs
  or starts, `start` weighs what the new slot takes (measured, else estimated)
  plus what runs against the GTT pool minus what programs outside llmctl hold
  and 2 GiB, and refuses what does not fit, with the numbers; `--ignore-memory`
  starts it anyway. halogen's pinned weights count, though they lie outside the
  pool: the pool is carved from the same RAM, and what lies beyond it is the
  system's and the page cache's, through which the n-gram table is read. A
  preset with halogen is weighed the same way as a whole and not started when
  it does not fit (without halogen an overcommitted preset still only warns).
  Measured with flash, embeddings, a reranker and the speech slot together:
  11.9 GiB really available, no swap on the SSD, all four answering. Start
  halogen first where you can: it wants contiguous 2 MiB blocks, and memory
  others have fragmented makes its startup compact.
- **Its proxy always runs.** Since 0.15.1 the server speaks the Anthropic
  Messages API itself — thinking blocks replayed exactly through their
  signature, `cache_control` as a resume point for the prompt cache — so the
  proxy passes `/v1/messages` through. Its own translation into Chat
  Completions (`anthropic_compat.py`: system, text, images, tool use and
  results, thinking, streaming with pings during prefill) is still there for an
  older image: `LLMCTL_HALOGEN_TRANSLATE=1` when starting. The proxy clamps token budgets to
  the server's cap — halogen answers a larger `max_tokens` with HTTP 400 instead
  of shortening it, and Claude Code asks for 32000 — and waits up to an hour for
  the backend, since a full 256K prefill alone takes minutes. Images given as
  http(s) URLs — which halogen refuses — are fetched by the proxy and passed on
  inline (Messages, Chat Completions and Responses alike; images only, at most
  20 MiB). Under `--tunnel` only hosts that resolve to public addresses are
  fetched, redirects included, so a token cannot reach this machine or the LAN
  through it. `env` always points
  at the proxy, and also exports `CLAUDE_CODE_MAX_CONTEXT_TOKENS` with the slot's
  context, which Claude Code cannot know for a model outside its catalog.
- **Settings are container environment variables.** `extra_args` holds
  `HALOGEN_*=VALUE` pairs; start options map onto the same variables:

  | Option | halogen |
  | --- | --- |
  | `--ctx N` | `HALOGEN_CTX`; above the native 262144 also `HALOGEN_ROPE_YARN` (⌈N/262144⌉), and the KV pool grows to hold one full request |
  | `--parallel N` | `HALOGEN_KV_SLOTS` (conversations generating at once, sharing one pool) |
  | `--reasoning off\|level\|N` | `HALOGEN_ENABLE_THINKING=0`, `HALOGEN_REASONING_EFFORT`, `HALOGEN_MAX_THINKING_TOKENS` — server defaults a request may override |
  | `--temp`, `--top-p` | `HALOGEN_TEMPERATURE`, `HALOGEN_TOP_P` (unset = greedy) |
  | `--max-predict N` | `HALOGEN_MAX_TOKENS_CAP`, and the proxy clamps to it |
  | `--cache-ram 0` | `HALOGEN_PROMPT_CACHE=0`; no other value exists |
  | `--mmproj` | `HALOGEN_VISION_TOWER=1` (the vision file must sit beside the checkpoint) |
  | `--host ADDR` | where podman publishes the port |
  | `--tunnel` | the **proxy only** goes out, in token mode — the server has no authentication of its own, so its port never does, and `--tunnel` with a LAN `--host` is refused |

  `--similarity`, `--gpu-priority`, `--verbose` and `--spec off` have no
  equivalent and are refused. The MTP draft is always on; it is byte-identical
  to plain decoding.
- **`flash` samples by default** (1.105.3): its `extra_args` set Qwen's
  thinking-mode settings, temperature 1.0, top-p 0.95, top-k 20, for requests
  that send none. Claude Code sends none and ran greedy before, which Qwen
  advises against with thinking on. A request that sends `temperature: 0`
  stays greedy and byte-identical. One coding task through Claude Code, two
  runs each: greedy 300 / 382 s with 19.1K / 24.3K tokens generated at
  71.1 / 69.3 t/s, sampled 299 / 301 s with 18.5K / 17.9K tokens at
  69.4 / 65.8 t/s (prompt lookup only drafts for greedy requests); all four
  finished with their tests passing.
- **`--compact`** (any model, but made for this one) has the kernel defragment
  free memory before the start (`sudo`). The server needs its ~30 GiB in 2 MiB
  pieces; with fewer free, the kernel compacts on the fly and startup and
  every prefill can stall for minutes. `start` measures this and suggests
  `--compact` below 40 GiB.
- `download` also pulls the container image, and offers to remove older tags of
  it that no models.conf entry names and no container runs (a few GB each);
  without a terminal it prints the `podman rmi` command instead.
- **`HALOGEN_CACHE_BRANCHES`** (0.13.3, default 2, 3 in models.conf here) is
  how many branches of one conversation the prompt cache keeps resume points
  for. Two is a conversation and one side turn; three is a parent forked into
  two children, which is what Claude Code running subagents does — on two, the
  parent's resume point is the one dropped. It costs ~0.8 GiB of host memory
  and raises the entry cap with it (16 entries here, ~111 MiB each).
- `clear-kv` has nothing to call (restart with `--cache-ram 0` for a hard reset),
  `cache-stats` reads the server's own `/cache` counters, `probe-reasoning` reads
  `tokenizer/chat_template.jinja` beside the checkpoint, and `bench` measures
  the running slot over HTTP (`halogen_bench.py`), since llama-bench cannot read
  `.hgn`: prefill at 1K/8K/32K tokens (`--full`: up to 128K) with the prompt
  cache defeated, decode on prose and code. The runs land in the same
  `benchmarks/*.jsonl` as llama-bench's, with a `results` list per run. While a
  halogen server runs, `bench` skips the llama models.

**Memory as `free` shows it is misleading.** The weights are pinned by the GPU
driver straight out of the file cache, not `mlock`ed, so `free` and
`MemAvailable` count them as reclaimable cache: ~80 GiB "available" while
~13 GiB really are. `status` prints the real figure.

**`HALOGEN_WEIGHTS_LOCK=1` (0.13.2) is deliberately not set.** Measured against
a co-tenant growing in 5 GiB steps, with it off: prefill 1084 tok/s alone, 947
at 10 GiB, and at 15 GiB the engine wedged — no answer for 180 s, then its own
watchdog took it down (the failure of issues #83 and #85, reproduced). With it
on, prefill held (1179 tok/s at 15 GiB) and the co-tenant was killed instead.
It stays off because of what each costs the disk: the weights are clean file
pages, so reclaiming them writes nothing and costs re-reads, while locking them
leaves only anonymous memory to reclaim, which goes to swap — on this host a
file on the SSD, which filled during that test. A killed server starts again;
SSD writes do not come back. Other slots start beside it only when they fit,
so the pressure can only come from programs outside llmctl. `status` follows the setting: with
the weights locked, `MemAvailable` has already dropped by them and subtracting
them again would count them twice.

**v2 against w4b** (0.15.1 with v2 against 0.14.2 with w4b and its sidecar,
two runs each, one session):

| | 0.14.2 + w4b | 0.15.1 + v2 |
| --- | --- | --- |
| halogen's own count | 96.3 GiB (68.0 weights, 7.2 pool, 21.1 working) | **81.7 GiB** (62.1, 7.2, 12.4) |
| GTT (GPU) | 34.7 GiB | **19.9 GiB** |
| `MemAvailable` drop on loading | 34.7 GiB | **19.1 GiB** |
| really available (`status`) | 8.4 GiB | **30.6 GiB** |
| prefill 850 / 6.6k / 26k tokens | 981–991 / 1344–1401 / 1351–1354 t/s | 1049–1051 / 1431–1435 / 1389–1396 t/s |
| decode prose / code | 29.5–37.5 / 46.9–53.9 t/s | 32.8–38.4 / 51.8–53.2 t/s |
| first streamed token | 0.6–0.7 s | 0.3 s |

14.6 GiB less memory — 5.9 from the checkpoint, 8.7 from 0.15.1's working
memory fit — for the same speed: prefill 3–7% faster, decode within the spread
between runs, which is wide (the first w4b run, with host memory fragmented
after a 118 GB download, decoded prose at 29.5). The two checkpoints are
different weights, so their greedy texts differ and so do their drafts.

**The host matters more than for llama-server.** Measured on 0.14.2 with w4b:
prefill 1310–1370 t/s (6.6k–26k tokens) and decode 39 / 59 t/s after a fresh
boot with `amd_iommu=off amdgpu.noretry=0` on the kernel line; the same server
with fragmented memory managed 8–370 t/s of prefill, most requests stalling
40–200 s in kernel compaction. Keep `vm.compaction_proactiveness` at the kernel
default (20) — 0 does not prevent the stalls.

### Qwen3.8-27B on halogen (`qwen-halogen`)

`qwen-halogen` runs the stock (not uncensored) Qwen3.8-27B from
[peonist-ai/halogen-qwen3.8-27b-ht4](https://huggingface.co/peonist-ai/halogen-qwen3.8-27b-ht4)
on halogen-flash-server (0.21 on), the image `flash` runs: the server picks the
engine from the checkpoint it is given. About 4 bits a weight (12.8 GiB) with
the model's MTP draft head; `--mmproj` loads the vision tower beside it. The
options are the ones above. Two requests at once run without drafting (the
server has not measured its concurrency mode on this engine yet).

Up to llmctl 1.107.28 this entry ran halogen-server 0.1.4 (image
`ghcr.io/peonist-ai/halogen`) with an FP8/4-bit checkpoint of 33.4 GiB, text
only. llmctl no longer starts that image; 0.21 does not load its checkpoint.
Measured 2026-11-28, two runs each, greedy, thinking off:

| | 0.21 ht4 | 0.1.4 | qwen-gufo | qwen |
| --- | --- | --- | --- | --- |
| prefill 850 / 6.6K / 26K tokens | 582 / 661 / 561 | **696 / 674 / 577** | 382 / 390 / 369 | 298 / 283 / 245 |
| decode prose / code (t/s) | **28.7 / 52.3** | 14.5 / 46.6 | 16.9 / 38.7 | 11.9 / 18.7 |
| short replies / follow-ups' first token | **382 / 373 ms** | 728 / 1661 ms | | |
| vision | yes | no | yes | yes |
| memory | **45.2 GiB** (13.7 pinned weights, 18.3 KV, 13.2 working) | ~54 GiB, ~74 with its prompt cache full | 44.1 GiB GPU + 31.4 GiB RAM | ~47 GiB |

The five test answers came out as right, Faust I's ending right where 0.1.4
had it wrong; sampled decoding (T 0.7 / 1.0) 26–28 t/s prose, 40–51 code.

### Qwen4-35B-A3B on halogen (`qwen4-halogen`)

`qwen4-halogen` runs the stock Qwen4-35B-A3B from
[peonist-ai/halogen-qwen4-35b-a3b-ht4](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht4)
on halogen-flash-server 0.22, the image `flash` runs: the checkpoint (about 4
bits a weight, 18.4 GB), its n-gram lookup table beside it (20.5 GB, read
through the page cache), the draft head v2 and, with `--mmproj`, the vision
tower. Requests that send no temperature are sampled with the model card's
thinking settings. Measured 2026-12-09 against `qwen4-moe` (unsloth Q8_0 on
llama.cpp v1.1.1, MTP), two runs each, alternating, greedy, thinking off:

| | `qwen4-halogen` | `qwen4-moe` |
| --- | --- | --- |
| prefill 850 / 6.6K / 26K tokens | **2920 / 3620 / 3275** | 929 / 1210 / 1005 |
| decode prose / code (t/s) | **97 / 138** | 44 / 59 |
| sampled decode prose / code (t/s) | **84–89 / 123–135** | 41–45 / 59–61 |
| short replies / follow-ups' first token | **107 / 143 ms** | 252 / 352 ms |
| a picture, first / again | **2.0 / 1.3 s** | 5.3 / 4.2 s |
| memory | **~34 GiB** (18.0 pinned, 15.6 GTT) | ~63 GB at start |
| C/C++ coding test, `--reasoning high` | 87 in 110 s a task | 80 in 237 s |

The five test answers are as sound on both, each with its slip (llama.cpp a
"Eastermarkt" and a Chinese word in German, halogen a Faust I summary that
moves the pact to the Blocksberg); the coding scores lie within the spread of
three runs, so the 4-bit weights cost nothing measurable against Q8_0.

From 0.23.6 halogen drafts with a block drafter if its file
(`qwen4-35b-a3b-dflash2-mixed.hgn`) lies beside the checkpoint. The entry turns
it off with `HALOGEN_DF2_FILE=none` and does not download it. On 0.23.7 it cost
speed (prose 88–96 t/s with it, 94–101 without). 0.23.9 uses it only where the
draft head already does well, and no longer loses by it, but gains nothing
either: over 22 prompts (prose, code, German, a code review, behind a long text;
two starts each, alternating, 2026-12-19) the mean differs by 0.1 %, and two
requests at once come at 151 t/s with and without it.

Since 0.24.0 there is a 5-bit checkpoint too
([peonist-ai/halogen-qwen4-35b-a3b-ht5](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht5),
23.4 GB), by its makers closer to the original (the same top token 92.3 % of the
time against 89.4 %). Measured 2026-12-28 on 0.25.0 and not taken:

| | 4 bits (`qwen4-halogen`) | 5 bits | 5 bits, `HALOGEN_DRAFTER=mtp` |
| --- | --- | --- | --- |
| C/C++ coding test, `--reasoning high`, three runs | 84.6 (74–92) | 85.0 (80–89) | — |
| time a task | **100 s** | 137 s | — |
| decode prose / code (t/s) | **92 / 151** | 66 / 138 | 83 / 128 |
| two requests at once (t/s) | **153** | 114 | 130 |
| prefill 26K tokens (t/s) | 4041 | 4100 | 4055 |

## The gufo backend

[gufo](https://github.com/gufo-org/gufo) (MIT) is an inference engine written
for Strix Halo alone, shipped as a container like halogen. Where halogen runs one
checkpoint of its own, gufo reads ordinary GGUFs — here the same HauhauCS
Qwen3.8-27B Q8 that `qwen` runs on llama.cpp, as `qwen-gufo`, with z-lab's
DFlash2 draft (1.1 GB) for speculation.

```bash
llmctl download qwen-gufo            # the GGUF, the draft and the image
llmctl start qwen-gufo 1 --mmproj    # or: llmctl preset qwen-gufo / qwen-gufo-256k
eval "$(llmctl env qwen-gufo 1)"
```

**Measured** against `qwen` on llama.cpp, same GGUF, same bench
(`halogen_bench.py`, which also measures any OpenAI server by `--url`), greedy:

| | prefill 850 / 6.6K / 26K tokens | decode prose | decode code | first token |
| --- | --- | --- | --- | --- |
| llama.cpp `qwen` (MTP head) | 312 / 286 / 247 t/s | 11.8 t/s | 19.0 t/s | 0.6–1.0 s |
| gufo, no draft | 402 / 406 / 381 | 7.0 | 7.0 | 0.38 s |
| **gufo + DFlash2** (`qwen-gufo`) | 389 / 406 / 379 | 15.3 | 37.4 | 0.39 s |

Prefill 30–55 % faster, code decoding twice as fast; without a draft gufo
decodes at 7 t/s, the bandwidth limit for 29 GiB of Q8. unsloth's UD-Q8_K_XL,
gufo's own target, ran no faster than HauhauCS's Q8_K_P. gufo runs MTP for
Flash-Next only, so the 27B speculates with DFlash2.

`flash-gufo` runs Flash-Next itself on gufo, from unsloth's UD-Q4_K_XL (four
shards, 111 GB). gufo reads the model's 26.8 GiB per-layer n-gram table row by
row from the SSD, past the page cache, so ~77 GiB of weights stay resident:
88.8 GiB GTT after loading at 2 × 128K, 95.5 at 2 × 256K, and its prompt-cache
snapshots go into GTT as well — capped at 8 GiB in models.conf so that 256K
stays under the 104 GiB limit. Against `flash` (halogen 0.17.3) the same
morning: prefill 1084–1164 / 1340–1403 / 1302–1332 t/s (1092 / 1528 / 1494),
decode 31–32 prose and 49–50 code (50.5 / 72.4). halogen stays the one for
daily use; the entry is there to see gufo catch up. gufo 0.10.0 brought the
prefill up a little (1149 / 1444 / 1404), the answers byte for byte the same;
0.11.0 the decode (38.1 prose, 55.3 code, one run each against 33.7 / 50.8 on
0.10.0 the same evening), 0.12.0 the prefill again (1108 / 1447 / 1386 against
1031 / 1394 / 1301), the decode within its spread; 0.13.0 the code decode
5 % down (53.3–53.8 against 56.1–56.6, two runs each), the rest the same;
0.14.0 all of it the same as 0.13.0 (two runs each, the answers byte for byte);
0.15.0 the long prefill 5 % up (1443–1491 / 1427–1484 against 1411–1424 /
1359–1380), the rest the same; 0.15.1 all of it the same (two runs each, the
answers byte for byte), and halogen 0.18.5 beside it the decode up (prose
54.3 against 51.2–52.1, code 83.7–86.0 against 75.8–76.2 t/s), the prefill
3–5 % up, its answers byte for byte too. gufo 0.16.0 (`/health` answers 503
while loading, where it was unreachable) the same again, qwen-gufo's prose
decode at most 6 % up (16.3–17.2 against 15.8–16.2); halogen 0.18.6 beside it
greedy the same and sampled code 6–10 % faster (T 0.7: 80.0–85.5 against
74.3–76.0 t/s), sampled prose 1–5 % slower. Without its draft gate
(`HALOGEN_SAMPLED_GATE=0`) sampled prose fell to 32–36 t/s, so the defaults
stay. halogen 0.18.7 (the draft chain ends at the end of the turn) made short
replies faster: ten one-word answers, greedy, 176–182 ms each against 208–213
on 0.18.6; the bench, sampled decode and the answers the same. gufo 0.17.0
the same as 0.16.0 for both models (two runs each), the answers and two image
descriptions each byte for byte; the first image still takes ~3 s longer than
the second (flash-gufo 8.8–9.4 against 6.1–6.8 s, qwen-gufo 21.0–21.5 against
16.4 s). halogen 0.18.8 (a long conversation keeps its prompt cache when many
short ones come between, subagents reuse their parent's context) the same:
prefill, code and sampled decode, short replies (173–176 ms) and the answers
byte for byte; greedy prose 3 % lower (53.0–53.2 against 54.8–55.1 t/s). halogen 0.18.9 the same as
0.18.8 (two runs each, the answers byte for byte). Its opt-in 8-bit KV cache
(`HALOGEN_KV8=1`, `/health` says `kv_cache: int8`) took 16.6 GiB GTT instead
of 19.7 at flash's 262144-position pool, with prefill, greedy and sampled
decode and short replies the same; its answers at temperature 0 are worded
differently (the same in both runs) and just as right. Since 1.106.2
flash runs it with the pool doubled to 524288 positions (GTT 20.6 GiB): two
256K sessions, or one with its subagents, fit without pushing each other out
of the prompt cache; the coding task through Claude Code 292 / 332 s with its
tests passing, a fact in the middle of 163K tokens found. `--ctx 524288`
(YaRN x2) on the same pool found the fact at 10, 50 and 90 % of 343K tokens
(~230 s prefill each) and passed the coding task too, slower (485 / 357 s,
more tokens); it stays opt-in.

On that pool, two runs each, the answers byte for byte unless said: halogen
0.18.10 prefill 2–12 % up (1429–1436 / 1818–1832 / 1736–1742 against
1272–1371 / 1718–1793 / 1666–1695 t/s), decode the same; 0.18.11 (three or four
requests at once decode faster, which two slots do not use) and 0.18.12 the
same again, 0.18.12's long prefill 1–3 % up (1746–1789 against 1728 t/s);
0.18.13 the same speed, and a short request sent while a 26 k-token prompt is
read in answers after 5.5 s instead of 23 s (the long one 0.4 s later). gufo
0.17.1 and 0.18.0 the same as before for both models, qwen-gufo's prefill under
0.18.0 1–2 % down (360–381 against 365–387 t/s). gufo 0.19.0 (a fix to
Flash-Next's 8-bit block sums) changed flash-gufo's answers, all five as right
as before, and its image description lost a stray Chinese word ("同样" for
"ebenfalls"); its code decode 58–59 against 54–57 t/s, images 6 % faster (8.0 /
5.6 against 8.5–8.7 / 6.0 s); qwen-gufo the same, byte for byte. gufo 0.20.0
the same answers and image descriptions for both, byte for byte; flash-gufo's
short prefill 11 % up (1320–1328 against 1176–1199 t/s), its prose decode
37 against 35.5 t/s, the rest unchanged. halogen 0.18.14 and gufo 0.21.0 the same
answers and image descriptions again, byte for byte, at the same speed (flash's
code decode 89–90 against 87–88 t/s). gufo 0.23.0 the same answers and image
descriptions for both, byte for byte, at the same speed (flash-gufo's code
decode 63–66 against 58–63 t/s). halogen 0.18.15 the same answers and speed;
it keeps where each reply ends, so a follow-up after a ~1,000-token reply
answers after 0.11 instead of 0.79 s, for ~20 ms more on every request — but
that keep can stall a request for minutes and hand a conversation another's
text (halogen #207, #208), so it is off (`HALOGEN_FORK=0`), as in 0.18.14.
halogen 0.18.16 (that keep off by default) and gufo 0.24.0 the same answers
and image descriptions, byte for byte, at the same speed.
gufo 0.25.0 again the same, byte for byte, at the same speed.
halogen 0.18.17 (tool-call arguments holding tool-call markup arrive whole,
Claude Code's MCP tool search on /v1/messages) the same answers, follow-ups
and short replies, byte for byte, at the same speed.
halogen 0.18.22 (fixes; decoding faster only with several requests at once)
the same answers, follow-ups and short replies, byte for byte, at the same
speed. gufo 0.28.1 (Flash-Next's prefill and MTP drafts reworked): qwen-gufo
the same answers and image descriptions, byte for byte, its prefill 1–6 %
lower (365–384 against 386–396 t/s); flash-gufo's answers worded differently,
all five as right, its decode 4–11 % up (prose 39.0–39.2 against 35.1–37.7,
code 69 against 64–68 t/s), image descriptions and prefill the same.
halogen 0.20.0 (ROCm 10.1, which may move the last bits at temperature 0):
answers worded differently in three of five, as right, the same in both runs;
prefill 2–8 % up (2010–2040 against 1862–1933 t/s at 6.6K), code decode 5 %
(94–96 against 90–91 t/s), prose and short replies the same. gufo 0.32.0: both
models the same answers and image descriptions, byte for byte; flash-gufo's
prefill 4–18 % up (1764–1767 against 1489–1653 t/s at 6.6K), the rest the same.
halogen 0.20.4 (follow-up turns sooner): the first token of a follow-up after
207 instead of 478 ms on average; four of five answers byte for byte as on
0.20.0, the fifth quotes the cities' own registers (München 1.62 against 1.51
million), prefill and decode the same. gufo 0.34.0: all three gufo models the
same answers and image descriptions, byte for byte, at the same speed. unsloth's
re-upload of the UD-Q4_K_XL (2026-11-04) holds the same 1224 tensors in the same
types, only split differently over its four files: the same answers byte for
byte and the same speed (six runs each). Fedora 45 (kernel 7.3, 2026-11-14):
every answer byte for byte as on Fedora 44; flash 3 % slower in decode (91.8
against 94.8 t/s code), the llama.cpp models within 1 %.
halogen 0.20.6 (with 0.20.5; a new draft head, `qwen38-flash-next-drafter-r2.hgn`
beside the checkpoint): decoding 3–4 % faster (prose 60.4–62.5 against 57.8–60.6,
code 98.5–99.3 against 94.2–95.5 t/s), short replies 165 against 174–180 ms,
follow-ups 196 against 206–210 ms, prefill the same; without the new head the
decode is 0.20.4's. Three of five answers worded differently (0.20.5's numerics,
the same with either head), as right. With `--mmproj` an image is described in
3.5 instead of 4.7 s the first time and 2.3 instead of 2.7 s after, the
description as right.
halogen 0.20.7 (concurrency mode by default; a faster draft head,
`qwen38-flash-next-drafter-r2-ht4.hgn`): code decoding 5 % faster (100.5–102.5
against 94.6–97.4 t/s), prose 1–2 % (61.6–63.7 against 60.6–62.8), prefill,
short replies, follow-ups and images the same or a little sooner; all five
answers worded differently, as right. gufo 0.35.0: all three gufo models the
same answers, byte for byte; image descriptions worded a little differently
(the vision encoder's attention is fused now), as right; code decoding 2–4 %
faster on flash-gufo and flash-gufo-unc, the rest the same.
The draft head's re-upload of 2026-11-24 (`qwen38-flash-next-drafter-r2-ht4.hgn`,
only the model identity in its header renamed): halogen 0.20.7 loads it, every
answer and image description byte for byte as before, at the same speed.
gufo 0.36.0 (JPEG decoded in Rust): all three gufo models the same answers
and PNG descriptions, byte for byte. A JPEG now reads to slightly other pixels
than libjpeg's (the same JPEG turned into a PNG by ImageMagick is described
as 0.35.0 described the JPEG), so JPEG descriptions are worded differently —
as right, but flash-gufo's slips one Chinese word ("同样") into the German.
flash-gufo reads a JPEG 1 s sooner, as fast as a PNG now; its prose decoding
is 6 % slower (38.5–39.0 against 40.9–41.9 t/s), the rest the same.
halogen 0.21.0 (Qwen3.8-27B in the same image, see `qwen-halogen`): flash's
answers, follow-ups and image description byte for byte as on 0.20.7, at the
same speed (prose 63.0–64.6 against 63.0–65.4, code 100.8–105.2 against
102.1–105.0 t/s). gufo 0.37.0 (HTTP served by hyper, PNG encoded in Rust): all
three gufo models the same answers and image descriptions, byte for byte,
streamed `/v1/messages` through the proxy the same, at the same speed; measured
again beside it (three runs, two benches each), 0.36.0's flash-gufo decoded
prose at 39.6–43.5 t/s, so the 6 % above was the machine's, not gufo's.
gufo 0.40.0 (the whole command line parsed in Rust, libcurl replaced by a Rust
HTTP client, DSpark removed): llmctl's command lines run unchanged; all three
gufo models the same answers, image descriptions and streamed `/v1/messages`,
byte for byte (measured 2026-12-05, three runs of flash-gufo, two of the
others, alternating with 0.37.0). Code decoding is 5–10 % faster on the two
Flash-Next models (flash-gufo 76.7–85.1 against 72.0–76.1 t/s, flash-gufo-unc
81.6–81.8 against 74.6–75.5), prose 2–5 % (40.3–43.5 against 38.4–41.7);
prefill, start-up, memory and qwen-gufo the same.
halogen 0.22.4 (with 0.22.0–0.22.3: Qwen4-35B-A3B in the same image, see
`qwen4-halogen`; Flash-Next's prefill kernels reworked): `flash` and
`qwen-halogen` give every answer, short reply, follow-up, streamed
`/v1/messages` and image description byte for byte as on 0.21.0 (measured
2026-12-09, two runs each, alternating). flash reads long prompts a little
faster and steadier (1903–1942 against 1610–1928 t/s at 26K, 1926–2035 against
1816–1951 at 6.6K), qwen-halogen writes code a little faster (52.5–53.0
against 51.2–51.6 t/s); decode, sampled decode, short replies, follow-ups,
images, start-up and memory the same.
gufo 0.41.0 (Qwen4-35B-A3B and DeepSeek V4.1 Flash added, Flash-Next on the
engine it now shares with Qwen4, its n-gram table read through the page cache
instead of with O_DIRECT): all three gufo models the same answers, image
descriptions and streamed `/v1/messages`, byte for byte (measured 2026-12-09,
three runs of flash-gufo, two of the others, alternating with 0.40.0).
flash-gufo and flash-gufo-unc read short prompts 3–7 % faster (1366–1465
against 1300–1374 t/s at 850 tokens), the rest the same. qwen-gufo decodes
5 % slower in both runs (prose 16.1–16.3 against 17.0–17.4, code 36.1–38.0
against 39.0–39.2 t/s), its prefill the same; it holds 0.9 GiB less in RAM.
halogen 0.23.1 (with 0.23.0: Loom programs, faster Qwen4 prefill and decode, a
thinking budget that ends one token sooner, `/metrics` and `/slots` that move
while a request runs): measured 2026-12-11, two runs each, alternating with
0.22.4. Short replies, follow-ups and streamed `/v1/messages` byte for byte as
before on all three models. Where a thinking budget fires — the test answers
and image descriptions ask for little thinking — the reasoning now stops one
token sooner ("Hamm 179" for "Hamm 179k") and the answer is worded a little
differently, as right, the same in both runs: one of five answers on `flash`
and on `qwen4-halogen`, the image descriptions on all three. `flash` and
`qwen-halogen` at the same speed. `qwen4-halogen` reads prompts 2–4 % faster
(3224–3299 against 3109–3246 t/s at 26K) and writes code 3–5 % faster
(145–151 against 138–144 t/s), prose the same; it holds 1.2 GiB more GTT
(16.9 against 15.7 GiB).
halogen 0.23.7 (0.23.2–0.23.7: mostly Qwen4 — faster prefill, a new draw for
sampling, a block drafter): measured 2026-12-18, two runs each, alternating with
0.23.1. `flash` and `qwen-halogen` give every test answer, greedy short reply,
follow-up, streamed `/v1/messages` and image description byte for byte as
before, at the same speed. `qwen4-halogen` gives the same answers and
follow-ups, one of two image descriptions worded differently; it reads prompts
about 11 % faster (3576–3650 against 3208–3278 t/s at 26K) and describes a
picture in 1.8 instead of 2.0 s. The block drafter made it write more slowly
(see [there](#qwen4-35b-a3b-on-halogen-qwen4-halogen)), so it is switched off.
halogen 0.23.8 (faster prefill for Qwen4 on long prompts; nothing else):
measured 2026-12-19, `qwen4-halogen` twice, alternating with 0.23.7. It reads a
105K-token prompt 12–13 % faster (3449–3481 against 3077–3078 t/s), at 26K within
the spread (3665–3877 against 3610–3714), and writes as fast. The test answers are
the same, follow-ups and image descriptions worded a little differently. `flash` and
`qwen-halogen`, one run each, give the same answers and image descriptions as on
0.23.7 the day before, at the same speed within a few percent.
halogen 0.23.9 (a crash fixed and a more careful block drafter, both Qwen4):
measured 2026-12-19, `qwen4-halogen` twice, alternating with 0.23.8: the same
test answers, follow-ups and image descriptions, at the same speed. From 0.23.6
to 0.23.8 the server could exit on very short replies with thinking on: asked for
1–16 tokens that way, 0.23.8 went down in both runs, 0.23.9 answered all 112
requests. `flash` and `qwen-halogen` as before (one run each).
halogen 0.23.11 (0.23.10–0.23.11: faster long prompts for Qwen4, Loom packages):
measured 2026-12-21, `qwen4-halogen` twice, alternating with 0.23.9. It reads 1K
and 8K prompts 5–6 % faster (2816 against 2686, 3998 against 3779 t/s), 26K as
fast, and writes as fast; the same answers, and no reply of the 56 very short ones
with thinking failed. `flash` and `qwen-halogen` (one run each) the same answers
at the same speed as on 0.23.9.
halogen 0.24.2 (0.23.12–0.24.2: faster Qwen4, follow-ups, Loom packages): measured
2026-12-24, `qwen4-halogen` twice, alternating with 0.23.11. The second pair, both
warm: prompts 3–8 % faster (3105 against 3010 t/s at 1K, 4244 against 3987 at 8K,
4080 against 3790 at 26K); decode varies by prompt and is 1 % faster in the mean of
22. Its test answers are worded differently, with slips on both versions. The first
token of a follow-up comes after 64 instead of 139 ms (mean); on `flash` after 114
instead of 196, on `qwen-halogen` after 137 instead of 376 (one run each, the same
answers, decode as fast).
halogen 0.25.0 (Loom packages for audio, speech recognition, pictures and 3D; one
wording for a prompt over the context; an image half the size): measured 2026-12-28,
`qwen4-halogen` twice, alternating with 0.24.2: the same answers, byte for byte, at
the same speed. `flash` and `qwen-halogen` (one run each) give the same answers as on
0.24.2 four days before, about as fast.
halogen 0.27.1 (0.26–0.27: it reconnects when the server loses the engine, Loom
LoRAs): measured 2027-01-01, `qwen4-halogen` twice, alternating with 0.25.0: the same
answers, byte for byte, at the same speed.
gufo 0.43.0 (0.42–0.43: LoRA, further models, fixes): all three gufo models the
same answers, image descriptions and streamed `/v1/messages`, byte for byte
(measured 2026-12-18, three runs of flash-gufo, two of the others, alternating
with 0.41.0). flash-gufo reads prompts 1–2 % faster (1641–1649 against
1611–1622 t/s at 26K), the rest the same within the spread.
gufo 0.44.0 (benchmark tooling, TP over RDMA, a native NemoChonk extension, fixes):
all three gufo models the same answers and image descriptions as on 0.43.0, at the
same speed within the spread, starting 2–4 s sooner (measured 2026-12-21, three runs
of flash-gufo, two of the others, alternating).
gufo 0.45.0 (faster Flash-Next, fixes): measured 2026-12-24, `flash-gufo` twice,
alternating with 0.44.0. It writes prose at 47–48 against 43–44 t/s, code at 85–88
against 77–81, and reads 26K at 1711–1715 against 1640–1656. `flash-gufo-unc` gains
as much (one run), `qwen-gufo` runs as before (one run each). All test answers are
the same, byte for byte.
gufo 0.46.0 (faster Flash-Next and picture reading, a stricter command line): measured
2027-01-01, two runs each, alternating with 0.45.0. `flash-gufo` writes prose at 50
against 45 t/s and code at 91–93 against 87–88, `qwen-gufo` 2–3 % faster. The text
answers are the same, byte for byte; pictures are described in other words (once with a
Chinese word in the German, in none of 40 further descriptions).

`flash-gufo-unc` is the uncensored Flash-Next on gufo: vmlinux's Q4 Mix of
orcarouter's Qwen3.8-Flash-Next-Uncensored (one file, 110 GB), with the MTP
predictor from jcbtc's CIRU Orca release. Its speed and memory are those of
`flash-gufo` (decode 32.7 / 53.1 t/s, 87.3 GiB GTT after loading at 2 × 128K,
94.0 at 2 × 256K); of eight borderline requests it refused none, where
`flash-gufo` and `flash` decline to explain opening one's own padlock.

Before a gufo start llmctl weighs what it will take — the GGUF's tensors, read
from its header, without Flash-Next's n-gram table, the draft, and the KV per
session — so a model it has not measured yet starts without `--ignore-memory`.

What llmctl does for it:

- **The container**: `podman run` as for halogen (`llmctl-gufo-<slot>`, the model
  directory read-only on `/models`, the draft's on `/draft`), with
  `--security-opt label=disable` — under SELinux it could otherwise neither
  read the mounted models nor map `/dev/kfd`. That concerns this container
  only; no `setsebool` for the whole host.
- **Settings are flags** of `gufo serve llm`: models.conf's extra_args hold
  them (`--temperature 0.6 …`), `--ctx` becomes `--context` (per session),
  `--parallel` `--sessions` (2 by default), `--reasoning off|on|<level>`
  `--think` / `--reasoning-effort`, `--temp`, `--top-p` and `--max-predict`
  replace the entry's values, `--spec off` drops the draft, `--verbose`
  logs at debug. `--served-model-name` is the entry's name: gufo refuses a
  request for any other model, and `llmctl env` hands Claude Code exactly
  that one.
- **Its proxy always runs and passes `/v1/messages` to gufo**, whose own
  Messages API splits the thinking off into a thinking block and handles
  tools, streamed or not, since 0.10.0 (0.4.0 still returned the thinking
  inside the text, `</think>` and all). It reports the prompt cache as it
  really was hit. Since 0.12.0 it also takes images (in tool results too, as
  Claude Code sends screenshots) and answers `count_tokens` itself, with its
  own tokenizer; up to llmctl 1.90 the proxy translated those two to chat
  completions and estimated the count. `LLMCTL_GUFO_TRANSLATE=images` does
  that again (for an older image), `LLMCTL_GUFO_TRANSLATE=1` translates every
  request, as up to llmctl 1.75. Claude Code also works against gufo's port
  directly, but loses the time stamp normalization (prompt-cache hits) and
  image URLs.
- **Vision with `--mmproj`**: gufo looks for `mmproj-BF16.gguf` beside the
  model and does not find HauhauCS's name on its own, so llmctl passes it;
  it is uploaded at the first image.
- **Memory**: the weights sit in the container's RAM (31 GiB), the KV of every
  session in GTT, reserved at start — 41 / 45 / 54 / 68 GiB in all at
  32K / 64K / 128K / 256K per session, two sessions. The memory check counts
  both, as it counts halogen's pinned weights: `flash` (84 GiB) is refused
  beside it, ComfyUI fits. gufo also keeps conversation snapshots in RAM for
  its prompt cache, sized by itself from what is free at start (~80 GB at
  most); 45 GiB at start grew to 50 GiB after a bench and an image.
- `status`, `stop`, `logs`, `bench`, `preset`, `preset-save`, `prune`,
  `download` and `outdated` know it; `cache-stats` and `clear-kv` have nothing
  to ask it. `--tunnel` reaches it from outside, as for the other backends.
- **Updates**: `outdated` asks the registry for newer tags of the image and
  shows the version headings of gufo's changelog in between, as for halogen.
  gufo releases nearly every day; move the tag in models.conf after a bench,
  and `download` pulls it and offers to remove the old one.

## The loom backend

[Loom](https://github.com/ROCm/hrx-system) is AMD's compiler and server for
models described in its own language: `loom-serve` (PyPI `hrx-loom`) compiles a
*model package* for the GPU at its start and reads ordinary GGUFs, but only the
very files the package names. Both are previews. Here it runs one model, Mistral 5
Nano, which stable llama.cpp cannot load yet:

```bash
llmctl download mistral-nano      # Loom, the package and the GGUFs it names (57 GB)
llmctl start mistral-nano 1       # vision is always there, loaded at the first image
eval "$(llmctl env mistral-nano 1)"
```

Measured 2026-12-21 (Loom 0.3.0, package `10f5c6f8`, two runs; llama.cpp
b13467, a pre-release, Vulkan, the same GGUF without its MTP head, which slowed
it, 2026-12-19):

| | prefill 26K | prose | code | two at once | short reply | GTT |
|---|---|---|---|---|---|---|
| **Loom** | 2531–2571 t/s | 56–62 | 74–81 | 95–100 | 0.42 s | 63 GiB |
| llama.cpp | 580 t/s | 32.5 | 33 | – | – | 57 GiB |

Do not stay on the packages `7b3a3e7e` and `0f0e1e17` (the latter in llmctl 1.111.1
and 1.111.2): their publisher withdrew them, as several requests at once could get
wrong tokens. `d7abdb56` fixes that; alternating with `0f0e1e17` it gives the same
answers and writes code about 6 % more slowly. With two and four requests at once
it copied 25 lines of random data exactly, 64 times out of 64; so did `0f0e1e17`
(32 of 32). Longer greedy texts may part from those of a request alone, in wording
only: with `d7abdb56` at the same places in both runs, with `0f0e1e17` at further
ones that changed from round to round. `10f5c6f8` (2026-12-21, alternating with
`d7abdb56`) gives the same answers but for two thinking passages, writes prose
behind a long prompt and with sampling 4–7 % faster, code and prefill as fast; the
copies with two and four at once were all exact, longer texts part at the same
places in both runs. `511734af` has the same programs and weights and only adds a
preset `chat`, a copy of `chat-1m` for gufo.

On the [C/C++ coding test](#cc-coding-test-llmctl-eval) at `--reasoning high`
`daaf26f5` scored 91.4 at 245 s a task (one run), a package before it 93.7 at
242 s (three runs); `flash` 95.9 at 419 s, `qwen4-halogen` 87.1 at 110 s. It lost most on
one task, where it thought until the 32768-token cap.

Why only this model: the packages for Qwen4-35B and Qwen3.6-35B were measured too
(2026-12-19). Loom reads prompts about 2.2 times as fast as llama.cpp there, but
writes prose only 5–13 % faster, takes 9–10 s instead of 2–4 s for a picture and
75 instead of 41 GiB for Qwen4, and finished the coding test no sooner than
`qwen4-moe` (229 against 237 s a task, 75.7 against 80.0 points) — where
`qwen4-halogen` needs 110 s.

- **Versions**: models.conf pins both Loom (`hrx-loom==0.3.0`) and the package
  (`revision=` in extra_args). `outdated` compares them with PyPI and with the
  package's repo, lists the commits in between and says whether the new package
  wants the same model files. After changing models.conf, `download` installs the
  version beside the old one and swaps the package, taking over GGUFs that still
  fit. `prune` offers Loom versions no entry runs.
- **Settings** go into a document per slot (`~/.local/state/llmctl/loom/`), whose
  file name spells them out — `mistral-nano-1,package=511734af,ctx=262144.json` —
  so `preset`, `status` and `preset-save` read them from the command line.
- **Its proxy always runs.** Loom has no Messages API, refuses image URLs and takes
  no samplers, effort or token cap at its start; the proxy translates, fetches, and
  fills `--reasoning`, `--temp`, `--top-p` and `--max-predict` into requests that
  name none. Requests straight to the server port get the package's defaults.
- **Reasoning**: Mistral 5 Nano always thinks; `--reasoning low|high|max` (high is
  its default). `off` and `medium` are refused; what a client sends as medium
  counts as high, xhigh as max.
- **Memory**: Loom loads the weights at the first request (`start` sends one) and
  takes memory as conversations fill, so the memory check goes by the package's
  files plus 11 GiB (67 GiB here) instead of a measurement.
- `--ctx 1048576` gives the native window; at most 4 pictures a conversation.
- **Known risk**: one GPU page fault has been reported on this chip with the
  Mistral package ([#4117](https://github.com/ROCm/hrx-system/issues/4117), open);
  it has not happened here.

## The comfyui backend

[ComfyUI](https://github.com/Comfy-Org/ComfyUI) generates and edits images. It is
no LLM, but it draws on the same GPU memory: FLUX.2 klein 9B or Qwen-Image 2.1
need ~30 GB of weights, FLUX.2 dev took ~105 GB while it ran. So it takes a slot
like any server, and `start`, `stop`, `status`, `preset` and `preset-save` all
handle it. A models.conf entry with `_model_backend="comfyui"` describes it
(`examples/models.conf` has `comfy`):

| Field | For comfyui |
| --- | --- |
| `binary` | the ComfyUI checkout, with its `.venv` beside `main.py` (`~/.local/share/llmctl/comfyui/app`) |
| `model` | the directory of the image models (`~/.local/share/llmctl/models/comfyui`) |
| `extra_args` | additional ComfyUI flags (`--disable-pinned-memory --use-pytorch-cross-attention --disable-async-offload`) |
| `rocm_env` | extra environment as KEY=VAL pairs (empty: since torch 2.14 the flash attention runs on gfx1151 without `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL`) |

llmctl starts ComfyUI with `ROCPROFILER_REGISTER_ENABLED=0` (#54): otherwise
torch's profiler registration takes the interrupt signals ROCm's event thread
needs on gfx1151, and after the first GPU operation that thread keeps one CPU
core at 100% for as long as ComfyUI runs, idle or not
([ROCm/TheRock#7051](https://github.com/ROCm/TheRock/issues/7051)). A
`rocm_env` setting of it overrides llmctl's.

The checkout's parent directory holds what ComfyUI writes: `user/` (settings,
saved workflows), `input/`, `output/`, `temp/` and `custom_nodes/`
(`--base-directory`).

```bash
llmctl download comfy                 # set it up, fetch every model its workflows name
llmctl download comfy klein           # …only what the workflows with "klein" in the name need
llmctl start comfy 9                  # web UI on http://127.0.0.1:8009
llmctl update comfy                   # to the newest release, Python dependencies, new and updated workflows
llmctl update comfy --torch           # …and torch itself
llmctl update comfy --master          # master instead of the releases (download comfy --master too)
```

- **Releases.** ComfyUI tags a release about once a week (vX.Y.0 on master,
  patch releases vX.Y.1, .2 … with backported fixes on a `release/vX.Y`
  branch). The checkout follows the newest tag: `download` checks it out,
  `update` moves onto a newer one, and `outdated` counts ComfyUI as current
  when it is on the newest tag or past it — not every commit on master.
  `update --master` follows master instead, for a fix or template that is
  only there (`download comfy --master` sets a new one up on master); a
  checkout on master is reported with its version (`v0.38.0+28, master`) and
  how far origin/master is ahead. The custom node packs stay on the commits
  `comfyui/custom_nodes.txt` pins, unless a pack releases after its pin —
  `update` takes that and `outdated` reports it; new commits are only shown.
  A release is a tag, or a version on the [Comfy Registry](https://registry.comfy.org),
  where most packs publish (ComfyUI-Manager installs from it) and tags are
  rare — Impact-Pack's newest tag, 8.28, lies 8 commits behind its pin,
  rgthree's 407. The registry names no commit: a version maps to the first
  commit whose `pyproject.toml` carries it. `outdated` shows each pack's
  registry version and its status there (*flagged* is the registry's own
  automatic scan, which marks many; it does not stop an update). With `--master` the packs follow
  their main branch too, tags or not: `outdated --master` reports a pack
  whose branch is past its pin, `update --master` moves it there. A plain
  `update` never moves a pack back: past its pin, it stays.
- **Setup.** `download` does whatever is still missing: a git checkout of
  ComfyUI, a venv with torch built for ROCm 7.14 (torchaudio, which 7.14 lacks,
  from ROCm 7.2; `COMFYUI_PYTHON` picks the interpreter, default `python3.13`), `requirements.txt` held to that torch, the
  CUDA packages a dependency drags in removed, the patches from
  `comfyui/patches/` applied, the bundled workflows copied, and the models.
  `--from DIR` moves an existing checkout into place instead of building a new
  one: its models, `user/`, `input/` and `output/` go to where llmctl keeps
  them, the checkout becomes `app/`, and the venv's scripts are rewritten to the
  new path. On one filesystem all of it is a rename.
- **Workflows.** `comfyui/workflows/` holds the workflows, and `download`/`update`
  copy the ones ComfyUI does not have yet into
  `~/.local/share/llmctl/comfyui/user/default/workflows/`, and replace a copy
  that is still an earlier bundled version (`comfyui/workflow_versions.txt`
  lists their SHA-256) with the current one. A workflow you changed in the UI
  matches none of them and stays as it is; they only report that it differs. To keep
  the workflows under version control instead, link the directory to a checkout
  — what the UI saves then lands there:
  `ln -sfn ~/AI/comfyui/workflows ~/.local/share/llmctl/comfyui/user/default/workflows`
- **Models come from the workflows.** Each loader node in a saved workflow names
  its file with source and folder (`properties.models`: name, url, directory).
  `download` collects these from every workflow, fetches each file once — the
  FLUX.2 dev text encoder serves all four dev workflows — and never fetches a
  file that is there. Where workflows name one file with different URLs, the
  URLs are tried in order and `list` reports the disagreement. Gated repos
  (black-forest-labs) need their licence accepted and `hf auth login`. `list`
  shows per workflow how many of its models are present, and the files no
  workflow names any more; nothing is ever deleted.
- **Models that exist only in another layout** are built instead of fetched.
  `comfyui/sources.json` holds a recipe for each: the repo pinned to a commit,
  its safetensors shards, and how to rename the tensors. `download` fetches the
  shards and writes one file with the new names, copying the tensor data byte
  for byte; tensor count and size are checked first. The Heretic text encoder
  for Qwen-Image 2.1 is such a case: its repo is a `transformers` checkpoint,
  and dropping the `language_model` level gives a file whose header is
  byte-identical to Comfy-Org's `qwen3vl_8b_bf16.safetensors`.
- **Civitai.** Workflows can name models on civitai.com, which hands most files
  out only to a logged-in account. `download` takes the API key from
  `~/.config/llmctl/civitai-token` (or `CIVITAI_TOKEN`). When there is none, or
  Civitai refuses it, `download` asks for one on the terminal, saying where to
  create it (civitai.com → Account settings → API Keys), and stores it there
  with mode 600. The key goes into the download URL's query and is masked in
  every message.
- **Steering Qwen-Image 2.1: ControlNet and inpainting.** alibaba-pai's
  [Fun ControlNet Union](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union)
  (7.6 GB, `model_patches/`) is one model for eight kinds of control image —
  canny, depth, pose, scribble, lineart, HED, MLSD, grayscale — and for
  inpainting. ComfyUI loads it as a model patch ("Load Model Patch" + "Apply Fun
  ControlNet"). One workflow, `Qwen-Image 2.1 Control`, whose *Steuerung*
  picks the kind and whose *Nur in der Maske* repaints only the masked part;
  as the image API's models (and the workflows they were):
  - `Qwen-Image 2.1 Control`: a control image of any of those kinds, the
    prompt paints the rest. Strength 0.5 by default: at 1.0 a scribble came
    back as flat vector art whatever the prompt asked, at 0.5 as the asked-for
    photograph on the scribble's layout. Raise it for a pose or depth map that
    has to be followed closely.
  - `Qwen-Image 2.1 Canny Control`: a photo's edges (ComfyUI's own Canny) as
    the control — a new picture on the old one's layout, e.g. as a watercolour.
  - `Qwen-Image 2.1 Pose Control`: the body pose of a person in a photo
    (DWPose) — someone else, somewhere else, standing the same way. Tried: a
    man waving in a park became a dancer on a stage, arm raised and hand on
    the hip exactly as his.
  - `Qwen-Image 2.1 Depth Control`: the spatial layout of a photo (Depth
    Anything V2 Large) — the same room or landscape in other materials and
    style, freer than Canny, which holds every edge. Tried: a modern living
    room became an alpine cabin, sofa, table, lamp, window and shelves where
    they were.
  - `Qwen-Image 2.1 Canny/Pose/Depth Inpaint`: repaint only inside the mask,
    while the whole photo's edges, pose or depth steer what is painted there
    (the control branch takes the control image and the mask at once). Tried
    against plain Inpaint, Turbo, two seeds each:
    - **Canny keeps the cut**: a black coat masked and asked to be red
      leather stayed the same coat — buttons, collar, folds — in red leather;
      plain Inpaint made a different jacket, a zipped biker one.
    - **Depth keeps the shape**: a tablecloth masked and asked to be a wooden
      table kept the cloth's drape, now dark; plain Inpaint made a wooden
      table (and once left a white rest). Use it to change a material, not a
      thing.
    - **Pose adds little** where the person stays: a cyclist in a new rain
      jacket sat the same way with plain Inpaint, which follows what is
      around the mask. It is for putting someone else into the pose.

    Turbo 25 s each; through the image API as
    `qwen-image-21-{canny,pose,depth}-inpaint[-turbo]` with `mask` or `boxes`.
  - `Qwen-Image 2.1 Colorize`: a black-and-white photo in colour. Its
    luminance (Image Luminance, from comfyui_controlnet_aux) is the control,
    so every line and texture stays; the prompt says what colours to give —
    the default asks for natural colour film, name the dress, car or sky
    for more. Strength 1.0, the default, is the faithful one: faces, ages
    and grey hair kept, colours a little reserved; at 0.8 livelier and
    mostly true, at 0.6 it invents (a bouquet in a 1950s family's hands,
    pink on a grey cat). Tried on four pictures turned grey, whose real
    colours were known, and an old family photograph: skin, sky, trees,
    jeans and the dog's coat came out close to the originals. Turbo 25 s,
    14 steps 79 s, alike enough that Turbo is the one to use.
    It colours what is there and mends nothing: a face already smeared in
    the photo comes back smeared, in colour. The Detailer does not save one
    either — on a face 80 px tall it repaints the smear (at 0.75 a hint of
    eyes, while the sharp faces around turn into other people). Inpaint
    does: a box over the face and a description ("a smiling middle-aged
    woman with light wavy hair") gave a clear face in 25 s — a new one,
    plausible, a little sharper than the grainy photo around it.
  - `Qwen-Image 2.1 Outpaint`: extend a picture beyond its edges. The canvas
    is padded (256 px left and right by default, set per side on the "New
    border" node) and the new border inpainted; the prompt describes the whole
    wider scene. The picture is scaled to ~0.8 MP first, so the result is
    ~1.3 MP (1424×912 from a square). Tried: a bench cut off at the left edge
    was completed, with more trees, lamps and benches around; a man in a park
    got more park on both sides; no visible seam. 112–124 s, Turbo 36 s.
  - `Qwen-Image 2.1 Inpaint`: paint the mask over what to redraw (the image
    node's mask editor); the prompt describes the whole picture, and only the
    masked part changes — for **replacing or adding** something (a cap
    swapped, a figure put in). It is not for removing: it fills the mask with
    an object of the mask's shape. A backpack masked on a bench came back as a
    wooden box and, with a tight mask and a prompt describing the bench's
    slats, as a grey seat shell. The Fun patch blanks the masked pixels itself
    (grey), so the shape comes from the mask, not from what was there. To
    **remove** something, use an Edit workflow ("Entferne den roten Rucksack,
    sonst nichts ändern"): Qwen-Image 2.1 Edit (97 s, 47 s as Turbo) and FLUX.2
    klein Edit (55 s) both took the backpack away and ran the bench's slats
    through; outside it they shift the picture slightly (7.7/255 on average,
    not visible), where Inpaint keeps it exact (3.8/255).

  Pose and depth come from the custom node pack
  [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux),
  installed like the others (`comfyui/custom_nodes.txt`, without its CUDA
  onnxruntime and mediapipe); each workflow shows the map it made as a
  preview. DWPose runs its torchscript models, on the GPU. Its detector models
  (1.6 GB) come from Hugging Face on first use into the pack's own `ckpts/`.
  Depth Anything V2 Large is licensed CC-BY-NC — fine at home, not for
  commercial work; `depth_anything_v2_vits.pth` (Apache-2.0, coarser) is one
  dropdown away. There is no official template for 2.1 yet; `comfyui/build_control_workflows.py` writes
  the graphs in API format and has ComfyUI's frontend turn them into UI
  workflows. Measured: ~80–95 s per 1024² image. Each has a **Turbo** variant
  (`… Turbo (bf16, 4 Schritte)`) with the 4-step Acc LoRA below: 25–38 s,
  control and quality held — pose, depth, canny and inpaint came out as good
  as at 14 steps; the scribble's cabin a little busier.
- **Detailer.** `Qwen-Image 2.1 Detailer (bf16, dpmpp_2m 14)` finds faces and
  hands (YOLO detectors from [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer)),
  outlines each with SAM ViT-H, crops it, repaints it at up to 1024 px with
  Qwen-Image 2.1 and pastes it back — so a small hand gets many more pixels
  than in the whole picture. Faces at denoise 0.45, hands at 0.6. It runs on
  the custom node packs [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)
  (GPL-3.0) and its Subpack (AGPL-3.0, with ultralytics), installed like the
  others; SAM 2 (a CUDA extension built from git) is left out, SAM 1 is pure
  Python. The detectors take 6–50 MB, SAM ViT-H 2.5 GB. Through the image API
  as `qwen-image-21-detailer`; the request's prompt is ignored, the detailer
  has its own (nodes titled "(fixed)").

  Tried on seven pictures, the machine to itself, 55 s for one hand or face,
  ~100 s for two, 6 min for a crowd:
  - **Hands at 0.6 get their shape mended**: a hand around a cup, two on
    piano keys, a fretting hand, hands on a bicycle chain came out better
    formed. At 0.45 the detailer only adds detail (wrinkles, nails) to the
    same shape.
  - **Faces drift.** On a clean portrait, brown eyes turned grey-green at
    0.6, 0.45 and 0.35 alike, with or without "eyes" in its prompt; the
    face is otherwise the same person. For a picture whose faces are fine,
    bypass the face pass (Ctrl+B on "Gesichter nachbessern").
  - **It is no rescue**: a crowd of melted faces stays melted — at 0.6 it
    grew new ones. Use a new seed for those.
  - **SAM keeps the surroundings**: without it 1.4–18 % of the picture
    changed, with it 0.5–12 % — piano keys around the hands stayed as
    they were. It costs 5–10 % more time.
  - **No Turbo**: with the 4-step LoRA skin came out coarse and aged, at 0.45
    and at 0.6, where 14 steps keep it natural.
  - Missed: hands knitting, partly hidden behind the needles and the wool.

  **Small faces, and `FLUX.2 klein 9B Detailer (bf16, 4 Schritte)`.** Faces of
  ~40 px came back unchanged: the noise mask's blur (`noise_mask_feather`)
  works on the crop at its own size, before the upscale, and at 20 it blurred a
  small face away — the latent moved by 0.02 where it should by ~0.08. Both
  detailers now blur by 4. Qwen-Image 2.1 still repaints a distorted small face
  as distorted, even at 0.7 without a noise mask. The FLUX.2 klein variant (same
  detectors and SAM, 4 steps, faces at 0.5, hands at 0.6) mends it: on a group
  photo of seven people, two of them with melted faces, both came out as faces
  and everyone stayed who they were, in 294 s for 7 faces and 10 hands (Qwen:
  ~330 s for the faces alone); on a large face it kept the person. Without
  its noise mask it made cleaner faces of other people (glasses, a moustache).
  Through the image API as `flux2-klein-9b-detailer`.
- **Background removal.** `Qwen-Image 2.1 Background Removal`
  is ComfyUI's own template on the bf16 models already here: an edit with
  the instruction "Remove the background, and output a PNG image", and
  Qwen-Image 2.1 answers with a real alpha channel. Tried: a man in a park cut
  out cleanly to the fingertips; in a living room it chose the sofa and the
  coffee table as the subject and dropped the room. 150–165 s per image (25
  steps); the Turbo variant (4 steps with the Acc LoRA) 47 s, as clean and as
  transparent. Through the image API as `qwen-image-21-background-removal`: the
  prompt is the instruction, so send that sentence; the PNG comes back with
  transparency.
- **BiRefNet background removal** (#34). `BiRefNet Background Removal`
  (general; *Feine Kanten* switches to HR matting) runs
  ZhengPeng7's BiRefNet through
  [ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG): no diffusion, the
  photo's own pixels with an alpha channel, in 2–3.5 s instead of 52–65 s
  with Qwen-Image Turbo. 885 MB (general) and 445 MB (HR matting), from
  1038lab/BiRefNet into `models/comfyui/RMBG/BiRefNet/`. Tried on six
  pictures against Qwen-Image 2.1 Background Removal Turbo:
  - Qwen dropped the woman on the street entirely, made the coat of a woman
    with curly hair half transparent, left out the carafe beside a wine glass
    and **redrew** a bicycle's spokes — it repaints, BiRefNet cuts out.
  - *general* keeps solid things solid: both glasses whole, the dog with
    some grass at its paws, flyaway hair with a few specks of background.
  - *HR matting* is the one for fine edges: hair strands with soft alpha,
    the spokes clean and thin (general left them dark with the brick wall
    in them), fur without the grass — and glass truly transparent, so a
    carafe nearly vanishes.

  ComfyUI-RMBG's `RMBG-2.0` model looked the same as *general* but is
  BRIA's, non-commercial; BiRefNet is MIT. The pack also brings face,
  clothes and body segmentation, SAM 2/3 and GroundingDINO masks, not used
  by a workflow here yet. Image API: `birefnet-background-removal`,
  `birefnet-matting-background-removal` — the prompt is ignored, the PNG
  comes back with transparency.
- **Text to mask (SAM 3) and captions (Florence-2)** (#36, #37). Two helper
  workflows the image API runs itself, usable in the UI as well:
  `SAM 3 Select` (Meta's SAM 3.1 through ComfyUI-RMBG's SAM3Segment, 1.7 GB
  from 1038lab's ungated repack, SAM License) outlines what a few words name,
  one mask per match, in ~5 s with loading; `Florence-2 Caption`
  ([kijai's ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2),
  Florence-2 large, MIT, 1.5 GB) describes a picture in detail in 1–3 s.
  Masks from words, tried on six pictures:

  | words | Florence-2 | SAM 3 |
  |---|---|---|
  | the sofa | the big sofa | both sofas, cushions left out |
  | the floor lamp | ✓ | ✓ |
  | the woman | her head only | all of her, exactly |
  | the guitar | ✓ | ✓ |
  | the left hand | the right hand | both hands |
  | hair | patchy, face included | clean |

  So SAM 3 makes the masks and Florence-2 the captions; GroundingDINO +
  SAM 2 (also in ComfyUI-RMBG) failed on its first call here. Neither knows
  left from right — a box drawn by hand does.
- **Z-Image Turbo.** `Z-Image Turbo T2I (bf16, 8 Schritte)` is ComfyUI's own
  template for Tongyi-MAI's Z-Image-Turbo (6B, Apache-2.0): photorealistic,
  8 steps, text-to-image only. 20.7 GB of models (12.3 the DiT, 8.0 the
  Qwen3-4B encoder, 0.3 the VAE). 18 s per 1024² image, 21 s with loading —
  on a par with Qwen-Image 2.1 Turbo, with a look of its own (a lighthouse,
  an old fisherman, a bookshop, a spice market came out clean, faces and
  hands included). **It runs beside flash**: 19–20 s per image there, no
  swap to the SSD, but it leaves flash 11.5 GiB instead of 31 for the page
  cache its n-gram table is read through — prefill held (1036/1385/1396 t/s
  at 850/6.6K/26K tokens), decode fell 20–30 % (prose 31.5 t/s, code 44)
  while ComfyUI kept the model loaded. Image API: `z-image-turbo`.
- **Qwen-Image Layered.** `Qwen-Image Layered (bf16, 20 Schritte)` is ComfyUI's
  template for Qwen's Qwen-Image-Layered (20B, Apache-2.0): it splits a
  picture into RGBA layers — the background with what stood in front of it
  filled in, and each thing on a layer of its own with transparency, to move,
  recolour, replace or reuse without touching the rest. 50 GB of models (40.9
  the DiT, 9 the Qwen2.5-VL-7B encoder it needs, 0.3 the VAE). It works at 640
  px; four layers take ~6.5 min, three ~5.5. The prompt describes the picture.
  Tried, four layers each:
  - a concert poster: the dark background, the stars and small print, the
    title complete — also where the guitar had covered it — and the guitar
    cut out;
  - a living room: the room without lamp, armchair and sofa (wall and floor
    behind them filled in), then each of the three on its own;
  - a woman on a street: the street without her, completed, and her cut out
    cleanly — but layers three and four were a white blob and her coat once
    more. **More layers than the scene holds give junk**: two suit a person in
    front of a scene, four a poster or a room.

  The template makes two; the image API takes `layers` (1–8) and answers with
  one transparent PNG per layer, background first. The model wants the
  picture described: **sent without a prompt, the image API has Florence-2
  describe it** and uses that (a woman on a street, two layers: the street
  without her and her cut out, 262 s with the caption). In the UI the
  workflow `Florence-2 Caption` gives the text to paste. Image API:
  `qwen-image-layered`.
- **Qwen-Image Layered Control.** `Qwen-Image Layered Control (bf16, 20
  Schritte)` is the sibling that pulls **one named thing** out of a picture:
  the prompt names it ("the red electric guitar", "the woman"), the first
  layer comes back as that thing alone on transparency. ComfyUI's template
  (`image_qwen_image_layered_control`) loads the DiT as fp8; here it reads
  the bf16 file (`qwen_image_layered_control_bf16.safetensors`, another 40.9
  GB, DiffSynth-Studio, Apache-2.0) with the same encoder and VAE. At 640 px
  with two layers a run takes ~4 min. Tried: the poster's title text, a
  sofa and a floor lamp in a living room, the woman on the street — each cut
  out cleanly; the guitar on the poster came back only at 1024 px (~13 min).
  The second layer is mostly junk — take the first. One layer alone is not
  the cheaper way: at 1024 px it gave the guitar but an empty layer for the
  woman. The model card names posters and graphics as its strength. Image
  API: `qwen-image-layered-control`, the prompt is the thing to extract,
  `layers` as above.
- **Z-Image Turbo 2K Upscale.** `Z-Image Turbo 2K Upscale (bf16, 5 Schritte)` is
  ComfyUI's own template: RealESRGAN ×4 (67 MB) on the picture scaled to 1 MP,
  halved, then a light Z-Image Turbo pass (denoise 0.33) that adds detail — a
  1024² picture comes back at 2048² in ~106 s. Image API:
  `z-image-turbo-2k-upscale`; it keeps its own prompt ("masterpiece, 8k"), as
  the request's is usually a placeholder. Compared on three pictures shrunk to
  384 px, against the originals: it stays faithful and sharp; SeedVR2 is the
  most faithful and the fastest (30 s, but ×4 from the input: 1536 px here);
  alibaba-pai's Z-Image **Tile ControlNet** (the same Union 2.1 repo, 6.7 GB),
  repainting at 2048² from the enlarged picture, invented the most — another
  face with new wrinkles, a wall in a different wood — in 160 s, so it is not
  a workflow here.
- **Z-Image Turbo NSFW.** `Z-Image Turbo T2I` with *Unzensiert* runs Turbo on tewea's NSFW finetune of its DiT
  (`z_image_turbo_bf16_nsfw_v2`, 12.6 GB, Apache-2.0, pinned; its model card
  says nothing about the training). Side by side with the original, same
  seed: a fox and a fisherman came out as good — the finetune costs no general
  quality — and on two artistic nudes the original already rendered nudity;
  the finetune showed more, in other poses. Where it differs is for prompts
  the original avoids: judge it on your own. An abliterated Qwen3-4B encoder
  (BennyDaBall's, same tensors as Comfy-Org's) changed next to nothing on top,
  as on klein — an image model's encoder translates the prompt, it does not
  refuse — so the workflow keeps the stock one. Image API: `z-image-turbo-nsfw`.
- **Z-Image, the base model.** `Z-Image T2I (bf16, 25 Schritte)` is ComfyUI's
  template for Tongyi-MAI's undistilled Z-Image: 25 steps at cfg 4, so a
  real negative prompt — the image API takes it as `negative_prompt` (only
  for workflows whose guidance uses one). Only the DiT is new (12.3 GB); the
  encoder and VAE are Turbo's. 106–109 s an image, six times Turbo's 18–19 s.
  Against Turbo, same prompts and seeds:
  - **Variety**: four seeds of "a woman sitting in a café" gave four
    different women, clothes and cafés; Turbo gave the same young woman in the
    same jumper four times.
  - **Style**: "Van Gogh: a harbour at night" painted a harbour at night in
    his brushwork; Turbo copied *The Starry Night*, cypress and all.
  - **Negative prompt**: "cars, traffic" turned a car-filled street into a
    busy pedestrian one, a few cars left far off.
  - Fox and fisherman as good (Turbo a little more polished); the shop sign
    misspelt by both ("Sonnensschin", "Sonnenschen").

  So: Turbo for speed, the base model when variety, a style or a negative
  prompt matter. Image API: `z-image`.
- **Z-Image Turbo with ControlNet.** `Z-Image Turbo Control / Canny Control /
  Pose Control / Depth Control / Inpaint / Colorize (bf16, 8 Schritte)` are
  the Qwen-Image 2.1 control workflows on Z-Image Turbo, with alibaba-pai's
  [Z-Image-Turbo-Fun-Controlnet-Union-2.1](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1)
  (2602, 8-step, 6.7 GB, Apache-2.0: canny, depth, pose, MLSD, HED,
  scribble, gray, and inpaint) through the same node. Side by side with the
  Qwen-Image Turbo variants on the same inputs and seed: pose (a man waving
  in a park → a dancer in red, arm, hand on hip and stance exact), depth (a
  living room → an alpine cabin), inpaint (a cake on an empty plate) and
  colourising came out as good, crisper and more photographic; ~28 s each
  warm. **Canny needs a lower strength**: at 1.0 it kept the photo whatever
  the prompt asked, at 0.65–0.8 it painted the asked watercolour on the
  photo's layout, at 0.5 it lost the layout — the workflow uses 0.65, the
  others 1.0 (control 0.8). Image API: `z-image-turbo-{control,canny-control,
  pose-control,depth-control,inpaint,colorize}`; `strength`, and `mask` or
  `boxes` for inpaint, as for Qwen-Image.
- **Qwen-Image 2.1 in 4 steps.** `Qwen-Image 2.1 [Heretic] T2I/Edit Turbo (bf16,
  4 Schritte)` add alibaba-pai's official 4-step Acc LoRA and sample 4 steps
  with `euler`: a 1024² image in 16 s instead of 70, an edit in 47 s instead
  of 77, with a composition of its own for a given seed. The LoRA is published
  for diffusers only — its keys lack `.weight`, each block's MLP has separate
  `gate_layer`/`proj` where ComfyUI's model fuses them into `gate_up`, and it
  carries one `proj_out` per sampling step — so ComfyUI loads nothing of it
  and the result is the bare model at 4 steps, a smear. `download comfy`
  converts it (`comfyui/sources.json`, `convert_qwenimage21_lora`): modules
  renamed, each MLP pair stacked into one LoRA on `gate_up` (exact), `proj_out`
  as the mean of its four steps (they differ by ~1%). Checked: bit-identical
  to a torch conversion, every key loaded, sharp images.
- **NSFW.** *Unzensiert* in `FLUX.2 klein 9B T2I/Edit` and `FLUX.2 dev
  T2I/Edit` adds a LoRA. For klein it is what makes nudity possible at all:
  without it klein dresses a figure the prompt describes as nude. FLUX.2 dev
  renders nudity on its own; there the LoRA shapes the style — a warmer film
  look, different poses and bodies. klein uses
  [Flux Klein – NSFW v2](https://huggingface.co/diroverflo/FLux_Klein_9B_NSFW)
  (Hugging Face), dev
  [SexGod Flux.2 D Female Nudity](https://civitai.com/models/2604891)
  (Civitai; trigger word `femalenudestyle`). Each LoRA sits in the subgraph
  right after the model loader; its strength is the **LoRA strength** slider
  on the workflow's node (1.0 by default, 0 to compare against the plain
  model). In the dev workflows it comes before the Turbo switch, so Turbo
  still toggles. The klein NSFW workflows also use an abliterated text encoder
  ([ponpoke/flux2-klein-9b-uncensored-text-encoder](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder),
  16.4 GB, same tensors as the stock one). On its own it changes nothing —
  klein's reluctance lives in the image model, which is what the LoRA is for.
  Beside the LoRA it changes little: 8 pairs with the same prompt and seed, one
  encoder each, were near-identical in 7; in the eighth only the abliterated
  one left out a garment the prompt had not asked for. The encoder is a
  dropdown on the workflow's node, so the stock one is a click away in the
  UI. Adults only.
- **Custom nodes.** `comfyui/custom_nodes.txt` names the node packs llmctl
  installs, each pinned to a commit: `download` clones them into
  `~/.local/share/llmctl/comfyui/custom_nodes/`, `update` moves them to the
  commit the file names, and their requirements go into ComfyUI's venv with
  torch held to its ROCm build (`-name` after the commit drops a requirement,
  `+name` adds one). Restart ComfyUI after either. Node packs that load whole
  model directories name them as Hugging Face repos
  (`https://huggingface.co/<org>/<repo>`), and `download` fetches the snapshot
  into `<directory>/<name>`. Because such packs look for their models under
  ComfyUI's base directory rather than `--models-directory`, llmctl links
  `~/.local/share/llmctl/comfyui/models` to the models directory.
- **rgthree-comfy.** [rgthree-comfy](https://github.com/rgthree/rgthree-comfy)
  (MIT) adds comfort in the UI and nothing else: a progress bar on top, bypass
  or mute a whole group with one click, seed control (random, last, fixed),
  an image comparer with a slider, context nodes that carry model, prompts and
  latent as one wire, and the power lora loader. No models, no requirements.
  None of the bundled workflows uses its nodes, and the API export
  (`export_api.py`) and the workflow builder give the same files with it
  loaded. Its settings are under the rgthree entry of ComfyUI's settings.
- **Music in ComfyUI (ACE-Step 1.5).** Two of ComfyUI's own templates, no
  node pack, as one workflow `ACE-Step 1.5`: XL Turbo (*XL* on, DiT 10 GB)
  or the 2B Turbo (DiT 4.8 GB), both with the 0.6B
  and 4B Qwen encoders (1.2 + 8.4 GB) and the VAE — 25 GB together,
  Apache-2.0. A song from a style description (tags), lyrics with `[Verse]`
  and `[Chorus]` markers, BPM, key, time signature and language; `[Instrumental]`
  as lyrics for none. Saved as MP3 in `output/audio/`. 90 s of music take
  33–34 s with either model (loading 5–9 s): the time goes into the 4B
  language model that writes the audio codes, not into the DiT, so the
  bigger one costs only disk. Tried with the same seed: a German pop ballad
  and an English indie rock song came out without a flaw in the singing
  with both. For an orchestral instrumental XL was clearly better — one
  piece — where the 2B Turbo made unrelated snippets with pauses between
  them: XL for instrumentals.

  Two more of ComfyUI's music templates earned their place against it (#41),
  tried with the same lyrics and styles:
  - `Stable Audio 3 Medium (8 Schritte)` (Stability AI, Stability Community
    License, free below $1M revenue; 15 GB with its T5Gemma and Qwen3.5-2B
    encoders): instrumentals, loops and sound design, no singing. A short
    idea is written out by Qwen3.5-2B first (*Enable_Reprompt*; categories
    Music, Instrument, SFX, One-shot). **90 s of orchestra in 14 s**, a
    10.7 s drum loop in 5 s — strong on the instrumental.
  - `YuE2 Text2Music (int8, 32 Schritte)` (CC BY-NC 4.0, 4 GB): songs with
    vocals from style and lyrics, with an optional symbolic plan (ABC) of
    the melody first. 81–100 s for 90 s; strong in German and English and
    on the instrumental.

  MiniMax Music 3 did not: 530–780 s for 90 s here (it plans ~2250 tokens,
  then its DiT takes 7–11 s a step), the singing unintelligible, the
  instrumental weaker and 62 s instead of 90. Not kept.

  **Music through the image API** (#33): `POST /v1/audio/music` on the
  slot's image API (port 808N, with `--proxy`) runs these workflows from
  `comfyui/api/audio/` and answers with the audio itself (MP3, or FLAC with
  `"response_format": "flac"`; the seed in `X-Seed`). `model`
  `ace-step-15-xl-turbo` (the default), `ace-step-15-turbo`,
  `yue2-text2music` or `stable-audio-3-medium`; `prompt` the style or the
  description; `lyrics` with `[Verse]`/`[Chorus]` (none: an instrumental;
  Stable Audio refuses lyrics); `duration` 5–300 s (60 by default); for
  ACE-Step also `bpm`, `key` ("C major"), `language` ("de") and `plan`
  (false: without the language model that plans the song first — short
  songs then keep their singing); for Stable Audio `reprompt` (false: the
  description as it is, not written out by Qwen3.5 first — which fails in
  ComfyUI from 0.48 on with `--disable-async-offload`, "Writable weights
  require prefetch",
  [ComfyUI#18414](https://github.com/Comfy-Org/ComfyUI/issues/18414); with that
  flag it is off unless asked for — then describe in English). Results go
  to ComfyUI's temp, not `output/`. Measured: 30 s of German song from ACE
  XL in 19 s, a 10.7 s loop from Stable Audio in 10 s.

  ```bash
  curl -s localhost:8089/v1/audio/music -H 'Content-Type: application/json' -o lied.mp3 \
    -d '{"model": "ace-step-15-xl-turbo", "prompt": "German pop ballad, piano, female vocals",
         "lyrics": "[Verse]\nDer Morgen hängt noch grau im Fenster", "duration": 60, "language": "de"}'
  ```
- **3D models from a picture** (#38). `Pixal3D TRELLIS.2 Image to Model (int8)`
  is ComfyUI's own template: a photo becomes a textured mesh (GLB in
  `output/3d/`, PBR: base colour, metallic/roughness, normal map, ambient
  occlusion). The background is cut away first (BiRefNet), then either
  **Pixal3D** (the default; it also estimates the photo's geometry and field
  of view with MoGe) or **TRELLIS.2** (Microsoft, 4B; *Switch to Trellis2*)
  builds the shape and its colours as voxels, which are meshed, decimated,
  UV-unwrapped and baked. All MIT; 15.2 GB of models. Tried on a product
  shot of a handbag, a ceramic fox figurine and a model of a half-timbered
  house, all made with Z-Image Turbo:

  | | Pixal3D | TRELLIS.2 |
  |---|---|---|
  | fox | 437 s | 620 s |
  | handbag | 735 s | 3788 s |
  | house | 2308 s | 4734 s |

  Both are kept: on the fox and the house both did well; on the plain white
  handbag both failed, TRELLIS.2 a little less. TRELLIS.2's texture stage is
  what takes the time (100–215 s a step here). Files are 23–50 MB at 200,000
  triangles with 4096 px textures.

  **The triangle count** (`target_face_count` on *DecimateMesh*, 200,000 here
  instead of the template's 700,000) hardly changes the time: the fine
  surface is baked into the normal map from the full mesh, and only the
  steps after the decimation run again. Changing just that number and
  running once more takes ~45 s while ComfyUI still holds the rest in its
  cache — a fox at 700,000, 200,000, 100,000 and 50,000 triangles came out
  in 437 s, then 48, 47 and 45 s, 42 to 17 MB, and all looked very good on
  a phone (more triangles a little better). After a restart a new count
  costs the whole run again.

  **More than one picture** (TRELLIS.2 only): with *Mehrere Ansichten
  (TRELLIS.2)* on, up to three more pictures of the object — *Ansicht 2–4*,
  the side, the back, from above, each with its own *Ansicht N verwenden* —
  are cut free and encoded like the main one, and their conditionings are
  combined for the structure and shape stages, where the form is decided.
  The upsampling (1536) takes the main picture alone: with every view it
  took 5027 s for the handbag instead of 851 s. The views can come from
  Qwen-Image Edit (Turbo, at ~1 MP: "the same object seen from the left
  side"). The gain is modest: the handbag's side profile came closer to its
  side view, the fox hardly changed — and from three pictures it took 190 s
  against 355 s from one. Off, the workflow is the template's; on Pixal3D
  (*Switch to Trellis2* off) the views go nowhere.

  On ROCm the UV unwrap's batched fp64 solve fails in hipBLAS
  (`HIPBLAS_STATUS_ALLOC_FAILED`); `comfyui/patches/mesh-uv-unwrap-rocm-cpu.patch`
  sends it to the CPU, where it takes ~40 s for 670,000 faces. Hunyuan3D 2.1,
  the other native 3D template, is not set up: its licence excludes the
  European Union. Not served through the image API.
- **Video (LTX-2.5)** (#40). Two of ComfyUI's own templates for Lightricks'
  LTX-2.5, no node pack: `LTX-2.5 Video (int8, distilled)` turns a picture
  into a clip — or, with *Switch to Text to Video?* on, a prompt alone — and
  `LTX-2.5 First-Last Frame (int8, distilled)` fills the clip between a first
  and a last picture. Both make the sound with it (an audio VAE beside the
  video one). 45 GB: the distilled 22B DiT (int8, 21.5 GB), Gemma-4 12B as
  its text encoder (15.4 GB), Gemma-4 E2B for the optional prompt
  enhancement (5.2 GB), the VAEs and a 2× latent upscaler. LTX-2.x Community
  License: free for personal use and below $10M revenue; the Hugging Face
  repo is gated — accept the licence there once with the account whose token
  `download` uses.

  The template samples in two stages: 8 steps at half the size, the latent
  upscaled 2×, then 3 steps at full size. Width and height go in steps of
  32, the length is frame rate × seconds + 1. Measured at 1280×704, 5 s at
  24 fps with sound: a beach scene from a picture in 409 s, a tram in a rainy
  street from text alone in 450 s (stage 1 ~40 s, stage 2 ~260 s), the beach
  from a first to a last picture in 895 s — the last one the most natural
  movement of all. For a quick look, 1024×576 with the second stage left out
  (its output decoded straight away; sampling at 512×288) gives 2 s in 55 s.
  A portrait picture is cut to the template's 16:9 unless the size is set.
  The image API serves both as `/v1/video/clips` (`ltx-25-video`,
  `ltx-25-first-last-frame`, `ltx-25-talking` with `audio`): a prompt, none,
  one or two pictures, `seconds`
  1–10, `size` (else the picture's shape at ~0.9 MP), `quality` `fast` (the
  first stage alone, half the size) or `full`; the talking clip also
  `end_strength` (0.7: it ends on its picture again, see *Make it sing*);
  back comes the MP4. ComfyUI
  has no temp node for video, so the clip stays in `output/llmctl-api/`.
- **Talking and singing pictures** (#43). `LTX-2.5 Talking (int8, distilled)`
  makes a picture speak or sing along to an audio file: the voice is encoded
  with LTX's audio VAE and held fixed by a noise mask while the video is made
  to it — ComfyUI's picture+audio template does this for LTX-2.3; here it runs
  on the LTX-2.5 models already in place. llmctl's *Audio to whole seconds*
  node pads the audio with silence to the video's length — whole seconds, then
  exactly N frames / 24, to the sample — and makes the video that long. That is
  what makes it work: with a voice of 6.1 s under a 7 s video the lips ran on
  for 20 frames after the voice had stopped and drifted from it; padded, they
  follow it closely and stop with it. The sound under the finished video is the
  original audio, not what comes back through LTX's audio VAE: that round trip
  moved the voice 60 ms ahead of the lips and cut 70 ms off its end. A close-up, the face filling the
  frame, follows better than a head-and-shoulders shot. A 7 s clip at
  1280×704 takes ~12 min. Voices from the speech slot or the Qwen3-TTS
  workflows, songs from ACE-Step or YuE2 fit in — with the voice alone for the
  lips (below).

  **Singing voice alone** (*Gesang abtrennen*, llmctl's `LlmctlVocals`): LTX
  reads the lips off the sound it encodes, and from a whole song it took the
  music for them — a 10 s German children's song from ACE-Step, *fast* and
  *full* alike: the singer smiled, nodded and gestured to it with her mouth
  shut. The same 10 s with the voice alone (separated with Demucs) and she
  sang, the mouth shaping the words. So the Talking workflow gives LTX the
  voice alone and keeps the song under the video: Hybrid Demucs, torchaudio's
  `HDEMUCS_HIGH_MUSDB_PLUS` (MIT, 335 MB, `models/audio_separation/`,
  fetched by `download comfy`), no new package. 20 s of song in 4.4 s, 0.6 s
  once loaded; in the song's instrumental end the voice track is at −66 dB
  (htdemucs v4: −65). A spoken voice passes it unharmed: the lips move with
  it as before. *enabled* off passes the audio as it is.
- **Longer videos: chains and storyboards** (#48). LTX makes 5–10 s a clip;
  `LTX-2.5 Chain (int8, distilled, 4 clips)` puts four in a row, each starting
  on the last frame of the one before with a prompt of its own (*Prompt 1–4*).
  The models load once. *LlmctlJoinClips* drops each repeated start frame,
  keeps the sound on its pictures to the sample and crossfades each join
  within the one frame two clips share. *Ton fortsetzen* (on) starts a clip's
  sound with the last second of the one before, so the same wind and surf go
  on instead of a new soundscape with a jump in level at every join. Over a
  plain chain a face drifts a little with every clip: in a 20 s test the
  fourth clip showed another woman (25 min).
  `LTX-2.5 Chain Keyframes (int8, distilled, 4 clips)` runs each clip on
  First-Last Frame from one picture to the next (*Bild 1–5*), so the person
  stays the same and the story follows the pictures (~60 min for 20 s).
  Each clip has its own length, *Dauer Clip N* (5 s; 1.5 is fine, rounded
  to LTX's grid: a clip has 8·n + 1 frames, at 24 fps steps of 1/3 s, a tie
  upwards): a walk wants more time than picking a shell up. A clip with too much time reaches its end
  picture early and waits there (a stall); one with too little rushes or
  does not get there. *Stärke Zielbild N* (0.5), also per clip, pulls a clip
  to its end picture; at the template's 0.7 LTX reached it early and held it
  for a second. *Schnitt vor Clip N*
  starts clip N on a picture of its own (*Start Clip N*), a hard cut, for what
  one movement in 5 s cannot reach. Crammed into one clip, a jump from close
  to wide ended in a double image. The sound goes on across the cut.

  **The video is only as good as its keyframes.** What the tests taught:
  - Make every keyframe straight from the photo; an edit of an edit gathers
    noise.
  - What the story needs must be in the scene from the first picture on, or
    it appears from nowhere. It must also look the same in every picture: a
    shell large in one and small in the next became two shells.
  - The composition must agree across pictures: where things lie, which way
    the person goes, which side the camera is on. Name places in the
    picture's terms ("lower left of the picture"), not the person's ("to her
    right").
  - Each picture must be reachable from the one before by a natural movement
    in 5 s; anything else is a cut. That includes direction: LTX walks a
    person where she faces. From a place she had to turn around and walk
    back from, about 1.5 m in 5 s, it dissolved her there instead, as a ghost
    fading in at the new place.
  - Keyframes are resting states (standing by the shell, holding it, shell at
    the ear), not a moment in the middle of a movement. With "bending down,
    hand at the shell" as the end of a clip, LTX picked the shell up early,
    then put it down again to reach the picture.
  - Nobody stands perfectly still. A clip that reaches its keyframe early
    holds it rigidly: in clip 3 the motion fell from 0.95 to 0.02 within a
    second, an abrupt halt. With idle motion in its prompt ("even standing
    still she keeps moving a little: breathing calmly, swaying very
    slightly, the wind in her hair") and pull 0.6 instead of 0.7, it stayed
    at 0.3–0.5 and ran out softly to 0.23. Done with `--redo-clip 3` in 5
    min.
  - Keep the object small. A shell "the size of a hand" came out as a giant
    conch that LTX could not hold together: it wobbled and blew away like
    foam.
  - Close-ups made from a full-figure photo get a face Qwen invents; try a
    few seeds and take close-ups that match each other and the photo.
  - What should keep moving must differ between the keyframes. Edited from
    one photo, every keyframe has the same sea to the pixel, and LTX kept it
    still from one to the next: 0.1–0.3 of change a frame, against 1.0–1.3
    in a plain LTX clip of the photo. With "the sea has moved on: other
    waves are breaking, in other places" in an edit it rose to 0.4–0.55, and
    the sand at her feet calmed down. Tie the rest down in the same edit
    ("same camera, horizon height, beach and light; only the waves differ"),
    or Qwen redraws the whole background. That holds for every keyframe made
    `"from"` another too: the close-up's end picture, made from its start
    with "keep it as it is", had the same sea, and it stood still (0.05–0.1)
    until its edit asked for the waves to move on (0.8–1.0 after).
  - The keyframe after an action shows where the action leaves her. With the
    shell 40 cm to the left of her feet, picking it up takes a step to it;
    a Bild 3 that had her back at her old place made LTX dissolve her there
    (a ghost from 8.3 s on, with every seed tried). Bild 3 made `"from"`
    Bild 2, standing where she picked it up, needed no seed search.
  - Her way must not cross the object: walking over the shell to stand
    beyond it, she raised a cloud of sand in which it vanished for a few
    frames.
  - An object that lies still must lie at the same pixels in every picture
    until it is picked up. Qwen draws it somewhere else in each edit, and LTX
    then gets it there anyway: at *Stärke Zielbild* 0.5 by blending, at 0.7
    the woman kicked it, at 1.0 it flew in through the air.
  - *Stärke Zielbild* against resting-state keyframes (clip 1, the walk to
    the shell, three times):
    - 0.5: she rocked in place and jumped to the end picture in its last
      frame, with a ghost of herself.
    - 0.7: she walked there, arrived at frame ~90 and stood still for 1.2 s,
      which a resting state allows.
    - 1.0: the same walk, with the flying shell.

    So 0.7 for resting states, 0.5 where a clip must keep moving to its end.

  `llmctl storyboard <plan.json>` does this on the running ComfyUI
  (`examples/storyboard.json` is the beach scene below). The plan
  names a photo, five keyframes (an `edit` prompt and a `check` of where
  things should be), four clip prompts, and optionally an `object`, a
  `cut`, and per clip `seconds` and `pull` (*Stärke Zielbild*; a plan-wide
  `pull` is the default). The steps:
  1. **Keyframes:** each straight from the photo with Qwen-Image Edit Turbo.
     The `object` is cut out of keyframe 1 (SAM 3) and goes into every later
     edit as `<image2>`, so it stays the same. A keyframe with
     `"object_stays": true` gets it pasted in where it lies in keyframe 1;
     its edit leaves the object out and places the person by it. A keyframe
     with `"from": "key_3"` is edited from that keyframe instead of the
     photo: the person stays where she was and only her pose changes (one
     edit of an edit is fine; a row of them gathers grain). Where the object
     lies decides the scene (does her way to it cross it, where does she
     stop), and Qwen puts it only roughly where a prompt asks. So keyframe 1
     can have it pasted in instead: `"object_at": [x, y]` and
     `"object_height"` as fractions of the picture, from the plan's
     `"object_image"`, a picture of the object with transparency.
  2. **Contact sheet** of the keyframes (`sheet.jpg`), and the object's size
     measured in each (SAM 3). Within a shot it must stay within 0.6–1.6
     times the first picture; the vision model had called a shell 1.4 times
     as large "the same size".
  3. **Check** with `--vision URL`: a vision model describes each picture
     (where the person and the object are, which way she moves, shot size,
     how many people, anything doubled or half transparent), compares it with
     its `check`, then looks at all pictures together.
  4. **Render** with `--render` (`--redo-clip N` for one clip again), then
     the motion measured by optical flow (`videocheck.py`, also on its own:
     `videocheck.py VIDEO [--cuts F,..] [--joins F,..]`). For each pair of
     frames it measures how far the picture moves and what that movement
     does not explain. It reports:
     - **JUMP:** unexplained change far above the second around it. A
       background snapping over, or a clip reaching its end picture only in
       its last frame.
     - **HALT:** movement falling by more than 70 % within half a second and
       staying down: someone stopping dead.
     - **FREEZE:** a second and more nearly without movement: a clip done
       early.

     Each comes with its time, frame and clip or join. A video the storyboard
     made has its joins and planned cuts beside it (`<video>.layout.json`,
     the final video too), which `llmctl videocheck` reads on its own. A
     planned cut is no fault, nor a clip's last frames before it. Calibrated on the
     beach scene's versions, it found every jump and stop seen by eye: the
     background snap at 9.88 s (18× the change around it), the end of clip 2
     at 9.0 s (3.4×), the sand fountain (35×), the halts and freezes. A slow
     dissolve changes each frame too little for it; that takes the vision
     check.
     `--check-video` checks a rendered video again, and with `--vision`
     every half second a frame for ghosts: two people, or one half
     transparent. On v4 it found the dissolve at 10.5–12.5 s and nothing
     else, in 33 s.

  Each step reuses what is unchanged: delete a picture, or give it a `seed` of
  its own, to have it made anew. Qwen Edit Turbo likes to draw a walking
  person twice, once as a half-transparent ghost (2 of 3 seeds). The check
  caught both doubles in a test ("two women visible") and passed the clean
  board. A llama.cpp model sees pictures only when started with `--mmproj`
  (`llmctl start qwen-vl 2 --mmproj`, then `--vision http://127.0.0.1:8002`).
  Keyframes take ~30 s each, the check ~1 min, the render about an hour.
  The beach scene (`examples/storyboard.json`): a woman walks to a shell
  lying in the sand, picks it up and holds it to her ear, then a cut to a
  close-up where she listens, opens her eyes and smiles. It took seven
  rounds, each fixing what the one before showed:
  - **v1:** a giant shell, put down again before it was picked up.
  - **v2:** a small shell, resting-state keyframes, but at pull 0.5 a ghost
    at every clip's end, and the shell moved from one keyframe to the next.
  - **v3:** the shell pasted in where it lies, pull 0.7. Each clip reaches
    its keyframe with no ghost and no jump, but clip 2 (pick it up, 5 s)
    stood still for a second before 10 s.
  - **v4:** clip 2 at 4 s and pull 0.6 kept moving. But clip 3 had her walk
    back to where Qwen had put her in Bild 4, and LTX dissolved her there.
  - **v5:** Bild 4 made from Bild 3, so she stays where she is. "Brushes the
    sand off it" in clip 2 became a fountain of sand with a small figure
    floating out of it, and the close-up's face dissolved from the middle
    to the edge.
  - **v6:** no sand in the prompt, Bild 5 made from the cut's picture, clip
    3 at 2⅔ s. No ghost (checked every 0.5 s), no jump. 16.75 s (402
    frames, the sound to the sample) in ~40 min.

  - **v7:** the shell pasted in far left (`object_at`), so her way no longer
    crosses it and it stays in sight; other waves in every keyframe, so the
    sea moves (0.4–1.4 instead of 0.2–0.3). No ghost, the shell never
    hidden, 16.75 s in ~40 min.

  **One clip again:** `--redo-clip N` (with `--seed S` for another take)
  renders clip N alone and splices it into the finished video at its
  frames. It starts on the video's own frame before it (at a cut, on its
  picture) and runs to its keyframe, as in the chain; the rest stays as it
  was (the video before is kept as `<plan>.before_redo.mp4`), then motion
  and ambience again. In v7 the background snapped over in one frame at
  9.85 s inside clip 3 (Bild 4's other waves and smoothed sand). Clip 3
  again with another seed took 5 min instead of the whole video's 40; the
  jump was gone, the rest unchanged.

  Why a clip can snap over shortly before its end: LTX works in blocks of 8
  frames, and the end picture's pull takes hold of the whole last block. If
  the clip has not got there by then, the picture jumps at the start of that
  block (in clip 2, at its 90th frame of 97, 8.79 s, with three seeds alike)
  and stands still after. Giving the clip more time made it worse: at 4⅔ s
  instead of 4 it got to Bild 3 early, snapped (20×) and halted. Another
  seed decides whether it gets there in time. In the beach scene clip 2 got
  there with seed 5003 and clip 3 with 6001, each found with `--redo-clip`
  in about 8 and 5 min a try, judged by the optical-flow check.
  `llmctl videocheck <video>` runs that check on any video.

  **A picture in the middle of a clip:** LTX hurries through a prompt. Told
  to listen first and then open her eyes, the close-up held the shell to
  her ear for about 1 s. A clip's `"guides"`
  (`[{"at": 2.67, "picture": "...", "pull": 0.5}]`, with `--redo-clip`; the
  chain has start and end alone) adds a picture it must pass at that time.
  It must not be a copy of the picture before: with the cut picture itself
  as the guide, the first 2.5 s were a still image (sea and hair at 0.02).
  A guide with its own `edit` (and `from`) makes a variant: the same pose,
  the waves and hair moved on. With that she listened for about 3.5 s, the
  sea and hair moving all along. A long, calm clip like that is better at
  pull 0.5 than 0.7: at 0.7 the wide shot's 4 s listening clip snapped its
  background in (seeds 6001 and 6011 alike) and froze; at 0.5 it was clean.
  The beach scene ends that way: 20.75 s, about 3 s of listening in the wide
  shot and 3.5 s in the close-up. `examples/storyboard.json` renders it with
  one `--render` (~2 h): the chain, then clip 4 with its guide (seed 7001).
  Afterwards no jump showed inside a clip and no ghost, the joins were
  smoothed, and the only change left was a last frame before the cut.

  **Sound:** LTX makes the sound clip by clip, each clip a soundscape of its
  own. In v7 it jumped 8 dB at a join (surf in one clip, wind in the next),
  and from about 5 s LTX added music nobody asked for. With `"ambience":
  "<what is heard>"` in the plan the video gets one soundtrack instead:
  Stable Audio 3 (SFX) makes it as long as the video, three takes, and the
  most even one goes under the picture. That costs ~10 s and was even from
  first to last frame. It may be written in German (or any language):
  Stable Audio reads English only — birds asked for in German were in none
  of six takes, in English in all six —, so what is not clearly English is
  translated by Darkroom's language model (`LLMCTL_DARKROOM_EXPAND_MODEL`),
  started for it when it does not run and stopped again; the English is
  printed and kept in `ambience_english.json` beside the takes. Without
  ~32 GiB free the text goes on as written, with a note. Until 1.122.0 the text went through the workflow's Qwen3.5
  first, which fails in ComfyUI with `--disable-async-offload`
  ([#18414](https://github.com/Comfy-Org/ComfyUI/issues/18414)): no
  ambience at all; and the takes fell silent 0.6 s before the video ended.

  **The video to watch** is `<plan>_final.mp4`. The rendered video stays as
  it is, so `--redo-clip` works on clean material; the final one is made
  from it after every render and redo:
  - **The joins are smoothed.** Where a clip goes on from the last frame of
    the one before, it starts a little darker and softer (that frame went
    through the VAE once more): 3 levels of brightness and a fifth of the
    sharpness, which the optical-flow check measured as jumps of 5× and
    3.2×. The new clip takes the tone of the frame before it, fading back
    to its own within a second, and its first 3 frames are eased in.
    Neither jump showed afterwards, and at the keyframes' resting states
    the easing leaves at most a faint edge on a swinging coat for 2–3
    frames. Cuts are left alone; `"smooth_joins": false` turns it off.
  - **Cuts can dissolve.** `"cut": {…, "dissolve": 0.75}` (seconds)
    cross-dissolves the last frames of the clip before into the first of
    the new one, eased at both ends, instead of switching hard. Nothing is
    rendered again; the video comes out that many frames shorter. In the
    beach scene the close-up rose out of the wide shot while she listened in
    both, in 0.75 s (20.0 s instead of 20.75). The dissolve is in the final
    video's layout, so videocheck does not report it.
  - **The sound** is the `"soundtrack"` (a song, from `"soundtrack_start"`
    seconds, faded out at the end), else the `"ambience"`, else LTX's own,
    made to the final video's length.

  **A scene to a song** (the link to `musicvideo`, #47/#48): with a song as
  the `"soundtrack"`, the storyboard runs as one continuous scene under it.
  The clips' `seconds` can follow the song's phrases, and the cut lands on
  a phrase. `musicvideo` remains the way to have someone sing it,
  lip-synced, section by section.

  **The plan says the whole video:** `--redo-clip N` writes the seed it
  used into clip N of the plan, and `--render` makes every clip with a
  `"seed"` or `"guides"` that way after the chain, in order. So a plan
  renders again to the video it describes. That takes the working video to
  be spliced losslessly: re-encoded lossily after each redo, the other
  clips' frames moved by 0.15 on average, and the next redo, starting on
  one of them, made a clip 10 off from the one before (the 8-step distilled
  sampler carries a small difference in its start frame far).

  The motion check's stalls and jumps are hints, not verdicts:
  - **Stalls:** it cannot tell a still moment meant (listening, eyes closed,
    before a cut) from one waited out.
  - **Jumps:** waves that start moving at a join count as one, where nothing
    jumps.
- **The gallery** (#53): `llmctl docs` builds pages of examples and results
  (storyboard, music video, video, pictures, Darkroom, music and sound, 3D,
  language models) and opens them — online at
  [chrbayer.github.io/AI](https://chrbayer.github.io/AI/). Each example shows its media and a *How it was
  made* block: the models, prompts, seeds and steps read from the files
  themselves (ComfyUI stores its graph in every PNG, MP4 and FLAC), and the
  graph to make it again. `docs/examples.json` lists the examples and
  `docs/build.py` builds the pages:
  - `--local` (what `llmctl docs` runs): every example, the media in full
    where they lie, in `~/.local/share/llmctl/docs`.
  - `--public`: the examples marked public, their media made small (pictures
    to 1280 px JPEG, video to 960 px, sound to MP3), into `docs/` for GitHub
    Pages; refused above 100 MB.
  - A section with `de` texts (title, intro, each example's title and text,
    `caption_de`) is built in German as well, `<id>.de.html`, the two linked.
    One with `"help": true` — Darkroom's — is also written into `docs/help/`
    as [its help](#darkroom-photos-from-the-phone-llmctl-darkroom): the
    section alone, in both languages, its media listed in `media.txt` for
    `make install`. Texts take a little markdown: `**bold**`, `*italic*`,
    `` `code` ``, `[links](url)`, lists.
- **Music videos** (#47): `llmctl musicvideo <song> <picture>...` makes one on
  the running ComfyUI. The song is cut into sections (`--seconds`, 5 by
  default); in each the pictures take turns to sing it (LTX-2.5 Talking), or a
  sections file has a scene play instead — `scene: <prompt>` from the text
  alone, `scene <picture>: <prompt>` from a picture, `sing <picture>: <prompt>`
  for a section of its own. Every clip is cut to exactly the frames of its
  section and the whole song goes underneath, so the picture stays on the sound
  from the first frame to the last (a 15 s test: 360 frames, 15.000 s).
  `--continuous` starts each section from the last frame of the one before.
  Finished sections are kept beside the output (`<out>.parts/`, with what they
  were made from): a run that stops, or one with a few sections changed, renders
  only what is missing. `--dry-run` shows the plan and the time it takes —
  about 6–7 min per 5 s section at 1280×704. Songs from ACE-Step or YuE2
  (`/v1/audio/music`), singers from Z-Image and Qwen-Image Edit fit straight in;
  the Talking workflow listens to the voice alone (*Singing voice alone*).
- **Smoother video** (#44). `Video Frame Interpolation (FILM)` is ComfyUI's own
  template: Google's FILM (69 MB) puts frames between the frames of a video,
  2× by default (up to 16×), the frame rate raised with it and the sound kept.
  A 5 s LTX clip at 1280×704 went from 24 to 48 fps (241 frames) in 64 s,
  visibly smoother in waves and hair. Takes any video file in `input/`.
  `SeedVR2 3B Video Upscale (int8)` (ComfyUI's template, 3.5 GB) sharpens and
  enlarges a video: the 5 s beach clip from 1280×704 to 1920×1056 came out with
  real detail in hair, coat and surf, not just a softer enlargement — but it
  is slow here: 595 s for one second of video, 2864 s for all five with *Split
  Latent* on. Without that switch the whole clip went into one step that had
  not finished after 40 minutes; leave it on for anything longer than a second.
  Best kept for a finished clip.

  The three LTX-2.5 workflows (Video, First-Last Frame, Talking) have both as
  switches before the video is put together, off by default:
  *Hochskalieren (SeedVR2)* (1.5×, Split Latent on) and *48 fps (FILM)* —
  upscaling first, so SeedVR2 sees half the frames. A switched-off branch
  loads nothing. 1 s at 1024×576 with both on: 1536×864 at 48 fps in 408 s.
  For a clip made already, or a whole music video, the two workflows above
  take the video file.
- **A video made again by LTX-2.5** (#45, #46). Lightricks' own IC-LoRAs take a
  whole video as the guide; ComfyUI's core nodes run them (*LTXV Add Guide* with
  *Get IC-LoRA Parameters*), no node pack needed.
  `LTX-2.5 Video Upscale x2 (int8, distilled)` doubles the size: LTX's latent
  upscaler, then only the last two steps with the Pixel Spatial Upscaler. 3 s
  from 960×544 to 1920×1088 took 241 s; all eight steps took 565 s and looked
  hardly better, SeedVR2 needs about 30 min for it. Detail is made up: a face's
  likeness to its photo went from 0.77 to 0.70 (the same person from 0.36).
  `LTX-2.5 Video Clean Plate (int8, distilled)` takes all people out, shadows
  included: a walker in a park, a crowded market street, the same with a
  panning camera. Both LoRAs (0.3 GB each) are gated: accept the licence on
  their Hugging Face pages first.
  Tried and left out, with the 2.5 model: the In/Outpainting LoRA (made for
  LTX-2.3) with a mask from SAM 3 — asked for a woman in a yellow raincoat it
  gave a green suit or other clothes, and where a man was to go it put somebody
  else —, and Ingredients, which is to keep a person from a reference sheet:
  five of six clips just showed the sheet, moving.
- **Speech in ComfyUI.** [ComfyUI-Qwen-TTS](https://github.com/flybirdxx/ComfyUI-Qwen-TTS)
  brings Qwen3-TTS; two workflows use it. `Qwen3-TTS Stimme entwerfen` designs
  a voice from a description (VoiceDesign), `Qwen3-TTS Stimme klonen` speaks in
  the voice of a recording (Base, `x_vector_only`, so the clone speaks
  accent-free German). The speech slot's voices appear in ComfyUI's input as
  `voice-<name>.wav` — hard links, since LoadAudio refuses a symlink that leads
  outside its input directory — and `llmctl voice` keeps them in step. The
  VoiceDesign model `voice design` already has is reflinked, not downloaded
  again. Both run through PyTorch at about 1.6× real time; for speech on
  demand the speech slot (llama.cpp) is faster.

  **Speech through the image API**: `POST /v1/audio/speech` on the slot's
  image API takes `input` (up to 1000 characters), `voice` (one of
  `GET /v1/audio/voices`, `frau` by default), `language` (`de` by default),
  `seed` and `response_format` (`wav`, `mp3`, `flac`) and answers with the
  audio. It runs the clone workflow's graph ahead of ComfyUI's queue — for
  Darkroom's *Make it talk* from a text, without a speech slot beside ComfyUI.
  Instead of `voice`, `reference_audio` (base64, 2–30 s of anyone speaking)
  is cloned, and `voice_description` (up to 300 characters, best in English)
  is designed with Qwen3-TTS VoiceDesign once — a sample sentence kept in
  ComfyUI's `input/llmctl-api/` under the description's hash — and then
  cloned.
- **Patches.** `comfyui/patches/qwen35-rocm-conv3d.patch` works around a
  segfault of PyTorch's Conv3d fallback on ROCm in the Qwen3-VL vision encoder
  (the Qwen-Image 2.1 edit workflow). `update` takes the patches out before
  pulling and puts them back after; one that no longer applies is reported, and
  ComfyUI runs without it.
- **Memory.** ComfyUI loads models per workflow and keeps them until something
  inside it needs the room — it cannot see an LLM coming. So every llama
  `start`, a preset's included, first asks each running ComfyUI to unload
  (`POST /free`) and waits until the memory is gone. A ComfyUI with a job in its
  queue is left alone, with a warning. `clear-kv` on its slot unloads too.
  `status` shows the GPU and RAM the process holds, read from its DRM fdinfo.
- **Beside halogen only what is left.** ComfyUI starts beside halogen when its
  idle footprint fits, but its workflows need 5–53 GB each once they run, and
  beside halogen's ~82 GiB little of that is there: `preset --dry-run` lists
  which workflows still fit.
- **Images** go to `~/.local/share/llmctl/comfyui/output/`, or wherever
  `--output DIR` says (`llmctl start comfy 9 --output ~/Bilder/comfy`; also in a
  preset entry, where `~` is expanded too). `preset-save` records it.
- **No authentication.** ComfyUI has none of its own, and llmctl adds none, so
  `--host` beyond localhost hands anyone on that network the ability to run
  workflows, read the input and output directories and install nodes. The same
  holds for the speech (`tts`) and speech-recognition (`asr`) slots: their
  servers answer whoever reaches them. Keep them on 127.0.0.1, or put something
  in front that authenticates — `--tunnel` does that, with tokens for speech and
  speech recognition and Basic Auth on the server for ComfyUI.
- **No LLM options.** `--host`, `--verbose` (`--verbose DEBUG`), `--clear-logs`,
  `--output` and `--proxy` (the image API, below) apply; everything else is refused. `env`, `bench`, `cache-stats` and
  `probe-reasoning` have nothing to do for it. ComfyUI has no authentication, so
  `--host` beyond localhost warns.

### Workflows with switches

Variants that differ in a model file, a LoRA or a few steps are one workflow
with switches rather than a workflow each — 31 workflows instead of 69. A
switch is a boolean on the canvas; ComfyUI runs only the branch it picks (the
If/Else switch's inputs are lazy), so the other branch loads no model and
costs nothing.

| Workflow | Switches |
|---|---|
| `Qwen-Image 2.1 T2I`, `Qwen-Image 2.1 Edit` | Turbo (Acc LoRA, 4 euler steps instead of 14 dpmpp_2m), Unzensiert (Heretic encoder) |
| `Qwen-Image 2.1 Control` | Steuerung (Bild, Kanten, Pose, Tiefe — llmctl's *Control image* node, each with its strength), Nur in der Maske, Turbo |
| `Qwen-Image 2.1 Inpaint` | Ausschnitt (crop and stitch), Turbo |
| `Qwen-Image 2.1 Outpaint`, `… Colorize`, `… Background Removal` | Turbo |
| `Z-Image Turbo T2I` | Unzensiert (the NSFW finetune) |
| `Z-Image Turbo Control` | Steuerung |
| `Z-Image Turbo Inpaint` | Ausschnitt |
| `FLUX.2 dev T2I`, `FLUX.2 dev Edit` | Turbo (its 8-step LoRA), Unzensiert (NSFW LoRA) |
| `FLUX.2 klein 9B T2I`, `FLUX.2 klein 9B Edit` | Unzensiert (uncensored encoder and NSFW LoRA) |
| `BiRefNet Background Removal` | Feine Kanten (HR matting) |
| `ACE-Step 1.5` | XL |

The image API keeps a model per variant, under the names it had: export_api.py
writes each variant's API graph with its switches set and the unused branch
cut away (`comfyui/variants.py` says which is which), so
`qwen-image-21-inpaint-crop-turbo` is `Qwen-Image 2.1 Inpaint` with Ausschnitt
and Turbo on. Each of the 62 image variants was checked against the workflow
it replaced: the same nodes with the same settings. `llmctl update comfy`
removes the replaced workflows from ComfyUI's list where they are still as
bundled (`comfyui/retired_workflows.txt`) and names the ones you changed.

### ComfyUI from the internet (`--tunnel`)

ComfyUI, its image API and the repair page can be reached from outside
through a server of your own that is on the internet, without opening a
port here:

```
Browser ──443 (Let's Encrypt) + Basic Auth──► Apache on the server ──► 127.0.0.1:18009  ComfyUI
                                                                   └─► 127.0.0.1:18089  /repair, /v1/images
                        autossh -R 18009, -R 18089 ◄── this machine (connects out)
```

`llmctl start comfy 9 --proxy --vision 2 --tunnel` starts autossh beside the
slot: `-R 18009:127.0.0.1:8009` for the UI and, with `--proxy`,
`-R 18089:127.0.0.1:8089` for the image API with its repair page — on the
server bound to its loopback only, each port 10000 above the one here
(`LLMCTL_TUNNEL_PORT_OFFSET`), apart from whatever the server runs on its own
80xx ports (code-server holds 8083 on this one). The server comes from `LLMCTL_TUNNEL_HOST` or
`~/.config/llmctl/tunnel-host` (`user@host`, a key that logs in without a
prompt; before autossh starts, one login is tried, so a locked key is
reported once instead of retried in a loop). `stop` ends the tunnel with the slot, `status` shows it. A port the
far side still holds from a session that died unnoticed makes the first try
fail (`ExitOnForwardFailure`); llmctl clears its own leftovers and tries again
after a pause.

As a preset: `llmctl preset comfy-remote` (`comfy 9 --proxy --vision 2
--tunnel`). On a ComfyUI that already runs, `preset` adds or stops the image
API and the tunnel on their own instead of restarting it, restarts the image
API when it asks another vision model, and renews the tunnel when the image
API comes anew; `preset --repair` (the watchdog of `llmctl service`) opens a
tunnel again that went down. Tried: switching `comfy` → `comfy-remote` →
`comfy` stopped and added image API and tunnel with ComfyUI kept running, and
a killed tunnel came back with `--repair`.

`deploy/vps-comfy-vhost.conf` is the Apache side: its own name with a Let's
Encrypt certificate, **Basic Auth in front of everything** — ComfyUI has no
login, and whoever reaches it runs workflows and uploads files — the
websocket, `/repair` and `/v1/images/` to the image API, one-hour timeouts
for the long jobs and 200 MB request bodies for pictures. The repair page
calls the image API from the browser with the same credentials; OpenAI
clients from outside send none, so the API stays closed to them. Its
*Vision starten/stoppen* buttons work from outside too: they run llmctl here.

Tried: the tunnel up in 3 s, 8009 and 8089 listening on the server's
loopback, UI, repair page and its status answering there; `stop` freed both
ports on the server and left no ssh behind; a restart came up at once. Through
the server's Apache with this vhost: 401 with a Basic Auth prompt on every
path without credentials, and with them ComfyUI and the repair page load in
the browser.

### Darkroom: photos from the phone (`llmctl darkroom`)

ComfyUI's workflows are not made for a phone. `/darkroom` is a page that is:
pick a photo from the gallery or take one, tap what should happen, look at
the result with a before/after slider, and save it to the phone's photos
through its share sheet — or switch to *Create* and make a picture from a
prompt, or to *Music* and make a song or an instrumental. *Animate* turns a photo into a short clip with sound, *Make it talk*
makes it speak a voice recorded on the phone or a text typed in, *Make it
sing* sing a song made from lyrics typed in. The actions come in four
groups: Enhance, Change, Reimagine, Video. Big buttons, one column, dark
mode; it can sit on the home screen like an app.

**On a desk.** In a browser at least 1100 px wide with a mouse, the page
spreads out: the form on the left with the actions three abreast, the
history beside it as a grid of large thumbnails that scrolls on its own. A
picture comes from a file, dragged onto the page (onto *Second photo* for
that one) or pasted with Ctrl+V; *Take a photo* is gone. In the result ←
and → step through the history (or the archive it was opened from), the
mouse wheel zooms; the sheets that slide up on a phone open as dialogs in
the middle. A phone, and a tablet held by its touch screen, keep the
one-column page.

**German and English.** The page speaks the browser's language, German or
English; *DE*/*EN* at the top switches and is remembered. The server answers
in it as well (`X-Darkroom-Lang`): actions, hints, templates, errors, the
history — what a job keeps is German on disk and translated on the way out —
and the notifications, in the language of the page that switched them on.
The models take what is typed in either. Below, the page's English names,
with the German ones in brackets where they first come.

The llmctl version stands small beside the page's name. **Help.** *?* at the top and *Example and tips* (*Beispiel und Tipps*) under
each action open `/darkroom/help`, at that action: what it does, a before and
after, the time it took here, what to write. It is the gallery's
[Darkroom section](https://chrbayer.github.io/AI/darkroom.html), built from
the same `docs/examples.json` in German and English and installed with
llmctl, so it matches the version that runs and works without the internet.
Every example went through the page (generated pictures only, 22 jobs, all
done): erasing power lines 65 s, a red Hawaiian shirt with *Keep shape* 26 s,
a knight in the man's pose 45 s, an alpine cabin 31 s, a comic 58 s, 5 s of
waves with sound 114 s, 9 s of speech 153 s, *Find flaws* on knitting hands
183 s and their repair 71 s. *Faces* took 526 s for seven people in a group:
it grows with every face and hand.

It was called *Fotos* (`llmctl fotos`, `/fotos`) until 1.86. `llmctl darkroom
enable` takes over what that left: the old service stopped and removed, its
jobs, templates, push subscriptions and tunnel key moved to the new names.
`/fotos` sends the page on to `/darkroom`, and `llmctl fotos` still works,
with a note. The vhost needs the `/darkroom` lines (see below); notifications
switched on at `/fotos` are switched off once and have to be switched on again
at `/darkroom`, and a home-screen icon for `/fotos` is best made anew.

| Action | Workflow (fast / thorough) | Measured here |
|---|---|---|
| Colorize (Kolorieren) — black and white to colour; colours can be named | Qwen-Image 2.1 Colorize Turbo / Colorize | 29 s / 65 s |
| Restore (Restaurieren) — scratches, stains, noise | Qwen-Image 2.1 Edit Turbo / Edit, with a restoring prompt that names no people (a wedding couple and a farm family kept their faces as well without "Keep the people, their faces") | 146 s (with loading) |
| Brighten (Aufhellen) — a photo taken in the dark; with variants | Qwen-Image 2.1 Edit Turbo / Edit: "Brighten this dark photo a lot, as if it had been taken in bright light … do not add, remove or redraw anything." — a park, a street and a room made five stops darker came back bright with their colours, nothing added; curves and CLAHE (OpenCV) left them grey and flat; asked only for "a good exposure" it kept an ice cave's gloom | 50–56 s |
| Remove shadows (Schatten entfernen) — hard cast shadows; with variants | Qwen-Image 2.1 Edit Turbo / Edit: "Remove the shadows from this photo … as if the scene had been lit by soft, even light from all sides … do not add, remove or redraw anything." — blinds' stripes across a man, a head and arm over a book, a tree's shadow over a family on a lawn: all three gone, the faces kept, the head over the book left as it was | 50–54 s |
| Sharpen (Scharf machen) — a dim photo, shaken or someone moving; with variants | Qwen-Image 2.1 Edit Turbo / Edit: "Sharpen this photo and reduce its noise. Change nothing else: do not add, remove or redraw anything." — naming no people: the prompt that spoke of "the people's faces, hands and arms" drew people into an ice cave that had none, at three seeds of three | 72 s / 78 s |
| Remove reflections (Spiegelung entfernen) — taken through a pane of glass; with variants; what stays, *Paint over* | Qwen-Image 2.1 Edit Turbo / Edit: "Remove the reflections of the glass pane … — whatever is mirrored in it … — add nothing", naming no subject, face or people — at a zoo window Turbo took the reflected hands out too, Edit did not | 70 s / 78 s |
| Faces (Gesichter) — faces and hands redrawn | Qwen-Image 2.1 Detailer / FLUX.2 klein Detailer (small faces) | 136 s / 235 s |
| Upscale (Vergrößern) — 4× | SeedVR2 7B (the picture brought to 1024 px first) | 142–145 s, 1024 → 4096 px |
| Remove background (Freistellen) — background removed (PNG) | BiRefNet / BiRefNet Matting | 3 s |
| Erase (Entfernen) — "the person", "the bin" | Qwen-Image 2.1 Edit Turbo / Edit: "Remove … completely from the photo, so that nothing of it is left …" | 45 s |
| Edit (Ändern) — in one's own words, with a second photo as "picture 2" | Qwen-Image Edit Turbo, Edit, FLUX.2 klein (one photo), FLUX.2 dev Turbo | 43–158 s |
| Expand (Erweitern) — more picture left and right, above and below, or all round | Qwen-Image 2.1 Outpaint Turbo / Outpaint | 26 s |
| Paint over (Übermalen) — a place marked with a finger, and what goes there; *Keep shape* (*Form behalten*) keeps cut and folds | Qwen-Image 2.1 Inpaint Crop Turbo / Inpaint Crop; Canny Inpaint Turbo / Canny Inpaint | 22 s; 29 s |
| Cut out (Ausschneiden) — one named thing, alone on transparency (PNG) | Qwen-Image Layered Control (640 px, the first of two layers) | 119 s |
| Copy pose (Pose übernehmen) — someone else, standing the same way | Z-Image Turbo Pose Control / Qwen-Image 2.1 Pose Control | 45 s / 72 s |
| Redesign (Neu gestalten) — the same room or landscape in another style | Qwen-Image 2.1 Depth Control Turbo / Depth Control | 27 s / 72 s |
| As artwork (Als Kunstwerk) — watercolour, pencil, oil, comic, anime | Qwen-Image 2.1 Edit Turbo / Edit: "Turn this photo into …" | 45–75 s |
| Animate (Animieren) — a clip of 3, 5 or 8 s with sound; with an end picture the clip runs to it | LTX-2.5 Video (first stage only / both) / First-Last Frame | 83 s / 375 s for 5 s |
| Make it sing (Singen lassen) — a song from lyrics, style and voice (ACE-Step XL, 10–60 s), sung in 10 s sections | LTX-2.5 Talking (first stage only / both), per section | 369 s for 20 s fast |
| Make it talk (Sprechen lassen) — the photo speaks or sings a recording of up to 10 s, or a typed text | LTX-2.5 Talking (first stage only / both) | 124 s for 6 s fast |

*Create* (*Erzeugen*) takes a prompt, a model, a shape (1:1, 4:3, 3:4, 16:9, 9:16, about
1 MP each) and a count (1–4, one job per picture): Z-Image Turbo 20 s,
FLUX.2 klein 30 s, Qwen-Image 2.1 46 s (lettering with umlauts right), Z-Image
~110 s, FLUX.2 dev Turbo 130 s, FLUX.2 dev ~5 min — as compared under
[Which model for a picture](#which-model-for-a-picture). *Uncensored* (*Unzensiert*), a switch
for both, takes the uncensored variant where there is one (Z-Image Turbo's
NSFW finetune, klein's and dev's NSFW workflows, Qwen-Image Heretic) and greys
out the models without (Z-Image base, FLUX.2 dev Turbo); colouring or
enlarging has nothing to refuse and stays as it is. With two photos, Qwen-Image
Edit Turbo took the whole woman from picture 2 into picture 1's beach where it
was asked for her outfit only — say plainly what comes from which.
*Create* also offers LTX-2.5 Video, in the same shapes at ~0.9 MP
(1280×704, 704×1280, 960×960, 1088×832, 832×1088): Z-Image Turbo makes the
first frame from the prompt (with *Uncensored* its NSFW finetune), and LTX
animates it — 133 s for 5 s fast. LTX from text alone drifts with a short
prompt: of three seeds for "a tram in a rainy street", two made a film still
of a man's face; the template's prompt enhancement (Gemma-4 E2B) answered
with an essay on the instructions instead of a caption.

*Reference* (*Vorlage*) in *Create* makes a new picture of the *same person* or
in the *same style*: the edit workflows with the format chosen as `size` (an
edit otherwise keeps its picture's) and a prompt of its own for each
(`REF_KINDS`). Three people in two scenes each, seed 11, the likeness of the
face by OpenCV's SFace (strangers 0.13–0.21, the same person from 0.36):

| Model | Likeness, mean (worst) | Time |
|---|---|---|
| Qwen-Image Turbo — the default | 0.72 (0.70) | 30 s |
| Qwen-Image | 0.84 (0.79) | 60 s |
| FLUX.2 dev Turbo | 0.41 (no face found, in profile) | 220 s |
| FLUX.2 klein | 0.39 (no face found, in profile) | 30 s |

Qwen-Image's were measured with the first wording of the prompt; the one used
now took its Turbo from 0.67 to 0.72. Qwen-Image may keep the reference's pose —
a waving man waved on the mountain too — unless the wish names one; FLUX.2 poses
people afresh. A reference cut to the head freed the pose too, but cost likeness
(0.37 against 0.57).

*Music* (*Musik*) makes pieces of 10 s to 4 min, no photo needed, through the
image API's `/v1/audio/music`. Each is a job like a picture's: history,
favourites, notification, *Again*, an archive filter of its own; up to three
variants at once. Saved or shared as MP3, OGG or FLAC (kept lossless, the
others made from it; the OGG without the prompts in its tags).

| What | Model | Measured here |
|---|---|---|
| Song (Lied) — style, voice, language, lyrics; tempo and key under *More* | ACE-Step 1.5 XL Turbo | 10 s for 20 s, 38 s for 2 min, 69 s for 4 min |
| Song, another make (Lied, andere Machart) — non-commercial only | YuE2 | 26 s for 20 s, 55 s for 1 min, 191 s for 3 min |
| Instrumental — a piece of music, a single instrument or a sound | Stable Audio 3 Medium | 29 s for 4 min, with loading |

A style is a chip, more goes into the description, which Gemma (the ✨ model)
puts into English for the models; tapping the chosen style again leaves it
out. *✨ Expand* (*✨ Ausbauen*) under it spells a few words out — mood,
instruments, how the piece builds up — or, with the field empty, the chosen
style. *✨ Write lyrics* writes them from a few words, as many lines as the song
has room for (4 for 20 s, 15 for 1 min, 60 for 4 min), and cuts what the
language model writes beyond a quarter more: asked for "about 4 lines" it
wrote 18. At 4 min both song models sang every line of a German text of 53
(by speech recognition); YuE2 ends where the lyrics do, after 182 s there. Of
12 songs of 20 s, made without ACE-Step's planning, one had no singing (3 of
8 with it), and of 14 songs of 1 min three: the page suggests a second
variant. A description spelled out by *✨ Expand* does not cost the singing
(4 of 4 sung, with the style alone 3 of 4).
*Endless loop* (*Endlosschleife*), for instrumentals: a generated piece ends,
and many build up, so that the jump from the dense end to the quiet beginning
is heard however well the beat fits. So up to twice the length is made and
`musicloop.py` (needs numpy) takes the loop from anywhere within: between two
places alike in the 3 s before and after them (semitone spectrum, loudness),
the longest one up to the wanted length that joins cleanly, down to 20 s; the
end is blended into the start over 0.3 s (1.5 s for sounds), where both are
quiet. Until 1.114 it looked near the wanted length only and compared only what
follows: of three pieces of film music that built up, one was heard to jump.
Cut anew from the same 56 s they came out at 20, 27 and 40 s, the jump back
within what changes inside the piece; from pieces made longer, three of 60 s
came out at 56, 56 and 60 s, a piano piece of 240 s at 240 (49 s in all). The
page says how long the loop is when it is much shorter, and warns of a join
that may be heard. *Hear the join* (*Übergang anhören*) plays it from 8 s
before the end, over and over without a gap; the OGG has exactly the loop's
samples, where MP3 pads. On its own:
`python3 musicloop.py in.flac out.flac --seconds 60`.

*Add music* (*Musik dazu*) in a clip's viewer lays a piece under it, *Put under
a video* (*Unter ein Video legen*) in a piece's viewer does so from the other
side: the other half is picked from a list, the music alone, 12 dB under the
clip's own sound or as loud as it. ffmpeg does it within the request, the
picture copied as it is — under a second for 5–20 s, no wait behind ComfyUI's
jobs. The piece is cut to the clip and faded out, a loop goes round as often as
needed; the result is an entry of its own, and *Other music* starts from the
clip as it was.

**Sliders.** *Sliders* (*Regler*) under the source picture and in a picture's
viewer sets brightness, contrast, saturation and warmth, each from −100 to 100,
without a model and with ComfyUI off. The page shows it live on a picture of at
most 1200 px; the server does the same sums on the picture in full
(`tone_tables()`; `toned()` in the page — the two differ by 0.3 of 255 on
average) and makes an entry of its own. Brightness bends the curve and contrast
steepens its middle, so black and white stay. *Sliders* on such an entry starts
again from its original with its values.

**Longer clips, own files.** *Continue* (*Fortsetzen*) in a clip's viewer takes
its last picture as the start of the next one (`/jobs/<id>/last`), for
*Animate* or any other action. *Join* (*Anhängen*) puts 2 to 20 clips one after
the other, up to 10 min, in the order they are tapped; a clip that goes on from
another brings that one along, and the picture the two share is left out once.
The result has the first clip's size and frame rate, another shape gets black
bars. *Upload a video or music of your own* below the history — also *Own file*
in *Add music* and *Own video* in *Join* — makes an entry like any other: a
video up to 5 min (H.264, at most 1920 pixels and 30 frames a second, a phone's
HDR brought to normal colours), music up to 10 min, also from a video's sound.
The metadata, a phone's location among it, is dropped, the uploaded file is not
kept, and only containers of sound and film are read, no playlists. ffmpeg does
all of it within the request, no wait behind ComfyUI's jobs.

*Smoother* (*Flüssiger*) gives a clip of up to 60 s twice the pictures a second
with Google's FILM, through the image API's `/v1/video/smooth` (`video`,
`multiplier` 2 to 4): 13 s for 3 s of a *Fast* clip, about a minute for 5 s at
1280×704. ComfyUI holds every picture of a video in memory, so Darkroom sends
it in parts of at most 240, each beginning with the last picture of the one
before. The sound is copied as it is. Join first, smooth afterwards.

*Larger* (*Größer*) and *Without people* (*Ohne Personen*) have LTX-2.5 make a
clip again, through the image API's `/v1/video/upscale` and `/v1/video/clean`
(`video`, optionally `prompt` and `seed`): twice as wide and high, or with
everybody in it gone. The model takes sides that divide by 32 and 8n + 1
pictures; Darkroom fits the clip to that and the result back to the size and
length it had. *Larger* takes up to 20 s, in passes of at most 121 pictures
that share 8, faded into each other — an 8 s clip from 640×352 took 227 s, and
the joint cannot be measured in the steps from picture to picture. *Without
people* takes up to 10 s in one pass: what the people hid is made up, and two
passes would make up two different things. *Larger* is offered up to a million
pixels, 1280×704 for instance; for *Without people* a larger video, a phone's,
is brought down to that, and a long one further: to what 8 s at 1280×704 are,
which took 17 min.

**How far a job is.** A running job shows ComfyUI's own count of its steps: a
bar and percentage in the viewer and the history, *Step 3 of 8* in the viewer,
and before and after the steps that models are loading or the result is being
finished. For this the image API listens on ComfyUI's websocket while a request
runs that names itself (`X-Request-Id`) and tells it under
`/v1/progress/<name>`: `phase` (waiting, loading, steps, finishing), `share`
from 0 to 1, `step` of `steps`. The share counts steps, not time: loading comes
before it and decoding after. Stages that a workflow has switched off are not
counted. A song's sections and a repair's spots are counted in.

*Photo sings it* (*Foto singt es*) in a song's viewer hands it to *Make it
sing*, lyrics and all; that takes its first 60 s.

*Animate* goes through the image API's `/v1/video/clips`. Without a text the
clip gets a prompt of gentle, natural movement with a still camera; what
should happen ("she waves at the camera") can be written in German or English. The clip
takes the photo's shape at ~0.9 MP (the template would cut a portrait to
16:9). *Fast* (*Schnell*) decodes LTX's first stage straight away: half the size
(640×352 from a 16:9 photo), 83 s for 5 s (112 s with loading), where both
stages take 375 s at 1280×704. Sampling the first stage at 960×544 instead
took 248 s: not worth it beside the full two stages.
A second photo makes it First-Last Frame, the clip running from the first
to the second; that workflow has one stage only, so *Fast* there makes it
at a third of the pixels (768×448, 159 s for 5 s). The player starts muted, as phones
want; *Save* (*Sichern*) hands the MP4 to the share sheet.

*Copy pose* and *Redesign* are the ControlNet workflows: the
photo's pose (DWPose) or depth (Depth Anything V2) and a new scene on it. Tried: a man waving in a park became a
dancer on a stage and a knight in a misty forest, arm and hand on the hip
exactly his; a living room became an alpine cabin and a spaceship cabin,
sofa, table, lamp and shelves where they were. **Describe the new scene in
full**: "als futuristisches Raumschiff-Quartier" alone left the living room
as it was, with "Metallwände, blaue Leuchtstreifen" it was a spaceship; "Als
Almhütte" only made a living room darker, and wrapping it ("the same room,
completely redesigned: …", German or English) did not help — the page says so
under the text while it is shorter than five words. *Paint over* the same: "rot"
left a grey hat grey, with *Keep shape* as well, "ein roter Hut" made it
red; one word gets the hint there.
*Redesign* runs on Qwen-Image's Depth Turbo: Z-Image's turned an
untidy garden into neon-green mush and a living room's windows into black
panels, where Qwen-Image laid out lawn, beds and path and kept the windows.
*As artwork* runs on Qwen-Image Edit, told "Turn this photo into a … .
Keep the composition and everything in it with its colours; add nothing"
(the pencil drawing keeps no colours). Until 1.102 it said "Keep the
composition, the people and their features, the hair colour and the colours
of the clothes": an ice cave without anyone in it came back as a watercolour
with three people walking in it; the new sentence painted none, and the man
in the park came out as alike as before. It used
to run on Canny, which sees only the photo's edges: a blonde girl in a grey
hat came back red- or purple-haired in a yellow one with a stranger's face,
and the old prompt without colour words ("clean line art") a pale line
drawing. Tried on a girl, a beach with a woman and her dog and a man in a
park, all five styles: faces, hair, clothes and the scene kept, 45–75 s. *Keep shape* (Canny Inpaint) changes the material and
keeps the thing: a black wool coat asked to be red leather stayed the same
coat, collar and buttons, where plain Inpaint made another coat with
zips — but only with all of the coat marked; half of it marked, it stayed
black (also at strength 0.6). *Cut out* takes the first layer of
Qwen-Image Layered Control: "the dog" came back as the dog alone, clean.

*Make it talk* records the voice in the browser (WebM/Opus, on an
iPhone MP4/AAC) or takes an audio file; the server makes it WAV, cut to
10 s, and LTX-2.5 Talking makes the clip exactly as long, the voice kept
as it is. *Fast* is the first stage alone, as for *Animate*. A face
that fills the picture works best: from a full-length photo the mouth
moves with the words, but small and soft.

Instead of a recording, *Type text* (*Text tippen*) takes up to 150
characters — about the 10 s — and a voice of `llmctl voice` (the speech
slot's voices, as chips). *Speak* has the image API say it with Qwen3-TTS
on the ComfyUI already running, ahead of its queue (after a job that runs,
which the button says after 15 s): a sentence of 5 s took 4–5 s, 8 s with
the model loading. It plays back like a recording and goes on as one; a
take that is not right is spoken again with another seed. Checked with the
speech recognition: three German takes came back word for word.

Beside those voices, two more chips:

- *This recording* (*Diese Aufnahme*), once something is recorded or an
  audio file chosen: the text is spoken in that voice — the recording goes
  along as the clone's reference (2–30 s, leveled to −20 dBFS like the voices
  of `llmctl voice`, the first 15 s used) and stays the reference however
  often the text is spoken again. Right after a recording, *Or have a text
  spoken in this voice ›* under it opens the text with this chip chosen — the
  chip alone, behind *Type text*, went unseen. A quiet WebM from the phone at −38 dBFS came
  out at −20; a higher reference (151 Hz) gave a higher clone (174 Hz), a
  lower one (113 Hz) a lower one (111 Hz).
- *Describe …* (*Beschreiben …*): a few words — "Ältere Frau, warme, ruhige
  Stimme, etwas heiser" — and Qwen3-TTS VoiceDesign makes the voice. It reads
  English: "Alter Mann, tiefe Stimme" came out at 270 Hz, "Deep bass voice of
  an old man" at 87 Hz. So Gemma (the ✨ model) translates the description
  first, word for word ("An elderly man with a deep voice": 105 Hz) — asked to
  sum up pitch, pace and mood it added a "high pitch" to a radio presenter —
  and Darkroom keeps the translation in `voices.json`. The design speaks a
  sample sentence once, as a native speaker of the page's language, and the
  sample is cloned for the text: the next text, or the same one again, has the
  same voice and needs only the clone. A new description took 16–20 s, again
  under 1 s. An old man, an older woman, a girl of six and a radio presenter
  came out at 105, 195, 296 and 146 Hz, and the speech recognition read all
  four word for word.

*Make it sing* (*Singen lassen*) takes lyrics (up to 1200 characters), a
style (children's song, pop, ballad, schlager, rock, jazz), a voice (woman,
man, child) and a length (10 to 60 s, in steps of 10). *Make the song* has ACE-Step 1.5
XL Turbo make it through the image API's `/v1/audio/music` (~10 s; up to
1½ minutes right after ComfyUI started, while its models load); it plays
first, *Make another song* makes a new take. The job sings it in sections of
10 s — LTX makes 10 s a clip at most — each from the photo with the same
seed, cuts each clip to exactly its frames, joins them and puts the song as
it came underneath: 20 s of song came out 480 frames and 20.000 s, in 369 s
(*fast*, 416×544); 10 s *best* (832×1088) took 1444 s. A rest under a second
(an MP3's padding: 20 s read 20.04) is no section of its own. The card says
which section runs. Each section starts on the photo and — all but the last —
ends on it again (the photo also as a guide at its last frame, strength 0.7,
`"end_strength"` in `/v1/video/clips`), so the sections join without a jump:
the singer sings to about half a second before the join, then is back in the
photo's pose. Before 1.103.1 each section just started from the photo again,
and the head jumped at every join; going on from each section's last frame
instead joined smoothly but drifted — after 30 s it was another girl.
LTX hears the voice alone (the Talking workflow's *Singing voice
alone*): from the whole song the singer kept her mouth shut. Where the lyrics
end, the music plays on and the photo stops singing — ACE-Step sang four short
lines in about 12 of 20 s, so the page asks for about 3 lines per 10 s —
2 under 30 s, see below.
Songs under 30 s are made without ACE-Step's planning (`"plan": false`, the
language model that first lays the song out as audio codes): planned, half
the 20-s songs came back without any singing — the lyrics all there, ACE-Step
just played the music; unplanned, all 20 tries were sung, in 4 instead of 8 s.
From 30 s on it plans: 30 and 40 s were sung every time, 18 lines in 60 s
all of them. Still, listen to the song first: without singing, *Make another
song*.
*✨ Write lyrics* (*✨ Text schreiben*) has the language model of *✨ Expand*
write them: it sees the photo, takes a few words ("Oma's birthday") or none
(then the song is about the photo), and rhymes three lines per 10 s of the
chosen length (two under 30 s: unplanned, four lines in 20 s were sung, six
only in part) in [Verse] and [Chorus], for the chosen style — 2.5 s with the
model up, 13 s while it loads.

*Animate* names the sound: told nothing of it, LTX lets the people babble
words of no language — for the short wish "Lächeln und mit den Flügeln
schlagen" in all 6 seeds, the voice 99.9–100 % of the sound (HDemucs's vocals
against the whole). " Audio: soft background music and the natural sounds of
the scene." at its end took the voice out of 5 of 6 (one kept 36 %); asking for
silence instead ("The person is silent, mouth closed … no speech, no voice")
did it in 2 of 6, the words calling the voice up. The longer default text had
no voice either way (beach and man, 3 seeds each). A wish that has someone
speak, sing, call or whisper gets no such end. LTX hears the sound only in
English, in such an "Audio:" line: an eagle beating its wings and screaming,
described in German, came out silent; with the generic end, a hum of music;
with "Audio: … eagle scream, … flapping wings" loud wing beats (3 seeds of 3,
the scream itself in none). So ✨ ends an *Animate* text with an English
"Audio:" line naming what the wish wants heard (in German too, by an exception
in its system prompt: asked in the task alone, it wrote the line in German), and
a text with that line gets no generic end.

**Templates.** Next to each text field, *Templates* (*Vorlagen*) opens a library of
prompts (`darkroom_prompts.json`, ~70, each in German and English): weather and light, seasons, tidying
up, people, backgrounds, rooms, new scenes, video, and pictures to make
(product photo, postcard, birthday card, logo). The search goes through
title, keywords and text, with umlauts folded ("sun", "rain" and "sky" all
find *Sunny day*; on the German page "sonne", "regen" and "himmel" find
*Sonniger Tag*); without a search it shows the ones for
the chosen action. A tap puts the text in and switches to its action;
a `[placeholder]` is selected to type over — left standing, its words
count, the brackets are dropped.

Own ones: with text in the field, *Save* (*Speichern*) beside *Templates* keeps it
under a title, with the action and what it has set (*Expand*'s sides, a
style, *Keep shape*). They are kept on the server
(`~/.local/share/llmctl/darkroom/prompts.json`, up to 200), so the phone and
the desk see the same, and stand first under *Mine* (*Eigene*), as written,
in either language; × and a second tap deletes one. The second photo
(*picture 2*, *Animate*'s end frame) can be taken with the camera, too.

**A history per login.** Behind the server's Basic Auth, the vhost passes the
login on (`RequestHeader set X-Remote-User "%{REMOTE_USER}s"` in
`<Location /darkroom>`, see `deploy/vps-comfy-vhost.conf`; it overwrites a
header the browser sent). Then each login sees its own jobs, own templates and
notifications — another's job is not there (404), nor can it be taken as a
source picture. The page at 127.0.0.1 (no login) sees everything, and jobs
and templates from before have no owner and stay shared. Without the vhost
line all logins share one history, as before.

**Recipes.** A fifth group, *Recipes* (*Rezepte*), runs several actions one
after the other, each on the result of the one before: *Do up an old photo*
(restore → colorize → upscale), *Bring an old photo to life* (restore →
colorize → animate), *For printing* (faces → upscale), *Rescue a blurred
photo* (sharpen → upscale). Each step is a job of
its own that waits for the one before (`after`) and takes its result, brought
to its own size, when its turn comes — so each has its card (step 1/3 …), its
cancel and its time; a cancelled or failed step stops the rest, and the push
comes once, at the end. A damaged wedding photo: restored 57 s, coloured 22 s,
enlarged to 3044×4096 in 138 s.

**Several photos at once.** Choosing several pictures in the gallery (up to
20) puts them all in as source pictures, shown as a row: the action runs for
each, one job per picture in the queue (three photos coloured: three jobs,
the first running before the last was up). Not for *Paint over* (its marking
belongs to one picture), and without a second photo.

**Share from the gallery (Android).** Added to the home screen, Darkroom is a
share target: in the phone's gallery, photo(s) → Share → Darkroom. The
manifest's `share_target` posts them to `/darkroom/share`, the server keeps
them in an inbox for a day (`inbox/` beside the jobs) and sends the page on
with `#share=<ids>`, and the page takes them as source pictures — several as
for *several photos at once*. Apple offers no share target to web apps, so on
an iPhone it is the gallery button as before.

**Crop and turn.** *Crop · Turn* (*Zuschneiden · Drehen*) beside the source picture opens it
with a frame to drag by its middle and its corners, free or held to 1:1, 4:3,
3:4, 16:9 or 9:16, and quarter turns either way. *Straighten* (*Gerade
richten*), a slider from −15° to +15° in tenths, turns a picture that is a
little askew over a grid to line it up by, and cuts it to the largest box of
its shape without empty corners (2.5° keeps 94.6 % of each side). It is by
hand: an automatic guess from straight edges (OpenCV, Hough) found none in an
ice cave and took a picture frame for a 10° tilt. *Done* makes the cut-out the
source picture — in the browser, on a canvas, nothing goes to the server
until the job.

**Marking.** Two fingers zoom up to 8× and move the picture, one paints; with
the mouse the wheel zooms and the right button moves. The brush keeps its size
on the screen, so zoomed in it is finer. *Erase* (*Radieren*) takes away what
was painted too much; *Again* and a reload bring the marking back to work on.

**Erase with a marking.** *Erase* (*Entfernen*) needs none, but takes one: then
nothing changes elsewhere, the photo stays up to 2048 px a side, and of several
alike the marked one goes. The thing is named all the same. Tried on four
photos' things marked roughly — a man, a dog, one of several power poles, a far
walker —: named, all four were gone cleanly; without a name none of six ways
did all (Inpaint in the marking painted another man and another dog into it, a
red or coloured spot left or replaced the man). The model sees the spot with
its surroundings, and what it changed joined to the marking — a missed sleeve,
the shadow — is taken over too. 33–52 s.

**Nothing is lost.** Each action keeps its own text while another is looked
at. Texts, photos, the marked spot and the voice or song also survive a
reload — a phone throws a page in the background away on its own — for a day,
in the browser only (localStorage and IndexedDB). The phone's back button
closes what is open, topmost first, instead of leaving the page. When the
server restarts, after an update say, waiting jobs keep their place and the
one that ran starts anew, once; after a restart of the computer they wait
until ComfyUI runs.

**Short ways.** The 24 actions and recipes fill two screens of a phone, so
once one is chosen only it is shown, with its settings right below; *Other
action* (*Andere Aktion*) opens the list, and so does *Edit further*. Beside
the gallery and the camera a picture can come from the archive (*Aus dem
Archiv*), also as the second photo or a clip's end picture. In the viewer all
buttons are in sight, and *Show all* (*Alle zeigen*) lays the variants of a
request — pictures, clips or songs — or the steps of a recipe side by side,
each variant with its *Keep*. Keyboard and screen reader: a window that opens
takes the focus and gives it back, what lies under it cannot be reached, and
messages and finished jobs are announced.

**Favourites.** ☆ in the viewer stars a result: the history lists it beside
the newest 25; *☆ Favourites* (*Favoriten*) over the history shows only them.

**History and archive.** On a card a red **U** marks a job run *Uncensored*,
a grey *2/4* its variant, *Schritt 1/3* (*Step*) its step of a recipe.
Nothing is deleted but by hand (🗑 in the viewer, *Select* in the archive, or
*Keep* among variants), and then it goes to the trash first. The history on the page shows the newest 25 jobs, the
starred ones and those still waiting or running; *Archive · n* (*Archiv*)
below it opens all of them as a grid by month, searched on the server — words
in the wish, the action's or the model's name — and filtered by time (today,
7 or 30 days, this year, a period), by action (chips with their counts under
the other filters), pictures, videos or music, favourites and failures, 60 at a
time.
It says what the whole archive takes on disk. The server reads a job.json
again only when it changed and counts a job's size once, so a long archive
stays quick.

**Select, trash, music.** *Select* (*Auswählen*) in the archive, or a tile held
for a while, chooses several: *All* takes everything the filters found, *Save*
hands up to ten to the phone's share sheet and else makes one ZIP, then there
are *Favourite* and *Delete*. What is deleted, there or in the viewer, lies in
the trash (*Papierkorb*, `trash/` beside `jobs/`) for 30 days, with an *Undo*
right after; from there it is restored as it was or deleted for good. Its room
on the disk is free only then. A piece of music shows its waveform on a colour
of its style, with name and length (∞: a loop), and plays from its tile.

**Again.** *Again* (*Nochmal*) in the viewer — also for a failed job — fills
the form as the job ran: its picture (the one it started from, not the
result) and a second one, the action, the wish, *Fast*/*Thorough*, the
model, *Uncensored*, the style, the sides, *Keep shape*, the number of
variants, a clip's length, *Paint over*'s marked spot, *Make it talk*'s
voice and *Make it sing*'s song with its lyrics, style, voice and length;
*Generate*'s text, model, format and length. Change a little, or tap *Go*
as it is: each run draws a new seed. Jobs from before 1.104 do not know
*Keep shape* nor a song's lyrics and settings; there the form keeps what
it had. Of a recipe it takes the one step.

**Expand a short wish.** A few words often do little — "Als Almhütte" put
mountains in the window, "rot" on a marked shirt made it white. *✨ Expand*
(*✨ Ausbauen*) under the text field sends the photo, the marked spot (drawn in
red) and the words to a language model that writes the wish out in full, in
the page's language, into the text field: read it, change it, then go; *Undo*
brings the short text back. The button stands there from the start: with the
field empty *Animate*, *Redesign*, *Expand*, *Copy pose*, *As artwork*,
*Colorize*, *Make it talk* and *Make it sing* get a suggestion made from the
photo; elsewhere it is grey and says what it needs. *Erase* and *Cut out* have
none, they only name a thing. "rot" became "Ein rotes T-Shirt aus leichter
Baumwolle, das den Oberkörper des Mannes vollständig bedeckt" and the shirt red,
the cabin got old-wood walls, floor boards and a sheepskin, "Hawaii" a Hawaiian
shirt. Tried on six wishes: Gemma-4 26B-A4B (`gemma-moe`) got them right, up in
9 s, 2–3 s an answer; Qwen3-VL-8B made "rot" a black shirt, Qwen3.6-35B-A3B
"Hawaii" a hibiscus flower on the chest. The model runs on a slot of its own
(`LLMCTL_DARKROOM_EXPAND_SLOT`, 4; `LLMCTL_DARKROOM_EXPAND_MODEL`), started
with `--mmproj --no-reasoning` in the background as soon as the text field is
entered (so the 9 s are over by the time the wish is typed; kept running
always it would hold 30 GB that FLUX.2 dev or an LLM at the desk need) —
not with less than 32 GiB free or another model on the slot — and stopped after 30 idle minutes,
or when *Find flaws* needs the room for flash — also when an earlier run of
the service started it (a check failed for want of 84 GiB while it held 29). For *Redesign*, *Paint over*,
*Edit*, *Copy pose*, *Expand*, *Animate* and *Create*. For *Animate* it writes
what moves, the faces and what is heard ("sie winkt und lacht": the girl on the
beach waves and laughs, the waves roll in, her laughter and the surf are heard),
3.6 s. For *Make it talk*, *Make it sing* and *Colorize* it works with nothing
typed as well, from the photo alone: how the person speaks or sings
("ganz gefühlvoll": a soft, moved face, the head tilted a little, relaxed
shoulders — expression, gaze, head and shoulders, never the words), and for
*Colorize* a list of things with their colours, in English whatever the page's
language, the only language Qwen-Image Colorize reads ("blue sky, green grass,
brown wooden barn, red dress" from a grey farm photo and "das Kleid rot"). A
wish for talking or singing no longer replaces the action's own prompt ("The
person speaks the words clearly and naturally, lips moving exactly with the
voice, …"): it follows it, and the prompt's "The camera holds still" goes only
when the wish names the camera. Tried with one photo, 5 s of speech and one
seed: the wish alone ("ganz gefühlvoll") kept the mouth shut throughout — also
with "Lips move exactly with the voice." after it, also spelled out by ✨ —
while after the prompt it talked as without a wish, the spelled-out one with
the head tilted as written. *Make it talk*'s typed words have
*✨ Suggest words* (*✨ Text vorschlagen*), as the lyrics have *✨ Write lyrics*:
the words to say, from a few ("Oma, Geburtstag": "Alles Liebe zum Geburtstag,
liebe Oma! Ich wünsche dir einen wunderschönen Tag und ganz viel Gesundheit.
Hab dich lieb!") or about the photo alone, at most 150 characters, cut at a
sentence. With neither a photo nor a wish, lyrics and words take a cheerful
general theme — asked about a photo it did not have, the model asked back for
it, into the text field. Whether the model is up already the page asks first: only when it is
not does it say the model is starting — describing a photo takes a few seconds
too, and the notice came every time.

**Variants, cancel, zoom.** Where one's own words steer the result
(*Edit*, *Paint over*, *Erase*, *Expand*, *Copy pose*, *Redesign*,
*As artwork*), *Variants* (*Varianten*) 1–3 makes as many jobs, each with a seed of
its own and a card of its own (marked 1/3, 2/3 …; in the viewer ‹ › go
from one to the next, and *Keep* keeps the one shown and puts the others in the trash): the same sunset on the beach came out once
with the sun hidden, once with it on the horizon and its glitter on the
sand, 21 and 17 s. A waiting or running job has *Cancel* (*Abbrechen*): one that waits
is crossed out, one that runs has ComfyUI's workflow interrupted — it
stopped after 1 to 4 s (the step it was in) and the next job ran on at
once. *Find flaws* cannot stop flash mid-answer; its answer is dropped and
flash stopped as usual. In the viewer two fingers zoom up to 4×, one finger
then moves the picture, a double tap zooms in 2.5× or back out (the wheel on
a desk); the slider and the boxes keep their size on screen.

**Notifications.** *Notify me when done* (*Benachrichtigen, wenn fertig*) subscribes the device
to Web Push: when a job ends, the server sends "Done: Edit · 62 s" ("Fertig:
Ändern · 62 s" to a German page) or what went wrong, and a tap opens it. Not for a cancelled job, nor for a
device whose page is being looked at — the page sends its device id with
each request while it is visible (`X-Darkroom-Device`). `webpush.py` encrypts
the message for the browser (RFC 8291) and signs it with VAPID (RFC 8292),
with `cryptography` — no push library, no service in between; the key is
made on first use (`~/.local/share/llmctl/darkroom/vapid.pem`), the
subscriptions are in `push.json` beside it, and one the push service calls
gone (404/410) is dropped. Tested against Mozilla's push service: the
message arrived 3 s after the job and decrypted. On an iPhone, Web Push needs
the page added to the home screen and opened from there; the switch says so.

**Find flaws.** Every picture a model made or changed — not a clip, not one
cut out on transparency — has *Find flaws* (*Fehler suchen*) in the viewer
(the knight from *Copy pose*: fused gauntlet fingers, found in 129 s): the image API's check from `/repair`. The
vision model (flash, `--mmproj`) and Inpaint do not fit together, so the job
has ComfyUI let go of its models, starts flash on the vision slot, checks,
and stops it again — unless it was running before. The page starts ComfyUI
with `--vision $LLMCTL_DARKROOM_VISION_SLOT` (2, as preset `comfy-remote`; 0
for none); a ComfyUI started without it says so. The flaws come as numbered
boxes over the picture and a list to tick, each with its fix to edit;
*Repair* (*Reparieren*) repaints the ticked ones with Inpaint Crop (Turbo or, *Thorough*,
14 steps), boxes whose crops meet in one run, the others one after the other,
the prompt made from the picture's and the fixes — as `/repair` does. A
check took 166 s (flash up 40 s, the check 116 s, down 8 s): on old hands
knitting it found a missing little finger and a "garbled" temple of the
folded glasses — the second healthy, which is why the list is there to
untick. Turbo (53 s, two runs) left a white fleck at the finger; *Thorough*
(134 s) made two clean curled fingers. A spot of one's own goes through
*Edit further* (*Weiter bearbeiten*) → *Paint over*. `/repair` stays, for the desk.

**Edits at 1 MP.** Qwen-Image Edit works at the picture's own size, and its
time grows faster than the pixels: a rainy street made sunny took 151 s at
1.6 MP, 62 s at 1.0 MP and 33 s at 0.7 MP (Turbo, warm). 1.0 MP was as sharp
as 1.6; at 0.7 MP it was softer and the framing shifted. *Edit*, *Erase*
and *Restore* bring the photo to 1 MP first.

*Erase* is an instruction edit, not Inpaint: a mask in the shape of a
person, SAM 3's, had another person painted into it (both Inpaint Crop
variants); told to remove her, Qwen-Image Edit filled in beach and waves —
in German as well as in English. The page sends, in its language, "Remove …
completely from the photo, so that nothing of it is left, and fill the spot
with what is behind it": told only "Entferne Teile einer Person mit Lampe am
linken Bildrand aus dem Foto", the model drew the half-seen person whole, at
both of two seeds; the longer sentence, in German or English, took her away
at both, and the help's power lines went as before. A result can be taken on
(*Edit further*): coloured, then enlarged.

**A service of its own.** The image API belongs to the ComfyUI slot and goes
with it; the page must not, or it could not start ComfyUI. `llmctl darkroom
enable` makes it a user service (`llmctl-darkroom.service`, port 8190, at every
login) with a tunnel of its own to the tunnel host (→ its localhost:18190;
`deploy/vps-comfy-vhost.conf` routes `/darkroom` there, and the old `/fotos`,
behind the same Basic Auth). The page shows whether ComfyUI runs, starts it (`llmctl start comfy 9
--proxy`, `LLMCTL_DARKROOM_SLOT`/`LLMCTL_DARKROOM_MODEL`) and stops it to free the
memory. With less than 40 GiB free — an LLM like `flash` beside it — it says
so and starts only on *Start anyway* (*Trotzdem starten*): Qwen-Image takes 25–30 GB while it
works, LTX-2.5 over 40. After 15 minutes without a job it has ComfyUI unload its models.

**Open files.** ROCm holds a dmabuf file descriptor for every block of GPU
memory. After a few models in one ComfyUI session — this test series went
through seven — it held 1622, and with the default limit of 1024 it failed:
"HIP kernel launch failed: out of memory" with 82 GiB free, then "Too many
open files" on every request. llmctl now starts ComfyUI with the soft limit
raised to the hard one.

**Jobs run on the server.** The phone sends the picture once — scaled to
2560 px in the browser, turned upright by its EXIF, iPhone HEIC as JPEG — and
the server queues it, one at a time, sends it to the image API and keeps the
result in `~/.local/share/llmctl/darkroom/jobs/` (all of them, until deleted). A locked screen
or a lost connection costs nothing: the page finds the result in its list
when it comes back. Results come as JPEG (quality 92), cut-outs as PNG.

**The tunnel's key.** A service has no ssh agent, so the tunnel logs in with
a key of its own without a passphrase (`~/.config/llmctl/darkroom_tunnel_key`),
and the tunnel host restricts it to that one forward — `llmctl darkroom key`
prints the line for its `authorized_keys`:

```
restrict,port-forwarding,permitlisten="localhost:18190",command="/bin/false" ssh-ed25519 AAAA… llmctl-darkroom@host
```

Setting it up: `llmctl darkroom enable`, the line from `llmctl darkroom key` into
the tunnel host's `~/.ssh/authorized_keys`, the vhost's `/darkroom` lines, and
`loginctl enable-linger $USER` for it to run before anyone logs in.
`llmctl darkroom status` shows service, page, tunnel and jobs; `darkroom disable`
stops it. The key made under the old name keeps working: it moves with the
rest, and its line in `authorized_keys` stays as it is.

### Which model for a picture

The text-to-image models side by side, one session, the machine to itself,
1024×1024, seed 42, each model's own workflow: a red fox in snow at morning
light, an old fisherman's portrait at a harbour, and a shop sign reading
"Bäckerei Sonnenschein – frisch seit 1952". Times are per image; the fox
includes loading the model.

| Model | Fox | Fisherman | Sign | Spelling of the sign | Look |
| --- | --- | --- | --- | --- | --- |
| FLUX.2 klein 9B | 40 s | 20 s | 41 s | "Sonnenschin" | vivid, warm light, a little polished |
| FLUX.2 dev Turbo | 170 s | 149 s | 157 s | right | close to dev; coloured specks on the fisherman's cap |
| FLUX.2 dev | 305 s | 288 s | 302 s | right | the best light and the sharpest faces |
| Qwen-Image 2.1 Turbo | 36 s | 17 s | 36 s | unreadable | grainy, darker, documentary |
| Qwen-Image 2.1 | 52 s | 51 s | 51 s | right | clean, flat light, bare backgrounds |
| Qwen-Image 2.1 Heretic | 57 s | 51 s | 57 s | right ("frischseit" tight) | as Qwen-Image for these prompts |
| Z-Image Turbo | 29 s | 18 s | 30 s | "Sonnenschen" | the most natural photographs, fine skin, soft background |
| Z-Image (base) | 109 s | 106 s | 106 s | "Sonnensschin" | like Turbo, less polished; far more variety between seeds, follows a style |

- **Photographs, fast:** Z-Image Turbo — the best look per second here.
- **Variety, styles, negative prompts:** Z-Image base — four seeds, four
  different pictures, where Turbo repeats itself.
- **The best picture, time no matter:** FLUX.2 dev, five minutes an image.
- **Text in the picture, German with umlauts:** Qwen-Image 2.1 at 14 steps
  (51 s) or FLUX.2 dev; Z-Image and klein drop a letter, Qwen-Image Turbo's
  4-step LoRA breaks the lettering altogether.
- **Editing, control, inpainting, colouring, details:** Qwen-Image 2.1 — the
  ControlNet, Inpaint, Detailer and Colorize workflows are built on it.

### The image API (`--proxy`)

`llmctl start comfy 9 --proxy` also starts `images_server.py` on the slot's
proxy port (:8089): OpenAI's image API, so an agent makes and edits images
without knowing a ComfyUI workflow.

```python
from openai import OpenAI
img = OpenAI(base_url="http://localhost:8089/v1", api_key="-", timeout=3600, max_retries=0)
r = img.images.generate(model="flux2-klein-9b", prompt="Ein roter Leuchtturm bei Sonnenuntergang",
                        size="1024x768", extra_body={"seed": 42})
png = base64.b64decode(r.data[0].b64_json)
r = img.images.edit(model="flux2-klein-9b", image=open("turm.png", "rb"),
                    prompt="Mache den Leuchtturm blau-weiß gestreift")
```

- **Models are the bundled workflows**, named after them: `flux2-klein-9b`,
  `flux2-klein-9b-nsfw`, `flux2-dev`, `flux2-dev-turbo`, `flux2-dev-nsfw`,
  `qwen-image-21`, `qwen-image-21-heretic`, `qwen-image-21-turbo`,
  `qwen-image-21-heretic-turbo` for generations and edits, `z-image-turbo`
  for generations,
  `qwen-image-21-control`, `qwen-image-21-canny-control`,
  `qwen-image-21-pose-control`, `qwen-image-21-depth-control`,
  `qwen-image-21-colorize` and
  `qwen-image-21-inpaint`, `qwen-image-21-outpaint` (256 px left and right)
  and `qwen-image-21-background-removal` for edits (each also as `…-turbo`)
  (the image is the control image, the photo or the picture to inpaint —
  transparent where to redraw, as OpenAI's edits take a mask),
  `qwen-image-21-detailer` for edits (faces and hands; its own prompts, no
  Turbo), and `seedvr2-7b-upscale` for edits (4× upscaling, no prompt). `GET /v1/models`
  lists those whose model files ComfyUI has, with the endpoints each serves.
  Without `model`, it is klein.
- **What a request sets:** `prompt`, `size` (generations; `WxH` rounded to 16,
  256–2048, or `auto` for the workflow's own), `n` (1–8, one after another),
  `seed` (not in OpenAI's API; the response names the one used, so a result
  can be made again) and `response_format` (`b64_json`, or `url` — a ComfyUI
  `/view` link, valid until ComfyUI restarts). Always PNG. Edits take one
  image per reference the workflow has (klein 1, dev and Qwen-Image 2), as
  `image`/`image[]` form fields or as data URLs in a JSON `images` list;
  fewer are fine — the unused references drop out of the workflow. An edit's
  size follows its first image unless `size` names one.
- **Extra fields for the ControlNet workflows** (#19), so an agent steers them
  as finely as the UI; `GET /v1/models` names the ones each model takes under
  `parameters`, and a workflow refuses a field it has no use for:
  - `mask` (Inpaint): a PNG the size of the image, transparent where to
    redraw — OpenAI's edits mask, as a form file or a data URL. It takes the
    place of the image's own transparency, so the image can stay a plain photo.
  - `strength` (all Qwen-Image 2.1 ControlNet workflows, 0–2): how closely the
    result follows the control image; the workflows use 0.5 (Control) and 1.
    For Canny at 0.3 a watercolour of the photo keeps only its layout, at 1.0
    every edge.
  - `boxes` (Inpaint): instead of a mask, rectangles `[x1, y1, x2, y2]` in the
    image's pixels, each grown by `margin` (16 px by default) — what
    `/v1/images/check` returns.
  - `select` (Inpaint): instead of a mask, a few English words — `"the floor
    lamp"`, `"hair"` — and SAM 3 outlines every match; the mask is their
    outline grown by `margin` (64 px by default here: at 16 the repaint kept
    the outline's shape, a lamp asked to become a plant came back a lamp).
    `POST /v1/images/select` with `image` and `prompt` answers with the
    `segments` alone, a `box` and the `share` of the picture for each — places
    for `boxes`. See *Text to mask* below.
  - `pad` (Outpaint): pixels to add, one number for every side or
    `{"left", "top", "right", "bottom", "feathering"}` (steps of 8, up to
    2048; feathering 40 by default).

  ```python
  r = img.images.edit(model="qwen-image-21-inpaint-turbo", image=open("tisch.png", "rb"),
                      mask=open("maske.png", "rb"), prompt="ein Stück Schokoladenkuchen")
  r = img.images.edit(model="qwen-image-21-outpaint-turbo", image=open("tisch.png", "rb"),
                      prompt="Küche mit Hängelampen", extra_body={"pad": {"top": 256}})
  ```
- **Checking a picture for artifacts** (#23): `POST /v1/images/check` with one
  `image` (and the `prompt` it was made from, which helps) asks a vision model
  for the flaws in it — extra fingers, melted faces, ghosted objects, garbled
  text — and answers with `artifacts`: an `id`, what is wrong, a `fix` (what
  the place should show, a prompt to repaint it) and a `box` in pixels, ready
  for `boxes`. A flaw whose box covers more than `max_area` of the picture
  (a share, 0.4 by default) comes as a remark in `remarks` — with its box, to
  use by hand — since repainting that much tends to make new flaws; `0.05`
  keeps to small glitches. `"preview": true` adds the picture with the
  numbered boxes drawn in. The vision model is a slot of its own: start the
  image API with `--vision SLOT` (`llmctl start comfy 9 --proxy --vision 2`)
  and that slot with `llmctl start flash 2 --mmproj`.

  ```python
  import requests
  c = requests.post("http://localhost:8089/v1/images/check", timeout=3600,
                    files={"image": open("bild.png", "rb")}, data={"prompt": prompt}).json()
  pick = [a for a in c["artifacts"] if a["id"] in (1, 3)]
  r = img.images.edit(model="qwen-image-21-inpaint-crop-turbo", image=open("bild.png", "rb"),
                      prompt=prompt + ". " + "; ".join(a["fix"] for a in pick),
                      extra_body={"boxes": [a["box"] for a in pick]})
  ```

  Measured on 24 Qwen-Image images with hand-judged flaws (22 flawed, 2 clean):
  flash finds 18 of the 22 at least partly (13 fully), puts 3 at the wrong
  place, misses 1, and flags one of the two clean images; ~40 s per image
  (7–170 s). Qwen3-VL-8B found 1 of 22; Qwen3.8-27B was no better than flash
  and ten times slower. So the check proposes and someone picks — repainting
  every box also repaints healthy places.

  **What repair is for:** small, local glitches in an otherwise good picture —
  a hand on a toothbrush, a guitar head, a milk jug, a doubled clock came out
  right in one go (26 s each with Inpaint Turbo). A picture that is flawed
  all over (a crowd of melted faces, tangled yoga bodies) has no sound
  surroundings to repaint from; there a new seed does better. Unattended,
  with every box: 9 of 21 pictures clearly better, 7 hardly changed, 2 worse
  (a cyclist lost his shorts, a new upside-down figure). Box size does not
  tell them apart — the harmful boxes held 10–13 % of the picture, good big
  repairs 10–29 %; `max_area` 0.05 would have spared both. flash (82 GiB) and the Inpaint
  workflow (~37 GiB of models: DiT, ControlNet, encoder) do not fit into the
  104 GiB together: check first, stop flash, then repair.

  **Repair on a crop** (#35): `qwen-image-21-inpaint-crop-turbo` (and
  `-crop`, `z-image-turbo-inpaint-crop`) use
  [ComfyUI-Inpaint-CropAndStitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch):
  the mask's box, 2.5 times as wide and high, is cut out, scaled to 1024²,
  repainted there and stitched back with a 32 px blended seam. The plain
  Inpaint workflows scale the whole picture to ~1 MP and send every pixel
  through the VAE — a 2048² photo came back at 1024² — the crop ones return
  the picture at its size, untouched outside the patch (on a 2048² piano
  photo every pixel away from the box was identical), and a small flaw gets
  the model's whole resolution. Inpaint Crop Turbo 27 s, Inpaint Crop 79 s.
  Context matters: at 1.5 times the box a face in profile came back frontal
  and a hand grew fingers; at 2.5 both held, and hands on piano keys and
  knitting came out sharper than from the whole picture. Z-Image Turbo on a
  crop did faces and the piano well, but made a hand on a coffee cup into
  glowing orange nails at every context — Qwen-Image is the one to use.
- **The repair page:** `http://localhost:8089/repair` does all of the above by
  hand. Drop in a picture (or pick one of ComfyUI's latest outputs), give the
  prompt it came from, press *Prüfen*: the flaws appear as numbered boxes over
  the picture, each with a checkbox and its `fix` text to edit. Boxes move,
  grow at their corner and go with ✕ or Delete; dragging on the picture adds
  one of your own. *Reparieren* repaints the ticked ones — the prompt is made
  from the picture's prompt and the fixes, and stays as you edit it — and
  shows the result beside the picture (hold it for the original). It uses
  Inpaint Crop Turbo by default: boxes whose crops overlap are repainted in
  one run, the others one after the other, each with its own fixes in the
  prompt (a prompt edited by hand goes to every run). The whole-picture
  Inpaint workflows stay in the list. *Stelle per Wort* adds boxes by name:
  SAM 3 finds what the words name ("the left hand" gives both hands — it
  knows things, not left and right), each match becomes a box to keep,
  move or drop, its fix left to write. *Nochmal*
  tries another seed, *Übernehmen & weiter* makes the result the picture to
  check again, *Herunterladen* saves it.

  The page starts and stops the vision model on request (*Vision starten*,
  *Vision stoppen*), since it and Inpaint do not fit together; starting first
  has ComfyUI let go of its models. That needs `--vision` as a slot number:
  the image API then calls `llmctl start flash N --mmproj` and `llmctl stop N`
  (`LLMCTL_VISION_MODEL` names another model). Nothing starts by itself. With
  `--host`, whoever reaches the page can press those buttons, as they can run
  workflows in ComfyUI.
- **The same in ComfyUI:** the workflow `Artifact Check (flash)` holds
  llmctl's own node *Artifact Check (llmctl)* (from `comfyui/nodes/`, linked
  into ComfyUI's `custom_nodes/` at every start). Load a picture, give its
  prompt, run: the node asks the image API's check and shows the picture with
  the numbered boxes, a report and the prompt for the repair. It also leaves
  the picture in `input/` as `artifacts_<hash>.png`, the flaws transparent.
  Load that file in `Qwen-Image 2.1 Inpaint` with *Ausschnitt* (and *Turbo*): the boxes are its mask,
  to edit in the MaskEditor (right-click the picture → *Open in MaskEditor*);
  paste the repair prompt and run. Its `vision` switch, *start if needed, stop
  after*, starts flash for the check (after unloading ComfyUI's models) and
  stops it afterwards, so the Inpaint run has the memory; *leave as is* (the
  default) touches nothing. The node reaches the image API through
  `LLMCTL_IMAGES_API`, which llmctl sets when it starts ComfyUI — so start it
  with `--proxy --vision SLOT`. The workflow is not served through the image
  API itself; after an install, `llmctl update comfy` adds it to the UI's list.
- **Results stay out of the gallery.** They go to ComfyUI's temp directory,
  not to `output/`; the caller has them.
- **Measured** at 1024×1024, the machine to itself, each including loading
  its model: Qwen-Image 2.1 51–77 s, an edit with one image 98 s, with two
  160 s; FLUX.2 dev 330 s, an edit with one image 630 s, with two ~20 min,
  FLUX.2 dev Turbo 137 s; SeedVR2 upscales 384 → 1536 px in 33 s.
  klein, beside a 70B and an 8B LLM with 37 GB free: 39–55 s, an edit 62 s —
  and once 350 s, when its ~33 GB met that memory and the system went into
  zram. The official `openai` Python client works unchanged.
- **Give the client time, and no retries.** The `openai` client gives up
  after 10 minutes and then sends the request again, twice — for FLUX.2 dev
  that is the same 20 minutes of work three times. Hence `timeout=3600,
  max_retries=0` above. The server waits up to an hour itself and stops the
  job in ComfyUI when that runs out.
- **The API format.** POST /prompt takes a workflow in ComfyUI's API format,
  which only its frontend can make from a saved one. `comfyui/api/` holds the
  bundled workflows in that format, made by `comfyui/export_api.py`: it opens
  the UI of a running ComfyUI in Chrome without a window and exports each
  workflow as "Export (API)" would. After changing a workflow, run it again
  (`comfyui/export_api.py 8009`) and commit what it writes; `make test` fails
  while a workflow has no API version.

## The tts backend (speech)

A models.conf entry with `_model_backend="tts"` (`speech` in the examples)
speaks: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 1.7B through llama.cpp,
behind `tts_server.py`, which answers the OpenAI speech API on the slot's server
port.

```bash
llmctl download speech        # GGUFs, VoiceDesign model, two voices (+ a venv, without ComfyUI)
llmctl start speech 5
curl -s localhost:8005/v1/audio/speech -H 'Content-Type: application/json' \
     -d '{"input": "Guten Morgen!", "voice": "frau"}' -o morgen.wav
```

- **API.** `POST /v1/audio/speech` takes `input` (up to 4096 characters),
  `voice`, `response_format` (`wav` or `pcm`: 24 kHz mono, 16 bit), `stream`
  and, as an extension, `language` (ISO 639-1: de, en, fr, es, it, pt, ru, zh,
  ja, ko). `GET /v1/audio/voices` lists the voices. `--lang` sets the slot's
  default (`de`); `--host` and `--clear-logs` apply too, nothing else.
- **Streaming.** As with OpenAI's API, the audio is sent as it is generated
  unless the request says `"stream": false` — the openai package expects that
  and sends no flag. A streamed `wav` has an unknown length in its header,
  which players read to the end, and `pcm` is raw. `"stream": false` returns one
  whole file, levelled to −20 dBFS. The text is spoken sentence by sentence, the first
  sentence on its own, so the first sound comes after that sentence: 1.0 s for
  a 16 s answer here, the rest generated at 1.7× real time, faster than it
  plays. Qwen3-TTS' vocoder works in windows of 72 frames (6 s), so a single
  long sentence arrives in 6 s pieces.
- **Variation.** Generation samples, so the same text sounds a little
  different each time, and so does how much the clone sounds like its
  reference: 0.78–0.89 by a speaker model (Resemblyzer) for one voice here,
  from draw to draw. The seed is therefore random by default. A request's
  `seed`, or the slot's `--seed N`, fixes it for output that must repeat.
  Measured and ruled out: a fixed seed keeps one draw for good (1234 happened
  to be a below-average one), and a "best seed per voice" does not carry over
  — the seeds best for one text were no better, or worse, for the next. The
  streaming engine is also only reproducible as a sequence: some state inside
  the server outlives a request: the same seed twice in a row gives two
  different draws, the same sequence after a restart the same audio again
  (measured on the PR build with its reseed fix and on v0.8.0 alike).
  Qwen3-TTS' cloning with the reference's transcript (ICL, PyTorch only) was
  no closer than the speaker embedding llama.cpp uses: 0.842 against 0.851.
  What helps is the reference itself: 10–15 s of clean speech. Replacing a
  7.6 s recording with a 21.6 s one raised the resemblance of its clones from
  0.866 to 0.898 (best draw 0.932).
- **Comparing two recordings** is worth measuring rather than guessing. A
  speaker model scores how close a clone comes to its reference; nothing of
  this belongs to llmctl, so it lives in a venv of its own:

  ```bash
  python3 -m venv ~/.cache/spk && ~/.cache/spk/bin/pip install \
      torch --index-url https://download.pytorch.org/whl/cpu
  ~/.cache/spk/bin/pip install resemblyzer soundfile
  ```

  Speak the same text with each voice (`curl … -o clone-<voice>.wav`), then:

  ```python
  import numpy as np
  from resemblyzer import VoiceEncoder, preprocess_wav
  enc = VoiceEncoder("cpu")
  ref = enc.embed_utterance(preprocess_wav("aufnahme.wav"))
  for f in ("clone-a.wav", "clone-b.wav"):
      print(f, float(np.dot(ref, enc.embed_utterance(preprocess_wav(f)))))
  ```

  Scores here: 0.85–0.93 for a clone of the speaker, 0.47–0.54 for a
  different voice. Take several draws per voice — one says little.
- **Chunking.** Each sentence is generated without the ones before it, so
  tone and pace can shift a little at sentence boundaries. `"chunking": false`
  (or the slot server's `--no-chunking`) speaks groups of sentences up to
  ~280 characters instead — smoother, but the first sound waits for the whole
  first group: 3.3 s instead of 1.5 s for two sentences here.
- **Engine.** Streaming needs llama-server with a `/tts` endpoint, which the
  ordinary llama-server has since llama.cpp v0.8.0 (PR #26603; `download
  llama` brings it). `tts_server.py` starts it as a child on a private port
  that dies with it; the model stays loaded (5.0 GiB with one slot of 4096
  tokens). Without it, llmctl falls back to `llama-tts`, run once per request:
  ~1.5 s of loading each time, no streaming, the model on the GPU only while
  it speaks. For comparison, the same model in PyTorch ran at 1.56× real time
  — slower than real time, bound by 90,000 kernel launches per sentence.
  Until 1.107.21 it ran on a build of the PR (patches/build-tts-server.sh);
  v0.8.0 against that build, 2026-11-01, two runs each: first sound 1.6–1.7 s
  (2.1–2.2 on the first request after a start), 1.6x real time, the same.
  v0.9.0 (2026-11-09) the same again: first sound 1.5–1.7 s, 1.6x real time;
  v1.0.0 (2026-11-14) too, 1.6–1.8 s and 1.6x.
  After a llama.cpp update, restart the speech slot: it runs the binary it
  started with.
- **Voices.** Qwen3-TTS Base speaks in the voice of a short reference recording,
  kept in `~/.local/share/llmctl/tts/voices/`, one file per voice, named by
  the file. The clone keeps the timbre and speaks accent-free German. Qwen3-TTS'
  own preset speakers (PyTorch CustomVoice) are English and Chinese speakers
  and keep their accent in German, so they are not used.

```bash
llmctl voice list
llmctl voice design erzaehler "Ein deutscher Muttersprachler um die sechzig, warme Stimme, ruhiges Erzähltempo, hochdeutsch ohne Akzent"
llmctl voice add ich ~/aufnahme.wav "meine eigene Stimme"
llmctl voice rm erzaehler
```

  `voice design` runs Qwen3-TTS VoiceDesign (PyTorch) once to speak a sample
  in the described voice, ~15 s. Where ComfyUI is set up it runs in ComfyUI's
  venv, with the `qwen_tts` its Qwen-TTS node ships as source — the same ROCm
  torch, not installed a second time (16 GB); the pip package `qwen-tts` would
  pin transformers 4.57 and break ComfyUI. Without ComfyUI, `download speech`
  builds a venv of its own under `~/.local/share/llmctl/tts/venv`, and `prune`
  offers it for deletion once ComfyUI's can take over; describe the speaker as a native speaker of the language, since
  the clone keeps any accent. `voice add` takes a recording of your own (wav,
  mp3 or flac); a few seconds of clean speech are enough.
- **Backing them up.** The voices live in `~/.local/share/llmctl/tts/voices/`
  and nowhere else (the two bundled ones aside), so a lost home directory means
  recording and designing them again. `llmctl voice export [FILE]` writes them
  all into one archive (default `~/llmctl-voices-<date>.tar.gz`), `llmctl voice
  import FILE` brings them back — existing voices of the same name stay unless
  `--force`.
- **Loudness.** A clone speaks as loud as its reference was recorded — a quiet
  recording measured 11 dB below the designed voices, and so did its clone.
  `voice add` and `voice design` therefore store every voice as mono 16-bit WAV
  at −20 dBFS RMS, and the speech server brings every answer to the same level
  (`--loudness`, −20 by default, `off` to disable) when it is not streamed.
  Both hold peaks below −1 dBFS, so a recording with strong plosives ends up a
  little quieter; a stream cannot be levelled, but clones of the stored voices
  land within a few dB of that level.

## Building blocks for a voice agent

llmctl does not contain an agent, but everything one needs to listen and speak:

| Step | Slot | Endpoint |
| --- | --- | --- |
| hear | `asr` (Qwen3-ASR 1.7B, `--mmproj --proxy`) | `POST :8086/v1/audio/transcriptions` |
| hear, live | `asr-live` (Nemotron 3.5 ASR on audio.cpp) | `POST :800N/v1/audio/transcriptions/live` |
| think | any LLM, e.g. `qwen-moe --proxy` | `POST :808N/v1/chat/completions` (`stream`) |
| speak | `speech` (Qwen3-TTS 1.7B) | `POST :8005/v1/audio/speech` (`stream`) |

`llmctl preset voice` starts the two speech slots (~10 GB together); add the
LLM to a preset of your own. All three listen on 127.0.0.1 without
authentication — an agent runs beside them, not across a network. The endpoints follow OpenAI's API, so its client
libraries work unchanged:

```python
from openai import OpenAI
asr = OpenAI(base_url="http://localhost:8086/v1", api_key="-")
tts = OpenAI(base_url="http://localhost:8005/v1", api_key="-")
text = asr.audio.transcriptions.create(model="asr", file=open("frage.wav", "rb")).text
with tts.audio.speech.with_streaming_response.create(
        model="qwen3-tts", voice="frau", input=answer, response_format="pcm") as r:
    for chunk in r.iter_bytes():          # 24 kHz mono s16le, as it is generated
        player.write(chunk)
```

- **Live speech recognition.** `asr-live` runs Nemotron 3.5 ASR (0.6B, 35
  languages, German found by itself) on [audio.cpp](https://github.com/0xShug0/audio.cpp),
  a ggml runtime for speech models, as backend `audiocpp`. It transcribes
  while the audio is still coming in: send raw 16 kHz mono s16le PCM as it is
  captured, in a chunked request body, and read the text as SSE deltas on the
  same connection —

  ```bash
  ffmpeg -f pulse -i default -ar 16000 -ac 1 -f s16le - |
    curl -sN -X POST -T - -H 'Expect:' 'http://127.0.0.1:8007/v1/audio/transcriptions/live?model=nemotron-asr-live'
  ```

  Measured on a 25 s German passage: first text after 1 s, a delta every
  320 ms, and the whole text 0.06 s after the last audio, where `asr` needs
  2.6 s once the recording is complete. A whole recording also works
  (`POST /v1/audio/transcriptions`, `model=nemotron-asr`, 0.34 s for 25 s). It
  is a little less exact than `asr`: three slips in that passage (a missing
  "Prozent", "vier, zwei" for "vier Komma zwei"), one in 22 s of free speech,
  and numbers stay words. ~2.4 GiB on the GPU. `llmctl download asr-live`
  clones audio.cpp at its newest release tag and builds it with Vulkan and only
  the model families `models.conf` names (85 s, 1.8 GB); when a newer release
  is out, `outdated` says so and `download asr-live` rebuilds at it
  (`--master`: at main; v0.9.4 is the fallback when GitHub cannot be asked).
  v0.9.4 against v0.9.3 (2026-11-09, two runs): the same transcripts, offline
  and live, at the same speed.
  New commits on main are only shown. The server takes its models from a JSON file llmctl writes
  per slot under `~/.local/state/llmctl/audiocpp/`.

  **When the speaker has finished** follows from the same stream: while
  someone talks, a delta arrives every 320 ms; when none has come for about
  700 ms, the utterance is over. audio.cpp's Silero VAD would say so directly,
  but its server does not deliver VAD over the live route yet (it waits for
  text and fails at the end), only its CLI does.

  Tried on audio.cpp and not taken: Qwen3-ASR (5.2 s for the passage, and its
  "streaming" only buffers) and Qwen3-TTS, which runs offline only — the
  passage above in 20.3 s with nothing before, where `speech` has the first
  sound after 3.5 s and all of it after 16.0 s.
- **Speech recognition.** Qwen3-ASR recognizes 30 languages including German
  and names the language. It writes "language German<asr_text>…" before the
  text; the proxy of the `asr` slot strips that and returns `language` as a
  field of its own (streamed: a `transcript.language` event first). Measured:
  a 7.6 s recording in 1.0 s, word for word. With `stream=true` the text comes
  as `transcript.text.delta` events. The recording has to be complete — cutting
  the microphone into utterances (voice activity detection) is the agent's job.
- **Latency.** From the end of an utterance: ~1 s to its text, then the LLM's
  time to its first sentence, then ~1 s to the first sound of that sentence.
  Feed the LLM's streamed answer to `/v1/audio/speech` sentence by sentence, or
  wait for the first sentence and send the rest as one request.
- **Round trip.** A German question spoken by a cloned voice and transcribed
  back came out identical, punctuation included.

## Building blocks for retrieval and memory

An agent that has to find something again — notes, documents, what was said
last week — needs two more slots beside its LLM:

| Step | Slot | Endpoint |
| --- | --- | --- |
| index and search | `embed` (Qwen3-Embedding 8B) | `POST :800N/v1/embeddings` |
| sort the hits | `rerank` (Qwen3-Reranker 0.6B) | `POST :800N/v1/rerank` |

`llmctl download embed` and `llmctl download rerank`, then start them on free slots
(`llmctl start embed 7`, `llmctl start rerank 8`) or add `"embed 7"` and
`"rerank 8"` to a preset. Neither generates text, so `env`, `bench` and
`probe-reasoning` leave them out, and `status` names the endpoint instead of
reasoning and drafting. Like the voice slots they have no authentication.

```python
from openai import OpenAI
import requests
emb = OpenAI(base_url="http://localhost:8007/v1", api_key="-")
docs = [...]                                                      # passages, as they are
query = "Instruct: Given a question, retrieve passages that answer it\nQuery: " + question
vectors = emb.embeddings.create(model="embed", input=docs + [query]).data  # 4096 dims
# ... nearest by cosine similarity, then the top 20 or so into the reranker:
hits = requests.post("http://localhost:8008/v1/rerank",
                     json={"query": question, "documents": top20}).json()["results"]
```

- **Queries carry an instruction, documents do not.** Qwen3-Embedding was
  trained that way; the instruction may be English whatever the language of
  the text.
- **Measured.** Three German questions against four unrelated passages: both
  slots put the right passage first every time, the reranker with scores of
  0.94–1.00 against ≤ 0.001 for the rest. 64 passages (8,200 tokens) embed in
  9.6 s (~850 tokens/s), rerank in 2.0 s. On the GPU: 11.9 GB and 2.6 GB.
- **Smaller.** `Qwen/Qwen3-Embedding-4B-GGUF` (Q8_0, 4.1 GB) roughly doubles
  the speed for a little retrieval quality: change the entry's `model` and
  `hf_includes`. Vectors from different models are not comparable — an index
  is rebuilt when the model changes.
- **One input, one batch.** A pooled input has to fit into one physical batch,
  so both entries set `-ub`/`-b` to the context size (8,192 tokens). Longer
  passages are refused; split them.

## LLM slots from the internet (`--tunnel`)

The way out this machine actually uses: a reverse SSH tunnel to a server with
Apache in front, as for ComfyUI (`deploy/vps-llm-tunnel-vhost.conf`). Any slot
but ComfyUI — llama, halogen, gufo, speech, audio.cpp — takes `--tunnel`:

```bash
umask 077 && openssl rand -hex 32 > ~/.config/llmctl/tokens   # once; one token per line
llmctl start qwen 1 --tunnel        # → https://llm.example.org/s1/v1  (OpenAI)
                                    #   https://llm.example.org/s1     (Anthropic)
```

- **Only the proxy goes out.** autossh opens port 1808N on the server
  (808N + `LLMCTL_TUNNEL_PORT_OFFSET`, 10000; ComfyUI's tunnel the same way) for the slot's proxy, apart from the ports
  here, which a server may use itself; the model server's own port never
  leaves the machine. llama
  slots get their proxy started for it, speech and audio.cpp get one too.
- **The token is the login.** The proxy runs in token mode: every request
  needs a token from `~/.config/llmctl/tokens`
  (`Authorization: Bearer …` from OpenAI clients, `x-api-key` from Anthropic
  ones such as Claude Code), only the API paths pass (`/v1/chat/completions`,
  `/v1/messages`, `/v1/models`, `/v1/embeddings`, `/v1/rerank`,
  `/v1/audio/speech`, `/v1/audio/transcriptions`, …), concurrent requests are
  capped, and image URLs are fetched by the proxy from public hosts only.
  llama-server checks the same tokens itself and runs `--no-webui --no-slots`.
  Generation is capped at 8192 tokens unless `--max-predict` says otherwise.
  audio.cpp's live route streams its upload, which the proxy reads whole — it
  stays local.
- **Tokens** live in `~/.config/llmctl/tokens`, one per line, `#` comments
  allowed, mode 0600 (enforced). Revoking one means deleting the line and
  restarting the slot. `llmctl env` picks up the first token, so the local
  workflow is unchanged.
- **Before autossh starts, one ssh login is tried.** A key the agent cannot
  sign with (locked after a reboot) or a host that refuses is reported once,
  rather than autossh retrying it in a loop until a server with fail2ban or
  sshguard bans this machine.
- `status` shows the tunnel, `stop` ends it, `preset` reconciles it,
  `preset --repair` reopens it, `preset-save` records `--tunnel`.

## Models

Order and names follow `models.conf`; `llmctl list` prints the same set. All of
them are served by the Vulkan build — the ROCm build is opt-in per model
(`LLAMA_ROCM_BIN`) and is what `bench` compares against.

- **qwen-moe** — Qwen3.6-35B-A3B MoE uncensored, Q8_K_P, 64K ctx, mmproj available
- **qwen4-moe** — Qwen4-35B-A3B MoE (stock), unsloth Q8_0, 256K ctx, mmproj available; needs llama.cpp v1.1.1. Its 22 GB n-gram table is read from the SSD (`--lazy-mode on`, 21 GB less memory at the same speed), its own MTP head drafts two tokens (prose 47 / code 58 t/s against 44 plain); 63 GB at start. Reasoning effort low / high / xhigh. In the [coding test](#cc-coding-test-llmctl-eval) 80 against `flash`'s 96
- **qwen** — Qwen3.8-27B uncensored (HauhauCS), Q8_K_P, 64K ctx, mmproj available; drafts its own tokens from the MTP head in the GGUF (~2.1×), and runs `templates/qwen3.8-unc.jinja` for the uncensored system default. Replaced the 3.6-27B entry, which it supersedes outright
- **qwen-vl** — Qwen3-VL-8B vision-language uncensored, Q8_0, 8K ctx, mmproj available
- **muse** — Muse-Glimmer-1.5-30B uncensored (AtomicChat; Meta base, agentic), Q8_0, 128K ctx, mmproj available; needs llama.cpp v1.3.0. Drafted by its own DFlash2 drafter (prose 11 / code 22 t/s against 8). Thinks at length. In the [coding test](#cc-coding-test-llmctl-eval) 92 at ~340 s a task (one run) against `flash`'s 96 at 419 s
- **gemma** — Gemma-4-31B-it uncensored, Q8_0, 128K ctx (uncensored); vision via the stock repo's mmproj, drafted by gemma-4-E2B (~1.8×)
- **gemma-moe** — Gemma-4-26B-A4B-it MoE uncensored, Q8_0, 128K ctx (uncensored); vision via the stock repo's mmproj, no speculation (MoE)
- **minimax** — MiniMax-M2.7, UD-IQ3_S, 64K ctx
- **llama3.3** — Llama-3.3-70B-Instruct abliterated, Q6_K, 32K ctx; drafted by Llama-3.2-1B (~2.7×)
- **scout** — Llama 4 Scout (109B MoE, 17B active) uncensored: Nekotekina's Projected-Abliterated, made Q5_K_M here from its Q8_0; 64K ctx, vision via `--mmproj` (llama.cpp's own projector); prompts read 2.6–3.4× and written ~1.3× as fast as `llama3.3` (271–283 / 15.2 t/s for the abliterated v2 measured). Its German is almost clean, where mradermacher's abliterated v1 and v2 made typos in most answers; it answers everything a censored model tends to refuse but crude jokes
- **scout-orig** — the same Llama 4 Scout as Meta made it, i1-Q5_K_M: clean German, but it refuses and lectures
- **r1** — DeepSeek-R1-Distill-Llama-70B Uncensored v2 Unbiased Reasoner, i1-Q5_K_M, 128K ctx
- **mistral** — Mistral-Medium-3.5-128B, UD-Q5_K_XL, 32K ctx
- **mistral-nano** — Mistral 5 Nano (95B MoE, 7B active, preview) on the [loom backend](#the-loom-backend), unsloth UD-Q4_K_XL with MTP and vision, 256K ctx (1M via `--ctx 1048576`); prose 55–56 / code 77–79 t/s, ~63 GiB GTT; always thinks
- **diamond** — L3.3-70B Magnum Diamond, i1-Q5_K_M, 32K ctx; drafted by the same Llama-3.2-1B (~2.0×)
- **magnum** — Magnum-v4-72B, Q6_K, 32K ctx; a Qwen2.5-72B fulltune, drafted by Qwen2.5-1.5B-Instruct Q4_K_M (~2.0×)
- **qwen-gufo** — the same Qwen3.8-27B uncensored Q8 on the [gufo backend](#the-gufo-backend), DFlash2 draft, 64K per session (256K in preset `qwen-gufo-256k`), vision via `--mmproj`; prefill 30–55 % and code decoding ~2× faster than `qwen`
- **qwen4-halogen** — the same Qwen4-35B-A3B on [halogen](#qwen4-35b-a3b-on-halogen-qwen4-halogen) 0.23, ht4 (~4 bpw, 18.4 GB) with its n-gram table and draft head, 256K ctx, vision via `--mmproj`; prefill 3.3× and decoding 2.2× as fast as `qwen4-moe` (prose 97 / code 138 t/s), ~35 GiB in all. Coding test 87 against 80
- **qwen-halogen** — Qwen3.8-27B stock (not uncensored) on [halogen](#qwen38-27b-on-halogen-qwen-halogen) 0.23, ht4 (~4 bpw, 12.8 GiB), MTP draft, 256K ctx, vision via `--mmproj`; prose 28.7 / code 52 t/s, prefill ~1.6× `qwen-gufo`, 45 GiB in all
- **flash** — Qwen3.8-Flash-Next 125B MoE on the [halogen backend](#the-halogen-backend), 4-bit `.hgn`, 256K ctx (512K with YaRN via `--ctx 524288`), vision via `--mmproj` (on in preset `flash`); ~82 GiB, other slots beside it only as they fit
- **flash-gufo** — the same Flash-Next on the [gufo backend](#the-gufo-backend), unsloth UD-Q4_K_XL (111 GB, its 26.8 GiB n-gram table read from the SSD), MTP, 2 × 128K, vision via `--mmproj`; ~94 GiB GTT. Kept to follow gufo: decoding ~35 % slower than `flash` (32 / 50 t/s prose / code against 50 / 72)
- **flash-gufo-unc** — the uncensored Flash-Next on gufo (vmlinux's Q4 Mix, 110 GB, MTP from jcbtc's CIRU Orca), otherwise as `flash-gufo`; refuses none of the borderline requests the others decline

- **embed** — Qwen3-Embedding-8B, Q8_0, 8K ctx; `/v1/embeddings` for [retrieval](#building-blocks-for-retrieval-and-memory)
- **rerank** — Qwen3-Reranker-0.6B, Q8_0, 8K ctx; `/v1/rerank`
- **asr-live** — Nemotron 3.5 ASR 0.6B, f16, on audio.cpp (backend `audiocpp`); [live speech recognition](#building-blocks-for-a-voice-agent)

Multimodal projectors are only loaded on an explicit `--mmproj`.

### Updating llmctl itself

`llmctl self-update` brings llmctl to its newest release (a `vX.Y.Z` tag on
GitHub; `--master` takes master instead, installed whenever asked, as its
version number stays the last release's until the next). Where it came from
decides how:

- run from a checkout (`make install-link`): the checkout is fast-forwarded to
  the release if it is behind, and that is all;
- installed with `make install`, which notes the checkout it was run from in
  `share/llmctl/source`: the checkout is fast-forwarded if it is behind the
  release, then `sudo make install` from it — so a checkout that is ahead of
  the release (your own commits) is installed as it is;
- installed without a checkout: the release's archive is downloaded and
  installed with `sudo make install`.

A checkout with uncommitted changes, or one that has diverged from the release,
is left alone. `--check` only tells what it would do. Afterwards it names the
steps that may apply (`update comfy`, `download llama`, `download asr-live`)
without running them. `outdated` lists llmctl first: the newest release and
the first lines of its notes, how far master is past it, and whether the
checkout is newer than the installed copy.

### What has a newer version

`llmctl outdated` asks, and changes nothing (exit 0: all current, 1: something
newer). Everything is measured against releases; `--master` measures llmctl,
the llama.cpp builds, audio.cpp and ComfyUI against master instead — what
`self-update --master`, `update llama --master`, `download asr-live --master`
and `update comfy --master` would bring — with the newest release beside it:

- **halogen**: the image tag in `models.conf` against the registry's newest,
  with the changelog headings in between;
- **Loom** against PyPI, and its model package against the package's repo on
  Hugging Face, with the commits in between;
- **llama.cpp**: the commit each installed llama-server reports in `--version`
  against the newest stable release (a `v` tag, e.g. v0.5.0) — at or past it
  is current; how far `master` has moved on is only shown;
- **ComfyUI** against its newest release tag (not master), and each custom node's pinned commit;
- **installed models against their Hugging Face repos, by content.** GGUFs and
  halogen through hf's own record of each file's SHA-256, taken at download.
  ComfyUI's models are read and hashed once — ~140 GB in 42 s here, four files
  at a time — and cached in `~/.local/state/llmctl/checksums.tsv` by size and
  mtime, so later runs take seconds; `--quick` compares size and the date of
  the repo's last change instead. The date is shown either way. Built models
  (`comfyui/sources.json`) come from a pinned revision and cannot drift.
  A model from Civitai is compared with the SHA-256 its public API gives for
  that file (no key sent); one from another host (download.pytorch.org) by
  the size and Last-Modified a HEAD request returns.

A changed model is fetched again by deleting it and running `download`.

### Watching for new versions

`outdated` ends with a *Watch* section from `comfyui/watch.conf`: for each model
family in use (LTX, Qwen-Image, Z-Image, FLUX, ACE-Step, TRELLIS, Stable Audio)
whether its author on Hugging Face has published a higher version than the one
in use — a new version is a new repo (`Lightricks/LTX-2.6`), which the checks
of the files in use would never see — and, for open issues that wait for a
ComfyUI template (an identity workflow for LTX-2.5 for #45, say), whether
ComfyUI's template list has it now. The LoRAs LTX-2.5 still lacks for #45 and
#46 (in/outpainting, canny/depth/pose, identity) are watched for as new repos.
A line in `watch.conf` adds a family, a repo or a template to wait for.

### Pruning what nothing names

`llmctl prune` lists what no longer belongs to anything, with its size on
disk and what deleting it would actually free, and deletes it after `yes` is
typed at a terminal (`--dry-run`, or no terminal: list only):

- a directory under the models directory no `models.conf` entry reaches into;
- inside one that an entry does reach, a `.gguf` no entry names — the further
  shards of a split GGUF count as named by its first, drafts named in
  `spec_args` count, halogen directories are left whole (the server mounts
  them), and so is the VoiceDesign model llmctl uses itself;
- ComfyUI models no installed workflow names (what `list` shows as such).

Never listed: a joined file's `X.gguf.parts.json` (see below), and the
joined file itself counts as named like any other. On btrfs, `prune` reports
what deleting would really free rather than the size of the files.

### Models split into byte parts

Some repos hold a large GGUF as plain byte parts — `X.gguf.part1of2`,
`X.gguf.part2of2` (mradermacher's Llama-3.3-70B Q6_K, for one) — which only
`cat` makes a model of. `download` handles them (`hf_parts.py`):

1. it fetches the parts, then reads each once and checks it against the
   SHA-256 the Hub keeps for it (its LFS hash);
2. joins them with `cat` — on btrfs a reflink, no second copy — and checks
   the size; a joined file already there is kept when its SHA-256 equals
   that of the parts in a row;
3. writes `X.gguf.parts.json` beside it: repo, revision, and each part's
   name, size and SHA-256, plus the joined file's;
4. deletes the parts, and what hf keeps about them in `.cache`.

From then on the companion stands for the parts. `download` does not fetch
them again while the Hub still has exactly those (`--exclude`); when the
Hub's hashes or sizes change, it fetches the new ones and joins anew.
`download --check` reports a joined file as the same on the Hub or changed,
from the companion — no local parts needed, no download. Without the Hub
(offline) the companion is trusted rather than fetching tens of GB.
gguf-split shards (`X-00001-of-00002.gguf`) are not parts: llama.cpp loads
those itself, and they stay as they are.

### Models made here from a bigger download

A repo may offer a model only too big — Nekotekina's Projected-Abliterated
Scout only as Q8_0 (106.7 GB) — and the entry names the file made from it
(`…-Q5_K_M.gguf`). `download` then fetches the repo's GGUF and, the named file
missing, quantizes it to the type the name carries with llama.cpp's
`llama-quantize --allow-requantize`, beside the llama-server in use
(`hf_parts.py derive`). The companion is the same `X.gguf.parts.json`: the
sources' names, sizes and SHA-256 in place of parts, and the recipe. So
`download` skips the sources while the Hub has them unchanged, `download
--check` and `outdated` report the file as made from files the same on the
Hub, and when they change, `download` fetches them and makes the file again.
The sources are deleted once the file is made.

### Kolibri-1

Aleph Alpha's **Kolibri-1** (`kolibri`; German and English, 78B total and
3.46B active per token, Apache-2.0) came into llama.cpp master with PR #30673
(2026-10-17) and into a release with v0.8.0; it runs on the ordinary build.
Before, it ran on ggml-org's prebuilt master build b11710, and before that on
a patched llama.cpp (836d571 + Hob-forge/Seraphiel102's MIT patch). v0.8.0
against b11710, 2026-11-01, two runs each: prefill 3 % lower (1207–1218 / 920–923
t/s at 6.6K / 26K against 1245–1251 / 945–948), decode the same (47.4–47.5),
the answers at temperature 0 worded differently, no worse (Faust's plot
muddled on both builds, in different places).

The Q8_0 is that patch's conversion, which spells two keys its own way: the
entry translates them with `--override-kv` (pre-tokenizer `kolibri1` → `qwen2`,
the same split; gating function 5 → upstream's sigmoid, 2, with the expert
bias). llama-bench takes no `--override-kv`, so `llmctl bench` skips such a
model and says to measure the server with `halogen_bench.py --url`. Against the
patched build, two runs each: prefill 1006–1072 / 1194–1202 / 902 t/s at
866 / 6.6K / 26K tokens (1059–1069 / 1126–1137 / 735–741), decode 46.4–46.5
(46.9–47.0), five answers at temperature 0 as sound.

Measured with Q8_0 (83.1 GB): prefill 1324 t/s (pp512), decode 50.1 t/s. On
six German prompts at reasoning `low`, against `llama3.3` (Llama 3.3 70B, the
German reference so far): German at least as good, more natural and concise;
both right on the trick question, the code and the table; both weak on how a
fridge works, Llama's answer physically wrong; 3–45 s an answer against 7–92 s
(~50 t/s against ~8). Qwen3.8-27B answered one of the six almost wholly in
English. Kolibri reasons in English.

## Architecture

- `llmctl` — Main entry point for all commands
- `proxy.py` — optional Flask proxy (`start --proxy`) that forwards requests to the local llama-server and optimizes prompts for caching; port and backend configurable via `LLM_PROXY_PORT` / `LLM_BACKEND_URL`. For halogen it also answers `/v1/messages` (`LLM_TRANSLATE_MESSAGES=1`), clamps token budgets (`LLM_MAX_TOKENS_CAP`) and waits longer (`LLM_PROXY_TIMEOUT`)
- `anthropic_compat.py` — the Messages ↔ Chat Completions translation `proxy.py` uses for backends without a Messages API
- `halogen_bench.py` — `bench` for halogen models: prefill and decode speed of a running slot
- `hf_parts.py` — joins models the Hub holds as byte parts (`*.partNofM`), checks them against its hashes and keeps those in `X.gguf.parts.json`
- `images_server.py` — OpenAI image API in front of a ComfyUI slot (`start comfy N --proxy`); `comfyui/export_api.py` makes the API-format workflows in `comfyui/api/` it runs
- `darkroom_server.py` — the Darkroom web server (`llmctl darkroom`, port 8190): the job queue in front of the image API, templates, cancelling, notifications, German and English; it serves `darkroom.html` (the phone page), `darkroom_prompts.json` (the template library) and the service worker
- `webpush.py` — Web Push for the Darkroom page without a library of its own: aes128gcm encryption (RFC 8291) and VAPID (RFC 8292) with `cryptography`
- `examples/models.conf` — Model definitions (paths, binaries, ROCm env vars); read from `~/.config/llmctl/`
- `examples/presets.conf` — Named configurations: which models run together, on which slots, with which flags (`llmctl preset <name>`)
- `templates/` — chat templates referenced from `models.conf` as `$SHARE_DIR/templates/…`
- `Makefile` — `install`, `install-link`, `uninstall`, `test`
- `tests/` — `smoke.sh` and `test_python.py`, see [Tests](#tests)
- `deploy/vps-llm-tunnel-vhost.conf` — Apache vhost on the server for tunnelled LLM slots (`/sN/`, the token as the login)
- `deploy/vps-comfy-vhost.conf` — Apache vhost on the server for ComfyUI, the image API and `/darkroom`, behind Basic Auth

## Tests

    make test                    # both suites
    tests/smoke.sh voice         # only the smoke cases whose name contains "voice"
    tests/test_python.py -k Loudness

Neither needs a GPU, a model or the network, and neither touches your
installation. `tests/smoke.sh` runs `llmctl` against a sandbox — its own
config, data, state and models directories through the `LLMCTL_*_DIR`
overrides, empty stand-ins for the model files `examples/models.conf` names, and
stub binaries on the `PATH` — and checks what each command prints: the command
lines `--print-cmd` builds for every backend, the options each backend refuses,
slots, presets, `env`, and voices from `add` to `export`/`import`.
`tests/test_python.py` covers the Python helpers' own rules: which models a
workflow needs, how text is split into pieces to speak, loudness levelling, the
streamed WAV header and the transcript clean-up in the proxy. A helper whose
imports (flask, numpy, requests) are missing is skipped, not failed.

What they cannot reach is everything that needs the real thing: a server that
starts and answers, a download, `update comfy`. `tests/setup_paths.sh` covers
the setup paths from nothing — ComfyUI (`download`, `update`, custom nodes,
an image through the API), the voice-design venv, the streaming speech build,
speech read back by asr — with only what setup builds in a scratch directory
(`SETUP_TEST_DIR`, default `/tmp/llmctl-setup-test`) and the real models, which
it never writes to. The two parts take ~17 GB each, one after the other, and
the machine to themselves.
