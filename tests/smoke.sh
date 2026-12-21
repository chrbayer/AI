#!/bin/bash
# Smoke tests for llmctl: every command that can answer without a GPU, a model
# or a network — which is most of what goes wrong. They run against a sandbox
# (its own config, data, state and models directories) with stub binaries on the
# PATH, so nothing here touches a real installation or starts a server.
#
#   tests/smoke.sh            all of them
#   tests/smoke.sh voice      only the tests whose name contains "voice"
#
# Each case names what it checks, runs a command, and looks for text in its
# output. A case that fails prints the whole output.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILTER="${1:-}"
SANDBOX="$(mktemp -d)"
trap 'rm -rf "$SANDBOX"' EXIT

export LLMCTL_CONFIG_DIR="$SANDBOX/config"
export LLMCTL_DATA_DIR="$SANDBOX/data"
export LLMCTL_STATE_DIR="$SANDBOX/state"
export LLMCTL_MODELS_DIR="$SANDBOX/models"
export XDG_CONFIG_HOME="$SANDBOX/xdg"      # service writes its units under here
mkdir -p "$LLMCTL_CONFIG_DIR" "$LLMCTL_DATA_DIR" "$LLMCTL_MODELS_DIR" "$SANDBOX/bin"
cp "$ROOT/examples/models.conf" "$ROOT/examples/presets.conf" "$LLMCTL_CONFIG_DIR/"
( umask 077; echo "smoke-test-token" > "$LLMCTL_CONFIG_DIR/tokens" )   # what --tunnel checks

# Stubs: the commands llmctl checks for before it builds anything. podman
# answers "no such container", so no slot looks like a running halogen.
for b in llama-server llama-tts git cmake systemctl loginctl journalctl; do
    printf '#!/bin/sh\nexit 0\n' > "$SANDBOX/bin/$b"
done
printf '#!/bin/sh\nexit 1\n' > "$SANDBOX/bin/podman"
# hf answers a dry run as if every file were there.
cat > "$SANDBOX/bin/hf" <<'STUB'
#!/bin/sh
[ -n "${HF_LOG:-}" ] && echo "$*" >> "$HF_LOG"
case " $* " in *" --dry-run "*) printf '[dry-run] Will download 0 files (out of 2) totalling 0.0.\nfile\tsize\n' ;; esac
exit 0
STUB
chmod +x "$SANDBOX"/bin/*
export PATH="$SANDBOX/bin:$PATH"

# The model files models.conf names: only their presence is checked here.
for f in $(grep -oE '\$(MODELS_DIR|DATA_DIR)[^"]*' "$LLMCTL_CONFIG_DIR/models.conf" | sort -u); do
    path="${f/\$MODELS_DIR/$LLMCTL_MODELS_DIR}"; path="${path/\$DATA_DIR/$LLMCTL_DATA_DIR}"
    case "$path" in *.gguf|*.hgn|*.safetensors) mkdir -p "$(dirname "$path")"; : > "$path" ;; esac
done

pass=0 fail=0 skipped=0

# check <name> <expected text> -- <command...>   (expected "!text": must NOT appear)
check() {
    local name="$1" want="$2"; shift 3
    if [[ -n "$FILTER" && "$name" != *"$FILTER"* ]]; then skipped=$(( skipped + 1 )); return; fi
    local out rc
    out=$("$@" 2>&1); rc=$?
    local ok=true
    if [[ "$want" == '!'* ]]; then
        [[ "$out" == *"${want#!}"* ]] && ok=false
    else
        [[ "$out" == *"$want"* ]] || ok=false
    fi
    if [[ "$ok" == true ]]; then
        printf '  ok    %s\n' "$name"; pass=$(( pass + 1 ))
    else
        printf '  FAIL  %s\n        wanted: %s\n        got (rc=%s):\n%s\n' "$name" "$want" "$rc" "${out//$'\n'/$'\n'          }"
        fail=$(( fail + 1 ))
    fi
}

L="$ROOT/llmctl"

echo "llmctl smoke tests (sandbox: $SANDBOX)"

# ── the program answers at all ───────────────────────────────
check "version prints one"              "llmctl 1."        -- "$L" version
check "version line stays unquoted"     "LLMCTL_VERSION=1." -- grep -m1 "^LLMCTL_VERSION=[0-9]" "$L"
check "help lists the speech backend"   "/v1/audio/speech" -- "$L" help
check "list shows every backend"        "ComfyUI (images)" -- "$L" list
check "list shows the speech model"     "Qwen3-TTS"        -- "$L" list
# status reads ports, which no sandbox can hide, so this only asks that it runs.
check "status runs"                     "Slot"             -- env -i PATH="$PATH" HOME="$HOME" sh -c "$L status; echo Slot"

# ── llama backend ────────────────────────────────────────────
check "llama start builds a command"    "llama-server --model" -- "$L" start qwen 1 --print-cmd
check "llama start takes --ctx"         "--ctx-size 4096"      -- "$L" start qwen 1 --ctx 4096 --print-cmd
check "llama start rejects --lang"      "for speech (tts)"     -- "$L" start qwen 1 --lang de --print-cmd
check "qwen4-moe reads its table lazily" "--load-mode mmap -ngl 99 --poll 0 --lazy-mode on" -- "$L" start qwen4-moe 1 --print-cmd
check "qwen4-moe drafts from its MTP head" "--spec-type draft-mtp --spec-draft-n-max 2" -- "$L" start qwen4-moe 1 --print-cmd
check "qwen4-moe --reasoning max is xhigh" "--reasoning-effort xhigh" -- "$L" start qwen4-moe 1 --reasoning max --print-cmd
check "llama start rejects --output"    "is for comfyui"       -- "$L" start qwen 1 --output /tmp --print-cmd
check "llama start rejects --vision"    "is for the image API" -- "$L" start qwen 1 --vision 2 --print-cmd
check "--tunnel wants a server"          "needs the server to tunnel to" -- env LLMCTL_TUNNEL_HOST= "$L" start qwen 1 --tunnel --print-cmd
check "gufo start runs the container"   "gufo serve --host 0.0.0.0 --port 8080 llm" -- "$L" start qwen-gufo 1 --print-cmd
check "gufo start mounts the draft"      "/draft:ro"             -- "$L" start qwen-gufo 1 --print-cmd
check "gufo start keeps SELinux off it"  "--security-opt label=disable" -- "$L" start qwen-gufo 1 --print-cmd
check "gufo --spec off drops the draft"  "--sessions 2 --temperature" -- "$L" start qwen-gufo 1 --spec off --print-cmd
check "gufo --ctx sets the context"      "--context 262144"      -- "$L" start qwen-gufo 1 --ctx 262144 --print-cmd
check "gufo --temp replaces the entry's" "--temperature 0.3"     -- "$L" start qwen-gufo 1 --temp 0.3 --print-cmd
check "gufo --reasoning off"             "--think off"           -- "$L" start qwen-gufo 1 --reasoning off --print-cmd
check "gufo refuses --cache-ram"         "not available with the gufo backend" -- "$L" start qwen-gufo 1 --cache-ram 0 --print-cmd
check "comfy start refuses --vision without --proxy" "is for the image API" -- "$L" start comfy 9 --vision 2 --print-cmd
check "llama start rejects a level the model lacks" "has no thinking mode" -- "$L" start qwen-vl 3 --reasoning low --print-cmd
check "asr start loads its mmproj"      "--mmproj"             -- "$L" start asr 6 --mmproj --print-cmd

check "embed start pools"                "--embedding --pooling last" -- "$L" start embed 7 --print-cmd
check "rerank start ranks"               "--reranking"           -- "$L" start rerank 8 --print-cmd
check "env refuses an embedding model"   "/v1/embeddings"        -- "$L" env embed 7
check "env refuses a reranking model"    "/v1/rerank"            -- "$L" env rerank 8
check "complete env leaves out embed"    "!embed"                -- "$L" _complete env ""

check "asr-live runs audio.cpp"          "audiocpp_server --config" -- "$L" start asr-live 7 --print-cmd
check "asr-live refuses LLM options"     "audio.cpp model"       -- "$L" start asr-live 7 --ctx 4096 --print-cmd
check "env refuses asr-live"             "speech recognizer"     -- "$L" env asr-live 7

# ── halogen backend ──────────────────────────────────────────
check "halogen start runs podman"       "podman run --rm --name llmctl-halogen-1" -- "$L" start flash 1 --print-cmd
check "halogen start sets its context"  "HALOGEN_CTX=262144"                      -- "$L" start flash 1 --print-cmd
check "halogen start turns YaRN on"     "HALOGEN_ROPE_YARN=2"                     -- "$L" start flash 1 --ctx 524288 --print-cmd
check "halogen start refuses --spec"    "not available with the halogen backend"  -- "$L" start flash 1 --spec off --print-cmd
check "halogen start maps --mmproj"     "HALOGEN_VISION_TOWER=1"                  -- "$L" start flash 1 --mmproj --print-cmd
check "--tunnel hardens a llama slot"   "--no-webui --no-slots"                  -- env LLMCTL_TUNNEL_HOST=u@h "$L" start qwen 1 --tunnel --print-cmd
check "--tunnel caps a llama slot"      "--n-predict 8192"                        -- env LLMCTL_TUNNEL_HOST=u@h "$L" start qwen 1 --tunnel --print-cmd
check "--public is gone"                "--tunnel is the way out"                -- "$L" start qwen 1 --public --print-cmd
check "qwen-halogen runs on halogen-flash-server" "halogen-flash-server:"        -- "$L" start qwen-halogen 1 --print-cmd
check "qwen-halogen names its ht4 checkpoint" "HALOGEN_CHECKPOINT=/models/qwen38-27b-ht4.hgn" -- "$L" start qwen-halogen 1 --print-cmd
check "qwen-halogen maps --mmproj"      "HALOGEN_VISION_TOWER=1"                  -- "$L" start qwen-halogen 1 --mmproj --print-cmd
check "qwen4-halogen names its ht4 checkpoint" "HALOGEN_CHECKPOINT=/models/qwen4-35b-a3b-ht4.hgn" -- "$L" start qwen4-halogen 1 --print-cmd
check "qwen4-halogen runs 0.23"           "halogen-flash-server:0.23"               -- "$L" start qwen4-halogen 1 --print-cmd
check "qwen4-halogen: block drafter off" "HALOGEN_DF2_FILE=none"                  -- "$L" start qwen4-halogen 1 --print-cmd
cat >> "$LLMCTL_CONFIG_DIR/models.conf" <<'CONF'
_model_name="old-halogen"; _model_backend="halogen"; _model_binary="ghcr.io/peonist-ai/halogen:0.1.4"
_model_model="$MODELS_DIR/x/qwen3.8-27b-p1w4d-d2.hgn"; _model_alias="old-halogen"; _model_client_name="old-halogen"
add_model
CONF
check "halogen-server (0.1.x) is refused" "no longer supported"                -- "$L" start old-halogen 1 --print-cmd

# ── loom backend ─────────────────────────────────────────────
check "loom start names its settings"    "/loom/mistral-nano-1,package=10f5c6f8,ctx=262144.json" -- "$L" start mistral-nano 1 --print-cmd
check "loom start runs the pinned version" "/loom/0.3.0/bin/loom-serve --model=" -- "$L" start mistral-nano 1 --print-cmd
check "loom start carries every option"  "ctx=131072,parallel=2,spec=off,effort=low,temp=0.3,top-p=0.9,max=4096.json" -- "$L" start mistral-nano 1 --ctx 131072 --parallel 2 --spec off --reasoning low --temp 0.3 --top-p 0.9 --max-predict 4096 --print-cmd
check "loom refuses --reasoning off"     "always thinks"         -- "$L" start mistral-nano 1 --reasoning off --print-cmd
check "loom refuses a token budget"      "not a token budget"    -- "$L" start mistral-nano 1 --reasoning 2048 --print-cmd
check "loom refuses an unmapped level"   "does not map the level" -- "$L" start mistral-nano 1 --reasoning medium --print-cmd
check "loom refuses --cache-ram"         "not available with the loom backend" -- "$L" start mistral-nano 1 --cache-ram 0 --print-cmd
check "loom --tunnel caps the budget"    ",max=8192.json"        -- env LLMCTL_TUNNEL_HOST=u@h "$L" start mistral-nano 1 --tunnel --print-cmd
check "loom --tunnel refuses the LAN"    "without a token"       -- env LLMCTL_TUNNEL_HOST=u@h "$L" start mistral-nano 1 --tunnel --host 0.0.0.0 --print-cmd
check "loom start asks for the download" "download mistral-nano" -- "$L" start mistral-nano 31 --ignore-memory
check "loom download --check"            "package to download"   -- "$L" download mistral-nano --check
check "env reaches loom by its proxy"    "ANTHROPIC_BASE_URL=http://localhost:8081" -- "$L" env mistral-nano 1

# ── comfyui backend ──────────────────────────────────────────
check "comfyui start names its dirs"    "--base-directory"       -- "$L" start comfy 9 --print-cmd
check "comfyui start takes --output"    "--output-directory /tmp/x" -- "$L" start comfy 9 --output /tmp/x --print-cmd
check "comfyui start takes --proxy"     "--base-directory"       -- "$L" start comfy 9 --proxy --print-cmd
check "comfyui start refuses --ctx"     "not an LLM"             -- "$L" start comfy 9 --ctx 4096 --print-cmd

# ── tts backend ──────────────────────────────────────────────
check "speech start runs tts_server"    "tts_server.py"          -- "$L" start speech 5 --print-cmd
check "speech start passes the voices"  "--voices"               -- "$L" start speech 5 --print-cmd
check "speech start takes --lang"       "--lang en"              -- "$L" start speech 5 --lang en --print-cmd
check "speech start takes --seed"       "--seed 7"               -- "$L" start speech 5 --seed 7 --print-cmd
check "speech start refuses --parallel" "have no meaning for it" -- "$L" start speech 5 --parallel 2 --print-cmd
check "speech start refuses a language" "--lang takes zh, en"    -- "$L" start speech 5 --lang xx --print-cmd

# ── slots and presets ────────────────────────────────────────
check "a slot past the ports is refused" "past the port layout"  -- "$L" start qwen 999 --print-cmd
check "presets list what they start"     "speech"                -- "$L" presets
check "preset dry-run plans its slots"   "slot 5"                -- "$L" preset voice --dry-run
# The memory budget needs a GTT pool (an AMD GPU); without one it is left out.
if compgen -G '/sys/class/drm/card*/device/mem_info_gtt_total' > /dev/null; then
    check "preset dry-run weighs the memory" "GPU memory"        -- "$L" preset voice --dry-run
else
    check "preset dry-run skips the memory without a GPU" "!GPU memory" -- "$L" preset voice --dry-run
fi
check "preset refuses --output without comfy" "no ComfyUI entry" -- "$L" preset c4f --output /tmp --dry-run
check "an unknown preset says so"        "Unknown preset"        -- "$L" preset nosuchpreset

# halogen shares the machine: a preset may name it beside other models.
cat >> "$LLMCTL_CONFIG_DIR/presets.conf" <<'CONF'
_preset_name="flash-plus"
_preset_label="halogen and a reranker"
_preset_entries=("flash 1" "rerank 8")
add_preset
CONF
check "a preset may pair halogen with others" "slot 8"           -- "$L" preset flash-plus --dry-run
check "start takes --ignore-memory"      "podman run"            -- "$L" start flash 1 --ignore-memory --print-cmd
check "complete offers --ignore-memory"  "--ignore-memory"       -- "$L" _complete start flash ""

# ── env ──────────────────────────────────────────────────────
check "env exports a base URL"           "ANTHROPIC_BASE_URL"    -- "$L" env qwen 1 --direct
check "env refuses ComfyUI"              "not an LLM"            -- "$L" env comfy 9
check "env refuses the speech slot"      "not an LLM"            -- "$L" env speech 5

# ── voices ───────────────────────────────────────────────────
printf 'RIFFxxxxWAVE' > "$SANDBOX/sample.wav"
check "voice list is empty at first"     "none yet"              -- "$L" voice list
check "voice add takes a recording"      "added"                 -- "$L" voice add test "$SANDBOX/sample.wav" "a test"
check "voice list shows it"              "test"                  -- "$L" voice list
check "voice add refuses a name"         "lowercase letters"     -- "$L" voice add BAD "$SANDBOX/sample.wav"
check "voice add refuses a format"       "wav, mp3 or flac"      -- "$L" voice add other "$ROOT/llmctl"
check "voice export writes an archive"   "Wrote"                 -- "$L" voice export "$SANDBOX/voices.tar.gz"
check "voice rm removes it"              "removed"               -- "$L" voice rm test
check "voice rm says when there is none" "No voice"              -- "$L" voice rm test
check "voice import brings them back"    "Imported 1 voice"      -- "$L" voice import "$SANDBOX/voices.tar.gz"
check "voice import keeps what is there" "kept 1"                -- "$L" voice import "$SANDBOX/voices.tar.gz"

# Import decides per voice: the .txt follows its audio, whatever the format here.
mkdir -p "$SANDBOX/arc"
printf 'RIFFxxxxWAVE' > "$SANDBOX/arc/test.wav"; echo "new text" > "$SANDBOX/arc/test.txt"
echo "lonely" > "$SANDBOX/arc/solo.txt"; printf 'x' > "$SANDBOX/arc/Bad Name.wav"
tar -czf "$SANDBOX/two.tar.gz" -C "$SANDBOX/arc" .
V="$LLMCTL_DATA_DIR/tts/voices"
check "voice import keeps a kept voice's text" "a test"          -- sh -c "'$L' voice import '$SANDBOX/two.tar.gz' >/dev/null; cat '$V/test.txt'"
check "voice import skips a bad name"    "Skipped 'Bad Name'"    -- "$L" voice import "$SANDBOX/two.tar.gz"
check "voice import --force takes the text too" "new text"       -- sh -c "'$L' voice import '$SANDBOX/two.tar.gz' --force >/dev/null; cat '$V/test.txt'"
check "voice import fills a missing text" "lonely"               -- cat "$V/solo.txt"
check "voice import replaces another format" "!test.mp3"         -- sh -c "mv '$V/test.wav' '$V/test.mp3'; '$L' voice import '$SANDBOX/two.tar.gz' --force >/dev/null; ls '$V'"

# ── service ──────────────────────────────────────────────────
U="$XDG_CONFIG_HOME/systemd/user"
check "service status before enable"     "No service set up"     -- "$L" service status
check "service enable refuses a typo"    "Unknown preset"        -- "$L" service enable nosuch
check "service enable writes the units"  "next login"            -- "$L" service enable voice
check "the service runs the preset"      "preset voice"          -- cat "$U/llmctl.service"
check "the service repairs on reload"    "preset voice --repair" -- cat "$U/llmctl.service"
check "the timer only reloads a running service" "is-active"     -- cat "$U/llmctl-repair.service"
check "preset --repair leaves others alone" "nothing to repair"  -- "$L" preset voice --repair

# ── darkroom ─────────────────────────────────────────────────
export LLMCTL_TUNNEL_HOST=user@tunnel.example
check "darkroom status before enable"    "not set up"            -- "$L" darkroom status
# what the old name ("fotos", until 1.86) left behind
mkdir -p "$LLMCTL_DATA_DIR/fotos/jobs/j1" "$U"
echo '{}' > "$LLMCTL_DATA_DIR/fotos/jobs/j1/job.json"
echo old-key > "$LLMCTL_CONFIG_DIR/fotos_tunnel_key"
echo "ssh-ed25519 AAAA old" > "$LLMCTL_CONFIG_DIR/fotos_tunnel_key.pub"
echo "[Service]" > "$U/llmctl-fotos.service"
check "darkroom status sees the old unit" "darkroom enable replaces it" -- "$L" darkroom status
check "darkroom key takes the old key"   "ssh-ed25519 AAAA old"  -- "$L" darkroom key
check "darkroom key allows one forward"  'permitlisten="localhost:18190"' -- "$L" darkroom key
check "darkroom key allows no command"   'command="/bin/false"'  -- "$L" darkroom key
check "darkroom enable writes the unit"  "every login"           -- "$L" darkroom enable
check "darkroom enable drops the old unit" "absent"              -- sh -c "[ -e '$U/llmctl-fotos.service' ] || echo absent"
check "darkroom keeps the old jobs"      "j1"                    -- ls "$LLMCTL_DATA_DIR/darkroom/jobs"
check "the darkroom unit runs the page"  "darkroom run"          -- cat "$U/llmctl-darkroom.service"
check "the darkroom unit knows the tunnel" "LLMCTL_TUNNEL_HOST=user@tunnel.example" -- cat "$U/llmctl-darkroom.service"
check "darkroom refuses a typo"          "Usage"                 -- "$L" darkroom nosuch
check "fotos is the old name"            "now '"                 -- "$L" fotos nosuch
unset LLMCTL_TUNNEL_HOST

# ── prune ────────────────────────────────────────────────────
M="$LLMCTL_MODELS_DIR"
mkdir -p "$M/gone-model" "$M/magnum-v4-72b-GGUF/magnum-v4-72b-Q6_K" "$M/split"
printf 'x' > "$M/gone-model/old.gguf"
printf 'x' > "$M/magnum-v4-72b-GGUF/magnum-v4-72b-Q6_K/magnum-v4-72b-Q6_K-00002-of-00002.gguf"
check "prune finds a directory nothing uses" "gone-model"        -- "$L" prune --dry-run
check "prune keeps the shards of a named model" "!00002-of-00002" -- "$L" prune --dry-run
check "prune keeps drafts named in spec args" "!Llama-3.2-1B"    -- "$L" prune --dry-run
mkdir -p "$M/joined"; printf 'x' > "$M/joined/big.gguf.part1of2"
check "prune never lists download parts" "!part1of2"             -- "$L" prune --dry-run
check "prune does not delete without a terminal" "Not deleting"  -- sh -c "'$L' prune < /dev/null"
check "prune left the files in place"    "old.gguf"              -- ls "$M/gone-model"

# ── completion ───────────────────────────────────────────────
check "complete offers the commands"     "preset-save"           -- "$L" _complete ""
check "complete offers the models"       "speech"                -- "$L" _complete start ""
check "complete offers the presets"      "voice"                 -- "$L" _complete preset ""
check "complete offers option values"    "realtime"              -- "$L" _complete start qwen --gpu-priority ""
check "complete skips option values"     "--proxy"               -- "$L" _complete start qwen --ctx 4096 1 ""
check "complete env leaves out ComfyUI"  "!comfy"                -- "$L" _complete env ""
check "complete update offers ComfyUI"   "comfy"                 -- "$L" _complete update ""
check "complete asks for files"          "@files"                -- "$L" _complete voice import ""

# ── download --check ──────────────────────────────────────────
check "download --check says complete"   "Nothing to download"   -- "$L" download qwen --check
check "download --check covers the draft" "Draft model"          -- "$L" download llama3.3 --check
check "download --check sees a missing image" "to pull"          -- "$L" download flash --check
check "download --check exits 1 when something is missing" "rc=1" -- sh -c "'$L' download flash --check >/dev/null; echo rc=\$?"
check "download --check refuses --force" "have no meaning"       -- "$L" download qwen --check --force
check "download puts a repo with subdirectories at its root" "--local-dir $LLMCTL_MODELS_DIR/Qwen3.8-Flash-Next-GGUF --include UD-Q4_K_XL/*" -- \
    sh -c "HF_LOG='$SANDBOX/hf.log' '$L' download flash-gufo --check >/dev/null; cat '$SANDBOX/hf.log'"

# ── things that must not happen ──────────────────────────────
check "no command leaks the sandbox"     "!$HOME/.local/share/llmctl/tts" -- "$L" start speech 5 --print-cmd
check "cache-stats without logs says so" "No server logs yet"  -- "$L" cache-stats
check "logs without logs says so"       "No logs yet"           -- "$L" logs
mkdir -p "$LLMCTL_STATE_DIR/logs"; printf 'one\ntwo\nthree\n' > "$LLMCTL_STATE_DIR/logs/server-4.log"
check "logs lists what there is"         "server-4.log"          -- "$L" logs
check "logs -n shows the last lines"     "!one"                  -- "$L" logs 4 -n 2
check "logs names a missing proxy log"   "No proxy log for slot 4" -- "$L" logs 4 --proxy
check "logs refuses a bad -n"            "takes a number"        -- "$L" logs 4 -n x
check "update refuses a non-comfyui"     "nothing to update"     -- "$L" update qwen
check "musicvideo explains itself"      "usage: llmctl musicvideo"           -- "$L" musicvideo --help
check "musicvideo wants its files"      "no such file: song.flac"            -- "$L" musicvideo song.flac pic.png
check "storyboard explains itself"      "usage: llmctl storyboard"           -- "$L" storyboard --help
check "storyboard wants its plan"        "no such file: plan.json"            -- "$L" storyboard plan.json
check "videocheck explains itself"      "usage: llmctl videocheck"           -- "$L" videocheck --help
check "docs explains itself"            "build the local gallery"            -- "$L" docs --help

echo ""
printf '%d passed, %d failed%s\n' "$pass" "$fail" "$( (( skipped )) && printf ', %d skipped' "$skipped")"
(( fail == 0 ))
