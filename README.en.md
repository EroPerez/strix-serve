# strix-serve

[Español](README.md)

The local AI stack in **a single file**: inference engine (Gufo or Halogen) →
LiteLLM (API and keys) → Open WebUI (chat), with local network and Cloudflare
for sharing. It runs on Podman rootless (per-user Quadlet services) on an AMD
Strix Halo PC. `strix-serve.exe` is a single file built with
[Cosmopolitan](https://github.com/jart/cosmopolitan): it generates the
configuration and drives everything.

> It replaces [`gufo-stack`](#gufo-stack-the-original): same commands, same
> state and same units, with two engines and optional pieces.

## Install

From the repo folder:

    ./install.sh              # installs into ~/.strix-serve

Options: `--home DIR` (another destination), `--no-start` (do not bring the
stack back up at the end), `--no-shell` (do not touch `~/.zshrc`) and `--yes`
(do not ask).

What it does:

1. copies the binary to `~/.strix-serve/bin/strix-serve` (if there is no binary,
   it compiles it with `cosmocc` using `make release`; if `cosmocc` is not
   available either, it downloads `strix-serve.exe` from the latest GitHub
   release);
2. creates the directory tree;
3. **moves** any models you already have (`~/gufo/models`, `~/halogen-models`)
   into each engine's folder —they are moved, not linked: podman does not follow
   symlinks in volume sources—;
4. copies the state and the secrets to `state/`;
5. creates each engine's configuration if it does not exist;
6. adds the alias and the completion to `~/.zshrc`;
7. if the stack was running, stops it, brings it back up with the new paths and
   runs `doctor`.

You can re-run it whenever you like: anything already in place is not overwritten.

### Build and run

The binaries (`strix-serve.exe` and `gufo-stack.exe`) are not stored in the
repo: they are built with `make` or downloaded from
[GitHub Releases](https://github.com/EroPerez/strix-serve/releases). Building
them requires the [Cosmopolitan](https://github.com/jart/cosmopolitan)
toolchain (`cosmocc`) on the `PATH` (on this PC it is at
`~/.local/opt/cosmocc/bin`):

    make release          # builds strix-serve.exe and gufo-stack.exe with -O2
    make run              # runs ./strix-serve.exe
    make run ARGS="up"    # passes arguments to it
    make clean            # removes the binaries and debug files
    strix-serve version   # embedded version (also --version or -V)

`make release` embeds `git describe --tags --always --dirty` in the binary; the
GitHub release uses the tag name (`v1.3.0`). `strix-serve version` does not
create directories or access the network.

When a `v*` tag is pushed, `.github/workflows/release.yml` builds both CLIs with
`cosmocc 5.1.0` and attaches `strix-serve.exe` and `gufo-stack.exe` to that
tag's release.

### Where everything lives

    ~/.strix-serve/
    ├── bin/strix-serve          the binary
    ├── bin/completion.zsh       zsh completion
    ├── state/                   stack state and secrets
    │   ├── .env  litellm.yaml  db.env  litellm.env  webui.env
    │   └── model  extra  contexts  chat  lan  autostart
    │       engine  port  npu  served  halo-model  components  profiles
    └── engines/
        ├── gufo/
        │   ├── models/          the GGUF files
        │   └── config           KEY=VALUE, injected into the container
        └── halogen/
            ├── models/          the .hgn files
            └── config           KEY=VALUE (HALOGEN_CTX, HALOGEN_API_KEY…)

`STRIX_SERVE_HOME` changes the installation folder (default `~/.strix-serve`).

Each **engine's configuration** is a set of `KEY=VALUE` lines (one per line, `#`
for comments) that strix-serve passes to the container when it starts it. They
come after whatever strix-serve sets, so they win:

    # ~/.strix-serve/engines/halogen/config
    HALOGEN_CTX=262144
    HALOGEN_KV_POOL_POSITIONS=524288

## Podman or Docker

strix-serve uses Podman (rootless, with Quadlet services). It also works with
Docker:

    strix-serve runtime            # the runtime in use
    strix-serve runtime docker     # switch (first: strix-serve down)

With nothing chosen it uses Podman, or Docker when that is the only one
installed. `STRIX_SERVE_RUNTIME` overrides the choice. Your user needs access to
Docker (the `docker` group).

Docker has no user systemd: strix-serve translates the same units (in
`state/units/`) to `docker run`, and Docker restarts containers that die.
Differences:

- `autostart on` needs Docker to start at boot (`sudo systemctl enable docker`),
  and only brings back what was running: after `down`, run `up`.
- With `lan on`, Docker opens the ports even if the firewall blocks them.
- Images and volumes (Open WebUI users, LiteLLM keys) belong to each runtime
  and are not moved when you switch. Models are shared.
- Rootless Docker is untested.

## Addresses

| What | Where |
|---|---|
| Chat | http://127.0.0.1:3000 |
| LiteLLM dashboard | http://127.0.0.1:4000/ui |
| API with keys (LiteLLM) | http://127.0.0.1:4000/v1 |
| Main model, no key | http://127.0.0.1:8080/v1 |
| Extra models (Gufo only), no key | ports 8081, 8082… |

`127.0.0.1` is this PC's address. By default the same ports also listen on the
local network (see [Sharing on the local network](#sharing-on-the-local-network)).

## How ports are assigned

The stack assigns them; you do not have to say anything:

| Port | Who uses it |
|---|---|
| 3000 | chat (fixed) |
| 4000 | LiteLLM (fixed) |
| 8080 | main model: the **first** one you pick in `up`, the one from `use`, or whatever you set with `--port` |
| 8081, 8082… | the other Gufo models, in the **order** you pick them in `up` or add them with `add` |

Example: `strix-serve up qwen27-q4 qwen4-35b-a3b-q4` leaves Qwen3.8 on 8080 and
Qwen4 on 8081. When you remove an instance, the following ones move down a port.
It does not check whether another program holds the port, except in `add`, which
refuses before touching anything (`strix-serve doctor` checks the main one). `strix-serve ps` shows the current assignment.

Through LiteLLM (4000) the port does not matter: you ask for the model by name
(`gufo/<id>`, or whatever Halogen reports).

To change the main engine's port: `strix-serve up --port 8081`.

## Alias and completion (zsh)

`install.sh` already sets this up. By hand, in `~/.zshrc`:

    alias strix-serve="$HOME/.strix-serve/bin/strix-serve"
    source "$HOME/.strix-serve/bin/completion.zsh"

Open a new zsh terminal (or run `source ~/.zshrc` while in zsh). Then
`strix-serve <Tab>` suggests commands, and `strix-serve use <Tab>`, `add`,
`remove`, `logs`… suggest models; the `up` options (`--halogen`, `--npu`,
`--port`, `--profile`…) come up too.

## Getting started

    strix-serve doctor       # checks the machine before anything else
    strix-serve up           # starts the engine and model from last time
    strix-serve status       # what is running
    strix-serve down         # stop everything (data is kept)

`up` without arguments uses the active engine: with Halogen it repeats its last
model, with Gufo it opens the model menu. `up gufo` and `up halogen` switch
engines and bring back that engine's last model without a menu:

    strix-serve up                        # interactive menu
    strix-serve up all                    # all of them, no questions
    strix-serve up gufo                   # Gufo with its last model
    strix-serve up halogen                # Halogen with its last model
    strix-serve up qwen4-35b-a3b-q4 qwen27-q4   # those; the first is the main one

In the menu, type the numbers separated by spaces (the first is the main one),
`a` for all, or Enter to cancel. The ones you do not pick are stopped. If no
model is installed, it tells you how to download one. The menu also asks whether
to start the chat (Open WebUI); the answer is remembered (`state/chat`) and
the menuless `up` respects it. To change it without opening the menu:
`strix-serve chat on|off` (or `--chat`/`--no-chat` on each `up`).

The first account created in the chat is the administrator. The LiteLLM user and
keys are shown by `strix-serve keys`.

After restarting the PC you have to run `strix-serve up`, unless you enable
`strix-serve autostart on` (starts at login).

## The two engines

| Engine | Image | Weights | Notes |
|---|---|---|---|
| `gufo` | `ghcr.io/gufo-org/toolboxes/gufo-runtime:latest` | `.gguf` in `~/.strix-serve/engines/gufo/models` | the usual one; supports several instances |
| `halogen` | `ghcr.io/peonist-ai/halogen-flash-server:0.23.9` | `.hgn` in `~/.strix-serve/engines/halogen/models` | Qwen3.8-Flash-Next and derivatives; **one process only** |

The active engine is stored in `state/engine`. `up` without a model repeats
whichever was there; `up <model>` goes back to Gufo.

### Switching engines

    strix-serve up gufo                     # last Gufo model
    strix-serve up gufo qwen27-q4           # Gufo with another model
    strix-serve up halogen                  # last Halogen model
    strix-serve up halogen <repo_or_hgn>    # same as up --halogen <repo_or_hgn>

`up gufo` brings back the main model and any extra instances still recorded.
Switching to Halogen drops the extras, so coming back restores the main one
only. If that model is no longer installed, the menu opens. `up --gufo` without
a model always opens the menu.

### Gufo

Serves GGUF and allows several instances at once (one per model, on different
ports). It is gufo-stack's engine: models are installed with
`strix-serve install` and listed with `strix-serve models`.

### Halogen

Closed image from peonist-ai with kernels written for gfx1151. The model is a
Hugging Face repo (downloaded on the first start) or a `.hgn` you already have
in `~/.strix-serve/engines/halogen/models`:

    strix-serve up --halogen                                   # Flash-Next (downloads ~118 GiB)
    strix-serve up --halogen qwen38-27b-ht4.hgn                # local checkpoint
    strix-serve up --halogen peonist-ai/halogen-qwen4-35b-a3b-ht4
    strix-serve up --halogen --npu                             # + small models on the NPU

- The first start is slow: it downloads the image and the weights, then loads
  them into memory (~68 GiB pinned for Flash-Next).
- `up` shows the waiting time and the total size of the models folder, and
  reports a failing service. `strix-serve logs halogen` follows the service
  journal, including download progress.
- The Hugging Face cache lives in `models/.cache/huggingface` (`HF_HOME`).
- Halogen listens on 8731 inside the container and is published on the stack port
  (8080), so LiteLLM and the chat do not notice the change.
- The name it appears under in the API is the one the server itself reports
  (`halogen-qwen3.8-flash-next`); `up` reads it from `/v1/models` and hands it to
  LiteLLM.
- With `--npu` it also serves small models on the Ryzen AI NPU (`decider-0.8b`,
  embeddings, reranker, guard…) behind the same port. It requires the fabric
  clock held (the `halogen-fabric-clock` unit from the Halogen repo);
  `strix-serve doctor --npu` checks it.
- The model is also prepared from the CLI: `strix-serve install --halogen <repo_or_hgn>`
  copies a checkpoint to `~/.strix-serve/engines/halogen/models` (or registers it) and `rm` deletes it;
  for a repo, the server itself downloads the weights on first start.
- `use`, `add` and extra instances **do not exist** with Halogen.

#### Memory

Halogen needs system RAM even when there is spare VRAM reserved for the GPU.
With 96 GB assigned to the GPU about 31 GB were left for the system, and
`halogen-qwen4-35b-a3b-ht4` did not load: `checkpoint: refusing to pin`. With
the current setup (1 GB in BIOS and 100 GiB of GTT, see
[GPU memory](#gpu-memory-ttmgtt)) there are about 124 GB visible. Options:

- Reserve less VRAM in the BIOS, or apply the
  [GPU memory](#gpu-memory-ttmgtt) setup.
- Ask for less memory in `~/.strix-serve/engines/halogen/config`:

      HALOGEN_MAX_TOK=16384
      HALOGEN_KV_POOL_POSITIONS=262144

  The pool cannot be smaller than one context. These two settings may not be
  enough on their own; the journal says how much is missing.
- Stop other programs that use RAM.

### One engine at a time

With Halogen you cannot run more than one process at a time: the server takes
the GPU and the unified memory (Flash-Next weights hold about 68 GiB pinned in
RAM), so there is no extra instance and no second engine. `add` refuses,
`up --halogen` drops any Gufo instances there were, and `strix-serve gufo
<command>` also refuses while Halogen runs. If you want several models at once,
use Gufo.

With Gufo there is also a physical limit: Qwen4 35B + Qwen3.8 27B use about 69
of 96 GB right after loading, and grow with long conversations. A third one
would have to be small. With several instances, each one's RAM cache is limited
to 4 GB (`CACHE_RAM_BYTES` variable).

`up` handles conflicts on its own: it detects who holds the GPU (including a
`gufo-stack` you started by hand), stops it and starts the engine you asked for.
If another process has `/dev/kfd` open, it lists it and asks; without a terminal
you need `--force`.

### Which commands work with each engine

| Command | Gufo | Halogen |
|---|---|---|
| `up`, `down`, `status`, `ps`, `logs`, `doctor`, `metrics` | yes | yes |
| `models` | yes (registry + custom models) | yes (`.hgn` checkpoints) |
| `install <id>` | downloads from the gufo registry | copies the `.hgn` or registers the repo |
| `rm <id>` | deletes a Gufo model | deletes the Halogen checkpoint |
| `use <id>` | yes | no (there is one model: `up --halogen`) |
| `add` / `remove` (extra instances) | yes | no |
| `gufo <command>` | yes | no (refuses while Halogen runs) |
| `component`, `chat`, `lan`, `share`, `unshare`, `keys`, `autostart` | yes | yes (they belong to the stack, not the engine) |
| `profiles` | yes | yes (each profile stores its engine) |

`install` and `rm` use the active engine; `install --gufo` / `--halogen` forces one:

    strix-serve install --halogen qwen38-27b-ht4.hgn   # copies to ~/.strix-serve/engines/halogen/models
    strix-serve install --halogen peonist-ai/halogen-qwen3.8-flash-next
    strix-serve rm qwen38-27b-ht4.hgn

## Optional components

Besides the engine, the stack is four pieces; any of them can be turned off:

    strix-serve component             # status of the four
    strix-serve component webui off   # no chat
    strix-serve component litellm off
    strix-serve component db off      # LiteLLM starts without stored keys
    strix-serve component tunnel off  # no Cloudflare

Turning `litellm` off also disables the chat (it has nowhere to point). What you
turn off stops being written as a unit, so it does not start with `autostart`.

`status` displays the public URL of an active quick tunnel by reading its logs.
It accepts only `trycloudflare.com` domains, does not execute log text or wait
for a new URL. For a named tunnel managed in Cloudflare, the URL depends on the
dashboard configuration and may not appear here. If the tunnel is enabled but
no URL is available yet, status reports that without failing.

## Profiles

Startup presets (engine, model, context, NPU and port):

    strix-serve profiles add rapido gufo qwen4-35b-a3b-q4 32768
    strix-serve profiles add flash halogen peonist-ai/halogen-qwen3.8-flash-next 262144
    strix-serve profiles add flash-npu halogen peonist-ai/halogen-qwen3.8-flash-next 131072 1
    strix-serve profiles              # list
    strix-serve profiles rm rapido
    strix-serve up --profile rapido

Each line of `state/profiles`: `name engine model ctx npu port`, with `-` for
what it does not carry. CLI options win over the profile.

## doctor

    strix-serve doctor          # active engine
    strix-serve doctor --npu    # as if it were going to use the NPU

Checks without starting anything: `/dev/kfd` and permissions, `render`/`video`
groups, render nodes, GTT and VRAM carve-out, TTM limit, available RAM and
whether the model fits, NPU (`accel0`, `amdxdna`, IOMMU, fabric clock), podman,
port, SELinux (`container_use_devices`), `memlock`, and the LiteLLM link. It
exits 1 if there is any `[error]`.

## Models

    strix-serve models              # list (--registry includes extensions)
    strix-serve models halogen      # only Halogen's .hgn checkpoints
    strix-serve install <id>        # download (Gufo) / prepare (Halogen)
    strix-serve use <id>            # change the main model (Gufo only)
    strix-serve rm <id>             # delete from disk (model or checkpoint)

With Halogen active (or with `--halogen`), `install` copies the checkpoint to
`~/.strix-serve/engines/halogen/models` and selects it; for a Hugging Face repo it only registers it,
because the server downloads the weights on the first `up`.

In LiteLLM and in the chat, every Gufo model is called `gufo/<id>`, for example
`gufo/qwen27-q4`; `up` registers them and confirms it. The chat connects to
LiteLLM by itself. The shortcut to the main model (port 8080) also accepts
`local`, which is what OpenCode uses. `use` and `add <id>` are for
**text models**; the others (speech, image, embeddings…) take their modality:
`add <modality> <id>` or `up --<modality> <id>` (see
[Other Gufo modalities](#other-gufo-modalities)).

Guidance for 96 GB of GPU memory:

| Model | Download | Note |
|---|---|---|
| `qwen4-35b-a3b-q4` | 37 GB | tested |
| `qwen27-q4` | 20 GB | tested |
| `qwen27-q8`, `qwen4-35b-a3b-q8`, `inkling-2-mini` | 34, 63, 19 GB | untested |
| `flash-next-q4`, `deepseek41`, `minimax-h3` | over 100 GB | do not fit entirely in the GPU |

For Qwen3.8-Flash-Next and derivatives (`.hgn`) there is Halogen, not Gufo.

### Custom models (not installed with `strix-serve install`)

Any GGUF can be used even if Gufo does not register it: create a folder in
`~/.strix-serve/engines/gufo/models/<id>/`, copy the weight `.gguf` there (if it is split into
several parts, copy all of them; no dflash or mmproj) and use
`strix-serve use <id>` or `strix-serve add <id>` like any other.
`strix-serve models` lists them separately and `strix-serve rm <id>` deletes the
folder.

Installed this way (from [Rumiii/Qwen4-35B-A3B-Fable-5-Coder-GGUF](https://huggingface.co/Rumiii/Qwen4-35B-A3B-Fable-5-Coder-GGUF), a Qwen4-35B-A3B finetune for code and tool-calling, text only):

Tried and **deleted** (they do not load in Gufo): `fable5-coder-q4` (Q4_K_M,
34 GiB — `token_embd` in Q4_K and `per_layer` in Q5_0, types the loader
rejects) and `fable5-coder-q6` (Q6_K, 48 GiB — the loader requires
F32/BF16/Q8_0 on the GDN SSM tensors and that quantization ships them as
Q6_K). Both are fine for llama.cpp/Ollama.

Of the repo's 17 quantizations, the **only one compatible with Gufo is Q8_0**
(60 GB): it keeps the SSM tensors in F32/Q8_0 and the rest in Q8_0 (accepted
for experts, mixers and dense). It needs the same 4D header patch
(`tools/gguf_fix_dims.py`) and about 62 GB of GPU, so it goes as the main
model with context ≤256k, not next to the current one. It shares the DFlash2
drafter of `qwen4-35b-a3b-q4` (symbolic link).

<details>
<summary>The 4D header patch</summary>

Gufo's loader (`qwen4exp_model`) requires `ndim==2` on `token_embd.weight`
and specific types per tensor (Unsloth style). Every GGUF in that repo ships
all 912 tensors in 4D (`cols, rows, 1, 1`). For `fable5-coder-q6` only the
header was patched (strip the trailing ones and shift the offsets; the data
is not touched) with `tools/gguf_fix_dims.py`; the original header is kept
in `*.gguf.hdr.bak` next to each part. The patch works (the loader passes
shape validation and reaches the type checks), but Q6_K dies afterwards on
the SSM tensors.

Usage (one file per invocation; for a split GGUF, once per part):

    # 1. Dry run: writes nothing; shows the trimmed tensors, the new ndims
    #    and the shift it would apply
    python3 tools/gguf_fix_dims.py ~/.strix-serve/engines/gufo/models/<id>/<file>.gguf

    # 2. Apply: rewrites only the header, in place, and keeps the original
    #    in <file>.gguf.hdr.bak (if it already exists, it is not overwritten)
    python3 tools/gguf_fix_dims.py --apply ~/.strix-serve/engines/gufo/models/<id>/<file>.gguf
    python3 tools/gguf_fix_dims.py --apply ~/.strix-serve/engines/gufo/models/<id>/<file>-00002-of-00002.gguf

- `--force` skips the warning about offsets outside the data section
  (truncated test file); a complete GGUF should not need it.
- To undo: restore only the first bytes, without truncating the file:
  `dd if=<file>.gguf.hdr.bak of=<file>.gguf conv=notrunc`
  (a plain `cp` of the `.hdr.bak` would destroy the model data).
- After patching, load the model with `strix-serve use <id>` or `add <id>` to
  check that Gufo accepts it.

</details>

Sampling recommended by the model author: with thinking (`reasoning_effort`
`high`/`xhigh`), `temperature=1.0, top_p=0.95, top_k=20`; without thinking
(`off`), `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.

### Several models at once (Gufo only)

    strix-serve add <id> [context]   # another Gufo instance with that model
    strix-serve remove <id>          # stop it
    strix-serve ps                   # picked models, status, context and port

### Other Gufo modalities

    strix-serve add <modality> <id>      # next to the LLM
    strix-serve up --<modality> <id>     # as the main model, no LLM
    strix-serve remove <modality> <id>   # stop only that one

| Modality | Models from `strix-serve install` | Route | Context |
|---|---|---|---|
| `asr` | `qwen3-asr` | `/v1/audio/transcriptions` | yes |
| `tts` | `qwen3-tts` | `/v1/audio/speech` | yes |
| `embedding` | `embeddinggemma-2` | `/v1/embeddings` | no |
| `rerank` | `qwen3-reranker-0.6b` | `/v1/rerank` | no |
| `image` | `qwen-image-2.1`, `qwen-image-2.1-turbo` | `/v1/images/generations`, `/v1/images/edits` | no |
| `video` | `minimax-h3` | `/v1/video/generations` | no |
| `decision` | — | `/v1/systemone` | yes |
| `audio-generation` | `yue2-3b` (experimental) | `/v1/audio/music`, `/v1/audio/sound-effects` | no |
| `frame-postprocess` | — (experimental) | `/v1/images/upscale`, `/v1/videos/upscale`, `/v1/videos/interpolate` | no |
| `object-generation` | — (experimental) | `/v1/3d/generations` | no |

"Context: no" means Gufo takes no `--context` there: strix-serve does not pass it
and rejects one given by hand. Every route also works through LiteLLM (4000) with
the key. Audio, image, embedding and rerank requests are routed by `model`
(`gufo/<id>-<modality>`), so several instances can coexist; the rest go to the
first instance of that modality. LiteLLM only publishes routes for what is up.

Fitting them is up to you: `minimax-h3` (144 GB) does not fit in the GPU and
`qwen-image-2.1` (33 GB) is very tight next to a large LLM. If it does not load,
`add` removes the instance and the LLM keeps running.

### Speech next to the LLM (ASR and TTS)

    strix-serve add asr <id> [context]   # speech to text: gufo serve asr
    strix-serve add tts <id> [context]   # text to speech: gufo serve tts
    strix-serve add asr <id> --dry-run   # print the unit, touch nothing
    strix-serve remove asr <id>          # stop only that one

The same model can run as `asr` and `tts` at once (and as an LLM): each instance
has its own unit (`stack-gufo-<id>-asr`), port and API name (`gufo/<id>-asr`,
`gufo/<id>-tts`).

- Ports follow the order, like any extra (8081, 8082…); if the port is taken,
  `add` says so and changes nothing.
- Without a context, Gufo's own speech default applies (1024 for ASR, 4096 for
  TTS), not the LLM one. They get no drafter and no `--cache-ram-bytes`, and do
  not count when the cache is split: adding speech neither changes nor restarts
  the main LLM.
- `down` stops them, `up gufo` brings them back, and `up <model>` or switching to
  Halogen drops them, like any other extra.
- `up` also takes the modality as a suffix: `strix-serve up <llm> <id>:asr <id>:tts`.

Through LiteLLM (4000) you must send `model` (`gufo/<id>-asr` on
`/v1/audio/transcriptions`, `gufo/<id>-tts` on `/v1/audio/speech`): it decides
which instance answers.

Example with SeamlessM4T v2, which needs its extension from
[gufo-extensions](https://github.com/EroPerez/gufo-extensions):

    strix-serve gufo extension install <gufo-extensions>/extensions/seamless_m4t_v2 --yes
    mkdir -p ~/.strix-serve/engines/gufo/models/seamless-m4t-v2
    cp --reflink=auto seamless-m4t-v2-large-f16.gguf ~/.strix-serve/engines/gufo/models/seamless-m4t-v2/
    strix-serve add asr seamless-m4t-v2
    strix-serve add tts seamless-m4t-v2

Copy the GGUF, do not symlink it: the container only sees the models folder. Keep
one per folder.

### Updating Gufo

    strix-serve update                # download, rebuild and restart
    strix-serve update --no-restart   # leave the restart for later

Downloads the latest Gufo image, rebuilds the installed extensions (each one is
built for a specific Gufo version) and restarts, one at a time, the instances that
were running the previous one, the LLM included. If everything is current it
touches nothing, and instances you had stopped stay stopped.

Extensions are built in a copy: if one fails, nothing is restarted and the previous
version is kept. If an instance that was working does not start on the new one, it
goes back to the previous image and extensions. Extensions are rebuilt from the
copy Gufo kept; if you change their code, install them again. The old image stays
on disk (`podman image prune` deletes it).

It does not update Halogen, whose version is pinned, or strix-serve itself.

### Metrics (tok/s)

    strix-serve metrics

Reads each running instance's `/metrics` and prints one row per model:

| Column | Meaning |
|---|---|
| GEN | generated tokens/s (instantaneous, latest segment) |
| MEDIA | generated tokens/s since startup |
| PROMPT | prompt-processing tokens/s |
| DRAFT | speculative drafter (DFlash2/lookup) acceptance % |
| KV | KV cache usage % |
| PET | requests in flight |

For per-request tok/s, OpenAI-compatible clients usually print them
(`usage.completion_tokens / seconds`); `metrics` is for watching the stack as a
whole or comparing models.

### Gufo commands

    strix-serve gufo <command>   # any gufo command, with GPU

Runs `gufo` inside the container with GPU access and the Gufo models mounted
at `/models`; works with interactive commands (`chat`, `prompt`) and with the
ones the stack does not expose: `diagnose`, `bench`, `eval`, `transcribe`,
`speak`, `decide`, `video`, `extension`, `model clean`…

    strix-serve gufo diagnose
    strix-serve gufo model clean          # lists junk in models/ (delete: --delete)
    strix-serve gufo bench --model /models/qwen4-35b-a3b-q4/Qwen4-35B-A3B-Q4_K_M.gguf

Blocked while Halogen runs (there is no GPU for a second process). With Gufo it
is also wise to stop the stack first (`strix-serve down`) for benchmarks.

### Context

When using the `up` menu, it asks for the context of each picked model. Enter
keeps the previous one (256k the first time). It accepts `32k`, `128k`, `1m` or
a token count (maximum `1m`).

| Model | Maximum |
|---|---|
| `qwen4-35b-a3b-q4` | 1m (loaded; reserves about 23 GB for the context) |
| `qwen27-q4` | 256k (beyond that, Gufo does not load it) |
| others | untested |

With Qwen4 at 1m, a second model may not fit.

Without the menu:

    strix-serve up qwen4-35b-a3b-q4:128k qwen27-q4:32k   # one per model
    strix-serve up -c 64k all                            # the same for all
    strix-serve up --halogen -c 131072                   # halogen (HALOGEN_CTX)
    strix-serve add qwen27-q4 32k

The context is remembered per model (`state/contexts`); Halogen's is stored
under the `halogen` key. A conversation that fills 256k or 1m has not been
tested.

## up options

| Option | What it does |
|---|---|
| `-c, --ctx 128k` | context (accepts `32k`, `1m`, `262144`) |
| `--port 8081` | port of the main engine API |
| `--halogen` / `--gufo` | pick the engine |
| `--npu` | small models on the NPU (Halogen only) |
| `--halo-model <m>` | HF repo or `.hgn` for Halogen |
| `--profile <n>` | apply a profile |
| `--chat` / `--no-chat` | force the chat without opening the menu |
| `--dry-run` | prints the generated Quadlet unit and starts nothing |
| `--force`, `--yes` | does not ask: frees the GPU even if it has to kill processes |

## OpenCode

Configured in `~/.config/opencode/opencode.jsonc` to use the main model
directly on port 8080 (previous copy: `opencode.jsonc.bak`). OpenCode has
`limit.context` at 262144. If you start the main model with less, lower that
value or long conversations will fail.

## Sharing on the local network

By default the stack's ports are published on the whole local network: other
machines can use the chat, LiteLLM and the models directly with the host's IP.
`strix-serve ps` shows a LOCAL NETWORK column with those addresses.

    strix-serve lan off    # listen on 127.0.0.1 only again
    strix-serve lan on     # publish on the local network again

- The choice is remembered (`state/lan`) and the next `up` respects it;
  `lan on|off` also restarts what is running to apply it right away.
- With firewalld active you must open the ports so others can connect:

      sudo firewall-cmd --permanent --add-port=3000/tcp --add-port=4000/tcp --add-port=8080-8099/tcp
      sudo firewall-cmd --reload

- The API requires a key (see `keys`) and the chat asks for an account, but
  direct model access (8080, 8081…) has no authentication: on a network you do
  not control, use `lan off`. Halogen has no key either unless you set
  `HALOGEN_API_KEY`.

## Sharing over Cloudflare

    strix-serve share         # publish the chat; if it is off, publishes the API
    strix-serve share api     # publish LiteLLM (API and /ui dashboard)
    strix-serve unshare       # cut public access

- Each `share` creates a temporary `*.trycloudflare.com` address.
- There is **a single tunnel**: `share api` replaces the chat one, and vice versa.
- If the chat is off, plain `share` publishes the API (see `chat on|off`).
- Before publishing, create your admin account in the chat.
- Chat sign-up is closed: other accounts are created from the admin panel.
- On the API, do not share the master key: create one key per person or
  application in the dashboard (*Virtual Keys*).

Own domain: create a tunnel in Cloudflare, put its token in `TUNNEL_TOKEN=` in
`.env` and configure the destination `http://stack-webui:8080` (chat) or
`http://stack-litellm:4000` (API) there.

## GPU memory (TTM/GTT)

On Strix Halo the RAM is unified. If the BIOS reserves a large dedicated VRAM
(*UMA Frame Buffer Size*), the OS sees less RAM and the kernel caps GTT: with
96 GB in BIOS, Linux only saw 30.96 GB and GTT stayed at 31.7 GB. The
`ttm.pages_limit=...` and `amdgpu.gttsize=...` parameters from older guides
assumed 128 GB of visible RAM, so the kernel ignored part of them.

The recommended setup is to leave the BIOS reservation at its minimum
(0.5–1 GB) and limit with TTM the memory the GPU may map; that limit does not
reserve memory, it is allocated on demand.

### Required packages (Fedora)

For `amd-ttm` (optional; `tools/ttm-config` does not need it):

    sudo dnf install -y python3-devel systemd-devel pipx
    pipx install amd-debug-tools

`python3-devel` provides `Python.h` and `systemd-devel` the libsystemd header
used by `cysystemd` when it is built from source (no prebuilt wheel). On
Debian/Ubuntu they are `python3-dev` and `libsystemd-dev`; the `pipx` package is
`pipx`.

### Setup

1. In the BIOS, set `Advanced → GFX Configuration → UMA Frame Buffer Size` to the
   minimum (0.5 GB or 1 GB). Save and boot.
2. Install the script and set the limit (100 GiB on this PC):

       sudo install -m 755 tools/ttm-config /usr/local/bin/ttm-config
       ttm-config                  # current status
       ttm-config --dry-run set 100
       sudo ttm-config set 100     # writes ttm.pages_limit and ttm.page_pool_size
       sudo reboot

`ttm-config` updates every boot entry with `grubby` (plus `/etc/default/grub`
and `/etc/kernel/cmdline`), removes the deprecated `amdgpu.gttsize`, backs up the
files to `/etc/ttm-config-backups/`, and refuses to go above 90 % of visible RAM
unless `--force` is used. `sudo ttm-config clear` restores the kernel default
(50 % of visible RAM).

Manual equivalent:

    sudo grubby --update-kernel=ALL --remove-args="amdgpu.gttsize ttm.pages_limit ttm.page_pool_size"
    sudo grubby --update-kernel=ALL --args="ttm.pages_limit=26214400 ttm.page_pool_size=26214400"

Pages = GiB × 262144 (4 KiB pages):

| GTT | `pages_limit` | Visible RAM with 128 GB (1 GB BIOS) | OS headroom |
|---:|---:|---:|---:|
| 96 GiB | `25165824` | 124.4 GB | ~28 GB |
| 100 GiB | `26214400` | 124.4 GB | ~24 GB |
| 112 GiB | `29360128` | 124.4 GB | ~12 GB |
| 120 GiB | `31457280` | 124.4 GB | ~4 GB |

### Check

    ttm-config status
    amd-ttm
    free -h
    cat /sys/class/drm/card*/device/mem_info_gtt_total
    journalctl -k -b | grep -E 'VRAM|GTT|Capping'

After the change on this machine: 124.43 GB visible, 1024M VRAM, 102400M GTT
and no `deprecated`, `unusual` or `Capping GTT` warnings.

### `gufo diagnose` warning

Gufo warns when GTT is below `visible RAM − 4 GiB`. With 1 GB in BIOS and
128 GB that is about 120.43 GiB; the warning suggests
`amdgpu.gttsize=123322 ttm.pages_limit=31570432`. `amdgpu.gttsize` is not needed
(it is deprecated and only adds kernel warnings): `ttm.pages_limit` alone is
enough.

With 100 GiB the warning appears on purpose, because ~24 GB are left for the OS.
If a higher ceiling is needed (models over 100 GiB):

    ttm-config --dry-run set 120.431884765625 --force
    sudo ttm-config set 120.431884765625 --force
    sudo reboot

That sets `ttm.pages_limit=31570496` (`RAM − 4 GiB`, 96.8 % of visible RAM, which
is why it needs `--force`) and leaves only ~4 GB of headroom for the system. An
intermediate value of 112 GiB (`29360128`) leaves ~12 GB, but the Gufo warning
stays because its threshold is 120.43 GiB.

## Troubleshooting

    strix-serve logs                # the engine (gufo or halogen)
    strix-serve logs gufo           # also: litellm, webui, db, tunnel
    strix-serve logs gufo-qwen27-q4 # an extra instance
    strix-serve logs halogen        # service journal (keeps going if the container dies)

- *Port 8080 busy:* do not run `podman run … gufo serve` by hand while the stack is up.
- *Halogen keeps restarting:* check `strix-serve logs halogen`; `refusing to pin`
  means not enough RAM (see [Memory](#memory)). `strix-serve down` stops it.
- *`Unit stack-gufo.service not found`:* Quadlet rejected the unit. This says why:
  `/usr/lib/systemd/system-generators/podman-system-generator --user --dryrun`
- *A model does not load:* `use` falls back to the previous one and `add` removes the new instance.
- *Gufo does not see the GPU:* `sudo setsebool -P container_use_devices true` lets
  containers use devices (affects **all** containers on the PC).
- *Halogen does not start with `--npu`:* the fabric clock is not held;
  `strix-serve doctor --npu` says what is missing.
- *The GPU "is still busy" after a `down`:* give it a few seconds; if it persists,
  run `strix-serve doctor` and `podman ps`.
- *`gufo diagnose` warns about a low GTT limit:* apply the
  [GPU memory (TTM/GTT)](#gpu-memory-ttmgtt) setup.

## Tested on

Tests done between December 16 and 20, 2026.

| Component | Version or data |
|---|---|
| System | Fedora Linux 45 (Workstation), kernel 7.3.9-300.fc45.x86_64 |
| CPU / GPU | AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151) |
| Memory | 128 GB LPDDR5X; during the tests, 96 GB in BIOS and ~31 GB for the system; later, 1 GB in BIOS + 100 GiB of GTT (see [GPU memory](#gpu-memory-ttmgtt)) |
| Podman | 6.2.1 (rootless, `crun`) |
| Gufo | 0.43.0 (container image, ROCm 10.1.0) |
| Halogen | image 0.23.9: download tested with `qwen4-35b-a3b-ht4`; it did not load for lack of RAM |
| Other | zsh 5.9.2, OpenCode 2.5.1, linux-firmware 20261124 |
| SELinux | Enforcing, `container_use_devices` enabled |

### System settings that were changed

- User in the `video` and `render` groups (already was).
- Locked memory unlimited, in `/etc/systemd/system/user@.service.d/memlock.conf`
  and `/etc/security/limits.d/90-gufo.conf`. The stack started without needing a reboot.
- `container_use_devices` was enabled, although `gufo diagnose` already saw the
  GPU without it. The stack has not been tested with that setting disabled.

`gufo diagnose` rated the machine as compatible, with two warnings: low GTT
limit and NPU not accessible (not used). The GTT limit was fixed later with
`tools/ttm-config` (see [GPU memory](#gpu-memory-ttmgtt)).

### Results

| Test | Result |
|---|---|
| Qwen3.8 27B without acceleration | 12.3 tokens/s |
| Qwen3.8 27B with DFlash2 | 34 to 42 tokens/s |
| Qwen4 35B with DFlash2 | about 92 tokens/s |
| Both at once, one request each | about 58 (Qwen4) and 24 (Qwen3.8) tokens/s |
| LiteLLM API without key | rejected (401) |
| Cloudflare, chat and API | reachable from the public address |
| Context 256k | both models loaded |
| Context 1m | Qwen4 loads; Qwen3.8 does not |

These are one-off tests with different questions, not a benchmark: they serve
as guidance.

**Not tested:** boot after PC restart, `autostart`, tunnel with own domain,
image sending, OpenCode tools and conversations that fill the context.

`strix-serve` was tested end to end with Gufo (`up`, `down`, `status`, `ps`,
`metrics`, `doctor`, `component`, `profiles`, and requests both direct and through
LiteLLM). For Halogen, service generation and the image and weight download were tested;
model loading and the API were not. `up gufo` and `up halogen` were only tested
with `--dry-run`.

## Files

| Path | Contents |
|---|---|
| `install.sh` | the installer: creates `~/.strix-serve`, moves the models, copies the state, installs the binary and brings the stack back up |
| `Makefile` | builds in release mode and runs: `make release`, `make run [ARGS=...]` and `make clean` |
| `.github/workflows/release.yml` | when a `v*` tag is pushed, builds both CLIs with `cosmocc 5.1.0` and attaches `strix-serve.exe` and `gufo-stack.exe` to the release |
| `strix-serve.c` | source of `strix-serve.exe`. Rebuild: `make release` (toolchain at `~/.local/opt/cosmocc/bin`, on the PATH; download at <https://github.com/jart/cosmopolitan/releases>) |
| `strix-serve.exe` | compiled binary, untracked: built by `make release` or downloaded from GitHub Releases; `install.sh` copies it to `~/.strix-serve/bin/strix-serve` |
| `strix-serve/` | Python prototype (behavioural reference, not maintained) |
| `gufo-stack.c` | source of the original stack, with a single engine (see [gufo-stack](#gufo-stack-the-original)); its binary `gufo-stack.exe` is built by `make release` or downloaded from GitHub Releases |
| `tools/gguf_fix_dims.py` | patches the header of GGUF files with 4D tensors (see [custom models](#custom-models-not-installed-with-strix-serve-install)) |
| `tools/ttm-config` | configures the TTM/GTT limit (`status`, `set <GiB>`, `clear`, `--dry-run`) and persists it in the boot entries (see [GPU memory](#gpu-memory-ttmgtt)) |
| `completion.zsh` | zsh completion (gufo-stack and strix-serve) |
| `~/.strix-serve/bin/` | the installed binary and the completion |
| `~/.strix-serve/state/` | state and secrets: `.env`, `litellm.yaml`, `db.env`, `litellm.env`, `webui.env`, `model`, `modality`, `extra`, `contexts`, `chat`, `lan`, `autostart`, `engine`, `port`, `npu`, `served`, `halo-model`, `components`, `profiles` |
| `~/.strix-serve/engines/gufo/` | `models/` (the GGUF files) and `config` (its configuration) |
| `~/.strix-serve/engines/halogen/` | `models/` (the `.hgn` files) and `config` |
| `~/.config/containers/systemd/stack*` | generated services |
| `stack-db`, `stack-webui` volumes | LiteLLM and chat data |

## gufo-stack (the original)

`gufo-stack.exe` is the same stack with a single engine (Gufo). It is kept for
compatibility, but **strix-serve is the one still being developed**.

Note after running the installer: the models moved to
`~/.strix-serve/engines/gufo/models`, so gufo-stack no longer finds them. If you
use it, tell it where they are:

    GUFO_MODELS="$HOME/.strix-serve/engines/gufo/models" gufo-stack up

Also, `install.sh` **copied** (did not move) the state to `~/.strix-serve/state/`,
so each one keeps its own: what you change in one is not seen in the other.
Stick with strix-serve.

Differences: gufo-stack has no Halogen, no `doctor`, no `component`, no
profiles, no `--port`/`--dry-run`. In `gufo-stack.c` the same fixes that came up
while writing strix-serve were applied (`envval` read the `.env` to the end, and
the stopping `systemctl` aborted if a unit was missing).

    alias gufo-stack="$HOME/gufo/stack/gufo-stack.exe"
