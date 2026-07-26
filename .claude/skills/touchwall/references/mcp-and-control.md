# The MCP server and control channel


Lets an operator drive the rig through an agent: "why am I getting ghosts?", "sweep
k_noise against the empty-wall clip", "recalibrate". Implemented in three layers, and the
separation is deliberate:

| File | Responsibility |
|---|---|
| `commands.py` | The command surface. Plain functions over a `Pipeline`, returning dicts. No transport, no MCP — testable with a stub. |
| `control.py` | Transport. A loopback-only WebSocket that parses, authenticates and **queues** requests. |
| `mcp_server.py` | A thin MCP wrapper. If logic accumulates here, it belongs in one of the other two. |
| `analysis.py` | Offline replay and sweeps over recordings. No camera, no pipeline. |

## Why a separate channel from `outputs/ws.py`

The two have **opposite binding requirements**, which is what settles it:

- `outputs/ws.py` binds `0.0.0.0` because clients are the point — a phone, a tablet, the
  projector machine. Read-only touch data; no authority over the rig.
- The control channel binds `127.0.0.1` because it can recalibrate the plane. At a public
  event on venue wifi, an open control port is somebody stopping the show.

One socket cannot be both. `ControlServer` **raises on any non-loopback host** rather than
warning — tunnel over SSH if you need it from another machine. An optional shared token
(`--control-token`) covers the case where localhost itself is shared.

An earlier design reused the broadcast socket's inbound message loop (which discards
everything). That looked cheaper until request/response correlation and the binding
conflict came up.

## Commands run between frames

`control.py` only queues. The frame loop drains the queue at the same point it handles
hotkeys, so commands see consistent state and can never race a detection pass. Two
consequences:

- Command handlers must be **cheap**. Anything slow shows up directly as a dropped frame.
- Commands that need the camera or the surface **set a flag** rather than acting —
  `request_calibration()`, `request_bundle()`, `request_shutdown()`. The loop does the
  work at a safe point.

The queue **sheds** above `MAX_QUEUED_COMMANDS` and replies with `overloaded`, so a client
that floods requests and never reads replies cannot starve the loop.

## Live vs offline tools

| | Needs the pipeline running | Notes |
|---|---|---|
| `status`, `touches`, `diagnostics` | Yes | Read-only |
| `get_live_config`, `set_live_config` | Yes | Live edits; nothing written to `config.yaml` |
| `calibrate_plane`, `set_roi`, `save_debug_bundle`, `stop_pipeline` | Yes | Mutating |
| `start_calibration`, `calibration_status`, `cancel_calibration` | Yes | **Asynchronous** — wait on a human. See below |
| `list_recordings`, `replay_recording`, `sweep_thresholds`, `get_file_config` | **No** | Work with no camera, no projector, no pipeline |

The offline half is most of the value. Sweeps need nothing but a recording, which is
exactly the situation while hardware is unavailable.

## `diagnostics` is the ghost tool, not `status`

For a ghost-touch complaint, `status` gives a count; `diagnostics` gives a **3×3 spatial
grid** of range, `t_min`, predicted noise, and recent blob positions. That matters because
the noise model predicts ghosts cluster where the surface is furthest:

- **Clustered in the far region** → the model is behaving; raise `range_aware.k_noise`.
- **Uniform across all nine cells** → not a threshold problem. Suspect a stale plane fit,
  and note it also **falsifies the z² model** — write that up rather than tuning around it.

## Guided calibration is asynchronous, and the prompts are for a human

`start_calibration` begins a step machine in `procedures.py` and returns its first prompt.
It does **not** complete within that call — the corner steps wait on somebody touching the
surface. The loop is: start, then poll `calibration_status` and **relay each `prompt`
verbatim**. The person capturing corners has their hands on a wall and cannot read a
screen, so paraphrasing "touch the top-right corner" into something vaguer actively costs
accuracy.

Two procedures, sharing one state machine:

| | Steps | Use when |
|---|---|---|
| `full_calibration` | plane fit → idle check → 4 corners | Fresh setup, or the camera moved |
| `capture_corners` | 4 corners | Only the active area changed; plane still good |

`state` is `running`, `done`, `failed` or `cancelled`. On `failed`, `message` names what to
change — an unhealthy plane says re-aim, a failing idle check names `k_noise`. `results`
holds whatever completed, so a failure part-way still tells you the plane RMS.

**Corner capture is by touch, not by mouse.** That is deliberate: it defines the reference
points where the detector actually measures, so the closest-quartile centroid's bias folds
into the mapping rather than fighting it — the same argument the spec makes for calibrating
the homography with the fingers that will use it. `set_roi` (mouse-clicked corners, or a
polygon with more than four points) remains for masking an irregular region.

The **idle check** folds the M2 ghost guarantee into calibration. It watches a supposedly
clear surface for ~2s and fails if confirmed contacts exceed a small budget. Cheapest
possible moment to discover the thresholds do not suit this surface.

Three details that took a test each to get right, and would be easy to break:

- **A held finger must be released before the next corner arms.** Without the release gate,
  one long press marches through all four corners.
- **Two contacts are refused with a message**, not silently resolved to one. Ambiguous
  input should say so.
- **A degenerate quad is rejected.** Four nearby points produce a mapping that magnifies
  every error enormously, so the shortest edge and area are checked before it is applied.

Procedures never block, never touch the camera, and ask for work through the same
`request_*` hooks the commands use. A step that raises fails the *procedure*, not the frame
loop.

## `calibrate_plane` is guarded, deliberately

It refuses when contacts are currently detected. Calibrating with a hand in frame biases
the surface model, and the failure is **subtle** — coverage dips slightly, thresholds
drift, ghosts appear later and get blamed on tuning. `force=true` overrides. The command
returns the previous `rms_mm`/`coverage` as `before` so the agent can verify its own work
with a follow-up `status`.

This is the only command that can quietly ruin a rig. Keep the guard.

## Sweeps: what the ranking means

`sweep_thresholds` evaluates a grid against **identical frames**, which repeatedly editing
`config.yaml` cannot. Ranked by:

1. `confirmed_ghost_contacts` — ghosts that survived `confirm_frames` and reached a client
2. `ghost_blobs` — raw detections on the idle portion
3. contact retention on the pressing portion
4. `ids_issued` — **not cosmetic.** A row issuing more IDs than there were fingers created
   pending tracks from marginal blobs that happened not to confirm. Without this key, rows
   tie on everything else and fall back to grid order — which did silently report a worse
   setting as the winner during development.

The surface fit uses a **fixed RANSAC seed**. Unseeded, the fitted plane shifts between
runs and moves marginal blobs in and out, making two rows incomparable — which is the
whole premise of a sweep.

Truncation above `max_combinations` is **reported**, never silent: a caller who believes
they swept the whole grid will read the winner as global when it isn't.

**A sweep optimises one clip.** Confirm the winner against a recording with the opposite
failure mode before adopting it — a setting with zero ghosts on an empty wall may also
reject real light contacts.

## Config edits are not persisted

`set_live_config` changes the running pipeline only. Nothing is written to `config.yaml` —
deliberately, so an agent experimenting cannot leave the rig in a state nobody can explain
after a restart. Paths under `camera.*`, `outputs.*`, `ui.mode` and `rig` are read once at
startup and are reported back in `restart_required`.

Incoming values are **coerced to the field's existing type**. JSON has no int/float
distinction and agents send `"8"` for numbers; without coercion a threshold silently
becomes a string and every later comparison is wrong in a way that is very hard to trace.

## Running it

```powershell
# terminal 1 — the rig (control channel opens on 127.0.0.1:8766 by default)
.venv\Scripts\python.exe -m touchwall --mock recordings\synthetic-touches

# terminal 2 — the MCP server, or register it with an agent (see README)
.venv\Scripts\python.exe -m touchwall.mcp_server
```

`--no-control` disables the channel entirely. `TOUCHWALL_CONTROL_URL` and
`TOUCHWALL_CONTROL_TOKEN` configure the MCP side.

Offline tools work with no pipeline running; live tools return
`{"error": "not_running", "hint": ...}` rather than hanging.
