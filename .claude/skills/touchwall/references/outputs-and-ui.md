# Outputs and the operator UI

Everything downstream of the tracker: how touches leave the server, and the window layer
the operator drives it through.

## What outputs receive, and why it is not the event stream

`tracker.update()` returns **what changed** this frame. Outputs need **what is**, so they
are handed `tracker.current_touches()` — a full snapshot of every live contact — plus the
`up` events for contacts that ended this frame.

The reason is TUIO. Its `alive` message enumerates the session ids that still exist, and a
client releases any id that stops appearing there. There is no explicit "up" message. So
an incomplete alive list does not merely omit information, it actively ends contacts. A
coasting contact left out of the wire would flicker off and back on in every client.

The WebSocket payload is a snapshot for the same reason: clients diff it against the last
frame, and an empty `touches` array is how they learn everything lifted.

## WebSocket (`:8765`)

```json
{"t": 1234567.89,
 "touches": [{"id": 12, "phase": "move", "x": 0.4312, "y": 0.7719, "pressure": 0.6}]}
```

`x`/`y` are normalized surface coordinates, **not** clamped — a client must be able to
distinguish "at the edge" from "off the surface". `pressure` is depth into the touch band
(1.0 at `t_min_mm`, 0.0 at `t_max_mm`), not force; a depth camera cannot measure force.

The frame loop is synchronous and websockets is asyncio, so the event loop runs on a
daemon thread and frames cross with `call_soon_threadsafe`. Everything touching a socket
stays on the loop thread.

Two details that are easy to get wrong:
- **Use `websockets.broadcast`, not `await send()` per client.** It writes into each
  connection's buffer without awaiting, so one stalled browser tab cannot back up the
  frame loop.
- **Shut down by resolving a future, not `loop.stop()`.** Stopping the loop leaves
  `run_until_complete` raising and the listening socket unreleased, so the next run fails
  to bind. `test_close_releases_the_port` guards this by rebinding.

## TUIO 1.1 (`:3333`)

One OSC bundle per frame, `/tuio/2Dcur`:

```
alive  <every live session id>
set    <id> <x> <y> <vx> <vy> <accel>    ... one per contact
fseq   <frame number>
```

Velocity is derived in the output layer from successive *normalized* positions — TUIO
wants surface units per second, and the tracker's velocity is in camera pixels.

`close()` sends an empty `alive`, otherwise contacts stay stuck down in every client after
the server exits.

## The demo client

`demo/paint.html` must be **served over HTTP**, never opened from disk. Chrome and Edge
treat a `file://` page as an opaque origin and block its WebSocket to localhost under
Private Network Access. The symptom is a demo that silently never connects while the
server is provably fine — it looks like a server bug and is not one. `demo_server.py`
exists solely to avoid this, and as a side effect makes the demo reachable from a phone on
the same network.

## OpenCV HighGUI traps

**`cv2.imshow` recreates a window that does not exist.** This is the big one. If the
operator closes a window with its X, the next `imshow` reopens it 33ms later — an
unkillable loop that also defeats Task Manager's End Task, since End Task sends `WM_CLOSE`
and the loop reopens the window before Windows escalates. `UI.window_closed()` polls
`getWindowProperty(..., WND_PROP_VISIBLE)` and **must be called before drawing**. Some
builds raise `cv2.error` instead of returning 0 once the handle is gone; both mean closed.

Related:
- A window created by `namedWindow` but not yet drawn to can read as not-visible, so the
  check is suppressed until the first `imshow` (`UI._shown`).
- `destroyAllWindows` alone does not always dispose windows; HighGUI does teardown inside
  `waitKey`, so pump it a few times after destroying.
- `waitKey` returns `-1` or `255` for "no key" depending on platform and build. Handle both.

## Display modes

Set with `--ui` or `ui.mode`. The pipeline is identical in all three; only pixel
destinations change.

| Mode | Layout | When |
|---|---|---|
| `controller` | One window, surface view as an inset | Default; standing at the wall with no projector |
| `projector` | Debug on the laptop, fullscreen surface on display 2 | The event configuration |
| `combined` | One window, debug and surface side by side | Screen recording, or showing someone the system |

`projector` mode fails soft: with no second display attached the surface window stays on
the primary one, which is what you want while developing without a projector.

## Latency ordering

The frame loop broadcasts **before** it renders. The spec's budget is camera capture to WS
emit, and the debug UI's render cost must not count against it. Do not reorder those two
steps for tidiness.

Render was once the most expensive stage — ~39ms in `combined` mode — and is now ~14ms,
behind the ~33ms capture interval. Three changes got it there, and the lesson generalises to
anything drawing over a full frame:

- **Quantize and use a LUT** rather than colourizing by boolean region. Three masked
  fancy-index writes over 400k pixels cost 26ms; one `cvtColor` + `cv2.LUT` costs 3.7ms and
  is bit-identical. `cv2.LUT` on a 3-channel source maps each channel through its own
  column, which is ~7x faster than numpy's `lut[index]` gather.
- **Blend or scale the whole image, then `cv2.copyTo` under a mask.** Counterintuitively
  this beats touching only the selected pixels: boolean indexing has to gather and scatter,
  while `addWeighted` and `copyTo` run straight down contiguous memory. ROI dimming went
  16.5ms to 1.8ms this way.
- **Prefer `MORPH_RECT` to `MORPH_ELLIPSE`** where the shape does not matter. OpenCV
  decomposes rectangular morphology into separable passes; at a 12px radius that is ~6x.

Capture is now the bottleneck, which is the right place for it.
