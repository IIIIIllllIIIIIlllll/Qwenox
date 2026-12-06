# Live View and Model Structure

The API ships with two visualization pages. Once the service is running, click "Live view" or "Model" in the web launcher's top bar (port 8729) to open them in a new tab, or visit their URLs directly:

| URL | Content |
|---|---|
| `http://<host>:8731/viz-live` | Live view: what the model is doing in real time. Adapts automatically to the loaded model's layer count, expert count, and top-k (e.g. 48 layers × 512 experts / top-10 for Qwen3.8-Flash-Next, 40 layers × 256 experts / top-8 for Qwen4-35B-A3B), showing the expert map, per-layer routing uncertainty, top-5 next-token candidates, and accepted tokens per verify round. |
| `http://<host>:8731/viz-model` | Model structure: a 3D view built dynamically from the engine's reported architecture metadata, covering the trunk layers, GDN/full-attention layout, four-way Hyper-Connection residual, expert grid, PLE, and draft head (MTP or DFlash2). While VIZ is enabled it follows live generation: the expert map shows the current token's routing, a lighter router color means the layer is less certain, the KV cache grows with the context, the output head lists the next-token candidates, and the draft block stretches with the number of tokens accepted per round. With VIZ off or no request running, the 48-layer × 512-expert architecture replays a recorded routing while other architectures show a static 3D structure (an architecture selector lets you preview presets offline). Append `#v=3` etc. to open a specific camera angle directly, or `#api=host:port` to point at a different API. |

The page sources live in `src/api/static/` (`viz-live.html`,
`viz-model.html`) and are embedded into the binary when the API is built. To
edit a page without rebuilding, copy the files into `web/` at the project
root and edit them there; see "Custom web pages" in
[QUICKSTART](QUICKSTART_EN.md).

## Using the live view

1. Set `VIZ=1` in `service.conf` and restart the service. The startup log
   shows a `viz: taps on` line.
2. Open `http://<host>:8731/viz-live` in a browser; the API address is
   filled in automatically. You can also save the file locally and open it
   directly — in that case enter the API address manually in the top-right
   corner.
3. Send messages with your usual client. The page follows the newest request
   by default; under concurrency you can pin one stream in "Sessions".

Interactions on the page:

- Click a token in the token stream to freeze the map and the gauges on that
  token's routing; click "Follow latest token" to return to real time.
- "Accumulate" switches the map to how much routing each expert carried over
  the whole request — useful for spotting hot experts.
- Hover over the map to see the layer number, expert id, its share of this
  request, and its weight on the current token.

## Cost and scope

- With `VIZ=0` (default) the engine allocates and writes nothing.
- With `VIZ=1` decode is about 1% slower, plus about 6 MiB of pinned host
  memory per concurrent stream.
- Each stream keeps the routing of the most recent 2048 positions. Earlier
  positions show text only, no routing.
- The taps record all backbone layers (e.g. 48 layers for Qwen3.8-Flash-Next, 40 layers for Qwen4-35B-A3B). MTP / DFlash2 draft layers are not recorded,
  and rows whose draft was rejected are not shown.
- The last position of a prompt has no candidates: its logits take the
  prefill path and do not pass the recording point.
- Prompt parts restored from an SSD/memory checkpoint have no routing,
  because they are not recomputed in that round.
- While enabled, anyone on the LAN who can reach the API port can watch the
  content being generated via `/viz`.

## Data interface

### Real-time streaming (used by the pages)

- `GET /viz/stream` (SSE, `text/event-stream`): the API opens one dedicated TCP `SUB VIZ` subscription to the engine only while at least one client is connected, multiplexes it to all open pages (`viz-live`, `viz-model`, etc.), and unsubscribes automatically once the last client disconnects.
- Events:
  - `event: summary`: per-stream overview (same payload as `GET /viz`), including `layers`/`experts`/`topk`/`qsa`, model geometry `arch` (`d`, `branches`, `vocab`, `ctx`, GDN/QSA head counts, MoE/shared-expert dimensions, PLE config, indexer flag), and draft head metadata `draft` (`none` / `mtp` / `dflash2` with layer/dimension/tap details).
  - `event: data`: incremental position records in the compact binary format (`enc: "b64v1"`, with actual column count `k_cols = min(topk, 10)` and no padding to 10). Each finalized position with routing data carries a single Base64 field `r` containing little-endian `e` (`int16[L×k_cols]`), `w` (`uint8[L×k_cols]`), `c` (`int16[L]`), and `h` (`int16[L]`), decoded directly into TypedArrays in the browser.
  - `event: status`: engine disconnect/reconnect notification.

### On-demand query (compatibility endpoint)

`GET /viz` returns a summary of each stream;
`GET /viz?slot=S&from=F&n=N` returns the records for positions `[F, F+N)` of
that stream (N ≤ 256), and appending `&enc=b64` returns the same compact
`b64v1` encoding used by `/viz/stream`. Field meanings are documented in the
comments of `src/engine/parts/19_viz.inc`. Main fields:

| Field | Meaning |
|---|---|
| `t` / `b` | token id / its raw bytes (hex) |
| `m` | emission time of the generated token (ms since request start); -1 for prompt |
| `r` | compact `b64v1` binary routing blob (Base64, packing `e`/`w`/`c`/`h`) |
| `e` / `w` | expert ids / weights (×255) in non-compact mode, laid out by layer |
| `c` / `h` | per-layer selected-expert probability mass / routing entropy (both ×1000) in non-compact mode |
| `k` / `q` / `kb` | top-5 candidate ids / probabilities (×10000) / bytes for the next token |

## Validation

The taps are validated: each configuration was started in turn, per-token
output matched exactly, data aligned with positions, and speed A/B runs are
supported. Stop the production service before running these checks.
