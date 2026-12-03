# Live View and Model Structure

The API ships with two visualization pages; the "Live view" and "Model
structure" entries in the console's bottom navigation bar open them in new
tabs:

| URL | Content |
|---|---|
| `http://<host>:8731/viz-live` | Live view: what the model is doing in real time. Which 10 of the 512 experts each token picked in each of the 48 layers (expert map), how hesitant each layer's routing was, the top-5 candidates for the next token, and how many tokens each MTP verify round accepted. |
| `http://<host>:8731/viz-model` | Model structure: a 3D view covering the 48 layers, GDN/full attention, the four-way Hyper-Connection residual, the 512-expert map, PLE, and MTP. While the engine has VIZ enabled it follows live generation: the expert map shows the current token's routing, a lighter router color means the layer is less certain, the KV cache grows with the context, the output head lists the next-token candidates, and the MTP draft block stretches with the number of tokens accepted per round. With VIZ off or no request running, it replays a recorded routing. Append `#v=3` etc. to open a specific camera angle directly, or `#api=host:port` to point at a different API. |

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
- The taps record the 48 backbone layers. MTP draft layers are not recorded,
  and rows whose draft was rejected are not shown.
- The last position of a prompt has no candidates: its logits take the
  prefill path and do not pass the recording point.
- Prompt parts restored from an SSD/memory checkpoint have no routing,
  because they are not recomputed in that round.
- While enabled, anyone on the LAN who can reach the API port can watch the
  content being generated via `/viz`.

## Data interface

`GET /viz` returns a summary of each stream;
`GET /viz?slot=S&from=F&n=N` returns the records for positions `[F, F+N)` of
that stream (N ≤ 256). Field meanings are documented in the comments of
`src/engine/parts/19_viz.inc`. Main fields:

| Field | Meaning |
|---|---|
| `t` / `b` | token id / its raw bytes (hex) |
| `m` | emission time of the generated token (ms since request start); -1 for prompt |
| `e` / `w` | 48×10 expert ids / weights (×255), laid out by layer |
| `c` / `h` | probability mass of the 10 selected experts per layer / routing entropy (both ×1000) |
| `k` / `q` / `kb` | top-5 candidate ids / probabilities (×10000) / bytes for the next token |

## Validation

The taps are validated: each configuration was started in turn, per-token
output matched exactly, data aligned with positions, and speed A/B runs are
supported. Stop the production service before running these checks.
