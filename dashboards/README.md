# Full-vascular dashboards

`full-coronary-2048.html` is a self-contained, offline dashboard for the
accepted 2,048-bed, 8 µm full-coronary construction. It embeds all 72,816
arterial and venous segments and does not depend on Plotly, a CDN, a sidecar
asset, or a local web server. The complete static fallback projection is
embedded in the same HTML file.

The vessel stage first displays a complete, script-independent SVG projection,
then replaces it after the WebGL2 renderer has decoded, validated, and uploaded
all vessel instances. The progress bar reports the one-time upload. The four
vascular networks remain resident in static GPU buffers after that point.
Camera motion updates yaw, pitch, zoom, projection, and viewport uniforms and
issues one instanced draw call per visible network; it does not reproject,
resample, or rebuild the 72,816 segments on the CPU. PNG export stays disabled
until the first GPU frame succeeds.
The interactive view supports network and provenance filters, diameter and
distal-detail controls, perspective and orthographic projection, segment
inspection, and PNG export. The remaining panels report construction timing,
coverage, capsule-clearance results, provenance, export hashes, and scientific
limitations.

## Renderer lifecycle

The decisive Safari evidence showed a nominally completed 72,816-segment
transaction with a blank canvas, while dragging exposed the valid SVG underlay.
The actual defect was the Base64 decoder. It called `atob`, allocated a new
zero-filled `Uint16Array`, then constructed its `DataView` over that destination
buffer instead of the decoded bytes. Every interactive coordinate, diameter,
and fixed-segment flag therefore decoded as zero. The renderer counted every
record but submitted only zero-length lines at one point, which produced no
canvas pixels.

Renderer v10 explicitly reconstructs each little-endian 16-bit word from the
decoded byte string. It fails closed unless the byte length is exactly
`segment_count * 16`, every fixed flag is Boolean, the fixed count matches the
embedded metadata, and every quantized segment has distinct endpoints. These
checks prevent a record counter from being mistaken for a successful geometric
decode again.

The resize guard remains as a separate correctness invariant: unchanged
`ResizeObserver` notifications perform no canvas dimension writes, while a real
device-pixel size change clears the bitmap and schedules a complete replacement
draw. The SVG is only a temporary underlay during that transaction.

Renderer v11 separates interaction from the authoritative full draw. During a
drag it renders a deterministic canvas preview containing every fixed segment,
every segment at least 100 µm, and an index-hashed sample of smaller vessels.
The complete progressive draw starts on release. After the first interactive
frame succeeds, the SVG underlay remains hidden for every preview and complete
redraw, so a static projection cannot replace the moving geometry. The preview
changes presentation latency only; it does not alter or resample the exported
vascular data.

Renderer v12 replaces that immediate-mode Canvas2D path with retained WebGL2.
Each segment is uploaded once as two normalized 3D endpoints, its log-encoded
diameter, provenance flag, and deterministic detail hash. A six-vertex
instanced screen-space quad represents each vessel, so thickness is supported
consistently across Safari implementations that restrict native WebGL line
width. The display width is a continuous monotone encoding of exported branch
diameter,

```text
w_px = clamp(0.6, 10.0,
             0.6 + 1.15 log2(d / d_min))
```

where `d_min` is the minimum exported diameter. This bounded logarithmic
encoding preserves diameter ordering and keeps both 8 µm terminals and
millimeter trunks visible. It is explicitly a visualization encoding, not a
claim that screen pixels are literal anatomical scale. Provenance changes
opacity, never diameter-derived width. GPU filtering affects presentation only
and does not change construction geometry, export content, or audit results.

Regenerate a dashboard from any accepted full-vascular output directory with:

```bash
julia --project=. scripts/render_full_vascular_dashboard.jl \
  /path/to/accepted/output \
  /path/to/new-dashboard.html
```

The generator requires `full_vascular_segments.csv`, `run_manifest.toml`, and
`validation_report.toml`. It fails closed when the validation status is not
`accepted` and refuses to overwrite an existing dashboard. It emits one
self-contained HTML artifact and no sidecar files.

The source CSV and audit files remain authoritative. The dashboard is a
geometry and construction-audit view; it is not a FlowSim result and does not
establish anatomical truth, calibrated pressure, clinical flow, or contrast
timing.
