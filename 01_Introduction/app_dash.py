#!/usr/bin/env python3
"""
Browser-based AVIRIS-NG explorer using Dash + Plotly.

Features:
- Dataset picker (discovers *_rdn_*_img with .hdr in ./data)
- Band browser with percentile stretch and downscale
- RGB composite from target wavelengths (nm)
- Spectrum at selected row/col with box averaging

Run:
  python 01_Introduction/app_dash.py
Then open http://127.0.0.1:8050 in a browser.
"""

from __future__ import annotations

from pathlib import Path
import re
import base64
import io
from typing import List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling

import dash
from dash import Dash, html, dcc, Input, Output, State, no_update
import plotly.graph_objects as go


HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
WAVELENGTHS_TXT = DATA_DIR / "wavelengths.txt"


def make_band_marks(count: int, waves: Optional[np.ndarray] = None, max_labels: int = 12) -> dict:
    if count <= 1:
        return {0: "1"}
    step = max(1, int(np.ceil(count / max_labels)))
    idxs = sorted(set([0, count - 1] + list(range(0, count, step))))
    marks = {}
    use_waves = waves is not None and waves.size == count and not np.array_equal(waves, np.arange(1, count + 1))
    for i in idxs:
        if use_waves:
            label = f"{waves[i]:.0f} nm"
        else:
            label = str(i + 1)
        marks[i] = {"label": label, "style": {"fontSize": "10px"}}
    return marks


def discover_datasets() -> List[Path]:
    if not DATA_DIR.exists():
        return []
    out = []
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_file() and p.name.endswith("_img") and (Path(str(p) + ".hdr")).exists():
            out.append(p)
    return out


def parse_envi_wavelengths_from_tags(tags: dict) -> Optional[np.ndarray]:
    w = tags.get("wavelength")
    if not w:
        return None
    s = w.strip().strip("{}")
    s = re.sub(r"[\n\r]+", " ", s)
    parts = [p.strip() for p in s.split(",") if p.strip()]
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    return np.array(vals, dtype=float) if vals else None


def load_wavelengths_for(path: Path, band_count: int) -> Optional[np.ndarray]:
    # 1) header tags
    try:
        with rasterio.open(path) as ds:
            tags_global = ds.tags()
        w = parse_envi_wavelengths_from_tags(tags_global)
        if w is not None and len(w) == band_count:
            return w
    except Exception:
        pass
    # 2) auxiliary text file
    if WAVELENGTHS_TXT.exists():
        try:
            w = np.loadtxt(WAVELENGTHS_TXT, dtype=float).reshape(-1)
            if w.size == band_count:
                return w
        except Exception:
            pass
    return None


def dataset_meta(path: Path):
    with rasterio.open(path) as ds:
        return {
            "width": ds.width,
            "height": ds.height,
            "count": ds.count,
            "dtype": ds.dtypes[0],
            "crs": str(ds.crs) if ds.crs else None,
            "transform": ds.transform,
            "nodata": ds.nodata,
        }


def compute_downscale(width: int, height: int, max_dim: int = 1024) -> int:
    scale = 1
    if max(width, height) > max_dim:
        scale = int(np.ceil(max(width, height) / max_dim))
    return max(1, scale)


def robust_stretch_uint8(arr: np.ndarray, q_low: float = 2, q_high: float = 98) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    valid = np.isfinite(a)
    if not np.any(valid):
        return np.zeros(a.shape, dtype=np.uint8)
    v = a[valid]
    vmin, vmax = np.percentile(v, [q_low, q_high])
    if not np.isfinite(vmin):
        vmin = float(np.min(v))
    if not np.isfinite(vmax):
        vmax = float(np.max(v))
    if vmax <= vmin:
        vmax = vmin + 1.0
    out = (a - vmin) / (vmax - vmin)
    out = np.clip(out, 0, 1)
    return (out * 255).astype(np.uint8)


def nearest_band_indices(waves: np.ndarray, targets: Tuple[float, float, float]) -> Tuple[int, int, int]:
    idx = []
    for t in targets:
        idx.append(int(np.nanargmin(np.abs(waves - float(t)))))
    return tuple(idx)  # type: ignore[return-value]


def read_band_scaled(path: Path, band_index0: int, downscale: int) -> np.ndarray:
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        out_h, out_w = max(1, h // downscale), max(1, w // downscale)
        # For single-band reads, use 2D out_shape; request masked array to handle nodata
        arr_ma = ds.read(
            band_index0 + 1,
            out_shape=(out_h, out_w),
            resampling=Resampling.bilinear,
            masked=True,
        )
        if getattr(arr_ma, "ndim", 2) == 3:
            arr_ma = arr_ma[0]
        arr = np.asarray(arr_ma.filled(np.nan), dtype=np.float32)
    return arr


def read_rgb_scaled(path: Path, ir: int, ig: int, ib: int, downscale: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        out_h, out_w = max(1, h // downscale), max(1, w // downscale)
        # Use 2D out_shape and masked arrays to propagate nodata -> NaN
        Rm = ds.read(ir + 1, out_shape=(out_h, out_w), resampling=Resampling.bilinear, masked=True)
        Gm = ds.read(ig + 1, out_shape=(out_h, out_w), resampling=Resampling.bilinear, masked=True)
        Bm = ds.read(ib + 1, out_shape=(out_h, out_w), resampling=Resampling.bilinear, masked=True)
        if Rm.ndim == 3:
            Rm = Rm[0]
        if Gm.ndim == 3:
            Gm = Gm[0]
        if Bm.ndim == 3:
            Bm = Bm[0]
        R = np.asarray(Rm.filled(np.nan), dtype=np.float32)
        G = np.asarray(Gm.filled(np.nan), dtype=np.float32)
        B = np.asarray(Bm.filled(np.nan), dtype=np.float32)
    return R, G, B


def read_spectrum_box(path: Path, row: int, col: int, box: int) -> np.ndarray:
    # Average a small box and return spectrum length==bands
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        r0 = max(0, int(row) - box // 2)
        c0 = max(0, int(col) - box // 2)
        r1 = min(h, r0 + box)
        c1 = min(w, c0 + box)
        window = rasterio.windows.Window.from_slices((r0, r1), (c0, c1))
        # read all bands in window => shape (bands, box_h, box_w); use masked arrays
        sub_ma = ds.read(window=window, masked=True)
        sub = np.asarray(sub_ma.filled(np.nan), dtype=np.float32)
        spec = np.nanmean(sub, axis=(1, 2))  # mean over y,x, ignore NaNs
    return spec


datasets = discover_datasets()
if not datasets:
    raise SystemExit("No radiance dataset found in ./data with matching ENVI header (*.hdr).")

default_path = datasets[0]
meta0 = dataset_meta(default_path)
waves0 = load_wavelengths_for(default_path, meta0["count"])
if waves0 is None:
    waves0 = np.arange(1, meta0["count"] + 1)

app: Dash = dash.Dash(__name__)
app.title = "AVIRIS-NG Explorer"

app.layout = html.Div([
    html.H3("AVIRIS-NG Radiance Explorer"),
    html.Div([
        html.Label("Dataset"),
        dcc.Dropdown(
            id="dataset",
            options=[{"label": p.name, "value": str(p)} for p in datasets],
            value=str(default_path),
            style={"width": "60%"},
        ),
    ]),
    html.Hr(),
    html.Div([
        html.Div([
            html.H4("Band Browser"),
            html.Div(id="dataset-meta"),
            dcc.Slider(
                id="band-index",
                min=0,
                max=int(meta0["count"]) - 1,
                step=1,
                value=0,
                marks=make_band_marks(int(meta0["count"]), waves0 if isinstance(waves0, np.ndarray) else None),
                tooltip={"placement": "bottom", "always_visible": False},
                updatemode="mouseup",
            ),
            html.Div(id="wavelength-info", style={"marginTop": "6px"}),
            html.Div([
                html.Label("Low %"),
                dcc.Slider(id="q-low", min=0, max=10, step=0.5, value=2),
                html.Label("High %"),
                dcc.Slider(id="q-high", min=90, max=100, step=0.5, value=98),
                html.Label("Downscale"),
                dcc.Slider(id="downscale", min=1, max=32, step=1, value=8),
            ], style={"marginTop": "10px"}),
            dcc.Graph(id="band-image", figure=go.Figure(), style={"height": "70vh"}),
        ], style={"flex": 1, "paddingRight": "10px"}),
        html.Div([
            html.H4("Spectrum at Row/Col"),
            html.Div([
                html.Label("Row (y)"), dcc.Input(id="row", type="number", min=0, value=int(meta0["height"]) // 2),
                html.Label("Col (x)"), dcc.Input(id="col", type="number", min=0, value=int(meta0["width"]) // 2),
                html.Label("Box"), dcc.Input(id="box", type="number", min=1, step=2, value=1),
                html.Button("Update Spectrum", id="update-spectrum", n_clicks=0, style={"marginLeft": "8px"}),
            ], style={"display": "flex", "gap": "10px", "alignItems": "center"}),
            dcc.Graph(id="spectrum-figure", figure=go.Figure(), style={"height": "40vh"}),
            html.Hr(),
            html.H4("RGB Composite (nm)"),
            html.Div([
                html.Label("R nm"), dcc.Input(id="rgb-r", type="number", value=660.0, step=5.0),
                html.Label("G nm"), dcc.Input(id="rgb-g", type="number", value=560.0, step=5.0),
                html.Label("B nm"), dcc.Input(id="rgb-b", type="number", value=470.0, step=5.0),
                html.Label("Downscale"), dcc.Input(id="rgb-downscale", type="number", value=4, min=1, step=1),
                html.Button("Update RGB", id="update-rgb", n_clicks=0, style={"marginLeft": "8px"}),
            ], style={"display": "flex", "gap": "10px", "alignItems": "center"}),
            dcc.Graph(id="rgb-image", figure=go.Figure(), style={"height": "40vh"}),
        ], style={"flex": 1, "paddingLeft": "10px"}),
    ], style={"display": "flex"}),
])


@app.callback(
    Output("dataset-meta", "children"),
    Output("band-index", "max"),
    Output("band-index", "marks"),
    Output("band-index", "value"),
    Output("row", "value"),
    Output("col", "value"),
    Input("dataset", "value"),
)
def on_dataset_change(dataset_value: str):
    path = Path(dataset_value)
    m = dataset_meta(path)
    meta_str = f"Shape: (bands, h, w)=({m['count']}, {m['height']}, {m['width']}), dtype={m['dtype']}, CRS={m['crs']}"
    # Compute marks using wavelengths if available
    w = load_wavelengths_for(path, m["count"])
    marks = make_band_marks(int(m["count"]), w if isinstance(w, np.ndarray) else None)
    return meta_str, int(m["count"]) - 1, marks, 0, int(m["height"]) // 2, int(m["width"]) // 2


@app.callback(
    Output("wavelength-info", "children"),
    Input("dataset", "value"),
    Input("band-index", "value"),
)
def show_wavelength(dataset_value: str, band_index: int):
    path = Path(dataset_value)
    m = dataset_meta(path)
    waves = load_wavelengths_for(path, m["count"])
    if waves is None:
        waves = np.arange(1, m["count"] + 1)
    if waves.size == m["count"] and not np.array_equal(waves, np.arange(1, m["count"] + 1)):
        return f"Band {band_index+1} — λ={waves[band_index]:.1f} nm"
    else:
        return f"Band {band_index+1}"


@app.callback(
    Output("band-image", "figure"),
    Input("dataset", "value"),
    Input("band-index", "value"),
    Input("q-low", "value"),
    Input("q-high", "value"),
    Input("downscale", "value"),
)
def update_band_image(dataset_value: str, band_index: int, q_low: float, q_high: float, downscale: int):
    path = Path(dataset_value)
    arr = read_band_scaled(path, int(band_index), max(1, int(downscale)))
    img = robust_stretch_uint8(arr, q_low=float(q_low), q_high=float(q_high))
    # Use Heatmap for robust grayscale cross-version compatibility
    fig = go.Figure(go.Heatmap(z=img, colorscale="gray", zmin=0, zmax=255, showscale=False))
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    fig.update_xaxes(title_text="x (pixels)")
    fig.update_yaxes(title_text="y (pixels)", scaleanchor="x", scaleratio=1, autorange="reversed")
    return fig


@app.callback(
    Output("spectrum-figure", "figure"),
    Input("update-spectrum", "n_clicks"),
    State("dataset", "value"),
    State("row", "value"),
    State("col", "value"),
    State("box", "value"),
)
def update_spectrum(n_clicks: int, dataset_value: str, row: int, col: int, box: int):
    if not dataset_value:
        return go.Figure()
    path = Path(dataset_value)
    m = dataset_meta(path)
    spec = read_spectrum_box(path, int(row), int(col), max(1, int(box)))
    waves = load_wavelengths_for(path, m["count"])
    if waves is None:
        waves = np.arange(1, m["count"] + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=waves, y=spec, mode="lines"))
    fig.update_layout(xaxis_title="Wavelength (nm)" if waves.size == m["count"] and not np.array_equal(waves, np.arange(1, m["count"] + 1)) else "Band index",
                      yaxis_title="Radiance",
                      margin=dict(l=40, r=10, t=30, b=40))
    return fig


@app.callback(
    Output("rgb-image", "figure"),
    Input("update-rgb", "n_clicks"),
    State("dataset", "value"),
    State("rgb-r", "value"),
    State("rgb-g", "value"),
    State("rgb-b", "value"),
    State("rgb-downscale", "value"),
)
def update_rgb(n_clicks: int, dataset_value: str, r_nm: float, g_nm: float, b_nm: float, downscale: int):
    if not dataset_value:
        return go.Figure()
    path = Path(dataset_value)
    m = dataset_meta(path)
    waves = load_wavelengths_for(path, m["count"])
    if waves is None:
        waves = np.arange(1, m["count"] + 1)
    if waves.dtype.kind != 'f':  # wavelengths unavailable
        # Fallback to three arbitrary bands near 660/560/470 by index
        targets = (int(m["count"]*0.65), int(m["count"]*0.5), int(m["count"]*0.35))
        ir, ig, ib = targets
    else:
        ir, ig, ib = nearest_band_indices(waves, (float(r_nm), float(g_nm), float(b_nm)))
    R, G, B = read_rgb_scaled(path, ir, ig, ib, max(1, int(downscale)))
    R8 = robust_stretch_uint8(R)
    G8 = robust_stretch_uint8(G)
    B8 = robust_stretch_uint8(B)
    rgb = np.dstack([R8, G8, B8])
    fig = go.Figure(go.Image(z=rgb))
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    fig.update_xaxes(title_text="x (pixels)")
    fig.update_yaxes(title_text="y (pixels)", scaleanchor="x", scaleratio=1, autorange="reversed")
    return fig


if __name__ == "__main__":
    app.run(debug=True)
