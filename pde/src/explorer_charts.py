"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/20/2026
"""

from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from urllib.parse import urljoin

import numpy as np
from PIL import Image
import plotly.graph_objects as go

from .explorer import COMPARTMENT_LABELS, COMPARTMENTS, ROOT, anatomy_quantities


INK = "#17263D"
MUTED = "#51627B"
BLUE = "#155ED2"
TEAL = "#0F766E"
GRID = "#E6ECF5"
ANATOMY_IMAGE = "app/static/anatomy-torso.png"
ANATOMY_REGIONS = ("Stomach", "Intestine", "Liver")  # The indexed mask uses these IDs starting at 1.
REGION_COLORS = {
    "Stomach": (180, 107, 23),
    "Intestine": (19, 127, 124),
    "Liver": (104, 62, 149),
    "Central Blood": (21, 94, 210),
    "Vascular": (29, 137, 175),
    "Tissue": (47, 128, 81),
}
QUANTITY_EMPTY = (235, 238, 244)
# Coordinates are for the fixed anterior projection, with the subject's right on the viewer's left.
COMPARTMENT_MARKS = {
    "Stomach": ((342, 291), (527, 328)),
    "Intestine": ((304, 208), (527, 217)),
    "Liver": ((259, 320), (91, 320)),
    "Central Blood": ((300, 414), (91, 414)),
}
BODY_TRANSFERS = {
    ("Stomach", "Intestine"): ((345, 275), (315, 222)),
    ("Intestine", "Liver"): ((294, 224), (262, 304)),
    ("Central Blood", "Liver"): ((292, 402), (264, 337)),
    ("Liver", "Central Blood"): ((264, 337), (292, 402)),
}
TRANSFER_NODES = {
    "Stomach": (90, 156),
    "Intestine": (300, 156),
    "Liver": (510, 156),
    "Central Blood": (510, 49),
    "Peripheral Bed": (260, 49),
}
TRANSFER_EDGES = {
    ("Stomach", "Intestine"): ((168, 156), (222, 156)),
    ("Intestine", "Liver"): ((378, 156), (432, 156)),
    ("Central Blood", "Liver"): ((488, 73), (488, 132)),
    ("Liver", "Central Blood"): ((532, 132), (532, 73)),
    ("Central Blood", "Peripheral Bed"): ((432, 59), (338, 59)),
    ("Peripheral Bed", "Central Blood"): ((338, 39), (432, 39)),
}
FONT = "system-ui, -apple-system, Segoe UI, sans-serif"


# Assigned contribution: Codex
# Encodes the torso image as an embeddable data URI for figures without a page URL.
@lru_cache(maxsize=1)
def embedded_anatomy_image():
    image = (ROOT / "static" / "anatomy-torso.png").read_bytes()
    return "data:image/png;base64," + b64encode(image).decode("ascii")


# Assigned contribution: Codex
# Loads and caches the anatomy image mask used to locate the region overlays.
@lru_cache(maxsize=1)
def anatomy_mask():
    with Image.open(ROOT / "static" / "anatomy-regions.png") as image:
        return image.convert("P")


# Assigned contribution: Codex
# Builds a transparent overlay for the anatomy regions using the supplied opacity levels and
# configured colors.
@lru_cache(maxsize=128)
def organ_overlay(opacities):
    mask = anatomy_mask().copy()
    palette = (channel for name in ANATOMY_REGIONS for channel in REGION_COLORS[name])
    mask.putpalette((0, 0, 0, *palette))
    buffer = BytesIO()
    mask.save(buffer, format="PNG", bits=2, transparency=bytes((0, *opacities)))
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


# Assigned contribution: Codex
# Normalizes a displayed quantity relative to its peak so anatomy colors can track changes over
# time.
def quantity_level(value, peak):
    # Keep small values visible while holding the scale fixed over the full playback.
    return float(np.sqrt(np.clip(value/peak, 0, 1))) if peak else 0.


# Assigned contribution: Codex
# Maps a named compartment and intensity level to its display color.
def quantity_color(name, level):
    rgb = (round(start+(end-start)*level) for start, end in zip(QUANTITY_EMPTY, REGION_COLORS[name]))
    return "rgb({},{},{})".format(*rgb)


# Assigned contribution: Codex
# Creates a Plotly figure with the shared visual defaults and the requested height and legend
# setting.
def chart(height, *, legend=False):
    fig = go.Figure()
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=7, r=9, t=16, b=7),
        font=dict(family=FONT, size=13, color=INK), hoverlabel=dict(bgcolor="#FFFFFF", font_size=13),
        showlegend=legend, legend=dict(orientation="h", y=1.04, x=0, yanchor="bottom"),
        uirevision=True,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


# Assigned contribution: Codex
# Adds a line segment between two plot coordinates using the specified color.
def line_shape(fig, start, end, color):
    fig.add_shape(type="line", x0=start[0], y0=start[1], x1=end[0], y1=end[1],
                  line=dict(color=color, width=1))


# Assigned contribution: Codex
# Adds a circular plot shape with the given center, radius, fill, and optional outline.
def dot(fig, x, y, radius, fill, outline=None):
    fig.add_shape(type="circle", x0=x-radius, x1=x+radius, y0=y-radius, y1=y+radius,
                  fillcolor=fill, line=dict(color=outline, width=1.6 if outline else 0))


# Assigned contribution: Codex
# Draws a routed flow arrow and optionally attaches hover text describing the transfer.
def flow_arrow(fig, points, width, color, label=None):
    start, end = np.asarray(points)
    samples = np.linspace(start, end, 16)
    fig.add_trace(go.Scatter(
        x=samples[:, 0].tolist(), y=samples[:, 1].tolist(), mode="lines",
        line=dict(color=color, width=width),
        hovertemplate=f"{label}<extra></extra>" if label else None,
        hoverinfo=None if label else "skip",
    ))
    x, y = end
    ax, ay = samples[-4]
    fig.add_annotation(x=x, y=y, ax=ax, ay=ay, xref="x", yref="y", axref="x", ayref="y",
                       text="", showarrow=True, arrowhead=3, arrowcolor=color, arrowwidth=width,
                       arrowsize=1.05, captureevents=False)


# Assigned contribution: Codex
# Adds the peripheral-tissue summary strip with vascular and tissue values, units, and selection
# styling.
def peripheral_strip(fig, selected, values, levels, unit):
    color = BLUE if selected else INK
    line_shape(fig, (300, 137), (300, 123), "#BCCBDE")
    fig.add_shape(type="path", path=(
        "M 111,101 Q 111,123 133,123 L 467,123 Q 489,123 489,101 "
        "L 489,57 Q 489,35 467,35 L 133,35 Q 111,35 111,57 Z"
    ), fillcolor="#F0F6FF" if selected else "#FAFBFE",
        line=dict(color="#B9D2F7" if selected else "#DCE5F1", width=1.2), layer="below")
    fig.add_annotation(x=300, y=105, text="<b>Peripheral Tissue</b>", showarrow=False,
                       captureevents=False, font=dict(color=color, size=12))
    line_shape(fig, (300, 47), (300, 83), "#DCE5F1")
    for name, x in (("Vascular", 204), ("Tissue", 394)):
        dot(fig, x-55, 65, 6, quantity_color(name, levels[name]), "#B3C8E4")
        fig.add_annotation(x=x+9, y=66, text=f"{name}<br><b>{values[name]:.3g} {unit}</b>",
                           showarrow=False, captureevents=False, align="center",
                           font=dict(color=INK, size=12))


# Assigned contribution: Codex
# Builds a frame-specific selectable anatomy diagram with organ shading and readouts. Uses an
# embedded asset when no page URL is supplied.
def flow_diagram(data, frame, selected, *, mode="Concentration", page_url=None):
    quantities, unit = anatomy_quantities(data, mode)
    displayed = {name: series for name, series in zip(COMPARTMENTS[:2], data.amounts.T[:2])}
    displayed.update(quantities)
    peaks = {name: float(series.max()) for name, series in displayed.items()}
    values = {name: float(series[frame]) for name, series in displayed.items()}
    levels = {name: quantity_level(value, peaks[name]) for name, value in values.items()}
    fig = chart(410)
    # Embed the asset for standalone charts where Streamlit has no browser URL.
    anatomy_source = urljoin(page_url.rstrip("/")+"/", ANATOMY_IMAGE) if page_url else embedded_anatomy_image()
    anatomy_layout = dict(xref="x", yref="y", x=142, y=505, sizex=316, sizey=399.35,
                          sizing="stretch", layer="below")
    fig.add_layout_image(source=anatomy_source, **anatomy_layout)
    opacities = tuple(round(205*levels.get(name, 0.)) for name in ANATOMY_REGIONS)
    if any(opacities):
        overlay_layout = {**anatomy_layout, "x": 300, "xanchor": "center"}
        fig.add_layout_image(source=organ_overlay(opacities), **overlay_layout)

    hit_x, hit_y, hit_names, hit_amounts = [], [], [], []

    # Assigned contribution: Codex
    # Collects chart coordinates, compartment identifiers, and hover text for selectable markers
    # on the anatomy diagram.
    def hotspot(x, y, name, text):
        hit_x.append(x)
        hit_y.append(y)
        hit_names.append(name)
        hit_amounts.append(text)

    for name, ((x, y), (label_x, label_y)) in COMPARTMENT_MARKS.items():
        readout = f"{values[name]:.3g} {unit if name in quantities else 'mg'}"
        label_edge = label_x + (55 if label_x < x else -47)
        line_shape(fig, (label_edge, label_y), (x, y), "#BCCBDE")
        hotspot(x, y, name, readout)
        for offset in (-26, 0, 26):
            hotspot(label_x+offset, label_y, name, readout)
        active = name == selected
        if active:
            dot(fig, x, y, 14, "rgba(21,94,210,0.16)")
        fill = quantity_color(name, levels[name])
        dot(fig, x, y, 7 if name == "Central Blood" else 5, fill, BLUE if active else "#8297B2")
        fig.add_annotation(x=label_x, y=label_y, text=f"<b>{name}</b><br>{readout}",
                           showarrow=False, captureevents=False, align="center",
                           font=dict(color=BLUE if active else INK, size=12))

    peripheral_strip(fig, selected == "Peripheral Bed", values, levels, unit)
    peripheral_readout = "<br>".join(f"{name} {values[name]:.3g} {unit}" for name in ("Vascular", "Tissue"))
    for x, y in ((300, 105), (205, 66), (295, 66), (395, 66)):
        hotspot(x, y, "Peripheral Bed", peripheral_readout)

    fig.add_trace(go.Scatter(
        x=hit_x, y=hit_y, customdata=hit_names, text=hit_amounts, mode="markers",
        marker=dict(size=40, color="rgba(0,0,0,0.003)"),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        hovertemplate="<b>%{customdata}</b><br>%{text}<extra></extra>",
    ))

    scale = max(float(rates.max()) for rates in data.transfers.values()) or 1.
    for edge, points in BODY_TRANSFERS.items():
        rate = float(data.transfers[edge][frame])
        if rate <= 1e-12:
            continue
        highlighted = selected in edge
        width = 1.25 + np.sqrt(rate/scale) if highlighted else 1.1
        color = BLUE if highlighted else "#819FC8"
        flow_arrow(fig, points, width, color, f"{edge[0]} → {edge[1]}<br>{rate:.4g} mg/s")

    if dosing_active(data, frame):
        if data.dose_target == "Stomach":
            points, label, position = ((397, 351), (354, 305)), "Oral Dose", (419, 364)
        else:
            points, label, position = ((401, 445), (317, 419)), "IV Dose", (422, 453)
        flow_arrow(fig, points, 1.65, TEAL)
        fig.add_annotation(x=position[0], y=position[1], text=label, showarrow=False,
                           captureevents=False, font=dict(color=TEAL, size=12))
    fig.update_layout(clickmode="event+select", dragmode=False, margin=dict(l=0, r=0, t=0, b=0),
                      meta={"unit": unit, "peaks": peaks})
    fig.update_xaxes(visible=False, range=[0, 600], fixedrange=True, constrain="domain")
    fig.update_yaxes(visible=False, range=[26, 512], fixedrange=True, constrain="domain", scaleanchor="x")
    return fig


# Assigned contribution: Eve Zhang
# Returns whether the frame represents the dosing event or falls before the end of an infusion.
def dosing_active(data, frame):
    return frame == 0 or data.time[frame] < data.infusion_end


# Assigned contribution: Codex
# Builds a selectable compartment map with rate-dependent arrows, transfer hover labels in mg/s,
# and an indicator for the dose route.
def transfer_map(data, frame, selected):
    fig = chart(200)
    nodes = tuple(TRANSFER_NODES)
    x, y = zip(*TRANSFER_NODES.values())
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", customdata=nodes,
        text=[COMPARTMENT_LABELS.get(name, name) for name in nodes],
        marker=dict(size=43, color="rgba(0,0,0,0.003)"),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        hovertemplate="%{text}<extra></extra>",
    ))
    for name, (x, y) in TRANSFER_NODES.items():
        active = name == selected
        hue = "Tissue" if name == "Peripheral Bed" else name
        fig.add_shape(type="rect", x0=x-74, x1=x+74, y0=y-20, y1=y+20, layer="below",
                      fillcolor=quantity_color(hue, .12),
                      line=dict(color=BLUE if active else "#D6DFED", width=1.7 if active else 1))
        label = COMPARTMENT_LABELS.get(name, name)
        if " " in label:
            label = label.replace(" ", "<br>")
        fig.add_annotation(x=x, y=y, text=f"<b>{label}</b>", showarrow=False, captureevents=False,
                           align="center", font=dict(color=BLUE if active else INK, size=12))

    for edge, points in TRANSFER_EDGES.items():
        rate = float(data.transfers[edge][frame])
        source, target = (COMPARTMENT_LABELS.get(name, name) for name in edge)
        color = (BLUE if selected in edge else "#516C90") if rate > 1e-12 else "#BDCADC"
        flow_arrow(fig, points, 1.9 if rate > 1e-12 else 1.2, color,
                   f"{source} → {target}<br>{rate:.4g} mg/s")

    oral = data.dose_target == "Stomach"
    x = TRANSFER_NODES[data.dose_target][0]
    points, label_y = (((x, 193), (x, 180)), 210) if oral else (((x, 13), (x, 25)), -1)
    color = TEAL if dosing_active(data, frame) else "#BDCADC"
    flow_arrow(fig, points, 1.4, color)
    fig.add_annotation(x=x, y=label_y, text="Oral Dose" if oral else "IV Dose", showarrow=False,
                       captureevents=False, font=dict(color=TEAL if dosing_active(data, frame) else MUTED, size=11))

    fig.update_layout(clickmode="event+select", dragmode=False, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False, range=[0, 600], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-13, 222], fixedrange=True)
    return fig


# Assigned contribution: Eve Zhang
# Plots named time series against seconds and marks the active playback frame with a vertical
# line.
def series_chart(time, series, *, frame, y_label, height=214):
    fig = chart(height, legend=len(series) > 1)
    for (label, values), color in zip(series.items(), (BLUE, TEAL)):
        if label in REGION_COLORS:
            color = quantity_color(label, 1.)
        fig.add_trace(go.Scatter(
            x=time, y=values, name=label, mode="lines", line=dict(color=color, width=2.5),
            hovertemplate="%{x:.2f} s<br>%{y:.4g}<extra>%{fullData.name}</extra>",
        ))
    fig.add_vline(x=time[frame], line_color=MUTED, line_dash="dot")
    fig.update_xaxes(title="Time (s)", range=[float(time[0]), float(time[-1])])
    fig.update_yaxes(title=y_label, rangemode="tozero")
    return fig


# Assigned contribution: Eve Zhang
# Plots one concentration field in mg/L on the supplied cell edges in mm, using a common color
# scale across all frames and an optional vessel wall marker.
def concentration_chart(field, frame, x_edges, y_edges, *, radial, radius=None):
    # Keep the display scale fixed throughout the run, including the zero-dose initial frame.
    maximum = float(np.max(field)) or 1.0
    fig = chart(280)
    fig.add_trace(go.Heatmap(
        x=x_edges, y=y_edges, z=field[frame], zmin=0.0, zmax=maximum,
        colorscale=[[0.0, "#F0F5FE"], [0.24, "#9BC9FF"], [0.55, "#397EDC"], [1, "#152D77"]],
        colorbar=dict(title=dict(text="mg/L"), thickness=11, len=0.84),
        hovertemplate="Axial: %{x:.3g} mm<br>Position: %{y:.3g} mm<br>%{z:.4g} mg/L<extra></extra>",
    ))
    if radius is not None:
        fig.add_hline(y=radius, line_color="#344966", line_dash="dash", line_width=1.5)
    fig.update_xaxes(title="Axial Position (mm)", range=[x_edges[0], x_edges[-1]])
    fig.update_yaxes(title="Radius (mm)" if radial else "Transverse Position (mm)",
                     range=[y_edges[0], y_edges[-1]])
    return fig


# Assigned contribution: Victoria Liu
# Plots predicted concentration and measured means with standard deviation bars, converting time
# to hours.
def fit_chart(curves, observations):
    fig = chart(410, legend=True)
    fig.update_layout(margin=dict(l=7, r=9, t=34, b=7))
    fig.add_trace(go.Scatter(
        name="Model Prediction", mode="lines", line=dict(color=BLUE, width=2.5),
        x=[float(row["time_s"]) / 3600 for row in curves],
        y=[float(row["plasma_mg_L"]) for row in curves],
        hovertemplate="%{x:.2f} h<br>%{y:.3f} mg/L<extra>Model Prediction</extra>",
    ))
    fig.add_trace(go.Scatter(
        name="Observed Mean ± SD", mode="markers", marker=dict(color=TEAL, size=7),
        x=[float(row["time_s"]) / 3600 for row in observations],
        y=[float(row["observed_mg_L"]) for row in observations],
        error_y=dict(type="data", array=[float(row["sd_mg_L"]) for row in observations],
                     color=TEAL, thickness=1.3, width=3),
        hovertemplate="%{x:.2f} h<br>%{y:.3f} mg/L<extra>Observed Mean</extra>",
    ))
    fig.update_xaxes(title="Time (h)")
    fig.update_yaxes(title="Plasma Concentration (mg/L)", rangemode="tozero")
    return fig
