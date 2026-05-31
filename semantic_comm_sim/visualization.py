"""Pure-Python visualization helpers for semantic communication simulations.

The module intentionally uses only the Python standard library.  It can render
SVG charts for reports/CI artifacts and provides a small Tkinter viewer for
local graphical inspection when a desktop display is available.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


@dataclass(frozen=True)
class SeriesSpec:
    """Description of one metric series in a chart."""

    key: str
    label: str
    color: str
    transform: Callable[[float], float] = lambda value: value


DEFAULT_SWEEP_SERIES = (
    SeriesSpec("mean_semantic_similarity", "Semantic similarity", "#2563eb"),
    SeriesSpec("mean_bleu1", "BLEU-1", "#16a34a"),
    SeriesSpec("checksum_success_rate", "Checksum success", "#9333ea"),
    SeriesSpec("mean_ber", "BER", "#dc2626"),
)


def render_snr_sweep_svg(
    rows: Sequence[dict[str, float]],
    title: str = "Semantic Communication SNR Sweep",
    width: int = 960,
    height: int = 560,
    series: Sequence[SeriesSpec] = DEFAULT_SWEEP_SERIES,
) -> str:
    """Render SNR-sweep metrics as an SVG line chart.

    The chart uses a shared 0..1 y-axis because the bundled metrics are rates or
    normalized scores.  Values outside that range are clipped to keep the plot
    readable when custom metrics are supplied.
    """
    if not rows:
        raise ValueError("rows must contain at least one sweep result")
    if width < 400 or height < 300:
        raise ValueError("chart dimensions are too small")

    margin_left = 86
    margin_right = 210
    margin_top = 64
    margin_bottom = 78
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    if plot_width <= 0 or plot_height <= 0:
        raise ValueError("chart dimensions leave no room for plotting")

    snr_values = [float(row["snr_db"]) for row in rows]
    min_x = min(snr_values)
    max_x = max(snr_values)
    x_span = max(max_x - min_x, 1.0)

    def x_coord(snr_db: float) -> float:
        return margin_left + ((snr_db - min_x) / x_span) * plot_width

    def y_coord(value: float) -> float:
        clipped = min(1.0, max(0.0, value))
        return margin_top + (1.0 - clipped) * plot_height

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{html.escape(title)}</title>",
        "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>",
        f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#111827">{html.escape(title)}</text>',
    ]

    # Grid and y-axis labels.
    for tick in range(0, 6):
        value = tick / 5
        y = y_coord(value)
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_width}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{margin_left - 14}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{value:.1f}</text>')

    # X-axis ticks use actual SNR values from the sweep.
    for snr_db in snr_values:
        x = x_coord(snr_db)
        parts.append(f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_height}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{x:.1f}" y="{margin_top + plot_height + 28}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{snr_db:g}</text>')

    axis_x = margin_left + plot_width
    axis_y = margin_top + plot_height
    parts.extend(
        [
            f'<line x1="{margin_left}" y1="{axis_y}" x2="{axis_x}" y2="{axis_y}" stroke="#111827" stroke-width="1.5"/>',
            f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{axis_y}" stroke="#111827" stroke-width="1.5"/>',
            f'<text x="{margin_left + plot_width / 2:.1f}" y="{height - 24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" fill="#111827">SNR (dB)</text>',
            f'<text x="22" y="{margin_top + plot_height / 2:.1f}" text-anchor="middle" transform="rotate(-90 22 {margin_top + plot_height / 2:.1f})" font-family="Arial, sans-serif" font-size="14" fill="#111827">Normalized metric</text>',
        ]
    )

    legend_x = margin_left + plot_width + 32
    legend_y = margin_top + 8
    rendered = 0
    for spec in series:
        points: list[tuple[float, float, float]] = []
        for row, snr_db in zip(rows, snr_values):
            if spec.key not in row:
                continue
            raw_value = spec.transform(float(row[spec.key]))
            points.append((x_coord(snr_db), y_coord(raw_value), raw_value))
        if not points:
            continue
        polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
        parts.append(f'<polyline points="{polyline}" fill="none" stroke="{spec.color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y, value in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{spec.color}"><title>{html.escape(spec.label)}: {value:.4f}</title></circle>')
        item_y = legend_y + rendered * 28
        parts.append(f'<line x1="{legend_x}" y1="{item_y}" x2="{legend_x + 28}" y2="{item_y}" stroke="{spec.color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 38}" y="{item_y + 5}" font-family="Arial, sans-serif" font-size="13" fill="#111827">{html.escape(spec.label)}</text>')
        rendered += 1

    parts.append("</svg>")
    return "\n".join(parts)


def write_snr_sweep_svg(path: str | Path, rows: Sequence[dict[str, float]], title: str = "Semantic Communication SNR Sweep") -> None:
    """Write an SNR-sweep SVG chart to disk."""
    Path(path).write_text(render_snr_sweep_svg(rows, title=title), encoding="utf-8")


def render_html_report(rows: Sequence[dict[str, float]], title: str = "Semantic Communication Simulation Report") -> str:
    """Render a self-contained HTML report containing the SVG chart and data table."""
    svg = render_snr_sweep_svg(rows, title="Semantic Communication SNR Sweep")
    headers = list(rows[0].keys()) if rows else []
    header_cells = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{float(row[header]):.6f}</td>" for header in headers)
        body_rows.append(f"<tr>{cells}</tr>")
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            f"<title>{html.escape(title)}</title>",
            "<style>body{font-family:Arial,sans-serif;margin:2rem;color:#111827}table{border-collapse:collapse;margin-top:1rem}th,td{border:1px solid #d1d5db;padding:.45rem .65rem;text-align:right}th{background:#f3f4f6}figure{margin:0;overflow-x:auto}</style>",
            "</head>",
            "<body>",
            f"<h1>{html.escape(title)}</h1>",
            f"<figure>{svg}</figure>",
            "<h2>Raw metrics</h2>",
            f"<table><thead><tr>{header_cells}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>",
            "</body>",
            "</html>",
        ]
    )


def write_html_report(path: str | Path, rows: Sequence[dict[str, float]], title: str = "Semantic Communication Simulation Report") -> None:
    """Write a self-contained HTML report to disk."""
    Path(path).write_text(render_html_report(rows, title=title), encoding="utf-8")


def show_snr_sweep_window(rows: Sequence[dict[str, float]], title: str = "Semantic Communication SNR Sweep") -> None:
    """Open a small Tkinter window that graphically displays sweep metrics.

    This viewer is intentionally minimal so it remains standard-library only.
    Use SVG/HTML output for headless CI environments.
    """
    import tkinter as tk

    if not rows:
        raise ValueError("rows must contain at least one sweep result")

    root = tk.Tk()
    root.title(title)
    width = 980
    height = 620
    canvas = tk.Canvas(root, width=width, height=height, bg="white")
    canvas.pack(fill=tk.BOTH, expand=True)

    margin_left = 86
    margin_right = 230
    margin_top = 70
    margin_bottom = 86
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    snr_values = [float(row["snr_db"]) for row in rows]
    min_x = min(snr_values)
    max_x = max(snr_values)
    x_span = max(max_x - min_x, 1.0)

    def x_coord(snr_db: float) -> float:
        return margin_left + ((snr_db - min_x) / x_span) * plot_width

    def y_coord(value: float) -> float:
        return margin_top + (1.0 - min(1.0, max(0.0, value))) * plot_height

    canvas.create_text(width / 2, 32, text=title, font=("Arial", 20, "bold"), fill="#111827")
    for tick in range(0, 6):
        value = tick / 5
        y = y_coord(value)
        canvas.create_line(margin_left, y, margin_left + plot_width, y, fill="#e5e7eb")
        canvas.create_text(margin_left - 14, y, text=f"{value:.1f}", anchor="e", font=("Arial", 10), fill="#4b5563")
    for snr_db in snr_values:
        x = x_coord(snr_db)
        canvas.create_line(x, margin_top, x, margin_top + plot_height, fill="#f3f4f6")
        canvas.create_text(x, margin_top + plot_height + 24, text=f"{snr_db:g}", font=("Arial", 10), fill="#4b5563")
    canvas.create_line(margin_left, margin_top + plot_height, margin_left + plot_width, margin_top + plot_height, fill="#111827", width=2)
    canvas.create_line(margin_left, margin_top, margin_left, margin_top + plot_height, fill="#111827", width=2)
    canvas.create_text(margin_left + plot_width / 2, height - 30, text="SNR (dB)", font=("Arial", 12), fill="#111827")

    legend_x = margin_left + plot_width + 32
    legend_y = margin_top + 8
    rendered = 0
    for spec in DEFAULT_SWEEP_SERIES:
        points = []
        for row, snr_db in zip(rows, snr_values):
            if spec.key in row:
                points.extend([x_coord(snr_db), y_coord(float(row[spec.key]))])
        if len(points) < 2:
            continue
        canvas.create_line(*points, fill=spec.color, width=3, smooth=False)
        for index in range(0, len(points), 2):
            x = points[index]
            y = points[index + 1]
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=spec.color, outline=spec.color)
        item_y = legend_y + rendered * 28
        canvas.create_line(legend_x, item_y, legend_x + 28, item_y, fill=spec.color, width=3)
        canvas.create_text(legend_x + 38, item_y, text=spec.label, anchor="w", font=("Arial", 11), fill="#111827")
        rendered += 1

    root.mainloop()
