"""Reproducible CPU-only figure generator (SVG + PNG).

Generates vector SVG directly (zero external runtime dependency beyond stdlib + numpy)
and raster PNG via matplotlib (if installed) or Pillow (built-in fallback).
Uses colorblind-safe Okabe-Ito palette, distinct line/hatch cues for diagnostic-only
curves, explicit zero reference lines, 95% CI error bars, units, and sign directions.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_GRAY = "#555555"
C_DARK = "#222222"
C_GRID = "#E2E6EA"
C_BG = "#FFFFFF"


def _hex_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _render_horizontal_bar_ci(
    out_svg: Path,
    out_png: Path,
    *,
    title: str,
    subtitle: str,
    xlabel: str,
    items: Sequence[Dict[str, object]],
    xlim: Tuple[float, float],
    ref_lines: Sequence[Tuple[float, str, str, bool]] = (),
) -> Dict[str, object]:
    """Render a horizontal bar/forest plot with optional 95% CIs to SVG and PNG."""
    w, h = 920, 140 + 44 * len(items)
    ml, mr, mt, mb = 270, 120, 76, 56
    pw, ph = w - ml - mr, h - mt - mb
    xmin, xmax = xlim

    def sx(val: float) -> float:
        return ml + (val - xmin) / (xmax - xmin) * pw

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="{C_BG}"/>',
        '<defs>'
        '<pattern id="diagHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#FFFFFF" stroke-width="2.5" stroke-opacity="0.65"/>'
        '</pattern></defs>',
        f'<text x="{ml}" y="28" font-family="sans-serif" font-size="16" font-weight="bold" fill="{C_DARK}">{escape(title)}</text>',
        f'<text x="{ml}" y="48" font-family="sans-serif" font-size="11.5" fill="{C_GRAY}">{escape(subtitle)}</text>',
    ]

    # Gridlines & x-ticks
    n_ticks = 6
    for i in range(n_ticks + 1):
        xv = xmin + (xmax - xmin) * i / n_ticks
        px = sx(xv)
        svg.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt+ph}" stroke="{C_GRID}" stroke-width="1"/>')
        svg.append(
            f'<text x="{px:.1f}" y="{mt+ph+18}" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="{C_GRAY}">{xv:+.4f}</text>'
        )

    # Reference lines
    for rx, rcol, rlbl, dashed in ref_lines:
        px = sx(rx)
        dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
        svg.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt+ph}" stroke="{rcol}" stroke-width="1.5"{dash_attr}/>')
        if rlbl:
            svg.append(
                f'<text x="{px+4:.1f}" y="{mt-6}" font-family="sans-serif" font-size="10" fill="{rcol}">{escape(rlbl)}</text>'
            )

    # Bars & CIs
    zero_x = sx(0.0)
    row_h = ph / max(len(items), 1)
    for idx, it in enumerate(items):
        cy = mt + (idx + 0.5) * row_h
        val = float(it["value"])
        col = str(it.get("color", C_BLUE))
        diag = bool(it.get("diagnostic_only", False))
        lbl = str(it["label"])
        bar_h = min(24.0, row_h * 0.56)
        x0 = min(zero_x, sx(val))
        bw = max(1.0, abs(sx(val) - zero_x))
        svg.append(
            f'<rect x="{x0:.1f}" y="{cy - bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'fill="{col}" stroke="{C_DARK}" stroke-width="0.9"{" stroke-dasharray=\"4,3\"" if diag else ""}/>'
        )
        if diag:
            svg.append(
                f'<rect x="{x0:.1f}" y="{cy - bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="url(#diagHatch)"/>'
            )
        lo = it.get("ci_low")
        hi = it.get("ci_high")
        if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
            xlo, xhi = sx(float(lo)), sx(float(hi))
            svg.append(f'<line x1="{xlo:.1f}" y1="{cy:.1f}" x2="{xhi:.1f}" y2="{cy:.1f}" stroke="{C_DARK}" stroke-width="1.8"/>')
            svg.append(f'<line x1="{xlo:.1f}" y1="{cy-5:.1f}" x2="{xlo:.1f}" y2="{cy+5:.1f}" stroke="{C_DARK}" stroke-width="1.5"/>')
            svg.append(f'<line x1="{xhi:.1f}" y1="{cy-5:.1f}" x2="{xhi:.1f}" y2="{cy+5:.1f}" stroke="{C_DARK}" stroke-width="1.5"/>')
            tx = max(sx(val), xhi) + 8
        else:
            tx = max(sx(val), zero_x) + 8
        svg.append(
            f'<text x="{ml-10}" y="{cy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="{C_DARK}">{escape(lbl)}</text>'
        )
        svg.append(
            f'<text x="{min(tx, w-10):.1f}" y="{cy+4:.1f}" text-anchor="start" font-family="monospace" font-size="10.5" fill="{C_DARK}">{val:+.6f}</text>'
        )

    svg.append(
        f'<text x="{ml + pw/2:.1f}" y="{h-14}" text-anchor="middle" font-family="sans-serif" font-size="11.5" fill="{C_DARK}">{escape(xlabel)}</text>'
    )
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")

    # Pillow PNG rendering (guaranteed offline, zero matplotlib requirement)
    scale = 2
    img = Image.new("RGB", (w * scale, h * scale), _hex_rgb(C_BG))
    dr = ImageDraw.Draw(img)
    dr.text((ml * scale, 18 * scale), title, fill=_hex_rgb(C_DARK))
    dr.text((ml * scale, 40 * scale), subtitle, fill=_hex_rgb(C_GRAY))
    for i in range(n_ticks + 1):
        xv = xmin + (xmax - xmin) * i / n_ticks
        px = int(round(sx(xv) * scale))
        dr.line([(px, mt * scale), (px, (mt + ph) * scale)], fill=_hex_rgb(C_GRID), width=2)
        dr.text((px - 28, (mt + ph + 10) * scale), f"{xv:+.4f}", fill=_hex_rgb(C_GRAY))
    for rx, rcol, _, _ in ref_lines:
        px = int(round(sx(rx) * scale))
        dr.line([(px, mt * scale), (px, (mt + ph) * scale)], fill=_hex_rgb(rcol), width=3)
    for idx, it in enumerate(items):
        cy = int(round((mt + (idx + 0.5) * row_h) * scale))
        val = float(it["value"])
        col = _hex_rgb(str(it.get("color", C_BLUE)))
        bar_h = int(round(min(24.0, row_h * 0.56) * scale))
        x0 = int(round(min(zero_x, sx(val)) * scale))
        x1 = int(round(max(zero_x, sx(val)) * scale))
        dr.rectangle([x0, cy - bar_h // 2, max(x1, x0 + 2), cy + bar_h // 2], fill=col, outline=_hex_rgb(C_DARK), width=2)
        lo = it.get("ci_low")
        hi = it.get("ci_high")
        if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
            xlo, xhi = int(round(sx(float(lo)) * scale)), int(round(sx(float(hi)) * scale))
            dr.line([(xlo, cy), (xhi, cy)], fill=_hex_rgb(C_DARK), width=3)
            dr.line([(xlo, cy - 8), (xlo, cy + 8)], fill=_hex_rgb(C_DARK), width=3)
            dr.line([(xhi, cy - 8), (xhi, cy + 8)], fill=_hex_rgb(C_DARK), width=3)
        dr.text((16 * scale, cy - 8), str(it["label"])[:36], fill=_hex_rgb(C_DARK))
        dr.text((int(round((max(sx(val), zero_x) + 8) * scale)), cy - 8), f"{val:+.6f}", fill=_hex_rgb(C_DARK))
    dr.text((int(round((ml + pw * 0.25) * scale)), (h - 22) * scale), xlabel, fill=_hex_rgb(C_DARK))
    img.save(out_png)
    return {"svg": str(out_svg.name), "png": str(out_png.name), "n_items": len(items)}


def generate_all_figures(summary: Dict[str, object], fig_dir: Path) -> Dict[str, object]:
    """Generate Fig 2, Fig 3, and Fig 4 numerical verification charts from recomputed summary."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = {}

    # Fig 2: Memory-only + G1 epsilon contrasts (reported/summary redraw + recomputed)
    mem = summary["memory_only"]
    g1c = summary["g1_contrasts_25"]
    fig2_items = [
        {
            "label": "Memory Arm 5: recent - joint",
            "value": mem["5-2048"]["primary_mean"],
            "ci_low": mem["5-2048"]["primary_ci"][0],
            "ci_high": mem["5-2048"]["primary_ci"][1],
            "color": C_ORANGE,
        },
        {
            "label": "Memory Arm 3: recent - robust",
            "value": mem["3-2048"]["primary_mean"],
            "ci_low": mem["3-2048"]["primary_ci"][0],
            "ci_high": mem["3-2048"]["primary_ci"][1],
            "color": C_ORANGE,
        },
        {
            "label": "Recent-Exc Arm 5: recent - exc",
            "value": mem["5-2048"]["exception_mean"],
            "ci_low": mem["5-2048"]["exception_ci"][0],
            "ci_high": mem["5-2048"]["exception_ci"][1],
            "color": C_GRAY,
        },
        {
            "label": "G1 25%: A8 vs A9 (h+rate)",
            "value": g1c["A8_vs_A9"]["mean"],
            "ci_low": g1c["A8_vs_A9"]["ci_low"],
            "ci_high": g1c["A8_vs_A9"]["ci_high"],
            "color": C_BLUE,
        },
        {
            "label": "G1 25%: A8 vs zero (eps=0)",
            "value": g1c["A8_vs_zero"]["mean"],
            "ci_low": g1c["A8_vs_zero"]["ci_low"],
            "ci_high": g1c["A8_vs_zero"]["ci_high"],
            "color": C_SKY,
        },
        {
            "label": "G1 25%: A8 vs donor (shuf eps)",
            "value": g1c["A8_vs_donor"]["mean"],
            "ci_low": g1c["A8_vs_donor"]["ci_low"],
            "ci_high": g1c["A8_vs_donor"]["ci_high"],
            "color": C_PURPLE,
        },
    ]
    generated["fig2_memory_and_g1_contrasts"] = _render_horizontal_bar_ci(
        fig_dir / "fig2_memory_and_g1_contrasts.svg",
        fig_dir / "fig2_memory_and_g1_contrasts.png",
        title="Fig. 2: Memory Selection vs Recency & Same-Trunk G1 Epsilon Contrasts",
        subtitle="2K dev audit (128 series, 95% paired within-source bootstrap CI; positive = learned/A8 better)",
        xlabel="Paired NLL difference (nat/token; >0 favors learned / A8)",
        items=fig2_items,
        xlim=(-0.020, 0.005),
        ref_lines=[(0.0, C_DARK, "0", False), (0.003, C_ORANGE, "+0.003 screen", True)],
    )

    # Fig 3: Mixed-depth 2x2 decomposition + A8 sign reversal (recomputed from 128 series)
    mix25 = summary["mixed_depth"]["25.0"]
    gran25 = summary["granularity"]["25.0"]["gains"]
    fig3_items = [
        {
            "label": "Mixed 2x2 Total excess (25%)",
            "value": mix25["total"]["mean"],
            "ci_low": mix25["total"]["ci95"][0],
            "ci_high": mix25["total"]["ci95"][1],
            "color": C_ORANGE,
        },
        {
            "label": "Core-only excess (25%)",
            "value": mix25["core"]["mean"],
            "ci_low": mix25["core"]["ci95"][0],
            "ci_high": mix25["core"]["ci95"][1],
            "color": C_BLUE,
        },
        {
            "label": "Coda-only excess (25%)",
            "value": mix25["coda"]["mean"],
            "ci_low": mix25["coda"]["ci95"][0],
            "ci_high": mix25["coda"]["ci95"][1],
            "color": C_SKY,
        },
        {
            "label": "Core x Coda interaction (25%)",
            "value": mix25["interaction"]["mean"],
            "ci_low": mix25["interaction"]["ci95"][0],
            "ci_high": mix25["interaction"]["ci95"][1],
            "color": C_PURPLE,
        },
        {
            "label": "A8 vs fixed2: Mixed (deployable)",
            "value": gran25["A8"]["mean"],
            "ci_low": gran25["A8"]["ci95"][0],
            "ci_high": gran25["A8"]["ci95"][1],
            "color": C_ORANGE,
        },
        {
            "label": "A8 vs fixed2: Pure-history [DIAG]",
            "value": gran25["A8_ideal"]["mean"],
            "ci_low": gran25["A8_ideal"]["ci95"][0],
            "ci_high": gran25["A8_ideal"]["ci95"][1],
            "color": C_GREEN,
            "diagnostic_only": True,
        },
    ]
    generated["fig3_mixed_depth_and_reversal"] = _render_horizontal_bar_ci(
        fig_dir / "fig3_mixed_depth_and_reversal.svg",
        fig_dir / "fig3_mixed_depth_and_reversal.png",
        title="Fig. 3: Mixed-Depth 2x2 Decomposition & A8 Sign Reversal (25.0% KV)",
        subtitle="Recomputed from 128 per-series rows (hatched = non-deployable diagnostic pure-history)",
        xlabel="nat/token (top 4: excess NLL over pure mix; bottom 2: gain vs fixed2, >0 better)",
        items=fig3_items,
        xlim=(-0.0025, 0.0095),
        ref_lines=[(0.0, C_DARK, "0", False)],
    )

    # Fig 4: Balanced 4-phase block rotation (recomputed from 128 series)
    r25 = summary["rotate"]["25.0"]
    r375 = summary["rotate"]["37.5"]
    fig4_items = [
        {
            "label": "25.0% KV: Block B=1",
            "value": r25["loss_1"]["mean"],
            "ci_low": r25["loss_1"]["ci95"][0],
            "ci_high": r25["loss_1"]["ci95"][1],
            "color": C_ORANGE,
        },
        {
            "label": "25.0% KV: Block B=32",
            "value": r25["loss_32"]["mean"],
            "ci_low": r25["loss_32"]["ci95"][0],
            "ci_high": r25["loss_32"]["ci95"][1],
            "color": C_BLUE,
        },
        {
            "label": "25.0% KV: Block B=128 (-69.5%)",
            "value": r25["loss_128"]["mean"],
            "ci_low": r25["loss_128"]["ci95"][0],
            "ci_high": r25["loss_128"]["ci95"][1],
            "color": C_GREEN,
        },
        {
            "label": "37.5% KV: Block B=1",
            "value": r375["loss_1"]["mean"],
            "ci_low": r375["loss_1"]["ci95"][0],
            "ci_high": r375["loss_1"]["ci95"][1],
            "color": C_YELLOW,
        },
        {
            "label": "37.5% KV: Block B=32",
            "value": r375["loss_32"]["mean"],
            "ci_low": r375["loss_32"]["ci95"][0],
            "ci_high": r375["loss_32"]["ci95"][1],
            "color": C_SKY,
        },
        {
            "label": "37.5% KV: Block B=128 (-68.1%)",
            "value": r375["loss_128"]["mean"],
            "ci_low": r375["loss_128"]["ci95"][0],
            "ci_high": r375["loss_128"]["ci95"][1],
            "color": C_PURPLE,
        },
    ]
    generated["fig4_block_granularity"] = _render_horizontal_bar_ci(
        fig_dir / "fig4_block_granularity.svg",
        fig_dir / "fig4_block_granularity.png",
        title="Fig. 4: 4-Phase Balanced Block Rotation Excess Loss over 0.75*L2 + 0.25*L3",
        subtitle="Recomputed from 128 common-prefix series (relative reduction is of excess loss, NOT total NLL)",
        xlabel="Excess NLL over sequence-level mixture (nat/token; 0 = pure mixture benchmark)",
        items=fig4_items,
        xlim=(-0.0005, 0.0075),
        ref_lines=[(0.0, C_DARK, "0 (pure mix)", False)],
    )
    return generated
