"""Draws docs/img/results.svg from the aggregate results in docs/EVIDENCE.md (no data files needed).

The numbers below are copied from EVIDENCE.md, which `optarb public-study` produced on Cboe's free files.
Re-run after a new study: python docs/img/make_results_chart.py
"""

from pathlib import Path

PREMIUM = [  # (label, at VIX, at 0.9 x VIX): mean P&L per unit of credit sold
    ("All entries", 0.235, 0.151),
    ("IV >= 1.10 x forecast", 0.245, 0.180),
    ("IV < 1.10 x forecast", 0.192, 0.099),
    ("Weakest 5 yrs (2020-24)", 0.133, 0.038),
]
DRAWDOWN = [  # (index, max drawdown %)
    ("S&P 500", -56.8),
    ("BFLY iron butterfly", -54.9),
    ("BXM covered call", -40.1),
    ("PUT short put", -37.1),
    ("WPUT weekly put", -28.6),
    ("CNDR iron condor", -19.8),
]
BLUE, GREY, RED, INK, MUTED, GRID = "#2563eb", "#93a3b8", "#c2410c", "#1f2937", "#6b7280", "#e5e7eb"


def text(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{s}</text>'
    )


def svg() -> str:
    w, h = 900, 360
    head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
    out = [head + 'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{w}" height="{h}" fill="#ffffff"/>']

    # Left: mean P&L per credit, vertical grouped bars
    x0, y0, pw, ph, top = 60, 300, 380, 220, 0.30
    out.append(text(20, 30, "Short 30-day S&P 500 straddle, 1991-2026", 15, weight="bold"))
    out.append(text(20, 48, "Mean P&L per $1 of premium sold, after an assumed spread", 12, MUTED))
    for v in (0.0, 0.1, 0.2, 0.3):
        y = y0 - v / top * ph
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(text(x0 - 8, y + 4, f"{v:.1f}", 11, MUTED, "end"))
    gw = pw / len(PREMIUM)
    for i, (label, a, b) in enumerate(PREMIUM):
        gx = x0 + i * gw + gw * 0.15
        bw = gw * 0.33
        for j, (v, colour) in enumerate(((a, BLUE), (b, GREY))):
            bh = v / top * ph
            bx = gx + j * (bw + 4)
            out.append(f'<rect x="{bx:.1f}" y="{y0 - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{colour}"/>')
            out.append(text(bx + bw / 2, y0 - bh - 5, f"{v:.2f}", 11, INK, "middle"))
        words = label.split(" ", 2)
        first, rest = " ".join(words[:2]), " ".join(words[2:])
        out.append(text(x0 + i * gw + gw / 2, y0 + 16, first, 11, INK, "middle"))
        if rest:
            out.append(text(x0 + i * gw + gw / 2, y0 + 30, rest, 11, INK, "middle"))
    out.append(f'<rect x="{x0}" y="62" width="12" height="12" fill="{BLUE}"/>')
    out.append(text(x0 + 18, 72, "priced at VIX", 11))
    out.append(f'<rect x="{x0 + 120}" y="62" width="12" height="12" fill="{GREY}"/>')
    out.append(text(x0 + 138, 72, "at 0.9 x VIX (skew haircut)", 11))
    note = "Entries opened mid-Feb to Apr 2020 that passed the gate lost 2.7 to 4.8 credits each."
    out.append(text(20, 352, note, 11, RED))

    # Right: max drawdown by index, horizontal bars
    rx, ry, rw = 620, 80, 240
    out.append(text(480, 30, "Max drawdown of Cboe's strategy indexes", 15, weight="bold"))
    out.append(text(480, 48, "Peak to trough, monthly, since each index starts", 12, MUTED))
    for i, (name, dd) in enumerate(DRAWDOWN):
        y = ry + i * 36
        bl = abs(dd) / 60 * rw
        colour = BLUE if name.startswith("CNDR") else (RED if name.startswith(("S&P", "BFLY")) else GREY)
        out.append(text(rx - 8, y + 15, name, 12, INK, "end"))
        out.append(f'<rect x="{rx}" y="{y}" width="{bl:.1f}" height="20" fill="{colour}"/>')
        out.append(text(rx + bl + 6, y + 15, f"{dd:.0f}%", 12))
    out.append(text(480, 320, "The defined-risk iron condor (CNDR) had the smallest drawdown.", 11, MUTED))
    source = "Source: optarb public-study on Cboe's free files. Details in docs/EVIDENCE.md."
    out.append(text(480, 336, source, 11, MUTED))
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    path = Path(__file__).with_name("results.svg")
    path.write_text(svg())
    print(f"wrote {path}")
