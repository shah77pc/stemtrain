"""Rebuild the documented event chart from demo.py's synthetic tracks."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arranger import extract, load  # noqa: E402
from demo import demo  # noqa: E402


def main():
    with TemporaryDirectory(prefix="stemtrain-chart-") as folder:
        root = Path(folder) / "demo"
        demo(root)
        extract(root / "input", root / "project", 120)
        bank, timeline = load(root / "project")
        counts = Counter()
        for event in timeline["events"]:
            role = bank[event["clip"]]["role"]
            counts[(event["step"] // 16, role)] += 1

    roles = ("kick", "snare", "hat", "bass")
    colors = {"kick": "#E6A000", "snare": "#5AA9E6",
              "hat": "#6CCB92", "bass": "#B597E3"}
    totals = {role: sum(counts[(bar, role)] for bar in range(16)) for role in roles}
    if sum(totals.values()) != len(timeline["events"]):
        raise AssertionError("Unexpected role in synthetic event timeline")
    max_count = max(sum(counts[(bar, role)] for role in roles) for bar in range(16))

    width, height = 1200, 500
    left, right, top, bottom = 90, 30, 100, 70
    plot_width = width - left - right
    plot_height = height - top - bottom
    slot = plot_width / 16
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#0d1117"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#e6edf3} .muted{fill:#a9b6c4}</style>',
             '<text x="28" y="42" font-size="28" font-weight="700">Synthetic clip events by bar</text>',
             '<text class="muted" x="28" y="72" font-size="17">Counts from demo.py → arranger.py extract; 16 bars at 120 BPM</text>']
    for tick in range(0, max_count + 1, 2):
        y = top + plot_height * (1 - tick / max_count)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#30363d"/>')
        parts.append(f'<text class="muted" x="{left-14}" y="{y+5:.1f}" text-anchor="end" font-size="15">{tick}</text>')
    for bar in range(16):
        x = left + bar * slot + slot * .18
        y_base = top + plot_height
        for role in roles:
            value = counts[(bar, role)]
            if not value:
                continue
            h = plot_height * value / max_count
            y_base -= h
            parts.append(f'<rect x="{x:.1f}" y="{y_base:.1f}" width="{slot*.64:.1f}" height="{h:.1f}" fill="{colors[role]}"/>')
        parts.append(f'<text class="muted" x="{left+(bar+.5)*slot:.1f}" y="{height-bottom+25}" text-anchor="middle" font-size="15">{bar+1}</text>')
    parts.append(f'<text class="muted" x="{width/2}" y="{height-12}" text-anchor="middle" font-size="17">Bar</text>')
    for index, role in enumerate(roles):
        x = 560 + index * 155
        parts.append(f'<rect x="{x}" y="34" width="17" height="17" fill="{colors[role]}"/>')
        parts.append(f'<text x="{x+24}" y="49" font-size="16">{role} ({totals[role]})</text>')
    parts.append('</svg>')
    output = Path(__file__).with_name("synthetic-drum-events.svg")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(output, "events", sum(totals.values()), "by role", totals)


if __name__ == "__main__":
    main()
