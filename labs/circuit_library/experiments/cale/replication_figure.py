"""Render a portable dot plot of the held-out results with no plotting dependencies."""

import argparse
import math
import xml.etree.ElementTree as xml
from pathlib import Path

from experiments.cale import preflight
from experiments.cale import replication as rep
from experiments.cale.replication_report import REPORT


def element(parent, tag, body=None, **attrs):
    child = xml.SubElement(
        parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()}
    )
    child.text = body
    return child


def swarm(values, step=15):
    """Pack equal or close observations vertically without moving the x coordinates."""
    placed = []
    for x in values:
        y = 0
        while any((a - x) ** 2 + (b - y) ** 2 < step**2 for a, b in placed):
            y += step
        placed.append((x, y))
    return placed


def render(result, ko=False):
    def lang(en, kr):
        return kr if ko else en

    stats = result["analysis"]
    scores = stats["scores"]
    fresh = sorted((scores[f"draw-{i}"]["total"], i) for i in rep.DRAWS)
    ci = stats["mean_accuracy_pct"]
    controls = [
        ("original", lang("Original", "원본")),
        ("previous", lang("Earlier seed 702", "이전 시드 702")),
        ("packed", lang("Packed parent", "기존 압축본")),
        ("math", lang("Arithmetic mask", "계산용 회로")),
    ]
    all_values = [v["total"] / 10 for v in scores.values()] + ci["ci95"] + [74.5]
    step = max(1, math.ceil((max(all_values) - min(all_values)) / 7))
    lo = math.floor((min(all_values) - 0.45) / step) * step
    hi = math.ceil((max(all_values) + 0.45) / step) * step

    def x(v):
        return round(202 + 600 * (v - lo) / (hi - lo), 2)

    dots = swarm([x(score / 10) for score, _ in fresh])
    baseline = 160 + max(v for _, v in dots)
    h = baseline + 336
    svg = xml.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 940 {h}",
        role="img",
        **{"aria-labelledby": "title desc"},
    )
    title = lang("Accuracy across 30 new random masks", "새 무작위 회로 30개의 정답률")
    element(svg, "title", title, id="title")
    element(
        svg,
        "desc",
        lang(
            "Dots show individual scores. Each control answered the same 1,000 questions.",
            "점 하나가 한 시드의 정답률입니다. 모든 조건이 같은 1,000문항에 답했습니다.",
        ),
        id="desc",
    )
    element(
        svg,
        "style",
        """
        text{font-family:Arial,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;font-size:16px;font-variant-numeric:tabular-nums}
        .bg{fill:#ffffff}.fg{fill:#172938}.muted{fill:#496273}.grid{stroke:#dee6eb}
        .draw{fill:#2567b7}.ink{fill:#145085}.band{stroke:#145085}
        .past{fill:#93551a}.reference{stroke:#b46d30;stroke-dasharray:5 5}
        .title{font-size:26px;font-weight:600}.bold{font-size:17px;font-weight:600}
        .small{font-size:15px}
        @media (prefers-color-scheme:dark){svg{color-scheme:dark}
        .bg{fill:#151b24}.fg{fill:#eef3f7}.muted{fill:#b6c6d8}.grid{stroke:#364353}
        .draw{fill:#73b4ff}.ink{fill:#a8d5ff}.band{stroke:#a8d5ff}
        .past{fill:#ffbf81}.reference{stroke:#e5a869}}
    """,
    )
    element(svg, "rect", x=0, y=0, width=940, height=h, **{"class": "bg"})

    def text(left, top, body, style="fg", anchor="start"):
        element(
            svg, "text", body, x=left, y=top, text_anchor=anchor, **{"class": style}
        )

    def line(a, b, c, d, style="grid", width=1):
        element(
            svg, "line", x1=a, y1=b, x2=c, y2=d, stroke_width=width, **{"class": style}
        )

    text(32, 44, title, "fg title")
    text(
        32,
        74,
        lang(
            "1,000 new questions   /   Four choices per item   /   One dot per seed",
            "새 문항 1,000개   /   4지선다   /   점 하나당 시드 한 개",
        ),
        "muted",
    )
    for i in range(lo, hi + 1, step):
        line(x(i), 122, x(i), h - 82)
        text(x(i), h - 54, f"{i}%", "muted small", "middle")
    tick = x(74.5)
    line(tick, 122, tick, h - 82, "reference", 1.7)
    text(
        tick,
        110,
        lang("Previous panel 74.5%", "이전 시험지 74.5%"),
        "past",
        "end" if tick > 690 else "start",
    )
    for (left, offset), (score, seed) in zip(dots, fresh, strict=True):
        dot = element(
            svg, "circle", cx=left, cy=baseline - offset, r=6.5, **{"class": "draw"}
        )
        element(dot, "title", f"{seed}   {score / 10:.1f}%")
    text(32, baseline + 5, lang("30 masks", "무작위 30개"), "ink bold")
    mid = baseline + 46
    line(32, mid - 23, 908, mid - 23)
    text(32, mid + 5, lang("Mean and 95% CI", "평균과 95% 신뢰구간"), "ink bold")
    a, b = map(x, ci["ci95"])
    line(a, mid, b, mid, "band", 3)
    for k in [a, b]:
        line(k, mid - 7, k, mid + 7, "band", 2)
    element(svg, "circle", cx=x(ci["estimate"]), cy=mid, r=7, **{"class": "ink"})
    text(906, mid + 5, f"{ci['estimate']:.2f}%", "ink bold", "end")
    for j, (key, name) in enumerate(controls):
        value = scores[key]["total"] / 10
        y = mid + 46 * (j + 1)
        text(32, y + 5, name, "fg")
        element(
            svg, "rect", x=x(value) - 6, y=y - 6, width=12, height=12, **{"class": "fg"}
        )
        text(906, y + 5, f"{value:.1f}%", "fg bold", "end")
    text(
        32,
        h - 18,
        lang(
            "95% interval for the mean from 4,000 paired bootstrap resamples of masks and items.",
            "회로와 문항을 함께 4,000회 재추출해 평균의 95% 신뢰구간을 구했습니다.",
        ),
        "muted small",
    )
    return xml.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ko", action="store_true")
    a = p.parse_args()
    a.output.write_text(
        render(preflight.read(a.evidence / REPORT), a.ko), encoding="utf-8"
    )
