"""Generate test images with KNOWN answers into data/images/ + data/images/answers.json.

Deterministic: same images every run (fixed values and positions). No network, no model calls.

  .\\.venv\\Scripts\\python.exe scripts\\make_test_images.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "images"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def save_fig(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=100, bbox_inches="tight")
    plt.close(fig)


def bar_chart() -> dict:
    labels, values = ["Q1", "Q2", "Q3", "Q4"], [12, 19, 7, 15]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(labels, values, color="#4C72B0")
    ax.bar_label(bars)
    ax.set_title("Robots shipped per quarter")
    ax.set_ylabel("Units")
    save_fig(fig, "bar_chart.png")
    return {"file": "bar_chart.png", "kind": "chart",
            "question": "Which quarter has the highest value in this bar chart, and what is that value?",
            "answer": "Q2, 19", "accept": ["q2", "19"], "accept_mode": "all"}


def receipt() -> dict:
    items = [("Coffee", 3.20), ("Sandwich", 6.90), ("Water", 1.80), ("Muffin", 2.50)]
    total = round(sum(p for _, p in items), 2)            # 14.40
    img = Image.new("RGB", (360, 420), "white")
    d = ImageDraw.Draw(img)
    d.text((110, 20), "CAFE ORBIT", font=font(26, True), fill="black")
    d.text((120, 58), "Receipt #4471", font=font(16), fill="black")
    y = 110
    for name, price in items:
        d.text((40, y), name, font=font(20), fill="black")
        d.text((250, y), f"{price:.2f}", font=font(20), fill="black")
        y += 40
    d.line((40, y + 5, 320, y + 5), fill="black", width=2)
    d.text((40, y + 20), "TOTAL EUR", font=font(22, True), fill="black")
    d.text((240, y + 20), f"{total:.2f}", font=font(22, True), fill="black")
    img.save(OUT / "receipt.png")
    return {"file": "receipt.png", "kind": "receipt", "question": "What is the total amount on this receipt?",
            "answer": f"EUR {total:.2f}", "accept": ["14.40", "14.4"], "accept_mode": "any"}


def circles() -> dict:
    img = Image.new("RGB", (420, 300), "white")
    d = ImageDraw.Draw(img)
    centres = [(60, 60), (180, 70), (320, 60), (90, 180), (220, 200), (350, 190), (150, 260)]
    for x, y in centres:
        d.ellipse((x - 28, y - 28, x + 28, y + 28), fill=(40, 90, 200))
    img.save(OUT / "circles.png")
    return {"file": "circles.png", "kind": "count", "question": "How many circles are in this image?",
            "answer": str(len(centres)), "accept": ["7", "seven"], "accept_mode": "any"}


def sign_text() -> dict:
    img = Image.new("RGB", (520, 220), (250, 200, 20))
    d = ImageDraw.Draw(img)
    d.rectangle((10, 10, 510, 210), outline="black", width=6)
    d.text((60, 70), "GATE 7 CLOSED", font=font(52, True), fill="black")
    img.save(OUT / "sign_text.png")
    return {"file": "sign_text.png", "kind": "text", "question": "What does the sign in this image say?",
            "answer": "GATE 7 CLOSED", "accept": ["gate 7", "closed"], "accept_mode": "all"}


def mixed_shapes() -> dict:
    img = Image.new("RGB", (460, 300), "white")
    d = ImageDraw.Draw(img)
    triangles = [(70, 50), (230, 60), (380, 200)]
    squares = [(330, 40), (60, 170), (190, 180), (130, 250)]
    for x, y in triangles:
        d.polygon([(x, y - 30), (x - 32, y + 28), (x + 32, y + 28)], fill=(210, 40, 40))
    for x, y in squares:
        d.rectangle((x - 24, y - 24, x + 24, y + 24), fill=(40, 160, 70))
    img.save(OUT / "mixed_shapes.png")
    return {"file": "mixed_shapes.png", "kind": "count", "question": "How many triangles are in this image?",
            "answer": str(len(triangles)), "accept": ["3", "three"], "accept_mode": "any"}


def pie_chart() -> dict:
    labels, shares = ["Europe", "North America", "Asia-Pacific"], [64, 24, 12]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(shares, labels=labels, autopct="%d%%", startangle=90, colors=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Revenue share by region")
    save_fig(fig, "pie_chart.png")
    return {"file": "pie_chart.png", "kind": "chart",
            "question": "Which region has the largest share in this pie chart, and what percentage is it?",
            "answer": "Europe, 64%", "accept": ["europe", "64"], "accept_mode": "all"}


def line_chart() -> dict:
    days, temps = ["Mon", "Tue", "Wed", "Thu", "Fri"], [14, 17, 21, 18, 16]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(days, temps, marker="o", color="#C44E52")
    for x, t in zip(days, temps):
        ax.annotate(str(t), (x, t), textcoords="offset points", xytext=(0, 7), ha="center")
    ax.set_title("Hall B temperature (°C)")
    ax.set_ylim(10, 25)
    save_fig(fig, "line_chart.png")
    return {"file": "line_chart.png", "kind": "chart",
            "question": "On which day is the temperature highest in this line chart, and what is it?",
            "answer": "Wednesday, 21 °C", "accept": ["wed", "21"], "accept_mode": "all"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    answers = [f() for f in (bar_chart, receipt, circles, sign_text, mixed_shapes, pie_chart, line_chart)]
    (OUT / "answers.json").write_text(json.dumps(answers, indent=2), encoding="utf-8")
    for a in answers:
        print(f"{a['file']:<18} {a['kind']:<8} answer: {a['answer']}")
    print(f"\n{len(answers)} images + answers.json written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
