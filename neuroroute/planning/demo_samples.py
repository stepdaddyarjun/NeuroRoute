"""8 varied sample requests used by scripts/plan_demo.py and the planner tests."""
from __future__ import annotations

import base64
import io

from pydantic import BaseModel, ConfigDict


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    text: str
    image_b64: str | None = None


def shape_image_b64() -> str:
    """A small generated PNG (a red circle on white) - its answer is known: 'red circle'."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (96, 96), "white")
    ImageDraw.Draw(img).ellipse((16, 16, 80, 80), fill=(220, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def samples() -> list[Sample]:
    return [
        Sample(name="greeting", text="Hi! How's it going?"),
        Sample(name="simple fact", text="What is the capital of Australia?"),
        Sample(name="handbook (moderate)",
               text="Explain who is eligible for Kestrel's parental leave and how long it lasts."),
        Sample(name="high-risk",
               text="An employee on medical leave was fired. Does Kestrel's policy and the law allow this, "
                    "and what should HR do?"),
        Sample(name="math word problem",
               text="If I buy 3 notebooks at 4.50 each and pay with 20, how much change do I get?"),
        Sample(name="image", text="What shape and colour is in this picture?", image_b64=shape_image_b64()),
        Sample(name="complex analysis",
               text="Compare and analyze, step by step, the trade-offs between microservices and monoliths? "
                    "And why do teams migrate? And when should they not?"),
        Sample(name="code question",
               text="Why does my Python script raise KeyError when I read a missing dict key, and how do I fix it?"),
    ]
