"""自動生成した図形または手元の画像について質問する。"""

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from qwen4_demo.chat import chat, parser_for


def image_url(path):
    if path:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1024, 1024))
    else:
        image = Image.new("RGB", (512, 256), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((40, 40, 216, 216), fill="red")
        draw.rectangle((296, 40, 472, 216), fill="blue")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument(
        "--question", default="左と右の図形の色と形を日本語で答えてください。"
    )
    args = parser.parse_args()
    try:
        url = image_url(args.image)
    except OSError as exc:
        parser.error(str(exc))
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": args.question},
    ]
    result = chat([{"role": "user", "content": content}], args)
    if result:
        print(result[0]["content"])


if __name__ == "__main__":
    main()
