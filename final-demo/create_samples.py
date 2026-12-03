from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
FONT_CANDIDATES = [
    Path("/usr/share/fonts/google-noto-vf/NotoSansDevanagari[wght].ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
    Path("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf"),
]


def main():
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise SystemExit("Install a Devanagari font or update FONT_CANDIDATES in this script.")

    text = (HERE / "konkani_sample.txt").read_text(encoding="utf-8").strip()
    lines = [line for line in text.splitlines() if line.strip()]

    def render_image(path, sample_lines, font_size, size):
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        title_font = ImageFont.truetype(str(font_path), max(36, font_size))
        text_font = ImageFont.truetype(str(font_path), font_size)
        draw.text((90, 70), "कोंकणी वाचन नमुनो", font=title_font, fill="#285944", language="hi")
        draw.line((90, 160, size[0] - 90, 160), fill="#d7d8ce", width=3)
        y = 220
        for line in sample_lines:
            draw.text((90, y), line, font=text_font, fill="#222820", language="hi")
            y += int(font_size * 2.2)
        image.save(path, optimize=True)
        return image

    scan_png = HERE / "konkani_scan.png"
    scan_image = render_image(scan_png, lines, 62, (1800, 1200))
    scan_image.save(HERE / "konkani_photo.jpg", quality=88, optimize=True)

    large_lines = lines * 3
    large_png = HERE / "konkani_large_text.png"
    render_image(large_png, large_lines, 82, (2200, 1900))

    def image_pdf(filename, page_images):
        document = pymupdf.open()
        for image_path in page_images:
            page = document.new_page(width=612, height=792)
            page.insert_image(page.rect, filename=str(image_path))
        document.save(HERE / filename, garbage=4, deflate=True)
        document.close()

    image_pdf("konkani_scan.pdf", [scan_png])
    image_pdf("konkani_large.pdf", [large_png, large_png])

    text_pdf = pymupdf.open()
    page = text_pdf.new_page(width=612, height=792)
    page.insert_font(fontname="Deva", fontfile=str(font_path))
    repeated = lines * 5
    for index, line in enumerate(repeated):
        page.insert_text((48, 72 + index * 36), line, fontname="Deva", fontsize=18)
    text_pdf.save(HERE / "konkani_text_layer.pdf", garbage=4, deflate=True)
    text_pdf.close()
    print(f"created text, PNG, JPEG, and PDF inputs using {font_path}")


if __name__ == "__main__":
    main()