from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
FONT_CANDIDATES = [
    Path("/usr/share/fonts/google-noto-vf/NotoSansDevanagari[wght].ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
    Path("/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf"),
    Path("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf"),
]

# Original multi-topic demonstration sections in Konkani (Devanagari).
SECTIONS = [
    (
        "गोंयचो पावसाळो आनी सैमीक सोबीतकाय",
        [
            "गोंय हो भारताच्या अस्तंत दर्यादेगेर वसिल्लो एक सोबीत आनी हरयाळो प्रदेश आसा. जून म्हयन्यांत पावसाच्यो पयल्यो सरी पडटात तेन्ना सगळे दोंगर आनी शेतां पाचव्या रंगाची शाल पांघरतात.",
            "न्हंयो आनी झरे उदकान भरून व्हांवूंक लागतात, आनी गांवांगांवांनी शेताचीं कामां नेटान सुरू जातात. शेतकार पहाटे उठून नांगरणी आनी रोवणी करपाक शेतांत वतात.",
            "सकाळच्या वेळार थंड वारो वाहता आनी मळबांत काळ्या कुपांचो खेळ चलता. दर्यादेगेर आनी कुळागरांत पावसाचे थेंबे पडटना सुंदर आवाज येता.",
        ],
    ),
    (
        "कोंकणी भास आनी देवनागरी लेखन",
        [
            "कोंकणी ही गोंयची राजभास आसा आनी देवनागरी लिपींत ती मुखेलपणान बरयतात. घरांत, शाळेंत, समाजीक कार्यावळींनी आनी खबरांपत्रांनी ती मोठ्या प्रमाणांत उलयतात.",
            "प्रत्येक म्हालांत कोंकणीच्या उलोवपांत थोडो थोडो फरक दिसून येता, पूण साहित्यांत आनी शिक्षणीक पुस्तकांनी एक सारकी देवनागरी शुद्धलेखन पद्धत वापरतात.",
            "भुरग्यांक ल्हानपणासावन वाचनाची आवड लावपाक शाळांनी कोंकणी पुस्तकां, कविता संग्रह आनी बालसाहित्य उपलब्ध आसा. डॉ. आनी प्रा. ह्या सारकिल्ल्या संक्षिप्त उतरांचो वापर लेखनांत जाता.",
        ],
    ),
    (
        "भाशा तंत्रज्ञान आनी निवळ मजकूर संग्रह",
        [
            "आयच्या डिजिटल काळांत भारतीय भाशां खातीर भाशा तंत्रज्ञान विकसित करप खूब गरजेचें जालां. कोंकणी भाशेंत निवळ मजकूर संग्रह तयार केल्यार शब्दकोश आनी वाक्य विभाजन साधनां तयार करूं येतात.",
            "जुन्या छापील पुस्तकांचीं आनी दिसाळ्यांचीं पानां स्कॅन करून ओसीआर तंत्रज्ञानान संगणकाचेर वाचपासारकीं करूं येतात. पूण केन्ना केन्नाय चुकीचीं अक्षरां वा अनुस्वार गळटात.",
            "ताका लागून मजकुराची निवळसाण करप, चुकीच्यो ओळी काढून उडोवप आनी हेर भासांचीं पानां वेगळीं करप गरजेचें आसता. ह्या प्रक्रियेक लागून भाशा नमुने अचूक तयार जातात.",
        ],
    ),
    (
        "शारां, शिक्षण आनी सांस्कृतीक जीवन",
        [
            "पणजी, मडगांव, म्हापशें, फोंडें, वास्को आनी सांखळी ह्या शारांनी ग्रंथालयां आनी सांस्कृतीक केंद्रां वावुरतात. थंय चर्चासत्रां, कविता वाचन आनी पुस्तक प्रदर्शनां घडून येतात.",
            "शिक्षण आनी विज्ञानाच्या क्षेत्रांतूय आतां कोंकणींतल्यान नवीं पुस्तकां आनी लेख उजवाडाक येतात. विद्यार्थ्यां खातीर प्रयोग आनी गणिताची माहिती सोप्या भाशेंत मांडिल्ली आसता.",
            "तरणाटे लेखक, पत्रकार आनी संशोधक आपल्या विचारांक कोंकणी भाशेंतल्यान रूप दितात. हे वरवीं भाशेची शब्दसंपत्ती वाडटा आनी नवे पारिभाशिक शब्द प्रचलित जातात.",
        ],
    ),
    (
        "पारंपारीक सण, संगीत आनी जेवणखाण",
        [
            "गोंयच्या गांवगिऱ्या वाठारांनी पारंपारीक सण आनी परबो मोठ्या उमेदीन मनयतात. चवथ, दिवाळी, शिगमो आनी नाताळ ह्या परबांनी लोक एकत्र येतात आनी लोकगीतां गातात.",
            "मांडो, दुलपोद आनी धालो हीं गोंयचीं पारंपारीक लोकगीतां आनी नाच प्रकार समाजाची सांस्कृतीक गिरेस्तकाय दाखयतात. तियात्र आनी नाटक हीं लोकांच्या जिवीताचो एक महत्वाचो भाग आसात.",
            "घरगुती जेवणांत तांदळाचें शीत, नुस्त्याची कडी, भाजी आनी आंब्याच्या दिवसांनी आमरस हांची रूच वेगळीच आसता. पोरण्या काळासावन चलत आयिल्ल्यो म्हणी आजूनय तोंडार खेळटात.",
        ],
    ),
    (
        "शेतकी, न्हंयो आनी पर्यावरण संवर्धन",
        [
            "मांडवी आनी जुवारी ह्यो गोंयच्यो दोन मुखेल न्हंयो राज्याच्या अर्थवेवस्थे खातीर खूब महत्वाच्यो आसात. न्हंयांच्या देगणांनी भात, नाल्ल, पोफळ आनी काजूचीं पिकावळ जाता.",
            "शेतकी आनी पर्यावरण संवर्धन हो गोंयच्या फुडारा खातीर एक गंभीर विशय जावन आसा. पारंपारीक कुळागर आनी काजूचीं भाटां सांबाळून दवरल्यार थळाव्या लोकांक रोजगार मेळटा.",
            "विद्यार्थ्यांनी निसर्ग, विज्ञान आनी इतिहास हांचो अभ्यास करतना आपल्या वाठारांतल्या पारंपारीक गिन्यानाचीय वळख करून घेवंक जाय. सैमाचें संतुलन टिकून उरल्यार फुडली पिळगी सुखी जातली.",
        ],
    ),
]


def wrap_lines(draw, text, font, max_width):
    """Wrap space-separated Devanagari text so each line fits within max_width."""
    words = text.split()
    lines, current = [], []
    for word in words:
        trial = " ".join(current + [word])
        box = draw.textbbox((0, 0), trial, font=font, language="hi")
        if current and (box[2] - box[0]) > max_width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def render_page(path, title, paragraphs, font_path, font_size=40, size=(1900, 2500), page_label=""):
    """Render a full multi-paragraph Devanagari document page as an image."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    margin_x = 110
    max_width = size[0] - 2 * margin_x
    title_font = ImageFont.truetype(str(font_path), int(font_size * 1.25))
    meta_font = ImageFont.truetype(str(font_path), int(font_size * 0.65))
    text_font = ImageFont.truetype(str(font_path), font_size)

    y = 95
    if page_label:
        draw.text((margin_x, y), page_label, font=meta_font, fill="#566057", language="hi")
        y += int(font_size * 1.1)
    draw.text((margin_x, y), title, font=title_font, fill="#285944", language="hi")
    y += int(font_size * 1.9)
    draw.line((margin_x, y, size[0] - margin_x, y), fill="#d7d8ce", width=3)
    y += int(font_size * 0.9)

    line_step = int(font_size * 1.65)
    for para in paragraphs:
        for line in wrap_lines(draw, para, text_font, max_width):
            if y + line_step > size[1] - 90:
                break
            draw.text((margin_x, y), line, font=text_font, fill="#222820", language="hi")
            y += line_step
        y += int(font_size * 0.7)

    image.save(path, optimize=True)
    return image


def main():
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise SystemExit("Install a Devanagari font or update FONT_CANDIDATES in this script.")

    # 1. Full-page scanned image (PNG + JPEG)
    scan_png = HERE / "konkani_scan.png"
    scan_paras = SECTIONS[0][1] + SECTIONS[1][1][:2]
    scan_image = render_page(
        scan_png,
        f"{SECTIONS[0][0]} · नमुनो १",
        scan_paras,
        font_path,
        font_size=42,
        size=(1900, 2500),
        page_label="कोंकणी वाचन प्रत · पान १",
    )
    scan_image.save(HERE / "konkani_photo.jpg", quality=88, optimize=True)

    # 2. Large dense multi-section document image (within 30 MP and 12 MB)
    large_png = HERE / "konkani_large_text.png"
    large_paras = SECTIONS[2][1] + SECTIONS[3][1] + SECTIONS[4][1][:2]
    render_page(
        large_png,
        "कोंकणी अभ्यास आनी डिजिटल संग्रह",
        large_paras,
        font_path,
        font_size=40,
        size=(2200, 3200),
        page_label="मोठो दस्तऐवज नमुनो · ८ परिच्छेद",
    )

    # 3. Temporary rendered pages for multi-page image PDFs (3 pages and 6 pages)
    tmp_dir = HERE / "_tmp_pages"
    tmp_dir.mkdir(exist_ok=True)
    page_paths = []
    try:
        for idx, (title, paras) in enumerate(SECTIONS, 1):
            p = tmp_dir / f"page_{idx}.png"
            render_page(
                p,
                title,
                paras + [f"ह्या पानाचेर {idx} क्रमांकाचो कोंकणी मजकूर संग्रह सादर केला. भाशेचो अभ्यास करप्यां खातीर हें एक उपयुक्त साधन आसा."],
                font_path,
                font_size=42,
                size=(1800, 2350),
                page_label=f"कोंकणी दस्तऐवज · विभाग {idx} / {len(SECTIONS)}",
            )
            page_paths.append(p)

        def build_image_pdf(filename, pages):
            doc = pymupdf.open()
            for img_path in pages:
                page = doc.new_page(width=612, height=792)
                page.insert_image(page.rect, filename=str(img_path))
            doc.save(HERE / filename, garbage=4, deflate=True)
            doc.close()

        # 3-page scanned PDF and 6-page large scanned PDF (well under 12 pages / 12 MB)
        build_image_pdf("konkani_scan.pdf", page_paths[:3])
        build_image_pdf("konkani_large.pdf", page_paths)
    finally:
        for p in page_paths:
            p.unlink(missing_ok=True)
        if tmp_dir.exists():
            tmp_dir.rmdir()

    # 4. Multi-page selectable text-layer PDF (4 pages, >200 Devanagari chars per page)
    text_pdf = pymupdf.open()
    probe_img = Image.new("RGB", (10, 10))
    probe_draw = ImageDraw.Draw(probe_img)
    probe_font = ImageFont.truetype(str(font_path), 14)

    for page_idx, (title, paras) in enumerate(SECTIONS[:4], 1):
        page = text_pdf.new_page(width=612, height=792)
        page.insert_font(fontname="Deva", fontfile=str(font_path))
        y = 66
        page.insert_text((50, y), f"{page_idx}. {title}", fontname="Deva", fontsize=17, color=(0.16, 0.35, 0.27))
        y += 34
        for para in paras:
            for line in wrap_lines(probe_draw, para, probe_font, 490):
                if y > 740:
                    break
                page.insert_text((50, y), line, fontname="Deva", fontsize=13)
                y += 22
            y += 14
    text_pdf.save(HERE / "konkani_text_layer.pdf", garbage=4, deflate=True)
    text_pdf.close()
    print(f"created large text, PNG, JPEG, and multi-page PDF inputs using {font_path}")


if __name__ == "__main__":
    main()
