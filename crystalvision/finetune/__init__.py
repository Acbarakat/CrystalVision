import os
import re

from jinja2 import Environment, FileSystemLoader, select_autoescape

RARITY_MAP = {
    "C": "Common",
    "R": "Rare",
    "H": "Hero",
    "L": "Legend",
    "S": "Starter",
    "PR": "Promo",
}

# -----------------------------
# Element translation map
# -----------------------------
ELEMENT_MAP = {
    "火": "Fire",
    "火_氷": "Fire & Ice",
    "火_風": "Fire & Wind",
    "火_土": "Fire & Earth",
    "氷": "Ice",
    "氷_風": "Ice & Wind",
    "氷_土": "Ice & Earth",
    "氷_雷": "Ice & Lightning",
    "風": "Wind",
    "風_土": "Wind & Earth",
    "風_雷": "Wind & Lightning",
    "風_水": "Wind & Water",
    "土": "Earth",
    "土_雷": "Earth & Lightning",
    "土_水": "Earth & Water",
    "雷": "Lightning",
    "雷_火": "Lightning & Fire",
    "雷_水": "Lightning & Water",
    "水": "Water",
    "水_氷": "Water & Ice",
    "水_火": "Water & Fire",
    "光": "Light",
    "闇": "Dark",
    "火_風_土_水": "Fire & Wind & Earth & Water",
}

# https://fftcg.square-enix-games.com/na/play-article/keywords
KEYWORD_ACTIONS = (
    "Activate",
    "Dull",
    "Break",
    "Discard",
    "Remove",
    "Shuffle",
    "Cast",
    "Search",
    "Party",
)
KEYWORD_ABILITIES = (
    "Brave",
    "Haste",
    "First Strike",
    "Freeze",
    # "Damage",
    # "Warp",
    # "Limite Break",
    # "Priming",
)
KEY_ZONES = ("Hand", "Break Zone", "Deck", "Field", "Damage Zone")
KEYWORDS = KEYWORD_ACTIONS + KEYWORD_ABILITIES + KEY_ZONES


def strip_leading_ws(match: re.Match) -> str:
    style, inner = match.groups()
    inner = inner.lstrip()  # strip leading whitespace ONLY

    match style:
        case "b":
            return f"**{inner}**"
        case "i":
            return f"*{inner}*"
        case "s":
            return f"***{inner}***"

    return inner


card_text_markdown = re.compile(r"\[\[(b|i|s)\]\](.*?)\[\[\/\]\]", flags=re.DOTALL)


def fftcg_markdown(
    text: str, card_name: str | None = None, format: str = "markdown"
) -> str:
    if not text:
        return text

    assert card_name, "No card name provided"

    text = text.replace("<p>", "").replace("</p>", "")
    text = text.replace("[[br]]", "\n\n")
    text = card_text_markdown.sub(strip_leading_ws, text)

    if format != "markdown":
        return text

    # text = re.sub(r"《S》(.*?:)", r"《~》\1", text)
    # text = re.sub(r"《~》", f"[Discard a card named exactly *'{card_name}'*]", text)
    text = re.sub(r"《１》", r"《1》", text)
    text = re.sub(r"《([0-9])》", r"[Pay *\1 CP* (of any Element(s))]", text)
    text = re.sub(r"《X》", r"[Pay any number of CP of any Element(s)]", text)
    text = re.sub(r"《C》(.*?:)", r"[Pay A *Crystal*]\1", text)
    text = re.sub(r"《C》", r"[*Crystal*]", text)
    text = re.sub(r"《S》", r"[*Special*]", text)
    text = re.sub(r"《ダル》", "[*Dull* this *Activate* card]", text)
    text = re.sub(r"《一般》", "**Multi-card**", text)
    text = re.sub(r"《LB》", "**Limit Break**", text)

    # Regex to find any Japanese element in 《…》
    pattern = r"《([火氷風土雷水光闇])》"

    def repl(match):
        elem_jp = match.group(1)
        elem_en = ELEMENT_MAP.get(elem_jp, elem_jp)
        start = match.start()
        after = text[start:]

        # Check if there is a colon before the end of the line
        line_end = after.find("\n")
        line_segment = after[:line_end] if line_end >= 0 else after

        if ":" in line_segment:
            return f"[Pay *{elem_en} CP*]"
        return f"[*{elem_en} CP*]"

    text = re.sub(pattern, repl, text)

    # Bold keywords (word-boundary aware)
    for kw in sorted(KEYWORDS, key=len, reverse=True):
        pattern = rf"\b{re.escape(kw)}\b"
        text = re.sub(
            pattern,
            rf"**{kw}**" if kw not in KEY_ZONES else rf"*{kw}*",
            text,
            flags=re.IGNORECASE,
        )

    if "《" in text:
        raise ValueError(f"There is issue with the card:\n{text}")

    return (
        text.replace("***Break** Zone*", "*Break Zone*")
        .replace("***Break** Zone:*", "*Break Zone:*")
        .replace("***Break** Zone:*", "*Break Zone,*")
        .replace("***Break** Zone:*", "*Break Zone.*")
        .replace("*Limit **Break**", "*Limit Break")
    )


env = Environment(
    loader=FileSystemLoader(os.path.join(os.path.dirname(__file__), "templates")),
    autoescape=select_autoescape([]),  # Markdown: no autoescape
    trim_blocks=True,
    lstrip_blocks=True,
)
env.globals["element_map"] = ELEMENT_MAP
env.globals["rarity_map"] = RARITY_MAP
env.filters["fftcg_md"] = fftcg_markdown


CARD_TEMPLATE = env.get_template("card.jinja")
CARD_XML_TEMPLATE = env.get_template("card_xml.jinja")

VISION_INSTRUCTION = (
    "You are an expert player of the Final Fantasy Trading Card Game (FFTCG). "
    "Describe accurately the card you see in this image as it related to the game. "
    "Please use markdown in your answer."
)

TEXT_INSTRUCTION = "You are an expert in FFTCG. "
