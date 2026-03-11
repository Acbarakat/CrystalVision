from typing import Dict, Any

try:
    from . import CARD_TEMPLATE
except ImportError:
    from crystalvision.finetune import CARD_TEMPLATE


def card_to_vision_conversation(card: Dict[str, Any]) -> Dict[str, dict]:
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What card(s) are in this image?"},
                {"type": "image", "image": card["image"]},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "This image is of the non-foil FFTCG "
                        f"(Final Fantasy Trading Card Game) card, {card['code']}."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Please tell me everything you know about {card['code']} in markdown."
                    ),
                }
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": CARD_TEMPLATE.render(**card)}],
        },
    ]

    return {"messages": {"messages": conversation}}


def card_to_conversation(card: Dict[str, Any]) -> Dict[str, dict]:
    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Please tell me everything you know about the FFTCG "
                        f"(Final Fantasy Trading Card Game) card {card['code']} in markdown."
                    ),
                }
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": CARD_TEMPLATE.render(**card)}],
        },
    ]

    return {"messages": {"messages": conversation}}
