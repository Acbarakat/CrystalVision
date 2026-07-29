from copy import deepcopy
from itertools import product
from functools import wraps
from typing import Dict, Tuple, Callable

import numpy as np
from datasets import Dataset, DatasetDict
from datasets.formatting.formatting import LazyBatch, LazyRow

try:
    from . import (
        CARD_TEMPLATE,
        CARD_XML_TEMPLATE,
        ELEMENT_MAP,
        RARITY_MAP,
        fftcg_markdown,
    )
except ImportError:
    from crystalvision.finetune import (
        CARD_TEMPLATE,
        CARD_XML_TEMPLATE,
        ELEMENT_MAP,
        RARITY_MAP,
        fftcg_markdown,
    )


def ensure_batched(column_name: str | None = None):
    def decorator(func: Callable):
        is_classmethod = isinstance(func, classmethod)
        func = func.__func__ if is_classmethod else func

        @wraps(func)
        def wrapper(*args, **kwargs):
            # args = (cls, cards, ...) for classmethods
            if len(args) < 2:
                cls_or_self = None
                cards, *rest = args
            else:
                cls_or_self, cards, *rest = args
            assert isinstance(cards, (Dataset, dict)), "Input must be a Dataset or dict"

            # Detect batched input
            try:
                first_val = next(iter(cards.values()))
                is_batched = isinstance(first_val, list)
            except Exception:
                is_batched = isinstance(cards, Dataset)

            if not is_batched:
                cards = {k: [v] for k, v in cards.items()}

            kwargs["is_batched"] = is_batched

            if cls_or_self is not None:
                result = func(cls_or_self, cards, *rest, **kwargs)
            else:
                result = func(cards, *rest, **kwargs)

            if column_name:
                result = {column_name: result}

            return result

        return classmethod(wrapper) if is_classmethod else wrapper

    return decorator


GENERIC_SYSTEM_PROMPT = {
    "role": "system",
    "content": [
        {
            "type": "text",
            "text": (
                "You are an expert player and rules judge of the Final Fantasy Trading Card Game (FFTCG)."
            ),
        },
    ],
}


class CrystalVisionConversation:
    CARD_TRAIN_STYLES: Dict[str, float] = {
        "markdown": 0.25,
        "xml": 0.15,
        "qa": 0.60,
    }

    def __init__(
        self,
        tokenizer,
        ds: DatasetDict,
        seed: int = 23,
        max_seq_length: int | None = None,
    ):
        np.random.seed(seed)

        if max_seq_length:
            self.check_styles(tokenizer, ds, max_seq_length)

    @classmethod
    def check_styles(cls, tokenizer, ds: DatasetDict, max_seq_length: int):
        def add_text_count(d):
            d["text_count"] = len(d["text"])
            return d

        conversation_styles = product(cls.CARD_TRAIN_STYLES.keys(), [True, False])

        for ds_key in ds.keys():
            cards = ds[ds_key].map(add_text_count).sort("text_count", True).take(10)

            for style, include_image in conversation_styles:
                card_messages = cls.create_messages(
                    cards, {style: 1.0}, include_image=include_image
                )["messages"]

                for card, message in zip(cards, card_messages):
                    input_text, tokens = cls.get_seq_len(
                        tokenizer, message, card["image"]
                    )

                    if not (0 < tokens <= max_seq_length):
                        raise ValueError(
                            f"Max is {max_seq_length} but tokens used are {tokens}:\n"
                            f"{input_text}\n{ds_key} {card}"
                        )

    @classmethod
    def create_message_batch(
        cls, cards: Dataset | Dict, styles: Dict[str, float] | None = None
    ):
        result = []
        result += cls.create_messages(cards, styles, include_image=True)["messages"]
        result += cls.create_messages(cards, styles, include_image=False)["messages"]
        return result

    @ensure_batched(column_name="messages")
    @classmethod
    def create_messages(
        cls,
        cards: Dataset | Dict,
        styles: Dict[str, float] | None = None,
        include_image: bool = True,
        is_batched: bool = True,
    ):
        messages = []
        keys = cards.features if hasattr(cards, "features") else cards.keys()

        card_iter = zip(*cards.values()) if hasattr(cards, "values") else cards

        if styles is None:
            message_styles = np.random.choice(
                list(cls.CARD_TRAIN_STYLES.keys()),
                size=len(cards),
                p=list(cls.CARD_TRAIN_STYLES.values()),
            )
        else:
            message_styles = np.random.choice(
                list(styles.keys()),
                size=len(cards),
                p=list(styles.values()),
            )

        for style, values in zip(message_styles, card_iter):
            if isinstance(values, dict):
                card = values
            else:
                card = dict(zip(keys, values))

            match style:
                case "markdown":
                    user_prompt, assistant_response = cls.create_markdown(
                        card, include_image=include_image
                    )
                case "xml":
                    user_prompt, assistant_response = cls.create_xml(
                        card, include_image=include_image
                    )
                case "qa":
                    user_prompt, assistant_response = cls.create_qa(
                        card, include_image=include_image
                    )
                case _:
                    raise ValueError(f"Unknown style: {style}")

            convo = [
                GENERIC_SYSTEM_PROMPT,
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": assistant_response,
                        }
                    ],
                },
            ]

            if include_image:
                convo[1]["content"].append({"type": "image", "image": card["image"]})

            messages.append(convo)

        # Return shape must match input mode
        if is_batched:
            return messages

        return messages[0]

    @staticmethod
    def get_seq_len(tokenizer, example, image=None) -> Tuple[str, int]:
        # Apply chat template (text formatting)
        text = tokenizer.apply_chat_template(
            example["messages"] if hasattr(example, "messages") else example,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Process full multimodal input
        model_inputs = tokenizer(
            text=[text],
            images=image,
            return_tensors="pt",
        )

        # Sequence length
        return text, model_inputs["input_ids"].shape[1]

    @staticmethod
    def create_markdown(
        card, include_image: bool = True, with_reasoning: bool = True
    ) -> Tuple[str, str]:
        assistant_response = ""
        if include_image:
            user_prompt = (
                "What card(s) are in this image? "
                "Please tell me everything you know about it in markdown."
            )
            if with_reasoning:
                assistant_response = (
                    "<think>This image is of the non-foil FFTCG "
                    f"(Final Fantasy Trading Card Game) card, {card['code']}.</think>\n"
                )
        else:
            user_prompt = (
                f"Please tell me everything you know {card['code']} in markdown."
            )
            if with_reasoning:
                assistant_response = (
                    f"<think>{card['code']} is a FFTCG "
                    "(Final Fantasy Trading Card Game) card.</think>\n"
                )
        assistant_response += f"{CARD_TEMPLATE.render(**card)}"
        return user_prompt, assistant_response

    @staticmethod
    def create_xml(
        card, include_image: bool = True, with_reasoning: bool = True
    ) -> Tuple[str, str]:
        assistant_response = ""
        if include_image:
            user_prompt = "Return this card's data in XML format."
            if with_reasoning:
                assistant_response = (
                    "<think>This image is of the non-foil FFTCG "
                    f"(Final Fantasy Trading Card Game) card, {card['code']}.</think>\n"
                )
        else:
            user_prompt = (
                f"Return everything you know about {card['code']} in XML format."
            )
            if with_reasoning:
                assistant_response = (
                    f"<think> {card['code']} is a FFTCG "
                    "(Final Fantasy Trading Card Game) card.</think>\n"
                )
        assistant_response += f"{CARD_XML_TEMPLATE.render(**card)}"
        return user_prompt, assistant_response

    @staticmethod
    def create_qa(
        card, include_image: bool = True, with_reasoning: bool = True
    ) -> Tuple[str, str]:
        assistant_response = ""
        if include_image:
            user_prompt = "Answer the following about this FFTCG card.\n\n"
            if with_reasoning:
                assistant_response = (
                    "<think>This image is of the non-foil FFTCG "
                    f"(Final Fantasy Trading Card Game) card, {card['code']}.</think>\n"
                )
        else:
            user_prompt = f"Answer the following about {card['code']}.\n\n"
            if with_reasoning:
                assistant_response = (
                    f"<think> {card['code']} is a FFTCG "
                    "(Final Fantasy Trading Card Game) card.</think>\n"
                )

        user_prompt += (
            "Rules:"
            "- Keep answers short"
            "- No extra text"
            "- Follow the numbering format exactly\n\n"
            "Questions:\n"
            "1) Whats this card's code?\n"
            "2) What is the name of the card?\n"
            "3) What is this card's type (Forward, Backup, Monster, or Summon)?\n"
            "4) What elements (Fire, Ice, Wind, Water, Earth, Lightning, Light, or Dark) are this card?\n"
            "5) How much CP does this card cost to play?\n"
            "6) Is this card's rarity a Common, Uncommon, Hero, Legend, Starter, or Promo?\n"
            "7) What job(s) does this card have (if any)? Say None if it has no jobs.\n"
            "8) What categories does this card belong to?\n"
            "9) What is the base power on this card (if any)? Say None if it has no base power.\n"
            "10) Does this hard have any particular icons (EX Burst, Limit Break, Multicard)? Say None if it has no special icons.\n"
            "11) What is the card's text?"
        )

        card_text = card["text"] if card["text"] else "(This card has no text)"
        card_text = fftcg_markdown(card_text, card_name=card["name"], format="qa")

        assistant_response += (
            f"1) {card['code']}\n"
            f"2) {card['name']}\n"
            f"3) {card['type']}\n"
            f"4) {ELEMENT_MAP[card['element']]}\n"
            f"5) {card['cost']}\n"
            f"6) {RARITY_MAP[card['rarity']]}\n"
            f"7) {card['job'] if card['job'] else 'None'}\n"
            f"8) {card['category_1']}\n"
            f"9) {card['power'] or card['power_v2'] if card['power'] or card['power_v2'] else 'None'}\n"
            f"10) {card['icons'] if card['icons'] else 'None'}\n"
            f"11) {card_text}"
        )
        return user_prompt, assistant_response


@ensure_batched(column_name="messages")
def card_to_conversation(
    cards: LazyBatch | LazyRow, is_batched: bool = True, seed: int = 23
) -> Dict[str, dict]:
    messages = []
    keys = cards.features if hasattr(cards, "features") else cards.keys()

    card_iter = zip(*cards.values()) if hasattr(cards, "values") else cards

    for values in card_iter:
        if isinstance(values, dict):
            card = values
        else:
            card = dict(zip(keys, values))

        messages.append(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Please tell me everything you know about "
                                f"{card['code']} in markdown."
                            ),
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": CARD_TEMPLATE.render(**card)}],
                },
            ]
        )

    # Return shape must match input mode
    if is_batched:
        return messages

    return messages[0]


@ensure_batched()
def card_to_eval_conversations(
    cards: LazyBatch | LazyRow, is_batched: bool = True, seed: int = 23
) -> Dict[str, dict]:
    keys = cards.features if hasattr(cards, "features") else cards.keys()

    system_prompt = {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": (
                    "You are an expert player and rules judge of the Final Fantasy Trading Card Game (FFTCG).\n\n"
                    "Task:\n"
                    "Fill in the blank with the correct card information. "
                    "Only reply with the what fills in the blank.\n\n"
                    "Rules:\n"
                    "- Do not include the card code\n"
                    "- Only provide the information in the blank\n"
                    # "- Do not include punctuation\n"
                    "- Do not use markdown\n"
                    "- Do not include explanations\n"
                    "- If unknown, output UNKNOWN\n"
                ),
            },
        ],
    }

    conversations = {
        "code_by_image": [],
        "name": [],
        "name_by_image": [],
        "rarity": [],
        "rarity_by_image": [],
        "element": [],
        "element_by_image": [],
        "cost": [],
        "cost_by_image": [],
    }

    # TODO: Consider the reversal, e.g. "What codes are CARD NAME?"

    card_iter = zip(*cards.values()) if hasattr(cards, "values") else cards

    for values in card_iter:
        if isinstance(values, dict):
            card = values
        else:
            card = dict(zip(keys, values))

        conversations["code_by_image"].append(
            [
                system_prompt,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Complete:\nThe image shows a card with the code **_____**.",
                        },
                        {"type": "image", "image": card["image"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": card["code"],
                        }
                    ],
                },
            ]
        )

        conversations["name"].append(
            [
                system_prompt,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Complete:\n{card['code']} is named **_____**.",
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": card["name"],
                        }
                    ],
                },
            ]
        )

        temp_prompt = deepcopy(conversations["name"][-1])
        temp_prompt[1]["content"][0][
            "text"
        ] = "Complete:\nThe image shows a card named **_____**."
        temp_prompt[2]["content"].append({"type": "image", "image": card["image"]})
        conversations["name_by_image"].append(temp_prompt)

        conversations["rarity"].append(
            [
                system_prompt,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Complete:\n{card['code']} has a rarity of **_____**.",
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": RARITY_MAP[card["rarity"]],
                        }
                    ],
                },
            ]
        )

        temp_prompt = deepcopy(conversations["rarity"][-1])
        temp_prompt[1]["content"][0][
            "text"
        ] = "Complete:\nThe rarity of the image shown is **_____**."
        temp_prompt[2]["content"].append({"type": "image", "image": card["image"]})
        conversations["rarity_by_image"].append(temp_prompt)

        conversations["element"].append(
            [
                system_prompt,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Complete:\n{card['code']}'s element(s) is/are **_____**.",
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": ELEMENT_MAP[card["element"]],
                        }
                    ],
                },
            ]
        )

        temp_prompt = deepcopy(conversations["element"][-1])
        temp_prompt[1]["content"][0][
            "text"
        ] = "Complete:\nThe image's element(s) is/are **_____**."
        temp_prompt[2]["content"].append({"type": "image", "image": card["image"]})
        conversations["element_by_image"].append(temp_prompt)

        conversations["cost"].append(
            [
                system_prompt,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Complete:\n{card['code']} costs **_____** CP.",
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": str(card["cost"]),
                            # "text": f"{card['code']} costs **{card['cost']} CP**.",
                        }
                    ],
                },
            ]
        )

        temp_prompt = deepcopy(conversations["cost"][-1])
        temp_prompt[1]["content"][0][
            "text"
        ] = "Complete:\nThe CP cost of the image shown is **_____**."
        temp_prompt[2]["content"].append({"type": "image", "image": card["image"]})
        conversations["cost_by_image"].append(temp_prompt)

    if is_batched:
        return conversations

    conversations = {k: v[0] for k, v in cards.items()}
    return conversations


GAME_INFO_CONVERSATIONS = [
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [{"type": "text", "text": "How do you play FFTCG?"}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "The most common way to play is the Standard Constructed format. "
                            "Start by creating a 50-card main deck and an 8 card Limit Break (LB) deck, "
                            "with no more than 3 copies of the same card. Unlike other formats, "
                            "you are allow to play using all expansions. "
                            "After the Game Setup, you proceed to take turns with your opponent, "
                            "and go through various Phases (and Steps) until one player wins. "
                            "You win the game by dealing your opponent 7 points of damage, "
                            'or making their deck run out (a.k.a "milling").'
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Please tell me about the Elements of FFTCG.",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "FFTCG offers 6 core Elements which accomodate various play styles: "
                            "Fire, Ice, Wind, Water, Earth, and Lightning. "
                            "Some are more agressive than others, "
                            "some are more about controlling the board or maximizing your resources, "
                            "and of course you can mix several Elements within one deck! "
                            "Multi-Element cards also exist, utilizing the power of each element. "
                            "There also are Light and Dark Elements that have special restrictions "
                            "and rules to thier use. "
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are the phases of an FFTCG turn?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## FFTCG Turn Phases\n\n"
                            "A standard FFTCG turn consists of the following phases in order:\n\n"
                            "1. **Active Phase** - All of your Character cards are activated and frozen cards lose the frozen status\n"
                            "2. **Draw Phase** - You draw cards (normally 2 cards, but only 1 on your very first turn)\n"
                            "3. **Main Phase 1** - You can play cards, activate abilities, and cast Summons\n"
                            "4. **Attack Phase** - You declare attacks and resolve combat with your opponent\n"
                            "5. **Main Phase 2** - Similar to Main Phase 1, you can play cards and activate abilities\n"
                            "6. **End Phase** - You discard down to hand size and all end-of-turn effects resolve\n\n"
                            "Each phase has specific actions available and is crucial for strategic gameplay."
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What happens during the Active Phase?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Active Phase\n\n"
                            "The Active Phase is the opening phase of your turn where your Character cards are activated.\n\n"
                            "### What Occurs\n"
                            "- All of your dull Character cards that are deployed on your field and under your control are activated (turned ready)\n"
                            "- This is a special action and does not use the stack\n"
                            "- Frozen cards do NOT activate during this phase\n"
                            "- After all cards are activated, frozen cards lose the frozen status\n\n"
                            "### Important Notes\n"
                            "- No players have priority during the Active Phase\n"
                            "- If any abilities are indirectly triggered in this phase, their effects resolve the next time a player gains priority\n"
                            "- This phase ensures your cards are ready to use in subsequent phases\n\n"
                            "### Strategic Importance\n"
                            "- Activation of your cards determines what resources are available for the turn\n"
                            "- Removal of frozen status prepares your Forwards for potential future attacks\n"
                            "- This phase is automatic and sets the stage for the rest of your turn"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What can I do during the Draw Phase?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Draw Phase\n\n"
                            "The Draw Phase is when you draw cards at the beginning of your turn.\n\n"
                            "### What Occurs\n"
                            "- The turn player draws cards. This is a special action and does not use the stack\n"
                            "- Normally, you draw **2 cards**\n"
                            "- However, on your **very first turn** of the game, you only draw **1 card**\n\n"
                            "### Important Notes\n"
                            "- No players have priority during the Draw Phase\n"
                            "- If any abilities are indirectly triggered in this phase, their effects are worked out the next time a player gains priority\n"
                            "- Drawing is mandatory and happens automatically\n\n"
                            "### Strategic Importance\n"
                            "- The additional card draw (compared to the first turn) gives you more resources\n"
                            "- Card draw is crucial for maintaining options throughout the turn\n"
                            "- This phase sets up your options for Main Phase 1"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What can I do during Main Phase 1?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Main Phase 1\n\n"
                            "Main Phase 1 is your primary action phase where you can deploy cards and cast spells.\n\n"
                            "### Available Actions\n"
                            "- **Deploy Character Cards** - Place Forwards or Backups from your hand onto your field\n"
                            "- **Warp Cards** - Remove cards from your hand from the game via warp\n"
                            "- **Cast Summons** - Play Summon cards from your hand\n"
                            "- **Use Action Abilities** - Activate action abilities from cards under your control\n"
                            "- **Use Special Abilities** - Activate special abilities from cards under your control\n\n"
                            "### Important Rules\n"
                            "- Only the first Main Phase in a turn is Main Phase 1 (all others are Main Phase 2)\n"
                            "- Both players have priority and can activate abilities\n"
                            "- You can deploy Characters while you have priority and the stack is empty\n"
                            "- Summons and action/special abilities can only be used during Main Phase or Attack Phase\n\n"
                            "### Phase Flow\n"
                            "1. Auto-abilities at the beginning of Main Phase are put on the stack\n"
                            "2. The turn player gains priority\n"
                            "3. Players alternate using abilities while they have priority\n"
                            "4. The phase ends when the stack is empty and both players forfeit priority\n"
                            "5. Then you move to the Attack Phase"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Explain the Attack Phase in detail.",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Attack Phase\n\n"
                            "The Attack Phase is where combat is resolved. It consists of four sub-steps:\n\n"
                            "### 1. Attack Preparation Step\n"
                            '- Auto-abilities triggered "at the beginning of the Attack Phase" are put on the stack\n'
                            "- The turn player gains priority\n"
                            "- Each player may use Summons, action abilities, or special abilities\n\n"
                            "### 2. Attack Declaration Step\n"
                            "- You declare which Forward(s) will attack, or you may form a party (multiple Forwards of the same Element)\n"
                            "- Valid attackers must be active, have Haste or have been under your control since the start of your turn\n"
                            "- Declared attackers immediately become Dull (unless they have Brave)\n"
                            "- If attackers have a cost, you lock in that cost now\n"
                            "- If no attacks are declared, skip to the next Main Phase\n"
                            "- The turn player gains priority and abilities triggered by attacking are put on the stack\n\n"
                            "### 3. Block Declaration Step\n"
                            "- Your opponent may choose one of their active Forwards to block each attack\n"
                            "- Each attacking Forward can be blocked by at most one Forward\n"
                            "- Blocking Forwards immediately become Dull (unless they have Brave)\n"
                            "- If a blocking Forward has a cost, that cost is locked in\n"
                            '- Both the attacker and blocker are now "in battle"\n'
                            "- The turn player gains priority and can activate abilities\n\n"
                            "### 4. Damage Resolution Step\n"
                            "- **Unblocked attacks** deal 1 damage directly to the opponent\n"
                            "- **Blocked attacks** deal battle damage:\n"
                            "  - Each Forward compares power values\n"
                            "  - The losing Forward takes damage equal to the difference\n"
                            "  - If a party was formed, the blocker distributes its damage freely (in multiples of 1000)\n"
                            "- Forwards that take damage equal to or greater than their HP are broken and go to the Break Zone\n"
                            "- Both players gain priority and can activate abilities\n"
                            "- If the turn player wants to make another attack, return to Attack Declaration Step\n"
                            "- Otherwise, proceed to Main Phase 2\n\n"
                            "### Key Concepts\n"
                            "- **Frozen**: Cards cannot attack or block\n"
                            "- **Haste**: Cards can attack even if played this turn\n"
                            "- **Brave**: Cards do not become Dull when attacking or blocking"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is Main Phase 2 and what can I do there?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Main Phase 2\n\n"
                            "Main Phase 2 is the second main action phase, occurring after the Attack Phase. Any subsequent Main Phases in a turn (from card effects) are also Main Phase 2.\n\n"
                            "### Available Actions\n"
                            "- **Deploy Character Cards** - Place Forwards or Backups from your hand onto your field\n"
                            "- **Warp Cards** - Remove cards from your hand from the game via warp\n"
                            "- **Cast Summons** - Play Summon cards from your hand\n"
                            "- **Use Action Abilities** - Activate action abilities from cards under your control\n"
                            "- **Use Special Abilities** - Activate special abilities from cards under your control\n\n"
                            "### Key Differences from Main Phase 1\n"
                            "- You **cannot declare attacks** during Main Phase 2\n"
                            "- Otherwise, it functions identically to Main Phase 1\n"
                            "- You can still deploy cards, cast Summons, and use abilities\n"
                            "- Auto-abilities triggered at the beginning of Main Phase still apply\n\n"
                            "### Strategic Uses\n"
                            "- Adjust your board after seeing how combat resolved\n"
                            "- Build toward future turns with additional development\n"
                            "- Deploy defensive Forwards or Backups\n"
                            "- Activate abilities that reward successful combat outcomes\n"
                            "- Manage your hand size in preparation for the End Phase\n\n"
                            "### Phase Flow\n"
                            "1. Auto-abilities at the beginning of Main Phase are put on the stack\n"
                            "2. The turn player gains priority\n"
                            "3. Players alternate using abilities while they have priority\n"
                            "4. The phase ends when the stack is empty and both players forfeit priority\n"
                            "5. Then you move to the End Phase"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What happens during the End Phase?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## End Phase\n\n"
                            "The End Phase is the final phase of your turn and involves important cleanup steps.\n\n"
                            "### Step 1: End Phase Auto-Abilities\n"
                            '- Auto-abilities with "at the beginning of the End Phase" and "at the end of the turn" triggers are put on the stack\n'
                            "- The turn player gains priority\n"
                            "- Players cannot cast Summons or use action or special abilities in the End Phase\n\n"
                            "### Step 2: Hand Size Discard\n"
                            "- If you have more cards than your maximum allowed hand size (usually 5), you must discard\n"
                            "- You choose which cards to discard until you reach the maximum\n"
                            "- This is a special action and does not use the stack\n\n"
                            "### Step 3: Cleanup\n"
                            "- Remove all damage from all Forwards on the field\n"
                            '- Stop applying all "until the end of the turn" effects\n'
                            "- These happen simultaneously and do not use the stack\n\n"
                            "### Step 4: Final Ability Resolution\n"
                            "- Check if any rule processes are triggered or if any auto-abilities are waiting to be placed on the stack\n"
                            "- If there are, resolve rule processes and put auto-abilities on the stack\n"
                            "- The turn player gains priority\n"
                            "- When the stack is empty and both players forfeit priority, go back to Step 3\n"
                            "- If no further processes, proceed to Step 5\n\n"
                            "### Step 5: Turn Transition\n"
                            "- Your turn is officially over\n"
                            "- Your opponent becomes the new turn player\n"
                            "- Your opponent's turn begins with the Active Phase\n\n"
                            "### Strategic Notes\n"
                            "- Carefully choose which cards to discard to maintain card advantage\n"
                            "- Remember that damage is removed each turn, affecting next turn's board state\n"
                            '- "Until end of turn" effects disappear, so plan accordingly for future turns'
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "How do you set up an FFTCG game?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## FFTCG Game Setup\n\n"
                            "Before you can begin playing, both players must follow the setup procedure:\n\n"
                            "### Step 1: Shuffle Decks\n"
                            "- Each player shuffles their own main deck\n"
                            "- Each player may also shuffle their opponent's main deck for fairness\n"
                            "- Main decks and Limit Break (LB) decks are placed face down and kept separate\n"
                            "- **Note:** LB decks do not need to be shuffled\n\n"
                            "### Step 2: Determine First Player\n"
                            "- Both players use a randomizing method (die roll, coin flip, etc.) to choose who goes first\n"
                            "- That player then decides whether they want to take the first turn or go second\n\n"
                            "### Step 3: Draw Initial Hand\n"
                            "- Each player draws **5 cards** from their main deck\n\n"
                            "### Step 4: Mulligan (Optional)\n"
                            "- **The player going first** may put their 5 cards to the bottom of their main deck in any order and draw 5 new cards (this mulligan option is used only once)\n"
                            "- **The player going second** may then do the same (also only once)\n"
                            "- This is your only opportunity to mulligan, so choose carefully!\n\n"
                            "### Step 5: Game Begins\n"
                            "- The first player becomes the turn player\n"
                            "- **Important:** The first player draws only **1 card** in their first Draw Phase instead of the normal 2 cards\n"
                            "- The second player will draw the normal 2 cards when their first turn comes\n"
                            "- The game is now ready to begin with the first player taking their first turn\n\n"
                            "### Key Setup Rules\n"
                            "- Maximum hand size is 5 cards\n"
                            "- Each deck must contain exactly 50 cards in the main deck\n"
                            "- The LB deck contains at most 8 cards with the Limit Break keyword\n"
                            "- You cannot have more than 3 copies of the same card (except for generic cards)\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is the mulligan and when can you use it?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## The Mulligan in FFTCG\n\n"
                            "The mulligan is your only chance to reshape your starting hand before the game begins.\n\n"
                            "### What is the Mulligan?\n"
                            "A mulligan allows you to reject your initial 5-card hand and draw 5 new cards instead. You place the cards you don't want on the **bottom of your main deck in any order** before drawing replacements.\n\n"
                            "### When Can You Use It?\n"
                            "- You can use the mulligan **only once per game**\n"
                            "- You can **only use it during the setup phase**, before the game begins\n"
                            "- The player going first gets to mulligan first (if they choose)\n"
                            "- The player going second then has the option to mulligan (even if the first player did)\n\n"
                            "### Strategic Considerations\n"
                            "- **The first player has a disadvantage:** They only draw 1 card on their first turn instead of 2, so your opening hand is critical\n"
                            "- **Mana curve:** Look for a good mix of cards you can play early\n"
                            "- **Backups:** Having Backup cards in your opening hand gives you resource generation\n"
                            "- **Characters:** You'll want at least a few playable forwards or backups\n"
                            "- **Summons:** While powerful, they depend on having the resources (CP) to cast them\n\n"
                            "### Important Notes\n"
                            "- You **must place rejected cards on the bottom of your deck in any order** - this is a hidden information choice\n"
                            "- Once you draw your new 5 cards, your mulligan is complete\n"
                            "- If both players mulligan, each puts their cards on the bottom in their own order separately\n"
                            "- The mulligan decision is made before seeing your opponent's hand\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Summons and how do they work?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Summons in FFTCG\n\n"
                            "Summons are a card type that represent magical beings summoned to aid you during gameplay.\n\n"
                            "### What is a Summon?\n"
                            "- Summons are cards with a **one-time effect** when played\n"
                            "- They are **never deployed to a field** like Character cards\n"
                            "- Once cast, they go to the Break Zone after their effect resolves\n"
                            "- They belong to either the Characters group (if they can be deployed) or stand alone\n\n"
                            "### How to Cast Summons\n"
                            "- **Playing Location:** You can cast Summons during Main Phase 1, Main Phase 2, or the Attack Preparation step\n"
                            "- **Cost Payment:** You must pay the CP cost listed on the card (at least one CP must match the card's Element)\n"
                            "- **Stack Usage:** When you cast a Summon, it goes onto the stack\n"
                            "- **Effect Resolution:** The effect is resolved when the stack is empty and all players have priority\n"
                            "- **Destination:** After the effect resolves, the Summon is placed in your Break Zone\n\n"
                            "### Strategic Uses\n"
                            "- **Instant Effects:** Summons provide immediate board impact (deal damage, destroy cards, draw cards)\n"
                            "- **Setup:** Use Summons to set up favorable board states before attacking\n"
                            "- **Resource Generation:** Some Summons generate CP or draw cards\n"
                            "- **Combat Support:** Use during Attack Phase preparations to improve your combat outcomes\n"
                            "- **Reactive Play:** Both players can use Summons during priority moments\n\n"
                            "### Important Notes\n"
                            "- Summons are not put on the field; only their effects apply\n"
                            '- You cannot "use" multiple Summons at once unless you have priority multiple times\n'
                            '- If a Summon\'s effect references a "field" card, it means cards currently on the field\n'
                            "- Summons are crucial for tactical flexibility and board control\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Forwards and how do they work?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Forwards in FFTCG\n\n"
                            "Forwards are Character cards that form the primary attacking force in FFTCG combat.\n\n"
                            "### What is a Forward?\n"
                            "- Forwards are Character cards that **can attack or block**\n"
                            "- They have a **Power value** indicating damage dealt in combat\n"
                            "- They are deployed to your field and exist there until they break (are defeated)\n"
                            "- They can have abilities that trigger when they enter the field or during combat\n\n"
                            "### Forward Mechanics\n"
                            "**Deploying Forwards:**\n"
                            "- Deploy during Main Phase 1 or Main Phase 2 by paying the CP cost\n"
                            "- Forwards enter the field in the Active (vertical) position\n"
                            '- When first deployed, they are considered to have "just entered" the field\n\n'
                            "**Attacking with Forwards:**\n"
                            "- Only active Forwards can attack\n"
                            "- A Forward must have been under your control since the start of your turn (unless it has Haste)\n"
                            "- Attacked Forwards become Dull (horizontal) after attacking (unless they have Brave)\n"
                            "- Unblocked attacks deal **1 damage** directly to opponent\n\n"
                            "**Blocking with Forwards:**\n"
                            "- Your opponent can choose one of your active Forwards to block their attack\n"
                            "- Blocking Forwards become Dull (unless they have Brave)\n"
                            "- Blocked combats compare Power values: the Lower power Forward takes damage\n\n"
                            "**Damage and Breaking:**\n"
                            "- When a Forward takes damage equal to or greater than its Power value, it is **broken**\n"
                            "- Broken Forwards go to the Break Zone and are removed from the field\n"
                            "- Damage is removed from all Forwards during the End Phase (they heal each turn)\n\n"
                            "### Strategic Importance\n"
                            "- Forwards are your primary offense and defense\n"
                            "- Power values determine combat outcomes\n"
                            "- Forward density (how many you deploy) affects board control\n"
                            "- Multiple Forwards can form a Party (group attack) with special rules\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Backups and how do they work?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Backups in FFTCG\n\n"
                            "Backups are Character cards that provide resource generation and support.\n\n"
                            "### What is a Backup?\n"
                            "- Backups are Character cards that **cannot attack or block**\n"
                            "- They have **no Power value** (they don't deal combat damage)\n"
                            "- Their primary function is **generating CP (Crystal Power)**\n"
                            "- They can have abilities that provide additional effects\n\n"
                            "### How Backups Generate CP\n"
                            "**CP Generation:**\n"
                            '- Each Backup can be **dulled" to produce **1 CP** toward paying card costs\n'
                            "- You can dull multiple Backups in succession to generate multiple CP\n"
                            "- The CP generated matches the Backup's Element\n"
                            "- This is a key resource mechanic\n\n"
                            "**Field Entry:**\n"
                            "- As a general rule, Backups enter the field in a **Dull state** (sideways)\n"
                            "- Some Backups might have abilities that override this default\n"
                            "- Dull Backups can still be dulled further during the same turn in some cases\n\n"
                            "**Maximum Limit:**\n"
                            "- You can have a **maximum of 5 Backups** on your field\n"
                            "- If you would deploy a 6th Backup, the extra one must be broken immediately\n"
                            "- If extra Backups exceed the limit, you choose which ones to break\n\n"
                            "### Strategic Importance\n"
                            "- Backups are essential for resource management and acceleration\n"
                            "- They allow you to play more cards faster\n"
                            "- They provide consistency and stability to your gameplan\n"
                            "- Backup-focused decks can generate significant CP advantage\n"
                            "- Many Backups have abilities beyond CP generation (draw, tutoring, effects)\n"
                            "- Protecting Backups from removal is strategically important\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is CP (Crystal Power) and how do you generate it?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## CP (Crystal Power) in FFTCG\n\n"
                            'CP is the primary resource you use to "cast" or deploy cards to the field.\n\n'
                            "### What is CP?\n"
                            "- **CP** stands for **Crystal Power**\n"
                            "- It's a temporary resource generated during your turn\n"
                            "- Each card has a CP cost in its upper left corner\n"
                            "- You must pay the full cost to play a card\n\n"
                            "### How to Generate CP\n"
                            "**Method 1: Dull Backups**\n"
                            "- Dull one of your Backups to generate **1 CP**\n"
                            "- The CP generated matches the Backup's Element\n"
                            "- You can dull multiple Backups in sequence\n"
                            "- This is the most reliable CP generation method\n\n"
                            "**Method 2: Discard from Hand**\n"
                            "- Discard a card from your hand to generate **2 CP**\n"
                            "- The CP generated matches the discarded card's Element\n"
                            "- You can discard multiple cards for multiple CP\n"
                            "- This trades card advantage for resource acceleration\n\n"
                            "**Method 3: Cards and Abilities**\n"
                            "- Some cards generate CP through their effects\n"
                            "- Summons may generate CP as part of their impact\n"
                            "- Abilities text may provide CP generation\n"
                            "- These are situational but can be powerful\n\n"
                            "### Cost Payment Rules\n"
                            "**Element Requirement:**\n"
                            "- To cast a card, you must pay its CP cost\n"
                            "- **At least ONE of the CP used must match the card's Element**\n"
                            "- The remaining CP can be any color\n"
                            "- Multi-Element cards allow you to choose which Element to use\n\n"
                            "**Exact Amount:**\n"
                            "- As a general rule, you must generate the **exact CP amount needed**\n"
                            "- Exception: When discarding cards for CP, you can generate up to **1 overage CP per Element required**\n"
                            "- This excess CP generally cannot be used\n\n"
                            "### Strategic Considerations\n"
                            "- Good Backup placement is crucial for CP generation\n"
                            "- Discarding for CP should be balanced with hand management\n"
                            "- Mana curves (deck composition by cost) affect playability\n"
                            "- Low-cost plays enable flexibility and responses\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "How does the Damage Zone work?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## The Damage Zone in FFTCG\n\n"
                            "The Damage Zone is where damage cards accumulate, and reaching critical thresholds causes you to lose the game.\n\n"
                            "### What is the Damage Zone?\n"
                            "- A special zone where damage is tracked in card form\n"
                            "- Cards from your main deck are placed here when you take damage\n"
                            "- Damage is **visible to both players** (it's a public zone)\n"
                            "- The order of cards **cannot be changed** once they're in the zone\n\n"
                            "### How Damage Works\n"
                            "**Taking Damage:**\n"
                            "- When you take damage, you flip the top card from your main deck\n"
                            "- Place it face-up in your Damage Zone\n"
                            "- Repeat this process until you've placed one card per point of damage\n"
                            "- If you take 3 damage, you flip and place 3 cards\n\n"
                            "**EX Burst Triggers:**\n"
                            "- If any revealed card has the **EX Burst icon**, you can activate it\n"
                            "- The EX Burst card's effect or auto-ability activates when placed\n"
                            "- You choose whether to trigger the EX Burst (you're never forced)\n"
                            "- If multiple damage is dealt sequentially, EX Bursts are revealed and triggered in order\n\n"
                            "### Damage Thresholds (Losing Conditions)\n"
                            "**Constructed Format (most common):**\n"
                            "- If you have **7 or more cards** in your Damage Zone, you **lose the game immediately**\n"
                            "- You lose as soon as the 7th card is placed\n\n"
                            "**Limited Format:**\n"
                            "- If you have **6 or more cards** in your Damage Zone, you **lose the game immediately**\n"
                            "- The threshold is lower due to smaller card pools\n\n"
                            "### Related Losing Conditions\n"
                            "**Deck Depletion:**\n"
                            "- If you take damage while your main deck is empty, you **lose immediately**\n"
                            "- You cannot draw cards for damage resolution\n"
                            "- If would have to draw but can't, you also lose\n\n"
                            "**Damage Removal:**\n"
                            "- During the End Phase, all damage is **removed from all Forwards**\n"
                            "- However, cards in your Damage Zone **stay there** until they are removed by card effects\n"
                            "- Damage cards are only removed via abilities that specifically target the Damage Zone\n\n"
                            "### Strategic Importance\n"
                            "- Managing damage is crucial to survival\n"
                            "- Some decks focus on healing or preventing damage\n"
                            "- The Damage Zone creates tension and risk throughout the game\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Keyword Abilities in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Keyword Abilities in FFTCG\n\n"
                            "Keyword Abilities are special game terms that appear on cards and grant specific mechanical effects.\n\n"
                            "### Major Keyword Abilities\n\n"
                            "**Brave**\n"
                            "- Forwards with Brave **do not become Dull** when attacking or blocking\n"
                            "- They remain active and ready for multiple attacks\n"
                            "- This is one of the most powerful keywords for aggressive strategies\n\n"
                            "**Haste**\n"
                            "- Forwards with Haste **can attack the turn they are deployed**\n"
                            "- Normally, Forwards must wait until the next turn to attack\n"
                            "- Enables immediate board impact\n"
                            "- Works with the Attack Phase preparation\n\n"
                            "**First Strike**\n"
                            "- When a Forward with First Strike attacks another Forward, it **deals damage first**\n"
                            "- The opponent's Forward doesn't get to deal damage back in the same combat\n"
                            "- This can enable damage asymmetry in combat\n\n"
                            "**Freeze**\n"
                            "- A Frozen card **cannot be activated during the Active Phase**\n"
                            "- It remains Dull (unless it has Brave)\n"
                            "- Frozen status is removed during the End Phase\n"
                            "- Prevents opponent's cards from acting for one full turn cycle\n\n"
                            "**Back Attack**\n"
                            "- Abilities with Back Attack can be **cast as reactions** during Block Declaration\n"
                            "- They interrupt the normal combat flow\n"
                            "- Create tactical depth and surprise plays\n\n"
                            "**Warp**\n"
                            "- Removes a card from play temporarily\n"
                            "- The card goes to Removed from Play zone instead of breaking\n"
                            "- Some Warp effects allow the card to return later\n\n"
                            "**Limit Break**\n"
                            "- Cards in your LB deck have this keyword\n"
                            "- Allows casting from the LB deck with additional costs\n"
                            "- Provides powerful off-role effects\n\n"
                            "**Priming**\n"
                            "- Allows stacking identical character cards for upgrades\n"
                            "- Only one copies of a non-generic card can be on field normally\n"
                            "- Priming lets you stack duplicates for additional effects\n\n"
                            "### How Keywords are Used\n"
                            "- Keywords simplify complex mechanics into short text\n"
                            "- Cards reference keywords in their abilities\n"
                            "- Some cards generate counters tied to keywords\n"
                            "- Understanding keywords is essential for reading card effects\n\n"
                            "### Strategic Application\n"
                            "- Brave Forwards enable aggressive strategies\n"
                            "- Haste enables tempo acceleration\n"
                            "- First Strike breaks combat symmetry\n"
                            "- Freeze disrupts opponent strategies\n"
                            "- Each keyword opens different tactical approaches\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What's the difference between Auto-Abilities and Action Abilities?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Auto-Abilities vs Action Abilities in FFTCG\n\n"
                            "Auto-Abilities and Action Abilities are two different ways card effects trigger and resolve.\n\n"
                            "### Auto-Abilities\n"
                            "**Triggering:**\n"
                            "- Auto-Abilities **trigger automatically** based on specific game events\n"
                            '- They require a trigger condition: "When..." "At the beginning of..." "Whenever..."\n'
                            "- You cannot choose whether to trigger them—they must activate if the condition is met\n"
                            '- They\'re sometimes called "triggered abilities"\n\n'
                            "**Resolution:**\n"
                            "- When triggered, the Auto-Ability is put on the stack immediately\n"
                            "- The ability resolves when the stack is empty\n"
                            "- Some Auto-Abilities have delayed effects (resolve later in the turn)\n\n"
                            "**Examples:**\n"
                            '- "When this Forward enters the field, draw a card"\n'
                            '- "At the end of your turn, deal 1 damage to opponent"\n'
                            '- "Whenever this card becomes Dull, put a Counter on it"\n\n'
                            "**Strategic Notes:**\n"
                            "- You cannot stop an Auto-Ability from triggering\n"
                            "- Both players' Auto-Abilities trigger in specific orders\n"
                            "- They're reliable and consistent\n\n"
                            "### Action Abilities\n"
                            "**Activation:**\n"
                            "- Action Abilities **must be activated** by paying a cost (usually CP)\n"
                            '- They\'re written with a cost followed by an effect: "[Cost]: [Effect]"\n'
                            "- You choose when and whether to use them (optional)\n"
                            "- You cannot use them without paying the cost\n\n"
                            "**When You Can Use Them:**\n"
                            "- Action Abilities can be used during **Main Phase 1** and **Main Phase 2**\n"
                            "- Some can be used during **Attack Phase preparation**\n"
                            "- Usually cannot be used during Active, Draw, or End Phases\n"
                            "- Both players can use their own Action Abilities when they have priority\n\n"
                            "**Examples:**\n"
                            '- "[1 CP]: Deal 1 damage to a Forward"\n'
                            '- "[Dull this card]: Draw a card"\n'
                            '- "[Dull a Backup]: Search your deck for a card"\n\n'
                            "**Strategic Notes:**\n"
                            "- Action Abilities give you tactical flexibility\n"
                            "- You control when to use them for maximum effect\n"
                            "- They require resource investment\n"
                            "- Can be held in reserve as threats\n\n"
                            "### Key Differences Summary\n"
                            "| Aspect | Auto-Ability | Action Ability |\n"
                            "|---|---|---|\n"
                            "| Triggering | Automatic (mandatory) | Manual (optional) |\n"
                            "| Cost | No cost | Requires payment |\n"
                            "| When Usable | When condition met | Main/Attack Phases |\n"
                            "| Control | Automatic | Player controlled |\n"
                            "| Reliability | Guaranteed | Depends on resources |\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Field Abilities?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Field Abilities in FFTCG\n\n"
                            "Field Abilities are ongoing effects that apply while a card is on the field, constantly influencing the game state.\n\n"
                            "### What is a Field Ability?\n"
                            "- Field Abilities are **continuous effects** that apply while the card is deployed\n"
                            "- They don't require activation or triggering—they're always \"on\"\n"
                            "- They affect the game state permanently until the card leaves the field\n"
                            "- Removal of the card disables the Field Ability immediately\n\n"
                            "### How Field Abilities Work\n"
                            "**Text Format:**\n"
                            "- Field Abilities are usually written without brackets or trigger conditions\n"
                            '- They state an ongoing effect: "All Forwards you have gain +1 Power"\n'
                            "- Some field abilities grant bonuses, restrictions, or modifications\n\n"
                            "**Application Timing:**\n"
                            "- Field Abilities apply as soon as the card enters the field\n"
                            "- They continue applying while the card is on your field\n"
                            "- If the card breaks or is removed, the effect stops\n"
                            "- Multiple Field Abilities stack, with careful ordering\n\n"
                            "### Types of Field Abilities\n"
                            "**Stat Modifications:**\n"
                            "- Grant Power increases to your Forwards\n"
                            "- Reduce opponent's card Power values\n"
                            "- Modify costs or effects of played cards\n\n"
                            "**Restrictions/Lockdown:**\n"
                            "- Prevent opponent's cards from attacking\n"
                            "- Freeze or Dull opponent's cards\n"
                            "- Disable opponent's abilities\n\n"
                            "**Resource Generation:**\n"
                            "- Generate CP each turn\n"
                            "- Draw cards automatically\n"
                            "- Create card advantage\n\n"
                            "**Category/Job Effects:**\n"
                            "- Apply bonuses based on card types or jobs\n"
                            '- Example: "All Wizard cards gain Haste"\n'
                            "- Enable synergies and tribal strategies\n\n"
                            "### Strategic Importance\n"
                            "- Field Abilities are powerful because they're always active\n"
                            "- Protection of cards with Field Abilities is important\n"
                            "- Multiple Field Abilities create exponential value\n"
                            "- Some decks are built around specific Field Abilities\n"
                            "- Opponent must respond to threatening Field Abilities\n"
                            "- Examples: Global stat buffs, cost reduction, card advantage engines\n\n"
                            "### Important Notes\n"
                            "- Field Abilities apply immediately upon entering the field\n"
                            "- There's no \"opt-in\" for Field Abilities—they're always on\n"
                            "- Some Field Abilities conflict with rules (overriding them in text)\n"
                            "- Card text takes precedence over standard Field Ability rules\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is an EX Burst?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## EX Burst in FFTCG\n\n"
                            "EX Burst is a special keyword ability that activates when damage is dealt to you.\n\n"
                            "### What is EX Burst?\n"
                            "- **EX Burst** is indicated by a special icon on cards\n"
                            "- Cards with EX Burst have an **effect or auto-ability** that can trigger\n"
                            "- EX Burst **only activates when the card is placed in your Damage Zone**\n"
                            "- It's a way to gain value even from taking damage\n\n"
                            "### How EX Burst Triggers\n"
                            "**When Damage is Taken:**\n"
                            "- When you take damage, cards are flipped from your main deck one at a time\n"
                            "- If any flipped card has the **EX Burst icon**, it's revealed\n"
                            "- You can choose whether or not to **activate the EX Burst**\n"
                            "- You're never forced to trigger it, but you can if beneficial\n\n"
                            "**Multiple Damage:**\n"
                            "- If you take multiple damage in a single damage resolution (e.g., 3 damage)\n"
                            "- Cards are revealed one by one in order\n"
                            "- Each EX Burst is triggered or passed, in sequence\n"
                            "- This happens before moving to the next card\n\n"
                            "**Effect Type:**\n"
                            "- EX Bursts can be **auto-abilities** (trigger automatically if you choose)\n"
                            "- Or they can be **simple effects** that you activate\n"
                            "- The card text determines what effect triggers\n"
                            "- Effects vary widely: damage, card draw, board clears, etc.\n\n"
                            "### Examples of EX Burst Effects\n"
                            "- Draw 2 cards\n"
                            "- Deal 2 damage to opponent\n"
                            "- Destroy all opponent's Summons\n"
                            "- Put a Counter on all opponent's Forwards\n"
                            "- Activate all your Forwards\n\n"
                            "### Strategic Implications\n"
                            "**Damage as Opportunity:**\n"
                            "- Taking damage can be beneficial if EX Burst effects trigger\n"
                            "- Some decks include cards that benefit from being damaged\n"
                            '- EX Burst cards turn "bad" outcome into advantages\n\n'
                            "**Deck Building:**\n"
                            "- Including EX Burst cards creates resilience\n"
                            "- Defensive decks use EX Burst for recovery\n"
                            "- Aggressive decks use EX Burst to mirror threats\n\n"
                            "**Gameplay:**\n"
                            "- Managing EX Burst activation is a tactical decision\n"
                            "- Sometimes you want to activate; sometimes you don't\n"
                            "- EX Bursts create tension and interesting decision points\n"
                            "- They provide hope when taking damage\n\n"
                            "### Important Notes\n"
                            "- EX Burst cards go to your Damage Zone, not your field\n"
                            "- You can activate EX Burst even if you're about to take lethal damage\n"
                            "- EX Bursts are revealed to both players\n"
                            "- The icon is visible on the card back, so you know when to expect them\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "How do Stack and Priority work?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Stack and Priority in FFTCG\n\n"
                            "Stack and Priority are core systems that govern when abilities resolve and what players can do.\n\n"
                            "### What is the Stack?\n"
                            "- The **Stack** is a zone where Summons and abilities temporarily wait to resolve\n"
                            "- It's a **public zone** – both players can see all cards and abilities in it\n"
                            "- Cards and abilities are placed on the stack in strict order\n"
                            '- New cards/abilities go "on top" of existing ones (Last In, First Out)\n\n'
                            "### How the Stack Works\n"
                            "**Adding to the Stack:**\n"
                            "- When you cast a Summon, it goes on the stack\n"
                            "- When an ability triggers, it goes on the stack\n"
                            "- Auto-Abilities that trigger are put on the stack automatically\n"
                            "- New items are placed **on top** of the existing stack\n\n"
                            "**Stack Resolution:**\n"
                            "- When a player gains priority and chooses not to add new items\n"
                            "- The topmost Summon or ability on the stack resolves\n"
                            "- Its effect is applied completely\n"
                            "- Then the next item on the stack is ready to resolve\n"
                            "- This continues until the stack is empty\n\n"
                            "**Stack is Empty:**\n"
                            "- When there are no more items on the stack\n"
                            "- Both players have opportunities to add new items\n"
                            "- If both players pass, the phase advances\n\n"
                            "### What is Priority?\n"
                            "**Priority Definition:**\n"
                            "- **Priority** is the right to add Summons or abilities to the stack\n"
                            "- Only the player with priority can add items to the stack\n"
                            "- Once you add an item, priority passes to your opponent\n"
                            "- Priority determines the order of effect resolution\n\n"
                            "**Who Has Priority:**\n"
                            "- The **turn player** usually gains priority first\n"
                            "- After adding to the stack, priority passes to the non-turn player\n"
                            "- If the non-turn player adds to the stack, priority returns to the turn player\n"
                            "- This continues back and forth until someone passes\n\n"
                            "**Passing Priority:**\n"
                            '- If you don\'t want to add anything, you "pass priority"\n'
                            "- It goes to your opponent\n"
                            "- If both players pass consecutively, the stack advances\n"
                            "- Strategic passing is crucial for baiting out responses\n\n"
                            "### Priority Timeline During a Phase\n"
                            "1. **Phase begins** → Turn player gains priority\n"
                            "2. Turn player can cast Summons or activate abilities\n"
                            "3. If they add something → Priority passes to opponent\n"
                            "4. Non-turn player can now cast/activate\n"
                            "5. If they add something → Priority returns to turn player\n"
                            "6. This alternates until someone passes\n"
                            "7. If opponent passes → Stack item resolves\n"
                            "8. Stack is rechecked; process continues\n"
                            "9. When stack is empty and both pass → Phase ends\n\n"
                            "### Strategic Applications\n"
                            "**Action Order:**\n"
                            "- Turn player acts first (inherent advantage)\n"
                            "- Non-turn player can respond (reactive play)\n"
                            "- Stack manipulation determines who acts when\n\n"
                            "**Bluffing:**\n"
                            "- Passing priority may be a bluff (you have no responses)\n"
                            "- Opponent must play around potential responses\n"
                            "- Timing your passes creates tension\n\n"
                            "**Counter-Play:**\n"
                            "- Keep cards/abilities in hand to respond\n"
                            "- Use back attack abilities to interrupt combat\n"
                            "- Save Summons for critical moments\n\n"
                            "### Important Notes\n"
                            "- Stack and Priority apply to both players equally\n"
                            "- Both can add Summons and abilities when they have priority\n"
                            "- The stack represents delayed effects and pending abilities\n"
                            "- Understanding stack order is crucial for complex interactions\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is the Limit Break (LB) deck and how does it function?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## The Limit Break (LB) Deck in FFTCG\n\n"
                            "The Limit Break deck is a secondary deck of powerful cards that can be cast with a special cost.\n\n"
                            "### What is the LB Deck?\n"
                            "- An optional **secondary deck** separate from your main deck\n"
                            "- Contains cards with the **Limit Break** keyword\n"
                            "- Can hold up to **8 cards** (but doesn't need to contain any)\n"
                            "- Is placed face down separate from your main deck\n"
                            "- Does not need to be shuffled at the start of the game\n\n"
                            "### Deck Construction Rules\n"
                            "**Limited vs Constructed:**\n"
                            "- In **Constructed format:** LB deck can ONLY contain cards with the Limit Break keyword\n"
                            "- In **Limited format:** Any cards can be included in the LB deck\n"
                            "- You can have fewer than 8 LB cards if you choose\n"
                            "- Some powerful cards can only be cast from the LB deck\n\n"
                            "**Limit Break Keyword Cards:**\n"
                            "- These are overpowered or off-role versions of cards\n"
                            "- They can only be cast from your LB deck using the special cost\n"
                            "- They cannot be cast from your hand\n"
                            "- They provide powerful effects beyond normal card power\n\n"
                            "### How to Cast LB Cards\n"
                            "**LB Cost:**\n"
                            "- LB cards have a normal CP cost plus an **LB cost**\n"
                            "- The standard cost is paid with CP (like normal cards)\n"
                            "- The LB cost is paid using cards from your **Damage Zone**\n\n"
                            "**Cost Payment Process:**\n"
                            "1. Have the required CP ready\n"
                            '2. Make the Limit Break "cost" by putting cards from your Damage Zone aside\n'
                            "3. You typically pay **X damage cards** for the Limit Break\n"
                            "4. Remove those cards from your Damage Zone\n"
                            "5. Cast the LB card to the field\n\n"
                            "**When You Can Cast:**\n"
                            "- During **Main Phase 1** or **Main Phase 2**\n"
                            "- During **Attack Phase preparation**\n"
                            "- Costs are paid the same way as regular cards\n\n"
                            "### Strategic Significance\n"
                            "**Risk/Reward:**\n"
                            "- LB cards are powerful but require damage as payment\n"
                            "- You're trading your health (damage cards) for strong effects\n"
                            "- This creates an interesting resource trade-off\n\n"
                            "**Deck Building Decisions:**\n"
                            "- Including LB cards means accepting damage-payment costs\n"
                            "- Some strategies abuse damage to access LB power\n"
                            "- Others focus on early game, minimizing LB use\n"
                            "- 8-card flexibility allows tech slots\n\n"
                            "**Powerful Effects:**\n"
                            "- LB cards are often stronger than main deck equivalents\n"
                            "- They can be finishing tools\n"
                            "- Enable desperate comebacks from high damage\n"
                            "- Can singlehandedly change game outcomes\n\n"
                            "### Example Gameplay\n"
                            "- You have 3 cards in Damage Zone and 5 CP ready\n"
                            "- An LB card costs 5 CP and 2 Damage as its LB cost\n"
                            "- You pay 5 CP + remove 2 damage cards from your Damage Zone\n"
                            "- You now have only 1 damage card and gain the powerful LB effect\n"
                            "- This is a 2-damage investment for access to high-impact play\n\n"
                            "### Important Notes\n"
                            "- LB costs are paid from your Damage Zone only (not opponent's)\n"
                            "- You must have the required damage cards available\n"
                            "- LB cards resolve through the stack like normal cards\n"
                            '- Some abilities generate "Damage" counters that count toward LB costs\n'
                            "- The LB deck is face-down; opponents don't know what's in it until cast\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What causes a Forward to break and what happens then?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Breaking Forwards in FFTCG\n\n"
                            "Breaking is when a Forward is defeated and removed from the field.\n\n"
                            "### What Does It Mean to Break a Forward?\n"
                            "- A Forward **breaks** when it takes damage equal to or greater than its **Power value**\n"
                            "- When broken, the Forward is immediately removed from the field\n"
                            "- The broken Forward is placed in your **Break Zone**\n"
                            "- Breaking is permanent (until a card brings it back)\n\n"
                            "### How Forwards Take Damage\n"
                            "**Combat Damage:**\n"
                            "- In battle with opponent's Forwards, losing Forward takes damage\n"
                            "- The damage equals the **Power difference** (higher power minus lower power)\n"
                            "- If Forward takes damage equal to/greater than its Power, it breaks\n"
                            "- Example: Your 3 Power Forward blocks 5 Power Forward → takes 2 damage → breaks\n\n"
                            "**Non-Combat Damage:**\n"
                            "- Other abilities and effects can deal damage to Forwards\n"
                            "- Summons can target specific Forwards\n"
                            '- Card effects can deal damage to "all Forwards" or specific targets\n'
                            "- When damage >= Power, the Forward breaks\n\n"
                            "**Accumulation:**\n"
                            "- Damage carries between turns\n"
                            '- A Forward can "tank" multiple attacks as long as total damage < Power\n'
                            "- Example: A 5 Power Forward takes 2 damage one turn, 2 damage next turn → total 4 < 5 → survives\n"
                            "- One more damage (total 5) → breaks\n\n"
                            "### Damage Removal\n"
                            "**End of Turn:**\n"
                            "- During the End Phase, **all damage is removed from all Forwards**\n"
                            "- This happens automatically as part of cleanup\n"
                            '- Forwards "heal" completely each turn\n'
                            "- They start fresh the next turn\n\n"
                            "**Exception:**\n"
                            "- If a Forward breaks, it doesn't get a chance to heal\n"
                            "- Breaking removes the card immediately\n"
                            "- No End Phase healing for broken Forwards\n\n"
                            "### Break Zone\n"
                            "**Destination:**\n"
                            "- Broken Forwards go to your **Break Zone**\n"
                            '- Also called the "discard pile" in some CCGs\n'
                            "- All broken cards and discarded cards go here\n"
                            "- It's a **public zone** – both players can see what's been broken\n\n"
                            "**Zone Order:**\n"
                            "- The Break Zone is **face up** and visible to all\n"
                            "- Cards are placed in the order they break\n"
                            "- Sometimes the order matters for recursive effects\n\n"
                            "**Recovery:**\n"
                            "- Unless a card ability retrieves them, broken Forwards stay in the Break Zone\n"
                            "- Some cards can recur broken cards back to hand or field\n"
                            "- Others create triggers based on breaking\n\n"
                            "### Strategic Implications\n"
                            "**Board Control:**\n"
                            "- Breaking opponent's Forwards is primary win condition path\n"
                            "- Force trades or one-sided damage\n"
                            "- Managing your own Forward survival is defensive\n\n"
                            "**Power Calculation:**\n"
                            "- High Power Forwards are harder to break\n"
                            "- Low Power Forwards break easily but may have other value\n"
                            "- Stat bonuses make Forwards harder to break\n\n"
                            "**Durability:**\n"
                            "- Some Forwards have defensive abilities\n"
                            "- Back Attack can block incoming threats\n"
                            "- Field Abilities can protect multiple Forwards\n\n"
                            "### Important Notes\n"
                            "- Breaking a Forward is not the same as destroying it via spell effects\n"
                            "- Both result in the Forward going to the Break Zone\n"
                            '- Some triggers care whether a card "broke" vs "was destroyed"\n'
                            "- Monitoring opponent's Forward Health is crucial for accurate combat math\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "How do you cast and deploy cards in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Casting and Deploying Cards in FFTCG\n\n"
                            "Casting cards and deploying them to the field is the primary way you build your board and use effects.\n\n"
                            '### What Does "Casting" Mean?\n'
                            "- **Casting** means using a card by paying its CP cost and following its requirements\n"
                            '- Different card types are "cast" in different ways:\n'
                            "  - Summons: Cast and resolve immediately\n"
                            "  - Characters: Deploy to the field\n"
                            "  - LB cards: Cast from Damage Zone payment\n"
                            "- Casting takes a specific action or phase opportunity\n\n"
                            "### Character Deployment\n"
                            "**When You Can Deploy:**\n"
                            "- Characters can be deployed during **Main Phase 1** or **Main Phase 2**\n"
                            "- Deployment happens **while you have priority** on an **empty stack**\n"
                            "- You can deploy multiple Characters in sequence (one at a time)\n"
                            "- Once each Character is deployed, priority passes to opponent\n\n"
                            "**Cost Payment:**\n"
                            "1. Declare which Character from your hand you're deploying\n"
                            "2. Pay the required CP cost:\n"
                            "   - At least 1 CP must match the card's Element\n"
                            "   - The remaining CP can be any color\n"
                            "   - Generate CP by dulling Backups or discarding cards\n"
                            "3. The cost is locked in once declared\n\n"
                            "**Entering the Field:**\n"
                            "- The Character is placed on your field\n"
                            "- Forwards enter in **Active (vertical)** position\n"
                            "- Backups typically enter in **Dull (horizontal)** position\n"
                            "- Character is now considered deployed\n\n"
                            "### Auto-Ability Triggering\n"
                            '**"When Entering the Field" Abilities:**\n'
                            '- Many Characters have "When this card enters the field..." abilities\n'
                            "- These trigger immediately when deployed\n"
                            "- They go on the stack and resolve\n"
                            "- Opponent gets priority once this ability is on the stack\n\n"
                            "**Timing Window:**\n"
                            "- Auto-Abilities don't prevent the card from being deployed\n"
                            "- The card is on the field, then the ability triggers\n"
                            "- This is key for interactions\n\n"
                            "### Summon Casting\n"
                            "**When You Can Cast Summons:**\n"
                            "- During **Main Phase 1** or **Main Phase 2**\n"
                            "- During **Attack Phase preparation**\n"
                            "- **While you have priority** on an **empty stack**\n"
                            "- Both players can cast Summons when they have priority\n\n"
                            "**Casting Process:**\n"
                            "1. Declare you're casting a Summon from your hand\n"
                            "2. Pay the CP cost exactly\n"
                            "3. Put the Summon on the stack\n"
                            "4. Priority passes to opponent (they can respond)\n"
                            "5. When stack resolves, the Summon effect applies\n"
                            "6. Summon goes to Break Zone after effect\n\n"
                            "### Deployment vs Casting\n"
                            "**Characters Deployed:**\n"
                            "- Go directly to field (for Forwards/Backups)\n"
                            "- Become permanent field presence\n"
                            "- Enter with specific position (Active/Dull)\n"
                            "- Do NOT go on stack\n"
                            "- Can't be stopped or responded to once priority is gained\n\n"
                            "**Summons Cast:**\n"
                            "- Go on stack when cast\n"
                            "- Opponent can add responses\n"
                            "- Resolve when stack is clear\n"
                            "- Have one-time effect and go to Break Zone\n"
                            "- Can potentially be countered by stack interactions\n\n"
                            "### Special Cases\n"
                            "**Warp:**\n"
                            "- Some cards warp (remove from play instead of deploying)\n"
                            "- Denoted by special ability text\n"
                            "- These cards go Removed from Play zone instead of field\n\n"
                            "**LB Cards:**\n"
                            "- Cast from Damage Zone paymentonly\n"
                            "- Cannot be cast from hand normally\n"
                            "- Have additional cost paid with removed damage\n\n"
                            "**Back Attack:**\n"
                            '- Some cards can cast "as reaction" during Block Declaration\n'
                            "- Interrupts normal flow\n"
                            "- Follows Back Attack timing rules\n\n"
                            "### Strategic Notes\n"
                            "- Sequencing deployment is crucial\n"
                            "- Deploy high-priority cards first (those with auto-abilities)\n"
                            "- Consider opponent's possible responses\n"
                            '- Some decks use creatures with strong "enters" effects\n'
                            "- Careful CP management enables optimal deployment patterns\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Light and Dark Element restrictions?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Light and Dark Element Restrictions in FFTCG\n\n"
                            "Light and Dark Elements have unique restrictions preventing multiple cards of the same player from being on field simultaneously.\n\n"
                            "### What are Light and Dark Elements?\n"
                            "- **Light** (white crystal) and **Dark** (black crystal) are special Elements\n"
                            "- They have distinct mechanics from the 6 core Elements\n"
                            "- Light/Dark cards are often thematically opposite or extreme\n"
                            '- Some cards are both Light/Dark "multi-element"\n\n'
                            "### The Core Restriction\n"
                            "**Maximum Field Presence:**\n"
                            "- You may only have **up to 1 Light or Dark card on your field at a time**\n"
                            "- This combines both Light AND Dark into one slot\n"
                            "- You could have 1 Light + 0 Dark, or 0 Light + 1 Dark, or mix them\n"
                            "- But you cannot have 2 Light cards or 2 Dark cards simultaneously\n"
                            "- Cannot have both 1 Light AND 1 Dark at the same time\n\n"
                            "### How the Restriction Works\n"
                            "**Playing a Light/Dark Card:**\n"
                            "- You can deploy a Light or Dark card if you have none on field\n"
                            "- If you already have one, you must remove the old one before playing new one\n"
                            "- Choosing which card to keep is a decision point\n\n"
                            "**Multiple Cards Exceeding Limit:**\n"
                            "- Typically, you **cannot perform an action** that violates this rule\n"
                            "- However, if a card effect would exceed the limit, the controller must break the excess immediately\n"
                            "- You choose which Light/Dark card(s) to break\n"
                            "- This maintains field legality\n\n"
                            "**Exceeding Limit Example:**\n"
                            "- You have a Light card on field\n"
                            "- A Summon effect puts a Dark card directly onto your field (without deploying)\n"
                            "- You now have 2 Light/Dark cards (1 + 1)\n"
                            "- Immediately after, you must break one of them\n"
                            "- You choose which one to keep\n\n"
                            "### Strategic Implications\n"
                            "**Card Selection:**\n"
                            "- You must choose between competitive Light and Dark options\n"
                            "- Limited deck slots mean difficult build decisions\n"
                            "- Some decks focus on ONE Light/Dark card as finisher\n"
                            "- Others accept that Light/Dark rotation is standard\n\n"
                            "**Sacrifice/Replacement:**\n"
                            "- Playing a new Light/Dark card removes the old presence\n"
                            "- The old card breaks and goes to Break Zone\n"
                            "- Some cards trigger when they break\n"
                            "- This creates interesting sacrifice-based strategies\n\n"
                            "**Synergies and Builds:**\n"
                            "- Light decks leverage powerful Light cards as engines\n"
                            "- Dark decks similarly but with evil or negative themes\n"
                            "- Multi-Element decks (Light/Dark mixed) play around the restriction\n"
                            "- Some cards explicitly care about Light/Dark (bonuses, tutors)\n\n"
                            "### Why This Restriction Exists\n"
                            "**Game Balance:**\n"
                            "- Light and Dark cards are typically overpowered\n"
                            "- The restriction prevents flooding the board with these powerful cards\n"
                            "- Creates interesting deck-building tension\n"
                            "- Defines the identity of Light/Dark strategies\n\n"
                            "**Thematic Flavoring:**\n"
                            '- Reinforces the "ultimate power" nature of Light/Dark\n'
                            "- A player can ally with ONE extreme force, not both\n"
                            "- Prevents dilacking thematic coherence\n\n"
                            "### Important Notes\n"
                            "- The restriction applies to **controlled** Light/Dark cards\n"
                            "- Control transfer may trigger the restriction on opponent\n"
                            "- Generic Light/Dark cards follow the same rules\n"
                            '- Cards that are both Light AND Dark still count as "1" card\n'
                            "- Multi-Element Light/Dark cards activate bonuses for both Elements\n"
                            "- Some card effects specifically override this to create special interactions\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What happens when you run out of cards in your main deck?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Running Out of Cards in Your Main Deck\n\n"
                            'Deck depletion is one of the loss conditions in FFTCG, creating a secondary win path through "milling."\n\n'
                            "### What Happens When Deck Runs Out?\n"
                            "- Your main deck becomes depleted when you have no cards left to draw\n"
                            "- This triggers specific loss conditions\n"
                            "- Common in mill-focused strategies\n"
                            "- Rare in standard play but creates interesting strategies\n\n"
                            "### Loss Conditions Related to Deck Depletion\n"
                            "**Condition 1: Draw from Empty Deck**\n"
                            "- If a card effect would make you draw, but your deck is empty...\n"
                            "- You **lose the game immediately**\n"
                            "- This includes Draw Phase mandatory draws\n"
                            "- Example: You're in Draw Phase, deck empty → can't draw → lose\n\n"
                            "**Condition 2: Take Damage with Empty Deck**\n"
                            "- If you take damage while your main deck is empty...\n"
                            "- You **lose the game immediately**\n"
                            "- You cannot place damage cards in Damage Zone\n"
                            "- This is considered a loss before any damage values are checked\n\n"
                            "**Condition 3: Cannot Draw for Damage**\n"
                            "- Related to Condition 1 but specific to damage resolution\n"
                            "- When you take damage and must flip cards to Damage Zone\n"
                            "- If you run out of deck cards during this flipping...\n"
                            "- You lose immediately (cannot complete damage resolution)\n\n"
                            "### How Deck Depletion Occurs\n"
                            "**Normal Draws:**\n"
                            "- Draw Phase draws deplete your deck each turn\n"
                            "- Active player draws 2 cards (or 1 on first turn)\n"
                            "- Over 30+ turns, deck depletes naturally\n\n"
                            "**Damage Resolution:**\n"
                            "- Taking damage flips cards from deck to Damage Zone\n"
                            "- Heavy damage rapidly depletes your deck\n"
                            "- 7+ damage in one turn can flip 7 cards\n\n"
                            "**Card Effects:**\n"
                            "- Some Summons or abilities force you to draw\n"
                            "- Searching effects pull from deck\n"
                            "- Mill strategies specifically target deck depletion\n\n"
                            "**Opponent Mill Effects:**\n"
                            "- Some cards force opponent to discard or mill\n"
                            "- Mill Summons target opponent's deck directly\n"
                            "- This is the primary way decks are depleted competitively\n\n"
                            "### Mill-Focused Strategies\n"
                            "**Mill Decks:**\n"
                            "- Focus on forcing opponent to draw/discard\n"
                            "- Use Summons that mill multiple cards\n"
                            "- Aim for deck depletion as alternate win condition\n"
                            "- Combine with damage to accelerate depletion\n\n"
                            "**Card Effects:**\n"
                            '- "Your opponent discards X cards from their deck"\n'
                            '- "Your opponent draws X cards" (forces deck depletion)\n'
                            '- "Search opponent\'s deck for..." (removes from deck)\n'
                            "- Effects stack to deplete 5+ cards per turn\n\n"
                            "**Deck Building for Mill:**\n"
                            "- Include cards with depletion effects\n"
                            "- Stack multiple mill sources for consistency\n"
                            "- Often combined with stall tactics\n"
                            "- May include ways to protect own deck\n\n"
                            "### Defensive Strategies\n"
                            "**Preventing Depletion:**\n"
                            "- Some cards prevent drawing (strange but possible)\n"
                            "- Others limit deck searches\n"
                            "- Shortening games prevents long attrition\n"
                            "- Aggressive decks race before mill becomes relevant\n\n"
                            "**Managing Your Own Deck:**\n"
                            "- Some cards put cards FROM Break Zone back into deck\n"
                            "- Recursion engines can replenish deck\n"
                            "- Shuffling effects may refresh depleted resources\n"
                            "- Cards that reduce hand discarding preserve deck cards\n\n"
                            "### Strategic Considerations\n"
                            "**Primary Win Condition:**\n"
                            "- Deal 7 damage is the primary win\n"
                            "- Most games are won through damage\n"
                            "- Deck depletion creates interesting alternatives\n\n"
                            "**Sideboards and Tuning:**\n"
                            "- Mill is meta-dependent\n"
                            "- Decks aren't built to counter mill unless it's prevalent\n"
                            "- When mill decks emerge, meta shifts to include answers\n\n"
                            "**Timing in Game:**\n"
                            "- Mill becomes relevant in long games\n"
                            "- Works best in stall/control matchups\n"
                            "- Aggro and tempo decks race faster than mill depletes\n\n"
                            "### Important Notes\n"
                            "- Depletion is a legitimate win condition\n"
                            "- Some competitive decks tech mill strategies\n"
                            "- The threat of mill can affect play patterns\n"
                            "- Both damage and depletion should be tracked throughout the game\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are categories and jobs in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Categories and Jobs in FFTCG\n\n"
                            "Categories and Jobs are classification systems that determine card interactions, synergies, and deck building strategies.\n\n"
                            "### What are Categories?\n"
                            "- **Categories** are broad classifications that cards can belong to\n"
                            "- A card can belong to **multiple categories** simultaneously\n"
                            "- If a card has multiple categories, it **belongs to all of them**\n"
                            "- Categories include: Character, Summon, and potentially others\n"
                            "- Effects and abilities can target specific categories\n\n"
                            "### Common Categories\n"
                            "- **Character:** Forwards, Backups, and Monsters (cards you deploy)\n"
                            "- **Summon:** One-time effect cards\n"
                            "- **Action:** Cards with action abilities\n"
                            "- Many others depending on card text\n"
                            "- Cards printed within themed sets often share categories\n\n"
                            "### What are Jobs?\n"
                            "- **Jobs** are card types that define character archetypes and roles\n"
                            "- Only **Character cards** have jobs (Forwards, Backups, Monsters)\n"
                            "- A Character card **always has at least one job**\n"
                            "- Some Characters have **multiple jobs** (dual-classed)\n"
                            "- Jobs are printed prominently on the card\n\n"
                            "### Common Jobs in FFTCG\n"
                            "**Warrior/Fighter:**\n"
                            "- Physical attackers with high Power\n"
                            "- Focus on combat and direct damage\n"
                            "- Often support aggressive strategies\n\n"
                            "**Wizard/Black Mage:**\n"
                            "- Magic users with damage effects\n"
                            "- May provide utility and board control\n"
                            "- Often have CP generation\n\n"
                            "**Monk/Dragoon:**\n"
                            "- Specialized combat roles\n"
                            "- May have unique keywords or synergies\n"
                            "- Vary by set and design\n\n"
                            "**Ranger/Archer:**\n"
                            "- Ranged attackers\n"
                            "- Often have specific targeting abilities\n"
                            "- Support ranged/control strategies\n\n"
                            "**Paladin/Knight:**\n"
                            "- Defensive characters\n"
                            "- Provide protection and blocking\n"
                            "- Enable defensive strategies\n\n"
                            "**Summoner/Scholar:**\n"
                            "- Support and utility roles\n"
                            "- Often generate resources\n"
                            "- Enable various strategies\n\n"
                            "**Thief/Rogue:**\n"
                            "- Evasion and sneaky abilities\n"
                            "- Often generate advantages\n"
                            "- Create unexpected interactions\n\n"
                            "### How Category/Job Mechanics Work\n"
                            "**Card Effects:**\n"
                            '- Effects can target cards by category: "Destroy all Summons"\n'
                            '- Effects can target by job: "All Warriors gain +1 Power"\n'
                            "- Some effects require matching both conditions\n"
                            "- Read card text carefully for targeting criteria\n\n"
                            "**Synergy and Tribes:**\n"
                            "- Decks often focus on specific jobs\n"
                            "- Job synergies provide bonuses and interactions\n"
                            '- Example: "Wizard deck" with multiple Wizard synergies\n'
                            "- Multi-job cards enable flexible deckbuilding\n\n"
                            "**Field Abilities:**\n"
                            '- Common as Field Ability: "All Warriors gain +1 Power"\n'
                            "- Some cards buff entire jobs\n"
                            "- Others restrict by job type\n"
                            "- Create incentive for focused strategies\n\n"
                            "### Tribal/Job-Focused Strategies\n"
                            "**Monocolor Tribes:**\n"
                            "- Build entire deck around one job\n"
                            "- Leverage shared synergies\n"
                            "- Enable recursive strategies\n"
                            "- Example: All Warrior cards synergize together\n\n"
                            "**Multi-Job Synergies:**\n"
                            "- Some cards grant benefits to multiple jobs\n"
                            "- Dual-job cards enable hybrid builds\n"
                            "- Create interesting deck-building puzzles\n\n"
                            "**Job Counters:**\n"
                            "- Some effects specifically counter certain jobs\n"
                            '- "Destroy all Summons" counters Summoner decks\n'
                            "- Diversity creates meta balance\n\n"
                            "### Strategic Deck Building with Jobs\n"
                            "**Depth vs Breadth:**\n"
                            "- Focused job decks use maximum synergy\n"
                            "- Diverse decks sacrifice some synergies for flexibility\n"
                            "- Meta dictates which approach is optimal\n\n"
                            "**Tech Slots:**\n"
                            "- Even focused decks include off-tribe cards\n"
                            "- These provide answers to specific threats\n"
                            "- Choose off-tribe cards that enable synergy if possible\n\n"
                            "**Evolution and Rotation:**\n"
                            "- New sets introduce new jobs and build archetypes\n"
                            "- Job strategies evolve as sets release\n"
                            "- Established jobs remain competitive over time\n\n"
                            "### Important Notes\n"
                            "- Categories and Jobs are printed on cards\n"
                            "- Always check card text for category/job dependencies\n"
                            "- Multi-job cards count as multiple jobs for synergy\n"
                            "- Some effects care about job count or combinations\n"
                            "- Job-focused strategies are viable and common\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Multi-Element cards in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Multi-Element Cards in FFTCG\n\n"
                            "Multi-Element cards have multiple Elements, providing flexibility in deck building and cost payment.\n\n"
                            "### What is a Multi-Element Card?\n"
                            "- A card with **multiple Element symbols** instead of just one\n"
                            "- Displayed in the upper left corner (where the crystal normally is)\n"
                            "- Shows 2 or more Element colors combined\n"
                            "- Can count toward synergies for any of its Elements\n"
                            "- Enables cross-Element deck strategies\n\n"
                            "### Multi-Element Cost Payment\n"
                            "**Element Requirement:**\n"
                            "- To cast a Multi-Element card, you need to pay its CP cost\n"
                            "- **At least ONE CP must match ONE of the card's Elements**\n"
                            "- You choose which Element you want to satisfy the requirement\n"
                            "- The remaining CP can be any color\n\n"
                            "**Example:**\n"
                            "- Card costs 5 CP and is both Fire and Ice\n"
                            "- You can pay: 1 Fire + 4 any color, OR 1 Ice + 4 any color\n"
                            "- Generates flexibility in resource management\n"
                            "- Easier to cast than single-Element cards in some situations\n\n"
                            "### Generating CP with Multi-Element Cards\n"
                            "**Backup Generation:**\n"
                            "- A Multi-Element Backup generates 1 CP when dulled\n"
                            "- You **choose which Element** the CP is when dulled\n"
                            "- Enables flexible CP generation\n"
                            "- Allows satisfying Element requirements more easily\n\n"
                            "**Discard for CP:**\n"
                            "- Discarding a Multi-Element card generates 2 CP\n"
                            "- You **choose which Element** to declare\n"
                            "- Allows targeted resource generation\n"
                            "- Supports playing cards of any Element they're used for\n\n"
                            "### Strategic Importance\n"
                            "**Deck Building Advantage:**\n"
                            "- Multi-Element cards enable color flexibility\n"
                            "- Reduce strict color requirements\n"
                            '- Enable "stretch" decks with diverse Elements\n\n'
                            "**Mana Fixing:**\n"
                            "- Acts like mana fix in other card games\n"
                            "- Missing Element colors can be satisfied by multi-element cards\n"
                            "- Improve deck consistency\n"
                            "- Enable unconventional color combinations\n\n"
                            "**Synergy:**\n"
                            "- Count toward both Element synergies they have\n"
                            "- Enable dual-color strategies\n"
                            "- Boost overall consistency of themed decks\n\n"
                            "### Examples of Multi-Element Synergies\n"
                            "- A Fire/Ice Multi-Element card counts toward both Fire synergies AND Ice synergies\n"
                            '- Field Abilities like "All Fire cards gain +1 Power" apply to it\n'
                            "- Cards that search for Fire cards can find it\n"
                            "- Enables mixed-color strategies\n\n"
                            "### Important Notes\n"
                            "- Multi-Element cards are printed with all their Element symbols visible\n"
                            "- You choose the Element when generating CP (for Backups or discard)\n"
                            "- You choose the Element to satisfy cost requirements\n"
                            "- They count as both Elements for ALL purposes\n"
                            "- Multi-Element cards are valuable in flexible deck strategies\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Parties in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Parties in FFTCG\n\n"
                            "Parties allow multiple Forwards to attack together as a coordinated group for powerful combined effects.\n\n"
                            "### What is a Party?\n"
                            "- A **group of multiple Forwards attacking together** in a single attack\n"
                            "- All Forwards in a Party must be the **same Element**\n"
                            "- Can consist of 2 or more Forwards\n"
                            "- Declared as a single attack unit during Attack Declaration\n"
                            "- Powerful mechanic for board presence strategies\n\n"
                            "### Party Requirements\n"
                            "**Element Restriction:**\n"
                            "- All Forwards in the party must share the same Element\n"
                            "- Fire Forwards can party with other Fire Forwards\n"
                            "- Cannot mix Fire and Ice Forwards in one Party\n"
                            "- Cannot form a party with different Elements even if otherwise eligible\n\n"
                            "**Validity Conditions:**\n"
                            "- Each Forward in the party must be a **valid attacker**:\n"
                            "  - Active (not Dull)\n"
                            "  - Either under your control since turn start, OR has Haste\n"
                            "- Multiple Forwards meeting these conditions can form a Party\n"
                            "- All Forwards must be under your control\n\n"
                            "### Party Attack Declaration\n"
                            "**Declaring a Party:**\n"
                            "1. During Attack Declaration Step, instead of declaring single Forward attacks\n"
                            "2. Select 2+ Forwards of the same Element from your field\n"
                            "3. Declare them as a single Party attack\n"
                            "4. All become Dull (unless they have Brave)\n"
                            "5. The Party becomes a single attacking unit\n\n"
                            "**Targeting:**\n"
                            "- The Party attacks as one unit\n"
                            "- Your opponent selects one of their Forwards to block\n"
                            "- The Party vs. Blocker battle is resolved as a group\n\n"
                            "### Party Battle Resolution\n"
                            "**Power Calculation:**\n"
                            "- The Party's total Power is the **sum of all Forwards' Power values**\n"
                            "- Example: 3 Power + 4 Power + 2 Power = 9 Power Party\n"
                            "- Compare the Party's total Power against blocker's Power\n"
                            "- Deal damage equal to the difference\n\n"
                            "**Damage Distribution:**\n"
                            "- The blocker is defeated if it takes damage >= its Power\n"
                            "- The Party's damage dealt can be distributed among opponent's Forwards\n"
                            "- **Blocker distributes damage in multiples of 1000**\n"
                            "- Example: Party deals 6 damage, blocker might take 3 and distribute 3 elsewhere\n\n"
                            "**Unblocked Parties:**\n"
                            "- If not blocked, the Party deals 1 damage to opponent (like normal attack)\n"
                            "- Does NOT deal multiple damage even with multiple Forwards\n"
                            "- If opponent doesn't block, you get 1 damage regardless of Party size\n\n"
                            "### Strategic Uses\n"
                            "**Efficient Attacks:**\n"
                            "- Combine multiple medium Forwards into one massive threat\n"
                            "- Harder to block with single Forward\n"
                            "- Enables damage distribution strategies\n\n"
                            "**Evasion:**\n"
                            "- No opponent can block multiple Parties at once\n"
                            "- One blocker stops one Party\n"
                            "- Multiple Parties force multiple blocks\n\n"
                            "**Element Synergy:**\n"
                            "- Encourages mono-Element decks\n"
                            "- Rewards focused color strategies\n"
                            "- Creates powerful endgame scenarios\n\n"
                            "**Damage Accumulation:**\n"
                            "- Can breach through multiple opponent Forwards\n"
                            "- Blocker distributes damage to damage multiple cards\n"
                            "- Creates cascading breaks\n\n"
                            "### Example Party Scenario\n"
                            "1. You have three Fire Forwards: 3 Power, 4 Power, 2 Power\n"
                            "2. During Attack Declaration, form a Party: 9 Power total\n"
                            "3. Opponent blocks with 5 Power Forward\n"
                            "4. Party's 9 Power > Blocker's 5 Power → deals 4 damage\n"
                            "5. Blocker distributed 4 damage (could be 4 to itself breaking, or split)\n"
                            "6. You attack with maximum efficiency using three Forwards\n\n"
                            "### Important Notes\n"
                            "- Parties must be same Element only\n"
                            "- Unblocked Parties still deal only 1 damage (not multiple)\n"
                            "- Parties can be massive board-clearing tools\n"
                            "- Blocker chooses damage distribution (player-controlled)\n"
                            "- Mono-Element decks leverage Parties heavily\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What does Active vs Dull mean?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Active vs Dull Card States in FFTCG\n\n"
                            "Active and Dull are the two physical orientations of deployed cards, representing readiness and exhaustion.\n\n"
                            "### What is Active?\n"
                            "- **Active** cards are oriented **vertically** (standing up)\n"
                            "- Represents a card that is **ready to act** or **not exhausted**\n"
                            "- Active cards can be used for their abilities\n"
                            "- Active Forwards can attack\n"
                            "- Active Backups can be dulled for CP generation\n"
                            '- Putting a card in Active state is called **"activating"** the card\n\n'
                            "### What is Dull?\n"
                            "- **Dull** cards are oriented **horizontally** (turned sideways)\n"
                            "- Represents a card that is **exhausted** or **has acted**\n"
                            "- Dull cards are treated as if they don't exist until activated\n"
                            "- Dull Forwards cannot attack or block\n"
                            "- Dull Backups cannot generate CP (must be active first)\n"
                            '- Putting a card in Dull state is called **"dulling"** the card\n\n'
                            "### How Cards Become Dull\n"
                            "**Attack Declaration:**\n"
                            "- When a Forward is declared as an attacker, it **becomes Dull**\n"
                            "- This happens during Attack Declaration Step\n"
                            "- Forward remains Dull for the rest of the turn (unless activated)\n"
                            "- Exception: Forwards with **Brave** do not become Dull\n\n"
                            "**Block Declaration:**\n"
                            "- When a Forward is selected to block, it **becomes Dull**\n"
                            "- Block step happens during opponent's Attack Phase\n"
                            "- Remains Dull unless later activated\n"
                            "- Exception: Forwards with **Brave** do not become Dull\n\n"
                            "**Backup CP Generation:**\n"
                            "- Dulling a Backup to generate CP is a cost\n"
                            "- You choose when to dull Backups for resources\n"
                            "- Backup becomes Dull, remains that way until activated\n\n"
                            "**Frozen Status:**\n"
                            "- A Frozen card cannot be activated (stays Dull)\n"
                            "- Persists until End Phase cleanup\n"
                            "- Frozen is a temporary override of active state\n\n"
                            "**Default Entry:**\n"
                            "- Backups typically **enter in Dull state** (sideways)\n"
                            "- Forwards typically **enter in Active state** (vertical)\n"
                            "- Card text may override these defaults\n"
                            "- Some abilities can make cards enter in unusual states\n\n"
                            "### How Cards Become Active\n"
                            "**Active Phase Activation:**\n"
                            "- During your Active Phase, all Dull Cards under your control are **automatically activated**\n"
                            "- This action does not use the stack\n"
                            "- Exception: Frozen cards do NOT activate during Active Phase\n"
                            "- After auto-activation, Frozen status is removed\n\n"
                            "**Manual Activation:**\n"
                            "- Some card abilities let you manually activate Dull cards\n"
                            '- "Activate all Forwards you control"\n'
                            "- These abilities don't use the stack\n"
                            "- Can be used outside Active Phase if ability allows\n\n"
                            "### Active/Dull Impacts on Gameplay\n"
                            "**Forwards:**\n"
                            "- Active Forwards can attack\n"
                            "- Dull Forwards cannot attack or block\n"
                            '- "Untapped" Forwards are Active and available\n'
                            "- Board state is determined by active/dull position\n\n"
                            "**Backups:**\n"
                            "- Active Backups can be dulled for CP\n"
                            "- Dull Backups cannot generate CP immediately\n"
                            "- Must wait for Active Phase to activate\n"
                            "- Resource generation depends on active status\n\n"
                            "**Resource Management:**\n"
                            '- Dull status "costs" an action (attack, CP generation)\n'
                            "- You decide when to dull Backups for CP\n"
                            "- Forcing excessive dulling creates resource scarcity\n\n"
                            "### Strategic Implications\n"
                            "**Tempo:**\n"
                            "- Attacking dulls Forwards, reducing next turn options\n"
                            "- Cards with Brave maintain tempo by staying active\n"
                            "- Frozen effects disrupt opponent's activation\n\n"
                            "**Creature Count:**\n"
                            "- Active Forwards represent real threats\n"
                            "- Dull Forwards are tempo-less after attacking\n"
                            "- Multiple active Forwards indicate stronger board\n\n"
                            "**Mana Production:**\n"
                            "- Dull Backups cost tempo to activate\n"
                            "- Early dulling for CP reduces next turn's resources\n"
                            "- Backup count vs. CP requirements determines feasibility\n\n"
                            "### Important Notes\n"
                            "- Active = vertical, ready to act\n"
                            "- Dull = horizontal, exhausted\n"
                            "- Active Phase automatically activates all Dull cards\n"
                            "- Frozen cards cannot activate (override)\n"
                            "- Brave prevents dulling when attacking/blocking\n"
                            "- Card state is central to FFTCG mechanics\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are Generic cards in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Generic Cards in FFTCG\n\n"
                            "Generic cards are special cards marked with a unique icon that allows multiple copies on the field simultaneously.\n\n"
                            "### What is a Generic Card?\n"
                            "- **Generic cards** are indicated by the **generic card icon** (three overlaying cards)\n"
                            "- Appears in the top-right corner of the card\n"
                            '- Signals an exception to the normal "one per field" rule\n'
                            "- Allows you to have **unlimited copies** of the same-name card on your field\n"
                            "- Provides unique deck-building flexibility\n\n"
                            "### Normal Same-Name Restriction\n"
                            "**Standard Rule:**\n"
                            "- You may deploy **only ONE copy** of a same-name Character to your field\n"
                            '- Example: Only 1 "Cloud" can be deployed at a time\n'
                            '- If you want to play another "Cloud", you must remove the old one first\n'
                            "- Applies to non-generic Forwards and Backups\n"
                            "- Prevents flooding board with duplicates\n\n"
                            "**Deck Construction:**\n"
                            "- You can still own **up to 3 copies** in your deck (normal limit)\n"
                            "- Only 1 can be deployed at a time (unless generic)\n"
                            "- The restriction is field-specific, not deck-specific\n\n"
                            "### Generic Card Exception\n"
                            "**Generic Icon Exception:**\n"
                            "- Cards with the generic icon **break the same-name rule**\n"
                            "- You can deploy **any number of same-name generic cards**\n"
                            '- Example: Deploy "Soldier" (generic) 10 times if you own them\n'
                            "- Only Generics can exceed the same-name card limit\n\n"
                            "**Mixed Scenarios:**\n"
                            "- If a generic and non-generic version exist:\n"
                            '- You can deploy 1 non-generic "Cloud" + any number of generic "Cloud"\n'
                            "- Non-generic and generic versions count separately\n"
                            "- Enables flexible board building\n\n"
                            "### Examples of Generic Cards\n"
                            "- **Soldier** (generic) - basic unit, can deploy many\n"
                            "- **Officer** (generic) - support unit, can deploy many\n"
                            "- **Grunt** (generic) - enemytype, can deploy many\n"
                            "- Named Forwards typically are NOT generic\n"
                            "- Named Characters are usually limited to 1 per field\n\n"
                            "### Strategic Uses\n"
                            "**Token/Grunt Strategies:**\n"
                            "- Generic cards enable token/grunt strategies\n"
                            "- Generate board presence quickly\n"
                            "- Lower power individually but additive together\n"
                            "- Create synergies through quantity\n\n"
                            "**Field Flooding:**\n"
                            "- Deploy multiple generics for overwhelming board\n"
                            "- Exceed opponent's removal capacity\n"
                            "- Enable Party attacks with many same-Element cards\n"
                            '- Create "go wide" strategies\n\n'
                            "**Passive Synergies:**\n"
                            "- Multiple generics enable cascading synergies\n"
                            "- Field Abilities affecting card type trigger multiple times\n"
                            '- "All Characters gain +1 Power" multiplies across generics\n'
                            "- Generate exponential value\n\n"
                            "**Budget Strategies:**\n"
                            "- Generics are often cheaper cards\n"
                            "- Enable affordable decks\n"
                            "- Don't require specific named cards\n"
                            "- Allow flexibility in deck construction\n\n"
                            "### Generic vs Non-Generic Deck Building\n"
                            "**Generic-Heavy Decks:**\n"
                            "- Focus on multiple generics for board presence\n"
                            "- Cheaper to build\n"
                            "- Require fewer named powerhouses\n"
                            '- Enable "go wide" strategies\n\n'
                            "**Named-Heavy Decks:**\n"
                            "- Focus on powerful named characters\n"
                            "- Careful selection of unique effects\n"
                            "- Often higher power/cost ratio\n"
                            "- Enable specific synergies\n\n"
                            "**Hybrid Approach:**\n"
                            "- Combine named and generic synergies\n"
                            "- Use generics as filler and support\n"
                            "- Use named cards as engines and finishers\n"
                            "- Optimize both quantity and quality\n\n"
                            "### Important Notes\n"
                            "- Generic icon is visible in top-right corner\n"
                            "- Only cards with the icon allow multiples\n"
                            "- Normal named characters max out at 1 per field\n"
                            "- Generic and non-generic versions are treated separately\n"
                            "- Generic cards enable token and go-wide strategies\n"
                            "- Generics are often less individually powerful but stack well\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is hand size and when do you have to discard?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Hand Size and Discarding in FFTCG\n\n"
                            "Hand size is limited by rules, and you must discard excess cards at the end of your turn.\n\n"
                            "### What is Maximum Hand Size?\n"
                            "- The **maximum hand size is 5 cards** (default rule)\n"
                            "- You can hold up to 5 cards in your hand\n"
                            "- Some abilities may modify this limit\n"
                            "- Field Abilities can change maximum hand size\n"
                            "- Card text always takes precedence over default rules\n\n"
                            "### Exceeding Hand Size\n"
                            "**During Gameplay:**\n"
                            "- You can **exceed hand size during a turn** while actively playing\n"
                            "- Drawing more than 5 cards is allowed temporarily\n"
                            "- You can hold excess cards while casting and using abilities\n"
                            "- No penalty for momentarily exceeding the limit\n\n"
                            "**End Phase Discarding:**\n"
                            "- During the **End Phase (Step 2)**, you must discard down to hand size\n"
                            "- This happens automatically (not a card effect)\n"
                            "- **You choose** which cards to discard\n"
                            "- Excess cards are put into Break Zone\n"
                            "- This is mandatory (not optional)\n\n"
                            "### When Do You Discard?\n"
                            "**End Phase Timing:**\n"
                            "- Occurs during the **End Phase**, after end-of-turn auto-abilities\n"
                            "- Happens **before final damage cleanup**\n"
                            "- You must discard if over the maximum\n"
                            "- You choose which copies to discard\n\n"
                            "**Trigger Condition:**\n"
                            "- Only triggers if you have more cards than maximum hand size\n"
                            "- If you have 5 or fewer, no discarding needed\n"
                            "- If you have 6+, discard down to 5\n"
                            "- Repeat until at or below maximum\n\n"
                            "**Example Scenarios:**\n"
                            "- Turn ends with 7 cards → must discard 2 cards\n"
                            "- Turn ends with 5 cards → no discard needed\n"
                            "- Turn ends with 4 cards → no discard needed\n"
                            "- Turn ends with 15 cards → must discard 10 cards\n\n"
                            "### Strategic Hand Management\n"
                            "**Discarding Choices:**\n"
                            "- You choose which cards go to Break Zone\n"
                            "- Choose wisely based on field state and next turn\n"
                            "- Some discards may trigger abilities\n"
                            "- Some cards want to be in Break Zone\n\n"
                            "**Planning Ahead:**\n"
                            "- Anticipate end-of-turn hand size\n"
                            "- Discard less critical cards\n"
                            "- Keep synergy engines alive\n"
                            "- Consider recursion opportunities\n\n"
                            "**Forced Draws:**\n"
                            "- Avoid drawing if you'll need to discard\n"
                            "- Limit card draw in late turns\n"
                            "- Balance drawing with discarding\n"
                            "- Some decks intentionally discard for value\n\n"
                            "### Using Discard Strategically\n"
                            "**Self-Discard Synergies:**\n"
                            "- Some cards benefit from being discarded\n"
                            '- Abilities that trigger "when discarded"\n'
                            "- Intentional mill strategies\n"
                            "- Graveyard synergies\n\n"
                            "**Card Advantage Trade-offs:**\n"
                            "- Drawing cards provides options\n"
                            "- But forces eventual discard\n"
                            "- Balance hand advantage with card loss\n"
                            "- Plan discard outcomes\n\n"
                            "**Deck Thinning:**\n"
                            "- Intentional discard removes cards from circulation\n"
                            "- Can thin unwanted cards\n"
                            "- Reduces deck size for future draws\n"
                            "- Enable focused tutoring later\n\n"
                            "### Modified Hand Sizes\n"
                            "**Field Ability Modifications:**\n"
                            "- Some Field Abilities increase/decrease hand size limit\n"
                            '- "Your hand size is 7 instead of 5"\n'
                            '- "Cards in hand cost 1 CP less to cast"\n'
                            "- Changes the dynamic of hand management\n\n"
                            "**Effect-Based Changes:**\n"
                            "- Specific card effects can modify hand size\n"
                            "- Usually grants increased limits\n"
                            "- Temporary or permanent depending on effect\n"
                            "- Creates interesting deck-building considerations\n\n"
                            "### Important Notes\n"
                            "- Maximum hand size is 5 cards (default)\n"
                            "- You discard excess cards during End Phase\n"
                            "- You choose which cards to discard\n"
                            "- Exceeding hand size during turn is allowed\n"
                            "- Only End Phase enforces the limit\n"
                            "- Discarding is mandatory if over limit\n"
                            "- Some decks leverage discard for value\n"
                        ),
                    }
                ],
            },
        ]
    },
    {
        "messages": [
            GENERIC_SYSTEM_PROMPT,
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are the different Zones in FFTCG?",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "## Zones in FFTCG\n\n"
                            "Zones are specific game areas where cards are placed during play. Understanding zones is crucial for game mechanics.\n\n"
                            "### What is a Zone?\n"
                            "- A **Zone** is a designated area where cards are placed\n"
                            "- Each player owns their own version of most zones\n"
                            "- Field and Stack are exceptions (shared)\n"
                            "- Cards moving between zones have specific rules\n"
                            "- Eight main zones exist in FFTCG\n\n"
                            "### The Eight Zones\n\n"
                            "## 1. The Field\n"
                            "**Purpose:** Where deployed Character cards exist\n\n"
                            "- **Public Zone:** Both players see all cards\n"
                            "- Forwards, Backups, and Monsters are deployed here\n"
                            "- Subject to Field Ability effects\n"
                            "- Limited to 5 Backups maximum\n"
                            "- Limited to 1 Light/Dark card maximum\n"
                            "- Non-generic cards limited to 1 same-name\n"
                            "- Generic cards unlimited same-name copies\n\n"
                            "## 2. The Main Deck\n"
                            "**Purpose:** Your primary draw pile\n\n"
                            "- **Hidden Zone:** Neither player sees the contents\n"
                            "- 50 cards required in Constructed format\n"
                            "- 40+ cards required in Limited format\n"
                            "- Face down at all times\n"
                            "- Cards drawn from top\n"
                            "- Shuffled at game start\n"
                            "- Deck depletion is a losing condition\n"
                            "- Cannot change card order\n\n"
                            "## 3. The Damage Zone\n"
                            "**Purpose:** Track damage taken\n\n"
                            "- **Public Zone:** Both players see all cards\n"
                            "- Cards placed when you take damage\n"
                            "- One card per point of damage\n"
                            "- 7+ cards in Constructed = immediate loss\n"
                            "- 6+ cards in Limited = immediate loss\n"
                            "- Cards cannot be reordered\n"
                            "- EX Burst cards trigger here\n"
                            "- Cards removed via abilities or LB costs\n\n"
                            "## 4. The Break Zone\n"
                            "**Purpose:** Discard pile for broken cards\n\n"
                            "- **Public Zone:** Both players see all cards\n"
                            "- Broken Forwards go here\n"
                            "- Discarded cards go here\n"
                            "- Resolved Summons go here\n"
                            "- Cards go face up\n"
                            "- Order matters for recursive effects\n"
                            "- Some abilities recurse from here\n"
                            "- Cards can be viewed to confirm game state\n\n"
                            "## 5. Player Hand\n"
                            "**Purpose:** Cards you can cast\n\n"
                            "- **Hidden Zone:** Your hand is private (to you)\n"
                            "- Cards you've drawn but not played\n"
                            "- Maximum 5 cards (can exceed temporarily during turn)\n"
                            "- You order cards freely\n"
                            "- Must discard excess in End Phase\n"
                            "- Both players know hand size but not contents\n"
                            "- Strategic hand management crucial\n\n"
                            "## 6. The Stack\n"
                            "**Purpose:** Temporary zone for abilities being cast\n\n"
                            "- **Public Zone:** Both players see all items\n"
                            "- Summons go here when cast\n"
                            "- Abilities are placed here when triggered\n"
                            "- Last In, First Out (LIFO) resolution\n"
                            "- Players gain priority to add items\n"
                            "- Items resolve from top down\n"
                            "- Empty stack allows new items or phase advancement\n\n"
                            "## 7. LB Deck\n"
                            "**Purpose:** Special deck of powerful cards\n\n"
                            "- **Hybrid Zone:** Face down but owner can see\n"
                            "- Up to 8 cards\n"
                            "- Only cards with Limit Break can be in Constructed\n"
                            "- Any cards allowed in Limited\n"
                            "- No shuffling required\n"
                            "- Cards revealed when cast\n"
                            "- Small deck size for specific strategies\n\n"
                            "## 8. Removed from Play Zone\n"
                            "**Purpose:** Cards removed from game temporarily or permanently\n\n"
                            "- **Public Zone:** Both players see cards\n"
                            "- Cards go here via Warp or specific effects\n"
                            "- Removed from play is NOT the same as Broken\n"
                            "- Some cards return from here\n"
                            "- Player can reorder cards in this zone\n"
                            "- Face down cards lose game information\n"
                            "- Cards here don't interact with field\n\n"
                            "### Owned vs Shared Zones\n"
                            "**Each Player Owns:**\n"
                            "- Main Deck\n"
                            "- Damage Zone\n"
                            "- Break Zone\n"
                            "- Hand\n"
                            "- LB Deck\n"
                            "- Removed from Play Zone\n\n"
                            "**Shared Zones:**\n"
                            "- Field (both players deploy here, but control separately)\n"
                            "- Stack (shared but LIFO order matters)\n\n"
                            "### Public vs Hidden Zones\n"
                            "**Public Zones (visible):**\n"
                            "- Field, Damage Zone, Break Zone, Stack, Removed from Play\n"
                            "- All cards face up and visible\n\n"
                            "**Hidden Zones (private):**\n"
                            "- Main Deck (face down, unseen)\n"
                            "- Player Hand (contents unknown to opponent)\n"
                            "- Hand size is public but contents are hidden\n\n"
                            "### Moving Between Zones\n"
                            "**Zone Transition Rule:**\n"
                            "- When a card moves to a different Zone, it's treated as a **new card**\n"
                            '- "Enters the field" abilities don\'t trigger on zone transitions\n'
                            "- Only the initial entry to field triggers enter effects\n"
                            "- Returning from Break Zone doesn't trigger enter effects\n\n"
                            "**Ownership Rule:**\n"
                            "- If a card would go to opponent's zone, put it in your version instead\n"
                            "- Example: You destroy opponent's Forward → goes to YOUR Break Zone\n"
                            "- Maintains ownership transparency\n\n"
                            "### Strategic Zone Knowledge\n"
                            "- Track what's in Break Zone for recursion potential\n"
                            "- Know opponent's hand size (even if not contents)\n"
                            "- Estimate remaining deck cards\n"
                            "- Monitor Damage Zone progression\n"
                            "- Watch Stack for incoming threats\n"
                            "- Understand field threats at a glance\n\n"
                            "### Important Notes\n"
                            "- Eight main zones govern card placement\n"
                            "- Public zones are visible to both players\n"
                            "- Hidden zones are private\n"
                            "- Each player owns their zones (except Field and Stack)\n"
                            "- Zone transitions affect card state\n"
                            "- Understanding zones is essential for gameplay\n"
                        ),
                    }
                ],
            },
        ]
    },
]
