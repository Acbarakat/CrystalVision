import re
from functools import cache
from typing import List, Dict

import numpy as np
import pandas as pd
from transformers import EvalPrediction


class CrystalVisionMetrics:
    CARD_CODE_REGEX = re.compile(r"(\d{1,2}-\d{3}[CRHLS]|PR-\d{3})")

    def __init__(self, tokenizer, metric_keys: List[str], index: List[str]):
        self.tokenizer = tokenizer

        self.metric_idx = 0
        self.metric_keys = metric_keys
        self.metric_df = pd.DataFrame(
            index=index,
            columns=pd.MultiIndex.from_product(
                [metric_keys, ["eval", "pred", "full"]], names=("Key", "Data")
            ),
        )
        self._idx = 0
        self.epoch = 1

    @cache
    def find_card_code(self, text: str) -> str:
        match = self.CARD_CODE_REGEX.search(text)
        if not match:
            raise ValueError(f"Cannot find card code in: {text}")
        return match.group()

    def compute_metrics(
        self, eval_pred: EvalPrediction, compute_result: bool = False
    ) -> Dict[str, float] | None:
        result = {}

        if self.metric_idx >= len(self.metric_keys):
            self.epoch += 1
            self.metric_idx = 0

        if (eval_key := self.metric_keys[self.metric_idx]) != "base":
            # base_texts = self.tokenizer.decode(
            # eval_pred.inputs["input_ids"], skip_special_tokens=True
            # )

            pred_ids = eval_pred.predictions
            label_ids = eval_pred.label_ids

            if isinstance(pred_ids, tuple):
                pred_ids = pred_ids[0]

            # logits → ids
            if pred_ids.ndim == 3:
                pred_ids = pred_ids.argmax(axis=-1)

            # Mask everything except assistant tokens
            mask = label_ids != -100

            # Flatten per row without Python loops (faster)
            filtered_preds = [pred[m] for pred, m in zip(pred_ids, mask)]
            filtered_labels = [label[m] for label, m in zip(label_ids, mask)]

            pred_texts = self.tokenizer.batch_decode(
                filtered_preds, skip_special_tokens=True
            )
            label_texts = self.tokenizer.batch_decode(
                filtered_labels, skip_special_tokens=True
            )

            for label, pred in zip(label_texts, pred_texts):
                # card_code = self.find_card_code(base)
                row_label = self.metric_df.index[self._idx]

                self.metric_df.loc[row_label, (eval_key, "full")] = pred

                label = label.split("</think>")[-1].strip().lower()
                pred = pred.split("</think>")[-1].strip().lower()

                self.metric_df.loc[row_label, (eval_key, "eval")] = label
                self.metric_df.loc[row_label, (eval_key, "pred")] = pred
                self._idx += 1

        if not compute_result:
            return

        self.metric_idx += 1
        self._idx = 0

        match eval_key:
            case "base":
                pass
            case "element":
                self.metric_df[("element", "eval")] = self.metric_df[
                    ("element", "eval")
                ].str.split(" & ")
                self.metric_df[("element", "accuracy")] = self.metric_df[
                    "element"
                ].apply(
                    lambda x: np.mean([elem in x["pred"] for elem in x["eval"]]), axis=1
                )
                result = {"accuracy": self.metric_df[("element", "accuracy")].mean()}
            case _:
                accuracy = (
                    self.metric_df[eval_key]["eval"] == self.metric_df[eval_key]["pred"]
                )
                result = {"accuracy": accuracy.mean()}

        self.metric_df.to_csv(f"compute_metrics_{self.epoch}.csv")

        return result
