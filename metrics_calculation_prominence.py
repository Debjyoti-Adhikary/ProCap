"""Utilities for measuring caption-object alignment on prominence datasets.

The script loads captions and prominence metadata, derives the set of salient
objects per row, and scores multiple caption variants for inconsistency
(`objects missing in the caption`) and completeness (`objects covered by the
caption`).  Results are written back to disk with both per-row and aggregate
summaries so downstream analyses can compare captioning strategies.
"""

import ast
import re
from typing import Iterable, List, Optional, Sequence, Set

import pandas as pd
from tqdm import tqdm

from similar_word import SentenceToClassMatcher

# Static YOLOv8 COCO class vocabulary so we do not need model weights.
class_list = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]
class_set = set(class_list)

# Pre-compiled tokenizer for lexical fallback matching.
TOKEN_PATTERN = re.compile(r"[a-z0-9']+")

# Lightweight alias map to catch common synonyms/plurals that the sentence encoder may miss.
# This is intentionally small and hand-tuned so it stays easy to audit.
LEXICAL_ALIAS_MAP = {
    # person-centric aliases
    'people': 'person',
    'crowd': 'person',
    'crowds': 'person',
    'man': 'person',
    'men': 'person',
    'woman': 'person',
    'women': 'person',
    'boy': 'person',
    'boys': 'person',
    'girl': 'person',
    'girls': 'person',
    'kid': 'person',
    'kids': 'person',
    'child': 'person',
    'children': 'person',
    'adult': 'person',
    'adults': 'person',
    'lady': 'person',
    'ladies': 'person',
    'gentleman': 'person',
    'gentlemen': 'person',
    'guy': 'person',
    'guys': 'person',
    'gal': 'person',
    'gals': 'person',
    'player': 'person',
    'players': 'person',
    'singer': 'person',
    'singers': 'person',
    'dancer': 'person',
    'dancers': 'person',
    'performer': 'person',
    'performers': 'person',
    'athlete': 'person',
    'athletes': 'person',
    'teacher': 'person',
    'teachers': 'person',
    'student': 'person',
    'students': 'person',
    'chef': 'person',
    'chefs': 'person',
    'cook': 'person',
    'cooks': 'person',
    'driver': 'person',
    'drivers': 'person',
    'pilot': 'person',
    'pilots': 'person',
    'baby': 'person',
    'babies': 'person',
    'musician': 'person',
    'musicians': 'person',
    # vehicle aliases
    'bike': 'bicycle',
    'bikes': 'bicycle',
    'motorbike': 'motorcycle',
    'motorbikes': 'motorcycle',
    'motorcycle': 'motorcycle',
    'plane': 'airplane',
    'planes': 'airplane',
    'jet': 'airplane',
    'jets': 'airplane',
    'automobile': 'car',
    'automobiles': 'car',
    'vehicle': 'car',
    'vehicles': 'car',
    'cab': 'car',
    'cabs': 'car',
    'taxi': 'car',
    'taxis': 'car',
    'coach': 'bus',
    'coaches': 'bus',
    'ship': 'boat',
    'ships': 'boat',
    # misc household / tech
    'cellphone': 'cell phone',
    'cellphones': 'cell phone',
    'mobile': 'cell phone',
    'mobilephone': 'cell phone',
    'phone': 'cell phone',
    'phones': 'cell phone',
    'television': 'tv',
    'televisions': 'tv',
    'tv': 'tv',
    'tvs': 'tv',
    'laptop': 'laptop',
    'laptops': 'laptop',
    'sofa': 'couch',
    'sofas': 'couch',
    'sofa': 'couch',
    'mic': 'microphone',
    'microwave': 'microwave',
}


def _safe_literal_eval(value: str):
    """Best-effort conversion of a stringified Python literal to a Python object."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None


def _ensure_iterable(obj) -> List:
    """Normalize parsed literals so downstream code can iterate safely."""
    if obj is None:
        return []
    if isinstance(obj, (list, tuple, set)):
        return list(obj)
    if isinstance(obj, dict):
        return [obj]
    return [obj]


def _extract_labels_from_collection(items: Sequence) -> List[str]:
    """Collect string labels from heterogeneous sequences."""
    labels: List[str] = []
    for item in items:
        if isinstance(item, str):
            candidate = item.strip()
            if candidate:
                labels.append(candidate)
        elif isinstance(item, (list, tuple, set)):
            labels.extend(_extract_labels_from_collection(item))
        elif isinstance(item, dict):
            label = item.get("class_label") or item.get("class_name")
            if isinstance(label, str):
                label = label.strip()
                if label:
                    labels.append(label)
    return labels


def parse_object_list(raw_value) -> List[str]:
    """
    Convert the `significant_objects` column into a list of labels.
    Handles plain strings, pipe-separated values, and stringified literals.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return []

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text or text in {"[]", "{}", "nan"}:
            return []
        parsed = _safe_literal_eval(text)
        if parsed is None:
            for delimiter in ("|", ","):
                if delimiter in text:
                    return [token.strip() for token in text.split(delimiter) if token.strip()]
            return [text]
        items = _ensure_iterable(parsed)
    else:
        items = _ensure_iterable(raw_value)

    return _extract_labels_from_collection(items)


def extract_objects_from_metadata(metadata_value, threshold: float) -> List[str]:
    """
    Parse the `metadata` column (list of dicts with prominence scores) and
    return labels that exceed the provided threshold.
    """
    if metadata_value is None or (isinstance(metadata_value, float) and pd.isna(metadata_value)):
        return []

    if isinstance(metadata_value, str):
        metadata_value = metadata_value.strip()
        if not metadata_value or metadata_value in {"[]", "{}", "nan"}:
            return []
        parsed = _safe_literal_eval(metadata_value)
    else:
        parsed = metadata_value

    items = _ensure_iterable(parsed)
    filtered: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        label = item.get("class_label") or item.get("class_name")
        prominence = item.get("prominence")
        if label is None or prominence is None:
            continue
        try:
            prominence_val = float(prominence)
        except (TypeError, ValueError):
            continue
        if prominence_val >= threshold:
            filtered.append(str(label).strip())
    return filtered


def normalize_caption(raw_value) -> str:
    """
    Convert caption-like fields that may be stored as stringified lists into a single string.
    Ensures downstream NLP components receive clean text.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return ""
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return ""
        parsed = _safe_literal_eval(text)
        if parsed is None:
            return text
        if isinstance(parsed, (list, tuple, set)):
            return " ".join(str(item) for item in parsed if str(item).strip())
        return str(parsed)
    if isinstance(raw_value, (list, tuple, set)):
        return " ".join(str(item) for item in raw_value if str(item).strip())
    return str(raw_value)


def lexical_match_classes(caption: str) -> Set[str]:
    """
    Heuristic matching to capture simple plural forms and common aliases the encoder misses.
    """
    caption_lower = caption.lower()
    tokens = TOKEN_PATTERN.findall(caption_lower)
    token_set = set(tokens)
    matched: Set[str] = set()

    for alias, canonical in LEXICAL_ALIAS_MAP.items():
        if alias in token_set and canonical in class_set:
            matched.add(canonical)

    for cls in class_list:
        cls_lower = cls.lower()
        if " " in cls_lower:
            if cls_lower in caption_lower:
                matched.add(cls)
            continue

        if cls_lower in token_set:
            matched.add(cls)
            continue

        if cls_lower.endswith("s"):
            singular = cls_lower[:-1]
            if singular and singular in token_set:
                matched.add(cls)
                continue

        simple_plural = f"{cls_lower}s"
        if simple_plural in token_set:
            matched.add(cls)
            continue

        es_plural = f"{cls_lower}es"
        if es_plural in token_set:
            matched.add(cls)
            continue

    return matched


def derive_significant_objects(row: pd.Series, metadata_threshold: float) -> Set[str]:
    """
    Determine the set of significant objects for a row, preferring the explicit column and
    falling back to metadata-derived labels when necessary.
    """
    explicit_objects = parse_object_list(row.get("significant_objects"))
    if not explicit_objects:
        explicit_objects = extract_objects_from_metadata(row.get("metadata"), metadata_threshold)

    return {label for label in explicit_objects if label in class_set}


def collect_caption_classes(
    caption_text: str,
    sentence_matcher: SentenceToClassMatcher,
) -> Set[str]:
    """Combine encoder-based matches with lexical fallbacks for better coverage."""
    if not caption_text:
        return set()

    matched: Set[str] = set()
    # Gradually relax the semantic threshold to capture borderline matches without exploding noise.
    for threshold in (0.5, 0.4, 0.3):
        try:
            matched = sentence_matcher.get_matching_classes(caption_text, threshold=threshold)
        except ValueError:
            matched = set()
        if matched:
            break

    matched |= lexical_match_classes(caption_text)
    return matched & class_set


def compute_metrics(
    df: pd.DataFrame,
    sentence_matcher: SentenceToClassMatcher,
    metadata_threshold: float = 5.0,
    columns_to_process: Optional[Iterable[str]] = None,
):
    if columns_to_process is None:
        columns_to_process = ("caption", "mplug_caption", "short_caption", "long_caption", "final_caption")
    else:
        columns_to_process = tuple(columns_to_process)

    for col in columns_to_process:
        df[f"{col}_inconsistency"] = float("nan")
        df[f"{col}_completeness"] = float("nan")
    df["derived_significant_objects"] = [[] for _ in range(len(df))]

    # Iterate once over the dataset, deriving objects per row and scoring each caption variant.
    for index, row in tqdm(df.iterrows(), total=len(df)):
        significant_objects = derive_significant_objects(row, metadata_threshold)
        df.at[index, "derived_significant_objects"] = sorted(significant_objects)

        for col in columns_to_process:
            caption_text = normalize_caption(row.get(col, ""))
            nouns = collect_caption_classes(caption_text, sentence_matcher)

            if not significant_objects:
                inconsistency = completeness = float("nan")
            else:
                missing = significant_objects - nouns
                overlap = significant_objects & nouns
                inconsistency = len(missing) / len(significant_objects)
                completeness = len(overlap) / len(significant_objects)

            df.at[index, f"{col}_inconsistency"] = inconsistency
            df.at[index, f"{col}_completeness"] = completeness

    results = {}
    for col in columns_to_process:
        results[col] = {
            "avg_inconsistency": df[f"{col}_inconsistency"].mean(),
            "avg_completeness": df[f"{col}_completeness"].mean(),
        }

    return df, pd.DataFrame(results)


if __name__ == "__main__":
    sentence_matcher = SentenceToClassMatcher(class_list)

    df = pd.read_csv("output_split_csvs/new_prominence_output_msrvtt_split_05_merged_dataset.csv")
    # output_split_csvs/prominence_output_msvd_split_01_merged_dataset.csv

    updated_df, results_df = compute_metrics(
        df,
        sentence_matcher,
        metadata_threshold=5.0,
        columns_to_process=("caption", "mplug_caption", "short_caption", "long_caption", "final_caption"),
    )

    updated_df.to_csv(
        "output_split_csvs/prominence_output_msrvtt_split_05_merged_dataset_metrics.csv",
        index=False,
        float_format="%.4f",
    )

    results_df.to_csv(
        "output_split_csvs/prominence_output_msrvtt_split_05_merged_dataset_aggregated_metrics.csv",
        float_format="%.4f",
    )
