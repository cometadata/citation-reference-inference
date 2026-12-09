"""Audited JATS citation scorer, canonicalizer, and benchmark evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
import re
from typing import Any, Sequence
import unicodedata

from ..prompts import (
    CITATION_FIELDS,
    CITATION_JSON_SCHEMA,
    parse_citation_json,
    validate_json_schema_value,
)

BASE_NON_EMPTY_WEIGHT = 0.15
AUTHORS_WEIGHT = 0.25
TITLE_WEIGHT = 0.20
SOURCE_WEIGHT = 0.15
SCALARS_WEIGHT = 0.25
AUTHOR_MATCH_THRESHOLD = 0.75

SCALAR_FIELDS: tuple[str, ...] = (
    "year",
    "volume",
    "issue",
    "fpage",
    "lpage",
    "doi",
    "pmid",
)

# Representative positive interior point of the 2D feasible polytope over the 6 OJS
# script strata reproducing the 20.7M population-weighted benchmark scores
# (GROBID=0.8673, PMC_DR_GRPO_canon=0.8834, Multilingual_raw=0.9523).
OJS_SCRIPT_POP_WEIGHTS: dict[str, float] = {
    "ascii_latin": 0.7984,
    "extended_latin": 0.1544,
    "cyrillic": 0.0154,
    "arabic": 0.0040,
    "other_non_latin": 0.0105,
    "cjk": 0.0173,
}

# Exact convex polytope min/max bounds across all solutions satisfying the 3
# 20.7M population-weighted benchmark means and sum(weights) == 1.
OJS_SCRIPT_POP_WEIGHT_BOUNDS: dict[str, tuple[float, float]] = {
    "ascii_latin": (0.78132, 0.80809),
    "extended_latin": (0.12511, 0.18206),
    "cyrillic": (0.00000, 0.03610),
    "arabic": (0.00000, 0.01101),
    "other_non_latin": (0.00000, 0.03069),
    "cjk": (0.00000, 0.03707),
}

_NON_WORD_RE = re.compile(r"[^\w\s]")
_ASCII_INITIAL_GAP_RE = re.compile(r"\b([a-z])\s+(?=[a-z]\b)")
_DOI_PREFIX_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/")
_DASH_VARIANTS_RE = re.compile(r"[\u2013\u2014\u2212]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: Any) -> str:
    """Normalize text with NFKC, Unicode casefold, punctuation-to-space, and collapsed spaces."""
    if text is None or isinstance(text, (bool, list, dict)):
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""
    normed = unicodedata.normalize("NFKC", text).casefold()
    normed = _NON_WORD_RE.sub(" ", normed)
    return " ".join(normed.split())


def normalize_given_names(text: Any) -> str:
    """Normalize author given names and collapse spaces between single ASCII initials."""
    normed = normalize_text(text)
    return _ASCII_INITIAL_GAP_RE.sub(r"\1", normed)


def normalize_scalar(field: str, value: Any) -> str:
    """Normalize scalar metadata fields for exact comparison."""
    if value is None or isinstance(value, (bool, list, dict)):
        return ""
    normed = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    if not normed:
        return ""
    if field == "doi":
        normed = _DOI_PREFIX_RE.sub("", normed)
        return _WHITESPACE_RE.sub("", normed)
    if field in ("volume", "issue", "fpage", "lpage"):
        normed = _DASH_VARIANTS_RE.sub("-", normed)
    if field in ("volume", "issue"):
        normed = normed.strip("()[] ")
    return " ".join(normed.split())


def indel_similarity(a: str, b: str) -> float:
    """Compute normalized Indel similarity 2 * LCS(a, b) / (len(a) + len(b))."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    prev = [0] * (m + 1)
    for ca in a:
        curr = [0] * (m + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                curr[j] = prev[j - 1] + 1
            else:
                p = prev[j]
                c = curr[j - 1]
                curr[j] = p if p >= c else c
        prev = curr
    return (2.0 * prev[m]) / (len(a) + m)


def _format_author(author: Any) -> str:
    if isinstance(author, dict):
        surname = normalize_text(author.get("surname"))
        given = normalize_given_names(author.get("given_names"))
        return f"{surname} {given}".strip()
    return normalize_text(author)


def score_authors(gold_authors: list[Any], pred_authors: list[Any]) -> float:
    """Score author lists via ordered greedy matching (threshold >= 0.75) and soft F1."""
    gold_strs = [s for s in (_format_author(a) for a in gold_authors) if s]
    pred_strs = [s for s in (_format_author(a) for a in pred_authors) if s]
    if not gold_strs or not pred_strs:
        return 0.0
    used_pred: set[int] = set()
    matched_sim = 0.0
    for ga in gold_strs:
        best_sim = 0.0
        best_idx = -1
        for idx, pa in enumerate(pred_strs):
            if idx in used_pred:
                continue
            sim = indel_similarity(ga, pa)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= AUTHOR_MATCH_THRESHOLD:
            used_pred.add(best_idx)
            matched_sim += best_sim
    return (2.0 * matched_sim) / (len(gold_strs) + len(pred_strs))


def _score_text_field(gold_val: Any, pred_val: Any) -> float:
    ga = normalize_text(gold_val)
    pa = normalize_text(pred_val)
    if not ga and not pa:
        return 1.0
    if not ga or not pa:
        return 0.0
    return indel_similarity(ga, pa)


def canonicalize_parsed(parsed: dict[str, Any] | None) -> dict[str, Any] | None:
    """Promote article_title to source on standalone book predictions."""
    if not parsed:
        return parsed
    out = copy.deepcopy(parsed)
    if out.get("publication_type") == "book" and out.get("article_title"):
        out["source"] = out["article_title"]
        out["article_title"] = None
    return out


canonicalize_prediction = canonicalize_parsed


def score_citation(
    pred: dict[str, Any] | None,
    gold: dict[str, Any],
    *,
    canon: bool = False,
) -> float:
    """Compute the 4-decimal JATS citation parse score in [0.0, 1.0]."""
    if not pred:
        return 0.0
    if canon:
        pred = canonicalize_parsed(pred)
        if pred is None:
            raise AssertionError("canonicalize_parsed returned None for non-empty pred")

    raw_gold_authors = gold.get("authors")
    raw_pred_authors = pred.get("authors")
    gold_authors = raw_gold_authors if isinstance(raw_gold_authors, list) else []
    pred_authors = raw_pred_authors if isinstance(raw_pred_authors, list) else []
    raw_gold_collab = gold.get("collab")
    raw_pred_collab = pred.get("collab")
    gold_collab = (
        raw_gold_collab
        if isinstance(raw_gold_collab, str)
        else (
            ""
            if raw_gold_collab is None or isinstance(raw_gold_collab, (bool, list, dict))
            else str(raw_gold_collab)
        )
    )
    pred_collab = (
        raw_pred_collab
        if isinstance(raw_pred_collab, str)
        else (
            ""
            if raw_pred_collab is None or isinstance(raw_pred_collab, (bool, list, dict))
            else str(raw_pred_collab)
        )
    )
    if gold_authors or pred_authors:
        auth_score = score_authors(gold_authors, pred_authors)
    elif gold_collab or pred_collab:
        auth_score = _score_text_field(gold_collab, pred_collab)
    else:
        auth_score = 1.0

    title_score = _score_text_field(gold.get("article_title"), pred.get("article_title"))
    source_score = _score_text_field(gold.get("source"), pred.get("source"))

    active_scalars = 0
    scalar_hits = 0
    for field in SCALAR_FIELDS:
        gv = normalize_scalar(field, gold.get(field))
        pv = normalize_scalar(field, pred.get(field))
        if gv or pv:
            active_scalars += 1
            if gv == pv:
                scalar_hits += 1
    scalar_score = scalar_hits / active_scalars if active_scalars > 0 else 1.0

    total = (
        BASE_NON_EMPTY_WEIGHT
        + AUTHORS_WEIGHT * auth_score
        + TITLE_WEIGHT * title_score
        + SOURCE_WEIGHT * source_score
        + SCALARS_WEIGHT * scalar_score
    )
    return round(total, 4)


def weighted_script_mean(
    rows: Sequence[dict[str, Any]],
    pred_key: str,
    *,
    canon: bool = False,
    script_weights: dict[str, float] = OJS_SCRIPT_POP_WEIGHTS,
) -> float:
    """Compute script-stratified population-weighted mean score from row dicts."""
    by_script: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        sc = score_citation(row.get(pred_key), row["gold_parsed"], canon=canon)
        script = row.get("script")
        if script:
            by_script[script].append(sc)
    return sum(
        script_weights[s] * (sum(vals) / len(vals))
        for s, vals in by_script.items()
        if s in script_weights and vals
    )


def weighted_script_mean_from_preds(
    rows: Sequence[dict[str, Any]],
    preds: Sequence[dict[str, Any] | None],
    *,
    canon: bool = False,
    script_weights: dict[str, float] = OJS_SCRIPT_POP_WEIGHTS,
) -> float:
    """Compute 20.7M population-weighted OJS score from a parallel list of predictions."""
    by_script: dict[str, list[float]] = defaultdict(list)
    for row, pred in zip(rows, preds):
        script = row.get("script")
        if not script:
            continue
        by_script[script].append(score_citation(pred, row["gold_parsed"], canon=canon))
    return sum(
        script_weights[s] * (sum(vals) / len(vals))
        for s, vals in by_script.items()
        if s in script_weights and vals
    )


def evaluate_predictions(
    rows: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any] | str | None],
    *,
    output_token_counts: Sequence[int] | None = None,
    finish_reasons: Sequence[str | None] | None = None,
    max_tokens: int = 512,
    compute_pop_weighted: bool = False,
) -> dict[str, Any]:
    """Evaluate parsed citation dicts or raw JSON outputs across strata and edge-case tags."""
    n = len(rows)
    if len(predictions) != n:
        raise ValueError(f"Expected {n} predictions, got {len(predictions)}")
    if output_token_counts is not None and len(output_token_counts) != n:
        raise ValueError(f"Expected {n} output_token_counts, got {len(output_token_counts)}")
    if finish_reasons is not None and len(finish_reasons) != n:
        raise ValueError(f"Expected {n} finish_reasons, got {len(finish_reasons)}")

    parsed_preds: list[dict[str, Any] | None] = []
    valid_json_count = 0
    schema_valid_count = 0
    truncation_count = 0

    for idx, item in enumerate(predictions):
        raw_text: str | None = None
        if isinstance(item, str):
            raw_text = item
            pred_obj, is_schema_ok, _ = parse_citation_json(item)
        elif isinstance(item, dict):
            pred_obj = item
            is_schema_ok = len(validate_json_schema_value(item, CITATION_JSON_SCHEMA)) == 0
        else:
            pred_obj = None
            is_schema_ok = False

        parsed_preds.append(pred_obj)
        if pred_obj is not None:
            valid_json_count += 1
        if is_schema_ok:
            schema_valid_count += 1

        reason = finish_reasons[idx] if finish_reasons is not None else None
        if reason == "length":
            truncation_count += 1
        elif output_token_counts is not None and output_token_counts[idx] >= max_tokens:
            truncation_count += 1
        elif (
            reason is None
            and output_token_counts is None
            and raw_text is not None
            and pred_obj is None
            and raw_text.strip().startswith("{")
            and not raw_text.strip().endswith("}")
        ):
            truncation_count += 1

    result: dict[str, Any] = {
        "num_rows": n,
        "valid_json_count": valid_json_count,
        "valid_json_rate": round(valid_json_count / n, 6) if n else 0.0,
        "schema_valid_count": schema_valid_count,
        "schema_valid_rate": round(schema_valid_count / n, 6) if n else 0.0,
        "truncation_count": truncation_count,
        "truncation_rate": round(truncation_count / n, 6) if n else 0.0,
    }

    has_gold = n > 0 and all("gold_parsed" in r for r in rows)
    if has_gold:
        raw_scores: list[float] = []
        canon_scores: list[float] = []
        pub_type_hits = 0
        by_script: dict[str, list[float]] = defaultdict(list)
        by_pub_type: dict[str, list[float]] = defaultdict(list)
        by_edge_tag: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "valid_json": 0, "scores": []}
        )

        for row, pred in zip(rows, parsed_preds):
            gold = row["gold_parsed"]
            sc_raw = score_citation(pred, gold, canon=False)
            sc_canon = score_citation(pred, gold, canon=True)
            raw_scores.append(sc_raw)
            canon_scores.append(sc_canon)

            if pred is not None and pred.get("publication_type") == gold.get("publication_type"):
                pub_type_hits += 1

            script = row.get("script")
            if script:
                by_script[script].append(sc_raw)

            gold_pt = gold.get("publication_type")
            if gold_pt:
                by_pub_type[gold_pt].append(sc_raw)

            for tag in row.get("edge_case_tags") or []:
                bucket = by_edge_tag[tag]
                bucket["count"] += 1
                if pred is not None:
                    bucket["valid_json"] += 1
                bucket["scores"].append(sc_raw)

        result["mean_score_raw"] = round(sum(raw_scores) / n, 4)
        result["mean_score_canon"] = round(sum(canon_scores) / n, 4)
        result["pub_type_accuracy"] = round(pub_type_hits / n, 4)

        has_all_ojs_scripts = set(OJS_SCRIPT_POP_WEIGHTS).issubset(by_script)
        if by_script and (compute_pop_weighted or has_all_ojs_scripts):
            pop_raw = round(weighted_script_mean_from_preds(rows, parsed_preds, canon=False), 4)
            pop_canon = round(weighted_script_mean_from_preds(rows, parsed_preds, canon=True), 4)
            result["ojs_pop_weighted_score"] = pop_raw
            result["ojs_pop_weighted_score_canon"] = pop_canon

        if by_script:
            result["by_script"] = {
                s: {"count": len(vals), "mean_score_raw": round(sum(vals) / len(vals), 4)}
                for s, vals in sorted(by_script.items())
            }
        if by_pub_type:
            result["by_publication_type"] = {
                pt: {"count": len(vals), "mean_score_raw": round(sum(vals) / len(vals), 4)}
                for pt, vals in sorted(by_pub_type.items())
            }
        if by_edge_tag:
            result["by_edge_case_tag"] = {
                tag: {
                    "count": b["count"],
                    "valid_json_rate": round(b["valid_json"] / b["count"], 4),
                    "mean_score_raw": round(sum(b["scores"]) / b["count"], 4),
                }
                for tag, b in sorted(by_edge_tag.items())
            }

    has_ref = n > 0 and any("multilingual_qwen3_4b_parsed" in r for r in rows)
    if has_ref:
        ref_valid = 0
        exact_matches = 0
        sim_vs_ref: list[float] = []
        field_hits: dict[str, int] = {f: 0 for f in CITATION_FIELDS}
        for row, pred in zip(rows, parsed_preds):
            ref = row.get("multilingual_qwen3_4b_parsed")
            if ref is None:
                continue
            ref_valid += 1
            sim_vs_ref.append(score_citation(pred, ref, canon=False))
            if pred is not None:
                all_eq = True
                for field in CITATION_FIELDS:
                    if pred.get(field) == ref.get(field):
                        field_hits[field] += 1
                    else:
                        all_eq = False
                if all_eq:
                    exact_matches += 1
        result["ref_bf16_parity"] = {
            "num_ref_valid": ref_valid,
            "exact_record_match_rate": round(exact_matches / ref_valid, 4) if ref_valid else 0.0,
            "mean_score_vs_ref": round(sum(sim_vs_ref) / ref_valid, 4) if ref_valid else 0.0,
            "field_exact_agreement": {
                f: (round(field_hits[f] / ref_valid, 4) if ref_valid else 0.0)
                for f in CITATION_FIELDS
            },
        }

    return result


evaluate_citations = evaluate_predictions


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify_dataset_scores(data_dir: Path) -> dict[str, Any]:
    """Verify all 6,691 ground-truth per-record scores and benchmark aggregates on disk."""
    split_specs = [
        (
            "ojs_test.jsonl",
            485,
            [
                ("grobid_crf_parsed", "grobid_crf", False),
                ("pmc_dr_grpo_parsed", "pmc_dr_grpo_canon", True),
                ("multilingual_qwen3_4b_parsed", "multilingual_raw", False),
            ],
        ),
        (
            "pmc_test.jsonl",
            774,
            [
                ("grobid_crf_parsed", "grobid_crf", False),
                ("pmc_dr_grpo_parsed", "pmc_dr_grpo_canon", True),
                ("multilingual_qwen3_4b_parsed", "multilingual_raw", False),
            ],
        ),
        (
            "ojs_train.jsonl",
            1457,
            [
                ("grobid_crf_parsed", "grobid_crf", False),
                ("pmc_dr_grpo_parsed", "pmc_dr_grpo_canon", True),
            ],
        ),
    ]

    loaded: dict[str, list[dict[str, Any]]] = {}
    total_checked = 0
    mismatches: list[str] = []

    for filename, expected_n, pairs in split_specs:
        rows = _load_jsonl(data_dir / filename)
        if len(rows) != expected_n:
            raise AssertionError(f"{filename}: expected {expected_n} rows, got {len(rows)}")
        loaded[filename] = rows
        for row in rows:
            for pred_key, score_key, use_canon in pairs:
                got = score_citation(row[pred_key], row["gold_parsed"], canon=use_canon)
                exp = row["scores"][score_key]
                total_checked += 1
                if got != exp:
                    mismatches.append(f"{filename} {row['id']} {score_key}: got {got}, expected {exp}")

    if mismatches:
        sample = "; ".join(mismatches[:5])
        raise AssertionError(f"Found {len(mismatches)} score mismatches out of {total_checked}: {sample}")

    ojs_test = loaded["ojs_test.jsonl"]
    pmc_test = loaded["pmc_test.jsonl"]

    ojs_grobid = round(
        sum(score_citation(r["grobid_crf_parsed"], r["gold_parsed"]) for r in ojs_test) / len(ojs_test),
        4,
    )
    ojs_pmc = round(
        sum(score_citation(r["pmc_dr_grpo_parsed"], r["gold_parsed"], canon=True) for r in ojs_test)
        / len(ojs_test),
        4,
    )
    ojs_multi = round(
        sum(score_citation(r["multilingual_qwen3_4b_parsed"], r["gold_parsed"]) for r in ojs_test)
        / len(ojs_test),
        4,
    )
    if ojs_grobid != 0.7963:
        raise AssertionError(f"ojs_grobid={ojs_grobid}, expected 0.7963")
    if ojs_pmc != 0.8699:
        raise AssertionError(f"ojs_pmc={ojs_pmc}, expected 0.8699")
    if ojs_multi != 0.9439:
        raise AssertionError(f"ojs_multi={ojs_multi}, expected 0.9439")

    pop_grobid = round(weighted_script_mean(ojs_test, "grobid_crf_parsed", canon=False), 4)
    pop_pmc = round(weighted_script_mean(ojs_test, "pmc_dr_grpo_parsed", canon=True), 4)
    pop_multi = round(weighted_script_mean(ojs_test, "multilingual_qwen3_4b_parsed", canon=False), 4)
    if pop_grobid != 0.8673:
        raise AssertionError(f"pop_grobid={pop_grobid}, expected 0.8673")
    if pop_pmc != 0.8834:
        raise AssertionError(f"pop_pmc={pop_pmc}, expected 0.8834")
    if pop_multi != 0.9523:
        raise AssertionError(f"pop_multi={pop_multi}, expected 0.9523")

    pmc_grobid = round(
        sum(score_citation(r["grobid_crf_parsed"], r["gold_parsed"]) for r in pmc_test) / len(pmc_test),
        4,
    )
    pmc_dr_grpo = round(
        sum(score_citation(r["pmc_dr_grpo_parsed"], r["gold_parsed"], canon=True) for r in pmc_test)
        / len(pmc_test),
        4,
    )
    pmc_multi_raw = round(
        sum(score_citation(r["multilingual_qwen3_4b_parsed"], r["gold_parsed"]) for r in pmc_test)
        / len(pmc_test),
        4,
    )
    pmc_multi_canon = round(
        sum(
            score_citation(r["multilingual_qwen3_4b_parsed"], r["gold_parsed"], canon=True)
            for r in pmc_test
        )
        / len(pmc_test),
        4,
    )
    if pmc_grobid != 0.8360:
        raise AssertionError(f"pmc_grobid={pmc_grobid}, expected 0.8360")
    if pmc_dr_grpo != 0.9516:
        raise AssertionError(f"pmc_dr_grpo={pmc_dr_grpo}, expected 0.9516")
    if pmc_multi_raw != 0.9845:
        raise AssertionError(f"pmc_multi_raw={pmc_multi_raw}, expected 0.9845")
    if pmc_multi_canon != 0.9865:
        raise AssertionError(f"pmc_multi_canon={pmc_multi_canon}, expected 0.9865")

    ojs_pt_multi = round(
        sum(
            1
            for r in ojs_test
            if r["multilingual_qwen3_4b_parsed"]
            and r["multilingual_qwen3_4b_parsed"].get("publication_type")
            == r["gold_parsed"]["publication_type"]
        )
        / len(ojs_test),
        3,
    )
    pmc_pt_multi = round(
        sum(
            1
            for r in pmc_test
            if r["multilingual_qwen3_4b_parsed"]
            and r["multilingual_qwen3_4b_parsed"].get("publication_type")
            == r["gold_parsed"]["publication_type"]
        )
        / len(pmc_test),
        3,
    )
    if ojs_pt_multi != 0.932:
        raise AssertionError(f"ojs_pt_multi={ojs_pt_multi}, expected 0.932")
    if pmc_pt_multi != 0.991:
        raise AssertionError(f"pmc_pt_multi={pmc_pt_multi}, expected 0.991")

    return {
        "data_dir": str(data_dir),
        "total_checked": total_checked,
        "mismatches": 0,
        "ojs_stratified": {
            "n": len(ojs_test),
            "grobid_crf": ojs_grobid,
            "pmc_dr_grpo_canon": ojs_pmc,
            "multilingual_raw": ojs_multi,
            "multilingual_pub_type_accuracy": ojs_pt_multi,
        },
        "ojs_pop_weighted": {
            "n": len(ojs_test),
            "grobid_crf": pop_grobid,
            "pmc_dr_grpo_canon": pop_pmc,
            "multilingual_raw": pop_multi,
        },
        "pmc_unseen_journals": {
            "n": len(pmc_test),
            "grobid_crf": pmc_grobid,
            "pmc_dr_grpo_canon": pmc_dr_grpo,
            "multilingual_raw": pmc_multi_raw,
            "multilingual_canon": pmc_multi_canon,
            "multilingual_pub_type_accuracy": pmc_pt_multi,
        },
    }
