"""Tests for Qwen3 chat formatting, JSON schema validation, and length sorting."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.prompts import (
    CITATION_FIELDS,
    CITATION_SYSTEM_PROMPT,
    SEGMENTATION_SYSTEM_PROMPT,
    format_citation_prompt,
    format_qwen3_chat_prompt,
    format_segmentation_prompt,
    length_sort_items,
    parse_citation_json,
    parse_segmentation_json,
    unsort_items,
)


class _DummyTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
            }
        )
        return (
            f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


class TestPromptsAndSorting(unittest.TestCase):
    def test_qwen3_chat_prompt_matches_template_and_tokenizer(self) -> None:
        prompt = format_qwen3_chat_prompt("SYS", "USER")
        expected = (
            "<|im_start|>system\nSYS<|im_end|>\n"
            "<|im_start|>user\nUSER<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        self.assertEqual(prompt, expected)

        tok = _DummyTokenizer()
        rendered = format_citation_prompt("Smith (2020).", tokenizer=tok)
        self.assertEqual(len(tok.calls), 1)
        self.assertFalse(tok.calls[0]["enable_thinking"])
        self.assertTrue(tok.calls[0]["add_generation_prompt"])
        self.assertEqual(rendered, format_citation_prompt("Smith (2020)."))

        seg_prompt = format_segmentation_prompt("[0] References\n[1] Smith (2020).")
        self.assertIn(SEGMENTATION_SYSTEM_PROMPT, seg_prompt)
        self.assertTrue(seg_prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_qwen3_chat_prompt_matches_jinja_file_if_available(self) -> None:
        jinja_path = (
            REPO_ROOT.parent
            / "data"
            / "models"
            / "citation-parsing-qwen3-4b-multilingual"
            / "chat_template.jinja"
        )
        if not jinja_path.is_file():
            self.skipTest("Local chat_template.jinja not present")
        try:
            from jinja2 import Template  # type: ignore
        except ImportError:
            self.skipTest("jinja2 not installed")

        tmpl = Template(jinja_path.read_text(encoding="utf-8"))
        rendered = tmpl.render(
            messages=[
                {"role": "system", "content": CITATION_SYSTEM_PROMPT},
                {"role": "user", "content": "Coffey Amanda (1999) The Ethnographic Self."},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.assertEqual(
            rendered,
            format_citation_prompt("Coffey Amanda (1999) The Ethnographic Self."),
        )

    def test_parse_citation_json_validation_and_recovery(self) -> None:
        valid_obj = {
            "authors": [{"surname": "Coffey", "given_names": "Amanda"}],
            "collab": None,
            "article_title": None,
            "source": "The Ethnographic Self",
            "year": "1999",
            "volume": None,
            "issue": None,
            "fpage": None,
            "lpage": None,
            "doi": None,
            "pmid": None,
            "publication_type": "book",
        }
        raw = json.dumps(valid_obj)
        parsed, ok, errs = parse_citation_json(raw)
        self.assertTrue(ok)
        self.assertEqual(errs, [])
        self.assertEqual(parsed, valid_obj)
        self.assertEqual(tuple(parsed.keys()), CITATION_FIELDS)  # type: ignore[union-attr]

        wrapped = f"<think>\n\n</think>\n```json\n{raw}\n```"
        parsed_w, ok_w, errs_w = parse_citation_json(wrapped)
        self.assertTrue(ok_w)
        self.assertEqual(errs_w, [])
        self.assertEqual(parsed_w, valid_obj)

        bad_enum = dict(valid_obj, publication_type="blog_post")
        parsed_bad, ok_bad, errs_bad = parse_citation_json(json.dumps(bad_enum))
        self.assertIsNotNone(parsed_bad)
        self.assertFalse(ok_bad)
        self.assertTrue(any("enum" in e for e in errs_bad))

        missing_key = dict(valid_obj)
        missing_key.pop("pmid")
        _p, ok_miss, errs_miss = parse_citation_json(json.dumps(missing_key))
        self.assertFalse(ok_miss)
        self.assertTrue(any("pmid" in e for e in errs_miss))

        parsed_trunc, ok_trunc, errs_trunc = parse_citation_json('{"authors": [{"surname": "Smith"')
        self.assertIsNone(parsed_trunc)
        self.assertFalse(ok_trunc)
        self.assertTrue(len(errs_trunc) > 0)

    def test_parse_segmentation_json_bounds_and_monotonicity(self) -> None:
        parsed, ok, errs = parse_segmentation_json(
            '{"start": 4, "end": 10, "ref_starts": [4, 6, 9]}',
            num_blocks=12,
        )
        self.assertTrue(ok)
        self.assertEqual(errs, [])
        self.assertEqual(parsed, {"start": 4, "end": 10, "ref_starts": [4, 6, 9]})

        parsed_empty, ok_empty, errs_empty = parse_segmentation_json(
            '{"start": null, "end": null, "ref_starts": []}',
            num_blocks=12,
        )
        self.assertTrue(ok_empty)
        self.assertEqual(errs_empty, [])
        self.assertEqual(parsed_empty, {"start": None, "end": None, "ref_starts": []})

        # Non-empty ref_starts with null span is rejected.
        _p, ok_null_bad, _errs = parse_segmentation_json(
            '{"start": null, "end": null, "ref_starts": [1]}',
            num_blocks=12,
        )
        self.assertFalse(ok_null_bad)

        # Out-of-bounds end is flagged invalid and clamped safely.
        clamped, ok_oob, errs_oob = parse_segmentation_json(
            '{"start": 5, "end": 15, "ref_starts": [5, 8, 14]}',
            num_blocks=10,
        )
        self.assertFalse(ok_oob)
        self.assertTrue(len(errs_oob) > 0)
        self.assertEqual(clamped, {"start": 5, "end": 9, "ref_starts": [5, 8]})

        # Unsorted ref_starts is flagged invalid and sorted cleanly.
        unsorted_res, ok_unsorted, _errs_u = parse_segmentation_json(
            '{"start": 2, "end": 8, "ref_starts": [6, 2, 5]}',
            num_blocks=10,
        )
        self.assertFalse(ok_unsorted)
        self.assertEqual(unsorted_res, {"start": 2, "end": 8, "ref_starts": [2, 5, 6]})

        # Non-null span with empty ref_starts must be flagged invalid so guided retry triggers.
        empty_refs_res, ok_empty_refs, errs_empty_refs = parse_segmentation_json(
            '{"start": 10, "end": 20, "ref_starts": []}',
        )
        self.assertFalse(ok_empty_refs)
        self.assertEqual(empty_refs_res, {"start": 10, "end": 20, "ref_starts": []})
        self.assertTrue(any("ref_starts" in e for e in errs_empty_refs))

        # Completely out-of-bounds spans normalize to null instead of fabricating a 1-block span.
        disjoint_hi, ok_hi, errs_hi = parse_segmentation_json(
            '{"start": 500, "end": 600, "ref_starts": [500]}',
            num_blocks=10,
        )
        self.assertFalse(ok_hi)
        self.assertTrue(len(errs_hi) > 0)
        self.assertEqual(disjoint_hi, {"start": None, "end": None, "ref_starts": []})

        disjoint_lo, ok_lo, errs_lo = parse_segmentation_json(
            '{"start": -5, "end": -1, "ref_starts": []}',
            num_blocks=10,
        )
        self.assertFalse(ok_lo)
        self.assertTrue(len(errs_lo) > 0)
        self.assertEqual(disjoint_lo, {"start": None, "end": None, "ref_starts": []})

    def test_length_sort_and_unsort_bijection(self) -> None:
        items = ["short", "a much longer string here", "mid-len", "mid-2!!", "x", "longest string of them all right here"]
        sorted_desc, inv_desc = length_sort_items(items, len, descending=True)
        self.assertEqual(
            [len(s) for s in sorted_desc],
            sorted((len(s) for s in items), reverse=True),
        )
        self.assertEqual(unsort_items(sorted_desc, inv_desc), items)

        transformed = [f"out:{s}" for s in sorted_desc]
        self.assertEqual(unsort_items(transformed, inv_desc), [f"out:{s}" for s in items])

        sorted_asc, inv_asc = length_sort_items(items, len, descending=False)
        self.assertEqual([len(s) for s in sorted_asc], sorted(len(s) for s in items))
        self.assertEqual(unsort_items(sorted_asc, inv_asc), items)

        self.assertEqual(length_sort_items([], len), ([], []))
        self.assertEqual(unsort_items([], []), [])
        with self.assertRaises(ValueError):
            unsort_items(["a"], [0, 1])


if __name__ == "__main__":
    unittest.main()
