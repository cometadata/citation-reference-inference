"""Tests for Qwen3 chat formatting, JSON schema validation, and length sorting."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference import prompts as prompts_mod
from citation_reference_inference.prompts import (
    CITATION_FIELDS,
    CITATION_JSON_SCHEMA,
    CITATION_SYSTEM_PROMPT,
    PUBLICATION_TYPES,
    SEGMENTATION_JSON_SCHEMA,
    SEGMENTATION_SYSTEM_PROMPT,
    CompiledChatTemplate,
    _extract_token_ids,
    _is_valid_citation_dict,
    _is_valid_segmentation_dict,
    format_citation_prompt,
    format_qwen3_chat_prompt,
    format_qwen3_chat_prompts_batch,
    format_segmentation_prompt,
    length_sort_items,
    parse_citation_json,
    parse_segmentation_json,
    unsort_items,
    validate_json_schema_value,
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


class _MockQwen3BPETokenizer:
    """Mock Qwen3 BPE tokenizer that merges leading newline/whitespace sequences."""

    _SPECIAL_TOKENS: dict[str, int] = {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<think>": 151667,
        "</think>": 151668,
    }
    _MERGED_TOKENS: tuple[tuple[str, int], ...] = (
        ("\n   ", 9001),
        ("\n  ", 9002),
        ("\n\n", 9003),
        ("\n\t", 9004),
        ("   ", 9005),
        ("  ", 9006),
        ("\t\n", 9007),
    )

    def __init__(self, *, custom_template: bool = False) -> None:
        self.custom_template = custom_template
        self.apply_calls = 0
        self.batch_calls = 0
        self.encode_calls = 0

    def _tokenize_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = False
            for tok_str, tok_id in self._SPECIAL_TOKENS.items():
                if text.startswith(tok_str, pos):
                    ids.append(tok_id)
                    pos += len(tok_str)
                    matched = True
                    break
            if matched:
                continue
            for seq, tok_id in self._MERGED_TOKENS:
                if text.startswith(seq, pos):
                    ids.append(tok_id)
                    pos += len(seq)
                    matched = True
                    break
            if matched:
                continue
            ids.extend(text[pos].encode("utf-8"))
            pos += 1
        return ids

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        self.encode_calls += 1
        return self._tokenize_plain(text)

    def __call__(
        self,
        texts: list[str] | str,
        *,
        add_special_tokens: bool = True,
        return_attention_mask: bool = True,
    ) -> dict[str, Any]:
        self.batch_calls += 1
        if isinstance(texts, str):
            return {"input_ids": self._tokenize_plain(texts)}
        return {"input_ids": [self._tokenize_plain(t) for t in texts]}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> Any:
        self.apply_calls += 1
        sys_text = messages[0]["content"]
        user_text = messages[1]["content"]
        if self.custom_template:
            rendered = f"[INST] <<SYS>> {sys_text} <</SYS>> {user_text} [/INST]"
        else:
            rendered = (
                f"<|im_start|>system\n{sys_text}<|im_end|>\n"
                f"<|im_start|>user\n{user_text}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        if tokenize:
            return self._tokenize_plain(rendered)
        return rendered


class _EncodeOnlyQwen3Tokenizer:
    """Tokenizer stub without __call__ to verify .encode() fallback in CompiledChatTemplate."""

    def __init__(self) -> None:
        self._inner = _MockQwen3BPETokenizer()

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._inner.encode(text, add_special_tokens=add_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> Any:
        return self._inner.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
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

    def test_compiled_chat_template_bpe_boundary_splice_and_fallback(self) -> None:
        tok = _MockQwen3BPETokenizer()
        sys_prompt = CITATION_SYSTEM_PROMPT

        # Demonstrate why naive splitting after "\n" breaks when BPE merges "\n  " or "\n\n".
        naive_prefix = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n"
        naive_suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        boundary_user = "  Leading two spaces after user newline"
        naive_ids = (
            tok.encode(naive_prefix, add_special_tokens=False)
            + tok.encode(boundary_user, add_special_tokens=False)
            + tok.encode(naive_suffix, add_special_tokens=False)
        )
        ref_boundary_ids = tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": boundary_user}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.assertNotEqual(naive_ids, ref_boundary_ids)

        # CompiledChatTemplate splits before "\n" and encodes "\n" + u, matching 100%.
        tok.apply_calls = 0
        tok.batch_calls = 0
        compiled = CompiledChatTemplate(tok, sys_prompt)
        self.assertTrue(compiled.use_fast_splice)
        self.assertEqual(tok.apply_calls, 3)

        cases = [
            "Coffey Amanda (1999) The Ethnographic Self.",
            "",
            "\n",
            "  Leading two spaces after user newline",
            "   \n",
            "\t\n",
            "\n\n  [1] Leading newlines and spaces",
            "   \t\nTabbed leading whitespace",
            "张三 (2024) 多语言参考文献解析研究. 信息学报, 12(3), 45-58.",
            "أحمد محمد (2023) تحليل المراجع العلمية في المجلات العربية.",
        ]
        batch_calls_before = tok.batch_calls
        apply_calls_before = tok.apply_calls
        encoded_batch = compiled.encode_batch(cases, chunk_size=3)
        # Fast splice uses batched __call__ (ceil(10/3) = 4 chunks) and zero apply_chat_template calls.
        self.assertEqual(tok.batch_calls - batch_calls_before, 4)
        self.assertEqual(tok.apply_calls, apply_calls_before)
        self.assertEqual(compiled.encode_batch([]), [])

        for user_text, got_ids in zip(cases, encoded_batch):
            expected_ids = tok.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            self.assertEqual(got_ids, expected_ids, msg=f"Mismatch for {user_text!r}")

        # Lightweight tokenizer stub without __call__ falls back cleanly to .encode().
        stub_tok = _EncodeOnlyQwen3Tokenizer()
        compiled_stub = CompiledChatTemplate(stub_tok, sys_prompt)
        self.assertTrue(compiled_stub.use_fast_splice)
        self.assertEqual(compiled_stub.encode_batch(cases), encoded_batch)

        # Non-Qwen3 tokenizer fails splice parity and delegates to apply_chat_template.
        custom_tok = _MockQwen3BPETokenizer(custom_template=True)
        compiled_custom = CompiledChatTemplate(custom_tok, sys_prompt)
        self.assertFalse(compiled_custom.use_fast_splice)
        custom_out = compiled_custom.encode_batch(cases[:3])
        for user_text, got_ids in zip(cases[:3], custom_out):
            expected_ids = custom_tok.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            self.assertEqual(got_ids, expected_ids)

        # _extract_token_ids supports list, tuple, Mapping, and BatchEncoding-like objects.
        class _FakeBatchEncoding:
            def __init__(self, input_ids: list[int]) -> None:
                self.input_ids = input_ids

        self.assertEqual(_extract_token_ids([1, 2, 3]), [1, 2, 3])
        self.assertEqual(_extract_token_ids((4, 5)), [4, 5])
        self.assertEqual(_extract_token_ids({"input_ids": [6, 7]}), [6, 7])
        self.assertEqual(_extract_token_ids(_FakeBatchEncoding([8, 9])), [8, 9])
        with self.assertRaises(TypeError):
            _extract_token_ids([True, 1])
        with self.assertRaises(TypeError):
            _extract_token_ids("not_ids")

    def test_compiled_chat_template_fallback_preserves_non_thinking_on_type_error(self) -> None:
        class _LegacyNoThinkingArgTokenizer:
            def __init__(self) -> None:
                self.template_calls: list[dict[str, Any]] = []
                self.encoded_texts: list[str] = []

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> Any:
                # Rejects enable_thinking via signature and omits <think></think> if called directly.
                self.template_calls.append(
                    {"tokenize": tokenize, "add_generation_prompt": add_generation_prompt}
                )
                rendered = (
                    f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
                    f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                return [ord(ch) for ch in rendered] if tokenize else rendered

            def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
                self.encoded_texts.append(text)
                return [ord(ch) for ch in text]

        tok = _LegacyNoThinkingArgTokenizer()
        compiled = CompiledChatTemplate(tok, CITATION_SYSTEM_PROMPT)
        self.assertFalse(compiled.use_fast_splice)

        encoded = compiled.encode_batch(["Smith, J. (2024). Title."])
        self.assertEqual(tok.template_calls, [])
        self.assertEqual(len(encoded), 1)
        decoded = "".join(chr(i) for i in encoded[0])
        self.assertTrue(decoded.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertIn("Smith, J. (2024). Title.", decoded)

    def test_format_qwen3_chat_prompts_batch_and_orjson_fallback(self) -> None:
        self.assertEqual(format_qwen3_chat_prompts_batch("SYS", []), [])
        items = ["first citation", "second citation", "\n  third citation"]
        direct = format_qwen3_chat_prompts_batch("SYS", items)
        self.assertEqual(direct, [format_qwen3_chat_prompt("SYS", u) for u in items])

        tok = _DummyTokenizer()
        batched_qwen = format_qwen3_chat_prompts_batch("SYS", items, tokenizer=tok)
        self.assertEqual(batched_qwen, direct)
        self.assertEqual(len(tok.calls), 1)

        custom_tok = _MockQwen3BPETokenizer(custom_template=True)
        batched_custom = format_qwen3_chat_prompts_batch("SYS", items, tokenizer=custom_tok)
        self.assertEqual(
            batched_custom,
            [format_qwen3_chat_prompt("SYS", u, tokenizer=custom_tok) for u in items],
        )
        self.assertEqual(custom_tok.apply_calls, len(items) * 2)

        # Optional orjson fast path falls back to stdlib json.loads before fence stripping.
        valid_cit = {
            "authors": [{"surname": "Smith", "given_names": "J."}],
            "collab": None,
            "article_title": "Test",
            "source": "Journal",
            "year": "2024",
            "volume": None,
            "issue": None,
            "fpage": None,
            "lpage": None,
            "doi": None,
            "pmid": None,
            "publication_type": "journal",
        }
        raw_valid = json.dumps(valid_cit)
        orjson_calls: list[str] = []

        class _WorkingOrjson:
            @staticmethod
            def loads(s: str) -> Any:
                orjson_calls.append(s)
                return json.loads(s)

        with patch.object(prompts_mod, "_orjson", _WorkingOrjson):
            parsed, ok, errs = parse_citation_json(raw_valid)
            self.assertTrue(ok)
            self.assertEqual(errs, [])
            self.assertEqual(parsed, valid_cit)
            self.assertEqual(len(orjson_calls), 1)

        class _StrictFailingOrjson:
            @staticmethod
            def loads(_s: str) -> Any:
                raise ValueError("strict orjson rejected input")

        with patch.object(prompts_mod, "_orjson", _StrictFailingOrjson):
            # Valid stdlib JSON (including NaN or normal dict) must succeed via json.loads fallback.
            parsed_raw, ok_raw, errs_raw = parse_citation_json(raw_valid)
            self.assertTrue(ok_raw)
            self.assertEqual(errs_raw, [])
            self.assertEqual(parsed_raw, valid_cit)

            parsed_nan, nan_errs = prompts_mod._decode_json_object('{"val": NaN}')
            self.assertIsNotNone(parsed_nan)
            self.assertEqual(nan_errs, [])

            wrapped = f"<think>thought</think>\n```json\n{raw_valid}\n```"
            parsed_w, ok_w, errs_w = parse_citation_json(wrapped)
            self.assertTrue(ok_w)
            self.assertEqual(errs_w, [])
            self.assertEqual(parsed_w, valid_cit)

    def test_pigeonhole_validators_exact_parity_with_recursive_schema(self) -> None:
        citation_schema_copy = copy.deepcopy(CITATION_JSON_SCHEMA)
        seg_schema_copy = copy.deepcopy(SEGMENTATION_JSON_SCHEMA)

        base_cit: dict[str, Any] = {
            "authors": [{"surname": "Coffey", "given_names": "Amanda"}],
            "collab": None,
            "article_title": "Ethnographic Methods",
            "source": "Qualitative Journal",
            "year": "1999",
            "volume": "12",
            "issue": "3",
            "fpage": "10",
            "lpage": "25",
            "doi": "10.1000/test",
            "pmid": None,
            "publication_type": "journal",
        }

        citation_cases: list[Any] = [
            base_cit,
            dict(base_cit, authors=[], article_title=None, source=None, year=None),
            *(dict(base_cit, publication_type=pt) for pt in PUBLICATION_TYPES),
            dict(base_cit, publication_type="blog_post"),
            dict(base_cit, publication_type=None),
            dict(base_cit, publication_type=123),
            {k: v for k, v in base_cit.items() if k != "pmid"},
            dict(base_cit, extra_field="unexpected"),
            {**{k: v for k, v in base_cit.items() if k != "pmid"}, "extra_field": None},
            dict(base_cit, authors=None),
            dict(base_cit, authors="Coffey"),
            dict(base_cit, authors=[{"surname": "Coffey"}]),
            dict(base_cit, authors=[{"surname": "Coffey", "given_names": "A", "extra": "x"}]),
            dict(base_cit, authors=[{"surname": "Coffey", "given_names": None}]),
            dict(base_cit, authors=[{"surname": 123, "given_names": "A"}]),
            dict(base_cit, authors=["Coffey"]),
            dict(base_cit, year=1999),
            dict(base_cit, year=True),
            dict(base_cit, doi=False),
            dict(base_cit, volume=[]),
            None,
            [],
            "raw_string",
        ]
        for case in citation_cases:
            recursive_errs = validate_json_schema_value(case, citation_schema_copy)
            fast_errs = validate_json_schema_value(case, CITATION_JSON_SCHEMA)
            self.assertEqual(fast_errs, recursive_errs, msg=f"Error mismatch for {case!r}")
            self.assertEqual(
                _is_valid_citation_dict(case),
                len(recursive_errs) == 0,
                msg=f"Validity mismatch for {case!r}",
            )

        seg_cases: list[Any] = [
            {"start": 0, "end": 10, "ref_starts": [0, 3, 7]},
            {"start": None, "end": None, "ref_starts": []},
            {"start": True, "end": 10, "ref_starts": [1]},
            {"start": False, "end": 10, "ref_starts": [0]},
            {"start": 0, "end": True, "ref_starts": [0]},
            {"start": 0, "end": False, "ref_starts": [0]},
            {"start": 0, "end": 10, "ref_starts": [True]},
            {"start": 0, "end": 10, "ref_starts": [0, False]},
            {"start": 1.0, "end": 10, "ref_starts": [1]},
            {"start": "0", "end": 10, "ref_starts": [0]},
            {"start": 0, "end": 10, "ref_starts": ["0"]},
            {"start": 0, "end": 10},
            {"start": 0, "end": 10, "ref_starts": [], "extra": 1},
            {"start": 0, "ref_starts": [], "extra": 1},
            {"start": 0, "end": 10, "ref_starts": None},
            {"start": 0, "end": 10, "ref_starts": (0, 2)},
            None,
            [],
        ]
        for case in seg_cases:
            recursive_errs = validate_json_schema_value(case, seg_schema_copy)
            fast_errs = validate_json_schema_value(case, SEGMENTATION_JSON_SCHEMA)
            self.assertEqual(fast_errs, recursive_errs, msg=f"Error mismatch for {case!r}")
            self.assertEqual(
                _is_valid_segmentation_dict(case),
                len(recursive_errs) == 0,
                msg=f"Validity mismatch for {case!r}",
            )


if __name__ == "__main__":
    unittest.main()
