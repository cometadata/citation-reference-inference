"""Tests for PyMuPDF block extraction, 30-block sliding windows, stitching, and pre-splitting."""

from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import re
import sys
import tempfile
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.pdf_blocks import (
    PROMPT_OVERHEAD_TOKENS,
    VisualBlock,
    _estimate_body_tokens,
    _extract_back_matter_task,
    build_sliding_windows,
    build_sliding_windows_with_text,
    estimate_tokens,
    extract_back_matter_blocks,
    extract_reference_strings_from_blocks,
    format_numbered_blocks,
    is_running_header,
    presplit_merged_reference,
    stitch_window_segmentations,
)

WORKSPACE_EVAL_DIR = (
    REPO_ROOT.parent / "data" / "multilingual-ojs-citation-parsing-eval" / "data"
)


class TestSlidingWindowsAndStitching(unittest.TestCase):
    def test_short_document_single_pass(self) -> None:
        blocks = [
            VisualBlock(index=i, page=0, bbox=(0.0, float(i * 12), 400.0, float(i * 12 + 10)), text=f"Block {i} sample text.")
            for i in range(25)
        ]
        windows = build_sliding_windows(blocks, max_window_tokens=14500, overlap_blocks=30)
        self.assertEqual(len(windows), 1)
        self.assertEqual(len(windows[0]), 25)

    def test_monograph_25k_token_450_block_sliding_window_and_stitching(self) -> None:
        # Simulate a 450-block, ~25k-token monograph with body [0..209], references [210..419], backmatter [420..449].
        blocks: list[VisualBlock] = []
        gold_ref_starts: list[int] = []
        for idx in range(450):
            if idx < 210:
                text = (
                    f"Monograph section discussion paragraph {idx}. "
                    "Empirical archival analysis across regional datasets demonstrates consistent variance "
                    "estimates under cross-institutional stratification and longitudinal cohort modeling."
                )
            elif idx < 420:
                if (idx - 210) % 2 == 0:
                    gold_ref_starts.append(idx)
                    ref_num = (idx - 210) // 2 + 1
                    text = (
                        f"[{ref_num}] Author{ref_num}, A. B., & Coauthor{ref_num}, C. ({1990 + (ref_num % 34)}). "
                        f"Extended bibliographic study number {ref_num} on multilingual reference extraction."
                    )
                else:
                    text = (
                        "International Journal of Scholarly Metadata and Archival Informatics, "
                        f"Vol. {10 + (idx % 40)}, pp. {100 + idx}-{118 + idx}. "
                        f"https://doi.org/10.1234/monograph.ref.{idx}"
                    )
            else:
                text = (
                    f"Appendix note {idx}: Supplementary archival documentation and institutional "
                    "funding acknowledgements for the monograph series."
                )
            blocks.append(VisualBlock(index=idx, page=idx // 12, bbox=(50.0, 10.0, 520.0, 40.0), text=text))

        full_est = estimate_tokens(format_numbered_blocks(blocks))
        self.assertGreater(full_est, 20000)

        windows = build_sliding_windows(blocks, max_window_tokens=14500, overlap_blocks=30)
        self.assertGreaterEqual(len(windows), 2)

        # Verify every window respects token ceiling and adjacent windows overlap by 30 blocks.
        covered: set[int] = set()
        for w_idx, win in enumerate(windows):
            self.assertLessEqual(estimate_tokens(format_numbered_blocks(win)), 14500)
            covered.update(b.index for b in win)
            if w_idx > 0:
                prev_win = windows[w_idx - 1]
                overlap_count = prev_win[-1].index - win[0].index + 1
                self.assertEqual(overlap_count, 30)
        self.assertEqual(covered, set(range(450)))

        # Simulate per-window model predictions including a realistic dangling fragment at Window 1's local index 0.
        gold_start = 210
        gold_end = 419
        gold_set = set(gold_ref_starts)
        window_preds: list[dict[str, object]] = []
        for w_idx, win in enumerate(windows):
            local_in_span = [l_i for l_i, blk in enumerate(win) if gold_start <= blk.index <= gold_end]
            if not local_in_span:
                window_preds.append({"start": None, "end": None, "ref_starts": []})
                continue
            local_refs = [l_i for l_i, blk in enumerate(win) if blk.index in gold_set]
            # Inject a spurious dangling continuation start at the leading edge of an overlap window.
            if w_idx >= 1 and win[0].index > gold_start:
                spurious_local = 0 if win[0].index not in gold_set else 1
                if spurious_local < len(win) and win[spurious_local].index not in gold_set:
                    local_refs = [spurious_local] + local_refs
            window_preds.append(
                {
                    "start": local_in_span[0],
                    "end": local_in_span[-1],
                    "ref_starts": sorted(set(local_refs)),
                }
            )

        stitched = stitch_window_segmentations(windows, window_preds)
        self.assertEqual(stitched["start"], gold_start)
        self.assertEqual(stitched["end"], gold_end)
        self.assertEqual(stitched["ref_starts"], gold_ref_starts)

    def test_giant_single_block_makes_forward_progress(self) -> None:
        huge = "word " * 8000
        blocks = [
            VisualBlock(index=0, page=0, bbox=(0.0, 0.0, 100.0, 100.0), text=huge),
            VisualBlock(index=1, page=1, bbox=(0.0, 0.0, 100.0, 100.0), text="Short tail block."),
        ]
        windows = build_sliding_windows(blocks, max_window_tokens=2000, overlap_blocks=30)
        self.assertEqual(len(windows), 2)
        self.assertEqual([w[0].index for w in windows], [0, 1])
        for win in windows:
            self.assertLessEqual(estimate_tokens(format_numbered_blocks(win)), 2000)

    def test_oversized_mid_document_block_avoids_subset_explosion_and_caps_prompt(self) -> None:
        giant_text = "word " * 15000
        blocks = [
            VisualBlock(
                index=i,
                page=i // 10,
                bbox=(0.0, 0.0, 500.0, 20.0),
                text=giant_text if i == 40 else f"Normal block {i} with scholarly citation text.",
            )
            for i in range(60)
        ]
        windows = build_sliding_windows(blocks, max_window_tokens=14500, overlap_blocks=30)
        self.assertEqual(len(windows), 3)
        end_indices = [win[-1].index for win in windows]
        self.assertEqual(end_indices, [39, 40, 59])
        for i in range(1, len(end_indices)):
            self.assertGreater(end_indices[i], end_indices[i - 1])
        for win in windows:
            self.assertLessEqual(estimate_tokens(format_numbered_blocks(win)), 14500)
        # Original VisualBlock.text remains untouched for downstream extraction.
        self.assertEqual(blocks[40].text, giant_text)

    def test_qwen3_digit_dense_bibliography_token_estimation(self) -> None:
        dense = "[123] 2021, 14(2): 101-118. 10.1016/2021.101118" * 200
        digit_count = sum(ch.isdigit() for ch in dense)
        self.assertGreaterEqual(estimate_tokens(dense), digit_count + PROMPT_OVERHEAD_TOKENS)

    def test_stitch_window_segmentations_preserves_tail_continuation_past_cutoff(self) -> None:
        all_blocks = [
            VisualBlock(index=i, page=i // 15, bbox=(0.0, 0.0, 500.0, 20.0), text=f"Block {i}")
            for i in range(450)
        ]
        win0 = all_blocks[0:250]
        win1 = all_blocks[220:450]
        # Overlap is [220..249], midpoint cutoff is (220 + 249) // 2 == 234.
        # A 3-block reference starts at 234 and wraps through 236, while Window 1 misses 235..236.
        pred0 = {"start": 210, "end": 236, "ref_starts": [210, 234]}
        pred1 = {"start": 0, "end": 14, "ref_starts": [0, 14]}  # global [220..234]
        stitched = stitch_window_segmentations([win0, win1], [pred0, pred1])
        self.assertEqual(stitched["start"], 210)
        self.assertGreaterEqual(stitched["end"], 236)
        self.assertEqual(stitched["ref_starts"], [210, 234])

    def test_estimate_body_tokens_bytes_translate_parity_and_visual_block_slots(self) -> None:
        blk = VisualBlock(0, 1, (1.0, 2.0, 3.0, 4.0), "Sample text")
        self.assertTrue(hasattr(VisualBlock, "__slots__"))
        self.assertFalse(hasattr(blk, "__dict__"))
        self.assertEqual(pickle.loads(pickle.dumps(blk)), blk)

        ref_punct_re = re.compile(r"[\n\r!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")

        def _ref_estimate(text: str) -> int:
            if not text:
                return 0
            utf8_len = len(text.encode("utf-8"))
            if utf8_len == len(text):
                ascii_text = text
                non_ascii_bytes = 0
            else:
                ascii_text = text.encode("ascii", "ignore").decode("ascii")
                non_ascii_bytes = utf8_len - len(ascii_text)
            ascii_digits = sum(ascii_text.count(d) for d in "0123456789")
            ascii_punct_or_nl = len(ascii_text) - len(ref_punct_re.sub("", ascii_text))
            ascii_other = max(0, len(ascii_text) - ascii_digits - ascii_punct_or_nl)
            qwen_est = int(
                math.ceil(
                    ascii_digits * 1.0
                    + ascii_punct_or_nl * 0.75
                    + ascii_other * 0.28
                    + non_ascii_bytes * 0.55
                )
            )
            return max(len(text) // 3, int(utf8_len * 0.36), qwen_est)

        samples = [
            "",
            "Plain ASCII academic citation text with spaces and\ttabs.",
            "0123456789 2024(12): 101-118. https://doi.org/10.1000/xyz_99",
            "\n\r!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
            "\u4e2d\u6587\u53c2\u8003\u6587\u732e [1] \u738b\u5c0f\u660e (2023). \u81ea\u7136\u8bed\u8a00\u5904\u7406\u7814\u7a76, 12(3): 45-59.",
            "\u0421\u043f\u0438\u0441\u043e\u043a \u043b\u0438\u0442\u0435\u0440\u0430\u0442\u0443\u0440\u044b: \u0418\u0432\u0430\u043d\u043e\u0432 \u0410.\u0412. (2020) \u0422. 2, \u0421. 15-28.",
            "\u0627\u0644\u0645\u0631\u0627\u062c\u0639: \u0623\u062d\u0645\u062f \u0639\u0644\u064a (2021). \u062f\u0631\u0627\u0633\u0629 \u0639\u0644\u0645\u064a\u0629 \u0631\u0642\u0645 42.",
            "Mixed \u0393\u03bd\u03ce\u03c3\u03b5\u03b9\u03c2 \u53c2\u8003\u6587\u732e \ucc38\uace0\ubb38\ud5cc \U0001f4da [99] 10.1234/test-2025\r\nNext line!",
        ]
        for text in samples:
            self.assertEqual(
                _estimate_body_tokens(text),
                _ref_estimate(text),
                msg=f"Mismatch on sample: {text!r}",
            )

    def test_build_sliding_windows_with_text_parity_and_batch_tokenizer(self) -> None:
        self.assertEqual(build_sliding_windows_with_text([]), ([], []))

        short_blocks = [
            VisualBlock(i, 0, (0.0, float(i * 10), 400.0, float(i * 10 + 8)), f"Short block {i}.")
            for i in range(6)
        ]
        s_wins, s_texts = build_sliding_windows_with_text(short_blocks, max_window_tokens=14500)
        self.assertEqual(s_wins, build_sliding_windows(short_blocks, max_window_tokens=14500))
        self.assertEqual(s_texts, [format_numbered_blocks(w) for w in s_wins])

        long_blocks = [
            VisualBlock(
                i,
                i // 5,
                (0.0, 0.0, 500.0, 20.0),
                f"[{i}] Author{i}, A. (2022). Extended bibliography record number {i} with doi 10.1000/r.{i}.",
            )
            for i in range(60)
        ]
        m_wins, m_texts = build_sliding_windows_with_text(
            long_blocks,
            max_window_tokens=600,
            overlap_blocks=5,
        )
        self.assertGreater(len(m_wins), 1)
        self.assertEqual(m_wins, build_sliding_windows(long_blocks, max_window_tokens=600, overlap_blocks=5))
        self.assertEqual(m_texts, [format_numbered_blocks(w) for w in m_wins])

        class _BatchTokenizer:
            def __init__(self) -> None:
                self.batch_calls: list[int] = []

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return list(range(max(1, len(text) // 2)))

            def __call__(
                self,
                texts: list[str],
                *,
                add_special_tokens: bool = False,
                return_attention_mask: bool = False,
            ) -> dict[str, list[list[int]]]:
                self.batch_calls.append(len(texts))
                return {"input_ids": [self.encode(t) for t in texts]}

        tok = _BatchTokenizer()
        tok_wins, tok_texts = build_sliding_windows_with_text(
            long_blocks,
            max_window_tokens=600,
            overlap_blocks=5,
            tokenizer=tok,
        )
        self.assertEqual(tok.batch_calls, [len(long_blocks)])
        self.assertGreater(len(tok_wins), 1)
        self.assertEqual(tok_texts, [format_numbered_blocks(w) for w in tok_wins])

        class _BrokenCallableTokenizer:
            def encode(self, text: str) -> list[int]:
                return list(range(max(1, len(text) // 2)))

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                raise TypeError("batch call unsupported")

        fb_wins, fb_texts = build_sliding_windows_with_text(
            long_blocks,
            max_window_tokens=600,
            overlap_blocks=5,
            tokenizer=_BrokenCallableTokenizer(),
        )
        self.assertEqual(fb_wins, tok_wins)
        self.assertEqual(fb_texts, tok_texts)


class TestBlockMergingAndPresplitting(unittest.TestCase):
    def test_wrapped_blocks_hyphenation_and_running_header_filtering(self) -> None:
        blocks = [
            VisualBlock(index=0, page=0, bbox=(0.0, 0.0, 500.0, 20.0), text="References"),
            VisualBlock(index=1, page=0, bbox=(0.0, 20.0, 500.0, 40.0), text="[1] Smith, J. (2020). Applied metho-"),
            VisualBlock(index=2, page=0, bbox=(0.0, 40.0, 500.0, 60.0), text="42"),
            VisualBlock(index=3, page=1, bbox=(0.0, 10.0, 500.0, 30.0), text="Journal of Science | Vol. 12 | p. 43"),
            VisualBlock(index=4, page=1, bbox=(0.0, 30.0, 500.0, 50.0), text="dology for citations. J. Sci., 12, 100-"),
            VisualBlock(index=5, page=1, bbox=(0.0, 50.0, 500.0, 70.0), text="115."),
            VisualBlock(index=6, page=1, bbox=(0.0, 70.0, 500.0, 90.0), text="Page 44"),  # Legitimate single-block ref start must not be stripped.
            VisualBlock(index=7, page=1, bbox=(0.0, 90.0, 500.0, 110.0), text="[2] Coffey Amanda (1999) The Ethnographic Self. London: Sage."),
        ]
        seg = {"start": 1, "end": 7, "ref_starts": [1, 6, 7]}
        refs = extract_reference_strings_from_blocks(blocks, seg, skip_running_headers=True)
        self.assertEqual(len(refs), 3)
        self.assertEqual(
            refs[0]["raw_citation"],
            "[1] Smith, J. (2020). Applied methodology for citations. J. Sci., 12, 100-115.",
        )
        self.assertEqual(refs[0]["block_start"], 1)
        self.assertEqual(refs[0]["block_end"], 5)
        self.assertEqual(refs[1]["raw_citation"], "Page 44")
        self.assertEqual(
            refs[2]["raw_citation"],
            "[2] Coffey Amanda (1999) The Ethnographic Self. London: Sage.",
        )

    def test_intra_block_line_wraps_compounds_urls_and_strict_running_headers(self) -> None:
        self.assertFalse(is_running_header("XML"))
        self.assertFalse(is_running_header("LLM"))
        self.assertFalse(is_running_header("CLI"))
        self.assertFalse(is_running_header("Civil"))
        self.assertFalse(is_running_header("vivid"))
        self.assertFalse(is_running_header("pp. 120"))
        self.assertTrue(is_running_header("42"))
        self.assertTrue(is_running_header("xii"))
        self.assertTrue(is_running_header("Journal | Vol. 12 | p. 43"))

        blocks = [
            VisualBlock(
                index=0,
                page=0,
                bbox=(0.0, 0.0, 500.0, 60.0),
                text=(
                    "[1] Smith, J. (2020). Applied metho-\n"
                    "dology for self-\nattention and p-\nvalue in cross-\nlingual NLP.\n"
                    "https://doi.org/10.1016/\nj.joi.2020.101"
                ),
            ),
            VisualBlock(index=1, page=0, bbox=(0.0, 60.0, 500.0, 80.0), text="[2] Doe, A. (2021). Study on"),
            VisualBlock(index=2, page=0, bbox=(0.0, 80.0, 500.0, 100.0), text="XML"),
            VisualBlock(index=3, page=0, bbox=(0.0, 100.0, 500.0, 120.0), text="Civil"),
            VisualBlock(index=4, page=0, bbox=(0.0, 120.0, 500.0, 140.0), text="pp. 120"),
            VisualBlock(index=5, page=0, bbox=(0.0, 140.0, 500.0, 160.0), text="J. Sci., 12, 100-"),
            VisualBlock(index=6, page=0, bbox=(0.0, 160.0, 500.0, 180.0), text="115"),
            VisualBlock(index=7, page=0, bbox=(0.0, 180.0, 500.0, 200.0), text="https://doi.org/10.1016/"),
            VisualBlock(index=8, page=0, bbox=(0.0, 200.0, 500.0, 220.0), text="j.joi.2020.102"),
        ]
        seg = {"start": 0, "end": 8, "ref_starts": [0, 1]}
        refs = extract_reference_strings_from_blocks(blocks, seg, skip_running_headers=True)
        self.assertEqual(len(refs), 2)
        self.assertIn("Applied methodology", refs[0]["raw_citation"])
        self.assertIn("self-attention", refs[0]["raw_citation"])
        self.assertIn("p-value", refs[0]["raw_citation"])
        self.assertIn("cross-lingual", refs[0]["raw_citation"])
        self.assertIn("https://doi.org/10.1016/j.joi.2020.101", refs[0]["raw_citation"])

        self.assertIn("XML", refs[1]["raw_citation"])
        self.assertIn("Civil", refs[1]["raw_citation"])
        self.assertIn("pp. 120", refs[1]["raw_citation"])
        self.assertIn("100-115", refs[1]["raw_citation"])
        self.assertIn("https://doi.org/10.1016/j.joi.2020.102", refs[1]["raw_citation"])

    def test_presplit_merged_reference_preserves_singles_and_splits_merged(self) -> None:
        singles = [
            "Smith, J. (2020). Analysis of systems. Journal of Science, 12(3), 45-67. https://doi.org/10.1234/js.2020.12",
            "Wallerstein, I. (2017b). France: Anyone but Le Pen? Commentary No. 448, May 1. Pobrane z: https://www.iwallerstein.com/france-anyone-but-lepen/",
            "Coffey Amanda (1999) The Ethnographic Self. London: Sage.",
        ]
        for cit in singles:
            self.assertEqual(presplit_merged_reference(cit), [cit])

        merged_newline = (
            "1. Smith, A. (2020). First study title. Journal of Research, 10(2), 1-14.\n"
            "2. Jones, B. (2021). Second study title. Journal of Research, 11(1), 15-29."
        )
        self.assertEqual(len(presplit_merged_reference(merged_newline)), 2)

        merged_brackets = (
            "[1] Smith, A. (2020). First study title. https://doi.org/10.1000/abc.1 "
            "[2] Jones, B. (2021). Second study title. https://doi.org/10.1000/abc.2"
        )
        parts_b = presplit_merged_reference(merged_brackets)
        self.assertEqual(len(parts_b), 2)
        self.assertTrue(parts_b[0].startswith("[1]"))
        self.assertTrue(parts_b[1].startswith("[2]"))

        merged_doi_dot = (
            "Smith, A. (2020). First study title. https://doi.org/10.1000/abc.1 "
            "2. Jones, B. (2021). Second study title. Journal of Data, 8, 22-35."
        )
        parts_d = presplit_merged_reference(merged_doi_dot)
        self.assertEqual(len(parts_d), 2)
        self.assertTrue(parts_d[1].startswith("2. Jones"))

        merged_seq_dot = (
            "1. Smith, A. (2020). First study title. J. Sci., 10, 1-10. "
            "2. Jones, B. (2021). Second study title. J. Sci., 11, 11-20."
        )
        parts_s = presplit_merged_reference(merged_seq_dot)
        self.assertEqual(len(parts_s), 2)
        self.assertTrue(parts_s[1].startswith("2. Jones"))

    def test_presplit_multilingual_single_guards_and_nobiliary_particles(self) -> None:
        protected_singles = [
            "1. \u041a\u044b\u0437\u043b\u0430\u0441\u043e\u0432 \u041b.\u0420. \u0410\u0440\u0445\u0435\u043e\u043b\u043e\u0433\u0438\u0447\u0435\u0441\u043a\u0438\u0435 \u0438\u0441\u0441\u043b\u0435\u0434\u043e\u0432\u0430\u043d\u0438\u044f \u043d\u0430 \u0433\u043e\u0440\u043e\u0434\u0438\u0449\u0435 \u0410\u043a-\u0411\u0435\u0448\u0438\u043c \u0432 1953-1954 \u0433\u0433. // \u0422\u041a\u0410\u042d\u042d, \u0422. 2. \u041c\u043e\u0441\u043a\u0432\u0430, 1959. - \u0421.155-227.",
            "1. M\u00fcller, H. (2019). Einf\u00fchrung in die Rechtswissenschaft. 2. Auflage. Berlin: Springer.",
            "1. Garc\u00eda, M. (2018). Manual de derecho civil. 2. Ed. Madrid: Tecnos.",
            "World Health Organization (2021). Global report. https://www.who.int/report.pdf (202) Accessed 10 May 2022.",
            "Smith, J. (2020). Study on (1) alpha receptors.\n(2) beta receptors in mice. J. Biol., 15, 1-9.",
        ]
        for cit in protected_singles:
            self.assertEqual(len(presplit_merged_reference(cit)), 1, msg=f"False split on: {cit}")

        merged_nobiliary = (
            "27. Previous Author, A. (2015). Study title. Small, 11, 100-110. Available from: "
            "10.1002/smll.201502309 28. van Dijken BRJ, van Laar PJ, Holtman GA, van der Hoorn A. "
            "Diagnostic accuracy of magnetic resonance imaging techniques. Eur Radiol. 2017."
        )
        parts_nob = presplit_merged_reference(merged_nobiliary)
        self.assertEqual(len(parts_nob), 2)
        self.assertTrue(parts_nob[1].startswith("28. van Dijken"))

        if (WORKSPACE_EVAL_DIR / "ojs_test.jsonl").is_file():
            for split_name in ("ojs_test.jsonl", "pmc_test.jsonl", "ojs_train.jsonl"):
                split_path = WORKSPACE_EVAL_DIR / split_name
                if not split_path.is_file():
                    continue
                false_splits: list[str] = []
                with split_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        raw = str(row["raw_citation"])
                        if len(presplit_merged_reference(raw)) != 1:
                            false_splits.append(f"{split_name}:{row.get('id')}")
                self.assertEqual(false_splits, [], msg=f"False splits in {split_name}: {false_splits[:5]}")

    def test_pymupdf_extract_back_matter_blocks_if_installed(self) -> None:
        try:
            import fitz  # type: ignore
        except ImportError:
            self.skipTest("PyMuPDF (fitz) not installed")

        # 1-page PDF must still be included.
        doc1 = fitz.open()
        p0 = doc1.new_page()
        p0.insert_text((72, 72), "References\n[1] Smith, J. (2021). Single page paper.")
        pdf1_bytes = doc1.tobytes()
        doc1.close()

        blocks1 = extract_back_matter_blocks(pdf1_bytes, back_fraction=0.65)
        self.assertGreaterEqual(len(blocks1), 1)
        self.assertEqual(blocks1[0].index, 0)
        self.assertEqual(blocks1[0].page, 0)

        # 4-page PDF with back_fraction=0.5 should start at page 2 (0-based).
        doc4 = fitz.open()
        for idx in range(4):
            pg = doc4.new_page()
            pg.insert_text((72, 72), f"Page {idx} content block.")
        pdf4_bytes = doc4.tobytes()
        doc4.close()

        blocks4 = extract_back_matter_blocks(pdf4_bytes, back_fraction=0.5)
        self.assertEqual([b.page for b in blocks4], [2, 3])
        self.assertEqual([b.index for b in blocks4], [0, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_file = Path(tmpdir) / "task.pdf"
            pdf_file.write_bytes(pdf4_bytes)
            task_blocks = _extract_back_matter_task((str(pdf_file), 0.5))
            self.assertEqual(task_blocks, blocks4)


if __name__ == "__main__":
    unittest.main()
