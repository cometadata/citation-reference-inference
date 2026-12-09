"""Reference segmentation scorer and self-contained multilingual synthetic benchmark builder."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any, Mapping, Sequence

from ..pdf_blocks import VisualBlock, estimate_tokens, format_numbered_blocks
from ..prompts import parse_segmentation_json

SCRIPT_STRATA: tuple[str, ...] = (
    "ascii_latin",
    "extended_latin",
    "cyrillic",
    "arabic",
    "cjk",
    "other_non_latin",
)

_FALLBACK_CITATIONS: dict[str, tuple[str, ...]] = {
    "ascii_latin": (
        "Smith, J. A., & Patel, R. (2021). Longitudinal variance in open scholarly metadata. Journal of Informetrics, 15(2), 101-118. https://doi.org/10.1016/j.joi.2021.101118",
        "Anderson, K., Miller, T., & Cho, S. (2019). Reference parsing benchmarks across academic disciplines. Scientometrics, 120(3), 412-429.",
        "Brown, L. (2018). Digital Archival Infrastructure. Cambridge University Press.",
    ),
    "extended_latin": (
        "Garc\u00eda, M., & L\u00f3pez, P. (2020). Evaluaci\u00f3n bibliom\u00e9trica en revistas iberoamericanas. Revista Espa\u00f1ola de Documentaci\u00f3n Cient\u00edfica, 43(1), 15-28.",
        "M\u00fcller, H., & Schr\u00f6der, K. (2022). Automatische Extraktion von Literaturverzeichnissen. Information Wissenschaft & Praxis, 73(4), 210-222.",
        "Silva, A. C., & Oliveira, R. (2019). Padr\u00f5es de cita\u00e7\u00e3o em peri\u00f3dicos de acesso aberto. Perspectivas em Ci\u00eancia da Informa\u00e7\u00e3o, 24(2), 88-104.",
    ),
    "cyrillic": (
        "\u0418\u0432\u0430\u043d\u043e\u0432 \u0410.\u0412., \u0421\u043c\u0438\u0440\u043d\u043e\u0432 \u041f.\u041d. (2021). \u0410\u0432\u0442\u043e\u043c\u0430\u0442\u0438\u0447\u0435\u0441\u043a\u0438\u0439 \u0430\u043d\u0430\u043b\u0438\u0437 \u0441\u043f\u0438\u0441\u043a\u043e\u0432 \u043b\u0438\u0442\u0435\u0440\u0430\u0442\u0443\u0440\u044b. \u041d\u0430\u0443\u0447\u043d\u043e-\u0442\u0435\u0445\u043d\u0438\u0447\u0435\u0441\u043a\u0430\u044f \u0438\u043d\u0444\u043e\u0440\u043c\u0430\u0446\u0438\u044f, 12(4), 34-45.",
        "\u041f\u0435\u0442\u0440\u043e\u0432\u0430 \u0415.\u0421. (2019). \u0421\u0442\u0440\u0443\u043a\u0442\u0443\u0440\u0438\u0440\u043e\u0432\u0430\u043d\u0438\u0435 \u0431\u0438\u0431\u043b\u0438\u043e\u0433\u0440\u0430\u0444\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u043c\u0435\u0442\u0430\u0434\u0430\u043d\u043d\u044b\u0445. \u0412\u0435\u0441\u0442\u043d\u0438\u043a \u0438\u043d\u0444\u043e\u0440\u043c\u0430\u0442\u0438\u043a\u0438, 8(2), 71-82.",
    ),
    "arabic": (
        "\u0627\u0644\u062d\u0633\u0646\u060c \u0645\u062d\u0645\u062f. (2020). \u062a\u062d\u0644\u064a\u0644 \u0627\u0644\u0627\u0633\u062a\u0634\u0647\u0627\u062f\u0627\u062a \u0627\u0644\u0645\u0631\u062c\u0639\u064a\u0629 \u0641\u064a \u0627\u0644\u062f\u0648\u0631\u064a\u0627\u062a \u0627\u0644\u0639\u0631\u0628\u064a\u0629. \u0645\u062c\u0644\u0629 \u062f\u0631\u0627\u0633\u0627\u062a \u0627\u0644\u0645\u0639\u0644\u0648\u0645\u0627\u062a\u060c 14(2)\u060c 45-62.",
        "\u0645\u0646\u0635\u0648\u0631\u060c \u0633\u0627\u0631\u0629. (2021). \u0645\u0639\u0627\u064a\u064a\u0631 \u0627\u0644\u0641\u0647\u0631\u0633\u0629 \u0627\u0644\u0631\u0642\u0645\u064a\u0629 \u0644\u0644\u0645\u062c\u0644\u0627\u062a \u0627\u0644\u0639\u0644\u0645\u064a\u0629. \u0627\u0644\u0645\u062c\u0644\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0644\u0644\u0645\u0643\u062a\u0628\u0627\u062a\u060c 19(1)\u060c 11-29.",
    ),
    "cjk": (
        "\u738b\u660e, \u674e\u534e. (2021). \u5b66\u672f\u6587\u732e\u53c2\u8003\u6587\u732e\u81ea\u52a8\u89e3\u6790\u65b9\u6cd5\u7814\u7a76. \u60c5\u62a5\u5b66\u62a5, 40(5), 512-523.",
        "\u5f20\u4f1f, \u9648\u6d9b. (2020). \u591a\u8bed\u79cd\u5f15\u6587\u6570\u636e\u6807\u51c6\u5316\u6846\u67b6. \u4e2d\u56fd\u56fe\u4e66\u9986\u5b66\u62a5, 46(3), 78-90.",
    ),
    "other_non_latin": (
        "\u03a0\u03b1\u03c0\u03b1\u03b4\u03cc\u03c0\u03bf\u03c5\u03bb\u03bf\u03c2, \u039d. (2020). \u0391\u03c5\u03c4\u03cc\u03bc\u03b1\u03c4\u03b7 \u03b1\u03bd\u03ac\u03bb\u03c5\u03c3\u03b7 \u03b2\u03b9\u03b2\u03bb\u03b9\u03bf\u03b3\u03c1\u03b1\u03c6\u03b9\u03ba\u03ce\u03bd \u03b1\u03bd\u03b1\u03c6\u03bf\u03c1\u03ce\u03bd. \u0395\u03c0\u03b9\u03c3\u03c4\u03b7\u03bc\u03bf\u03bd\u03b9\u03ba\u03ae \u0395\u03c0\u03b5\u03c4\u03b7\u03c1\u03af\u03b4\u03b1, 18(2), 55-70.",
        "\u039a\u03c9\u03bd\u03c3\u03c4\u03b1\u03bd\u03c4\u03af\u03bd\u03bf\u03c5, \u0395. (2021). \u03a0\u03bf\u03bb\u03c5\u03b3\u03bb\u03c9\u03c3\u03c3\u03b9\u03ba\u03ac \u03bc\u03b5\u03c4\u03b1\u03b4\u03b5\u03b4\u03bf\u03bc\u03ad\u03bd\u03b1 \u03b1\u03bd\u03bf\u03b9\u03ba\u03c4\u03ae\u03c2 \u03c0\u03c1\u03cc\u03c3\u03b2\u03b1\u03c3\u03b7\u03c2. \u03a4\u03b5\u03c7\u03bd\u03b9\u03ba\u03ac \u03a7\u03c1\u03bf\u03bd\u03b9\u03ba\u03ac, 9(1), 12-27.",
    ),
}

_BODY_PARAGRAPHS: dict[str, tuple[str, ...]] = {
    "ascii_latin": (
        "In the comparative analysis of longitudinal observations across participating regional centers, "
        "the regression coefficients remained stable after controlling for institutional size and reporting period.",
        "These findings align with prior empirical literature emphasizing the relationship between methodological "
        "standardization and downstream reproducibility across archival digitization cohorts.",
    ),
    "extended_latin": (
        "Los resultados obtenidos en el an\u00e1lisis comparativo confirman una asociaci\u00f3n estad\u00edsticamente "
        "significativa entre la calidad documental y la trazabilidad bibliogr\u00e1fica en revistas acad\u00e9micas.",
        "A discuss\u00e3o dos dados emp\u00edricos evidencia que a padroniza\u00e7\u00e3o editorial favorece a recupera\u00e7\u00e3o "
        "autom\u00e1tica de metadados em peri\u00f3dicos cient\u00edficos de acesso aberto.",
    ),
    "cyrillic": (
        "\u041f\u0440\u043e\u0432\u0435\u0434\u0435\u043d\u043d\u044b\u0439 \u0441\u0440\u0430\u0432\u043d\u0438\u0442\u0435\u043b\u044c\u043d\u044b\u0439 \u0430\u043d\u0430\u043b\u0438\u0437 \u044d\u043c\u043f\u0438\u0440\u0438\u0447\u0435\u0441\u043a\u0438\u0445 \u0434\u0430\u043d\u043d\u044b\u0445 \u043f\u043e\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0430\u0435\u0442 \u0443\u0441\u0442\u043e\u0439\u0447\u0438\u0432\u043e\u0441\u0442\u044c "
        "\u0432\u044b\u044f\u0432\u043b\u0435\u043d\u043d\u044b\u0445 \u0437\u0430\u043a\u043e\u043d\u043e\u043c\u0435\u0440\u043d\u043e\u0441\u0442\u0435\u0439 \u043d\u0430 \u0440\u0430\u0437\u043b\u0438\u0447\u043d\u044b\u0445 \u0440\u0435\u0433\u0438\u043e\u043d\u0430\u043b\u044c\u043d\u044b\u0445 \u0432\u044b\u0431\u043e\u0440\u043a\u0430\u0445.",
        "\u0421\u0442\u0430\u043d\u0434\u0430\u0440\u0442\u0438\u0437\u0430\u0446\u0438\u044f \u0431\u0438\u0431\u043b\u0438\u043e\u0433\u0440\u0430\u0444\u0438\u0447\u0435\u0441\u043a\u043e\u0433\u043e \u043e\u043f\u0438\u0441\u0430\u043d\u0438\u044f \u043f\u043e\u0432\u044b\u0448\u0430\u0435\u0442 \u0442\u043e\u0447\u043d\u043e\u0441\u0442\u044c "
        "\u0430\u0432\u0442\u043e\u043c\u0430\u0442\u0438\u0437\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u043e\u0439 \u043e\u0431\u0440\u0430\u0431\u043e\u0442\u043a\u0438 \u043d\u0430\u0443\u0447\u043d\u044b\u0445 \u043f\u0443\u0431\u043b\u0438\u043a\u0430\u0446\u0438\u0439.",
    ),
    "arabic": (
        "\u062a\u0634\u064a\u0631 \u0646\u062a\u0627\u0626\u062c \u0627\u0644\u062a\u062d\u0644\u064a\u0644 \u0627\u0644\u0645\u0642\u0627\u0631\u0646 \u0625\u0644\u0649 \u0648\u062c\u0648\u062f \u0639\u0644\u0627\u0642\u0629 \u062f\u0627\u0644\u0629 \u0628\u064a\u0646 \u062c\u0648\u062f\u0629 \u0627\u0644\u062a\u0648\u062b\u064a\u0642 \u0648\u062f\u0642\u0629 \u0627\u0633\u062a\u0631\u062c\u0627\u0639 \u0627\u0644\u0628\u064a\u0627\u0646\u0627\u062a.",
        "\u062a\u0624\u0643\u062f \u0627\u0644\u0646\u062a\u0627\u0626\u062c \u0623\u0647\u0645\u064a\u0629 \u062a\u0648\u062d\u064a\u062f \u0645\u0639\u0627\u064a\u064a\u0631 \u0627\u0644\u0641\u0647\u0631\u0633\u0629 \u0648\u062a\u0646\u0633\u064a\u0642 \u0627\u0644\u0645\u0631\u0627\u062c\u0639 \u0641\u064a \u0627\u0644\u0645\u062c\u0644\u0627\u062a \u0627\u0644\u0623\u0643\u0627\u062f\u064a\u0645\u064a\u0629.",
    ),
    "cjk": (
        "\u7efc\u5408\u5b9e\u8bc1\u5206\u6790\u7ed3\u679c\u8868\u660e\uff0c\u5728\u4e0d\u540c\u5b66\u79d1\u6837\u672c\u6761\u4ef6\u4e0b\uff0c\u6838\u5fc3\u56de\u5f52\u7cfb\u6570\u5747\u4fdd\u6301\u7edf\u8ba1\u663e\u8457\u3002",
        "\u6807\u51c6\u5316\u6587\u732e\u7ed3\u6784\u80fd\u591f\u63d0\u5347\u5b66\u672f\u6570\u636e\u62bd\u53d6\u7684\u51c6\u786e\u6027\uff0c\u5e76\u5728\u8de8\u8bed\u79cd\u671f\u520a\u4e2d\u8868\u73b0\u7a33\u5b9a\u3002",
    ),
    "other_non_latin": (
        "\u0397 \u03c3\u03c5\u03b3\u03ba\u03c1\u03b9\u03c4\u03b9\u03ba\u03ae \u03b1\u03bd\u03ac\u03bb\u03c5\u03c3\u03b7 \u03c4\u03c9\u03bd \u03b5\u03bc\u03c0\u03b5\u03b9\u03c1\u03b9\u03ba\u03ce\u03bd \u03b4\u03b5\u03b4\u03bf\u03bc\u03ad\u03bd\u03c9\u03bd \u03b5\u03c0\u03b9\u03b2\u03b5\u03b2\u03b1\u03b9\u03ce\u03bd\u03b5\u03b9 \u03c4\u03b7 \u03c3\u03c4\u03b1\u03c4\u03b9\u03c3\u03c4\u03b9\u03ba\u03ae \u03b5\u03c5\u03c3\u03c4\u03ac\u03b8\u03b5\u03b9\u03b1.",
        "\u0397 \u03c3\u03c5\u03c3\u03c4\u03b7\u03bc\u03b1\u03c4\u03b9\u03ba\u03ae \u03bf\u03c1\u03b3\u03ac\u03bd\u03c9\u03c3\u03b7 \u03c4\u03c9\u03bd \u03b2\u03b9\u03b2\u03bb\u03b9\u03bf\u03b3\u03c1\u03b1\u03c6\u03b9\u03ba\u03ce\u03bd \u03c3\u03c4\u03bf\u03b9\u03c7\u03b5\u03af\u03c9\u03bd \u03b2\u03b5\u03bb\u03c4\u03b9\u03ce\u03bd\u03b5\u03b9 \u03c4\u03b7\u03bd \u03b1\u03ba\u03c1\u03af\u03b2\u03b5\u03b9\u03b1 \u03b5\u03be\u03b1\u03b3\u03c9\u03b3\u03ae\u03c2.",
    ),
}

_REF_HEADERS: dict[str, tuple[str, ...]] = {
    "ascii_latin": ("References", "REFERENCES", "Bibliography"),
    "extended_latin": ("Referencias", "Refer\u00eancias", "Bibliographie"),
    "cyrillic": ("\u0421\u043f\u0438\u0441\u043e\u043a \u043b\u0438\u0442\u0435\u0440\u0430\u0442\u0443\u0440\u044b", "\u041b\u0438\u0442\u0435\u0440\u0430\u0442\u0443\u0440\u0430"),
    "arabic": ("\u0627\u0644\u0645\u0631\u0627\u062c\u0639", "\u0642\u0627\u0626\u0645\u0629 \u0627\u0644\u0645\u0631\u0627\u062c\u0639"),
    "cjk": ("\u53c2\u8003\u6587\u732e", "\u53c3\u8003\u6587\u737b"),
    "other_non_latin": ("\u0392\u03b9\u03b2\u03bb\u03b9\u03bf\u03b3\u03c1\u03b1\u03c6\u03af\u03b1", "References"),
}

_BACKMATTER: dict[str, tuple[str, ...]] = {
    "ascii_latin": (
        "Funding: Supported by the Regional Open Science Infrastructure Grant.",
        "Conflict of Interest: The authors declare no competing interests.",
        "About the Authors: Associate Professor of Quantitative Methods.",
    ),
    "extended_latin": (
        "Financiaci\u00f3n: Programa Nacional de Ciencia Abierta.",
        "Conflicto de intereses: Los autores declaran no tener conflictos de inter\u00e9s.",
    ),
    "cyrillic": (
        "\u0424\u0438\u043d\u0430\u043d\u0441\u0438\u0440\u043e\u0432\u0430\u043d\u0438\u0435: \u0423\u043d\u0438\u0432\u0435\u0440\u0441\u0438\u0442\u0435\u0442\u0441\u043a\u0438\u0439 \u0433\u0440\u0430\u043d\u0442 2024-07.",
        "\u041a\u043e\u043d\u0444\u043b\u0438\u043a\u0442 \u0438\u043d\u0442\u0435\u0440\u0435\u0441\u043e\u0432: \u0410\u0432\u0442\u043e\u0440\u044b \u0437\u0430\u044f\u0432\u043b\u044f\u044e\u0442 \u043e\u0431 \u043e\u0442\u0441\u0443\u0442\u0441\u0442\u0432\u0438\u0438 \u043a\u043e\u043d\u0444\u043b\u0438\u043a\u0442\u0430 \u0438\u043d\u0442\u0435\u0440\u0435\u0441\u043e\u0432.",
    ),
    "arabic": (
        "\u0627\u0644\u062a\u0645\u0648\u064a\u0644: \u0644\u0645 \u064a\u062a\u0644\u0642 \u0647\u0630\u0627 \u0627\u0644\u0628\u062d\u062b \u0623\u064a \u062a\u0645\u0648\u064a\u0644 \u062e\u0627\u0631\u062c\u064a.",
        "\u062a\u0636\u0627\u0631\u0628 \u0627\u0644\u0645\u0635\u0627\u0644\u062d: \u0644\u0627 \u064a\u0648\u062c\u062f \u062a\u0636\u0627\u0631\u0628 \u0641\u064a \u0627\u0644\u0645\u0635\u0627\u0644\u062d.",
    ),
    "cjk": (
        "\u57fa\u91d1\u9879\u76ee\uff1a\u56fd\u5bb6\u5f00\u653e\u79d1\u5b66\u57fa\u7840\u8bbe\u65bd\u4e13\u9879\u8d44\u52a9\u3002",
        "\u5229\u76ca\u51b2\u7a81\u58f0\u660e\uff1a\u6240\u6709\u4f5c\u8005\u58f0\u660e\u4e0d\u5b58\u5728\u5229\u76ca\u51b2\u7a81\u3002",
    ),
    "other_non_latin": (
        "\u03a7\u03c1\u03b7\u03bc\u03b1\u03c4\u03bf\u03b4\u03cc\u03c4\u03b7\u03c3\u03b7: \u03a0\u03c1\u03cc\u03b3\u03c1\u03b1\u03bc\u03bc\u03b1 \u03b1\u03bd\u03bf\u03b9\u03ba\u03c4\u03ae\u03c2 \u03b1\u03ba\u03b1\u03b4\u03b7\u03bc\u03b1\u03ca\u03ba\u03ae\u03c2 \u03c5\u03c0\u03bf\u03b4\u03bf\u03bc\u03ae\u03c2.",
        "\u03a3\u03cd\u03b3\u03ba\u03c1\u03bf\u03c5\u03c3\u03b7 \u03c3\u03c5\u03bc\u03c6\u03b5\u03c1\u03cc\u03bd\u03c4\u03c9\u03bd: \u0394\u03b5\u03bd \u03c5\u03c0\u03ac\u03c1\u03c7\u03b5\u03b9 \u03c3\u03cd\u03b3\u03ba\u03c1\u03bf\u03c5\u03c3\u03b7 \u03c3\u03c5\u03bc\u03c6\u03b5\u03c1\u03cc\u03bd\u03c4\u03c9\u03bd.",
    ),
}


def is_valid_segmentation_prediction(pred: Any) -> bool:
    """Return True if pred satisfies the segmentation JSON schema and span invariants."""
    if not isinstance(pred, dict):
        return False
    if set(pred.keys()) != {"start", "end", "ref_starts"}:
        return False
    start = pred["start"]
    end = pred["end"]
    ref_starts = pred["ref_starts"]
    if not isinstance(ref_starts, list):
        return False
    prev_idx = -1
    for idx in ref_starts:
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            return False
        if idx <= prev_idx:
            return False
        prev_idx = idx
    if start is None and end is None:
        return len(ref_starts) == 0
    if not (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(end, int)
        and not isinstance(end, bool)
        and 0 <= start <= end
    ):
        return False
    if not ref_starts:
        return False
    return all(start <= idx <= end for idx in ref_starts)


def score_segmentation(
    predictions: Sequence[dict[str, Any] | str | None],
    golds: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute valid_json_rate, presence precision/recall/F1, span IoU, and exact ref_starts F1."""
    n = len(golds)
    if len(predictions) != n:
        raise ValueError(f"Expected {n} predictions, got {len(predictions)}")
    if n == 0:
        return {
            "num_docs": 0,
            "valid_json": 0.0,
            "valid_json_rate": 0.0,
            "valid_json_count": 0,
            "reference_presence_precision": 0.0,
            "reference_presence_recall": 0.0,
            "reference_presence_f1": 0.0,
            "presence_confusion": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "mean_span_iou": 0.0,
            "mean_exact_ref_starts_f1": 0.0,
            "mean_span_iou_ref_docs_only": 0.0,
            "mean_exact_ref_starts_f1_ref_docs_only": 0.0,
        }

    valid_count = 0
    tp_pres = fp_pres = fn_pres = tn_pres = 0
    ious: list[float] = []
    ref_f1s: list[float] = []
    ref_only_ious: list[float] = []
    ref_only_f1s: list[float] = []

    for raw_pred, gold in zip(predictions, golds):
        if isinstance(raw_pred, str):
            pred, is_valid_str, _ = parse_segmentation_json(raw_pred)
            valid = is_valid_str and is_valid_segmentation_prediction(pred)
        else:
            pred = raw_pred
            valid = is_valid_segmentation_prediction(pred)

        gold_has_refs = gold.get("start") is not None and gold.get("end") is not None
        if valid:
            valid_count += 1
        pred_has_refs = bool(valid and pred is not None and pred["start"] is not None)

        if gold_has_refs and pred_has_refs:
            tp_pres += 1
        elif not gold_has_refs and pred_has_refs:
            fp_pres += 1
        elif gold_has_refs and not pred_has_refs:
            fn_pres += 1
        else:
            tn_pres += 1

        if not valid or pred is None:
            iou = 0.0
            boundary_f1 = 0.0
        elif not gold_has_refs and not pred_has_refs:
            iou = 1.0
            boundary_f1 = 1.0
        elif gold_has_refs != pred_has_refs:
            iou = 0.0
            boundary_f1 = 0.0
        else:
            gs, ge = int(gold["start"]), int(gold["end"])
            ps, pe = int(pred["start"]), int(pred["end"])
            inter = max(0, min(ge, pe) - max(gs, ps) + 1)
            union = (ge - gs + 1) + (pe - ps + 1) - inter
            iou = inter / union if union > 0 else 0.0

            gold_set = set(gold["ref_starts"])
            pred_set = set(pred["ref_starts"])
            if not gold_set and not pred_set:
                boundary_f1 = 1.0
            elif not gold_set or not pred_set:
                boundary_f1 = 0.0
            else:
                hits = len(gold_set & pred_set)
                boundary_f1 = (2.0 * hits) / (len(gold_set) + len(pred_set))

        ious.append(iou)
        ref_f1s.append(boundary_f1)
        if gold_has_refs:
            ref_only_ious.append(iou)
            ref_only_f1s.append(boundary_f1)

    pres_denom = 2 * tp_pres + fp_pres + fn_pres
    presence_f1 = (2.0 * tp_pres / pres_denom) if pres_denom > 0 else 1.0
    presence_precision = (tp_pres / (tp_pres + fp_pres)) if (tp_pres + fp_pres) > 0 else 1.0
    presence_recall = (tp_pres / (tp_pres + fn_pres)) if (tp_pres + fn_pres) > 0 else 1.0
    valid_rate = round(valid_count / n, 4)

    return {
        "num_docs": n,
        "valid_json": valid_rate,
        "valid_json_rate": valid_rate,
        "valid_json_count": valid_count,
        "reference_presence_precision": round(presence_precision, 4),
        "reference_presence_recall": round(presence_recall, 4),
        "reference_presence_f1": round(presence_f1, 4),
        "presence_confusion": {"tp": tp_pres, "fp": fp_pres, "fn": fn_pres, "tn": tn_pres},
        "mean_span_iou": round(sum(ious) / n, 4),
        "mean_exact_ref_starts_f1": round(sum(ref_f1s) / n, 4),
        "mean_span_iou_ref_docs_only": (
            round(sum(ref_only_ious) / len(ref_only_ious), 4) if ref_only_ious else 0.0
        ),
        "mean_exact_ref_starts_f1_ref_docs_only": (
            round(sum(ref_only_f1s) / len(ref_only_f1s), 4) if ref_only_f1s else 0.0
        ),
    }


evaluate_segmentation = score_segmentation


def _wrap_citation_blocks(citation: str, n_parts: int) -> list[str]:
    words = citation.split()
    if n_parts <= 1 or len(words) < n_parts * 3:
        return [citation]
    step = len(words) // n_parts
    out: list[str] = []
    for i in range(n_parts):
        lo = i * step
        hi = (i + 1) * step if i < n_parts - 1 else len(words)
        chunk = " ".join(words[lo:hi]).strip()
        if chunk:
            out.append(chunk)
    return out if len(out) >= 2 else [citation]


def build_synthetic_segmentation_eval(
    citations_by_script: Mapping[str, Sequence[str]] | None = None,
    *,
    num_docs: int = 120,
    seed: int = 42,
    num_zero_ref: int = 12,
    doc_id_prefix: str = "synth_pdf",
) -> list[dict[str, Any]]:
    """Build multilingual back-65% synthetic segmentation docs with exact gold indices."""
    rng = random.Random(seed)
    pools: dict[str, list[str]] = {}
    for script in SCRIPT_STRATA:
        supplied = list(citations_by_script.get(script, [])) if citations_by_script else []
        pool = supplied if supplied else list(_FALLBACK_CITATIONS[script])
        rng.shuffle(pool)
        pools[script] = pool

    weights = [
        ("ascii_latin", 0.35),
        ("extended_latin", 0.25),
        ("cyrillic", 0.13),
        ("arabic", 0.10),
        ("cjk", 0.085),
        ("other_non_latin", 0.085),
    ]
    schedule: list[str] = []
    for script, frac in weights:
        schedule.extend([script] * max(1, int(round(num_docs * frac))))
    while len(schedule) < num_docs:
        schedule.append("ascii_latin")
    schedule = schedule[:num_docs]

    zero_ref_indices: set[int] = set()
    by_script_idx: dict[str, list[int]] = defaultdict(list)
    for idx, sc in enumerate(schedule):
        by_script_idx[sc].append(idx)
    cursor = 0
    target_zero = min(num_zero_ref, num_docs)
    while len(zero_ref_indices) < target_zero and cursor < num_docs * 4:
        sc = SCRIPT_STRATA[cursor % len(SCRIPT_STRATA)]
        for cand in by_script_idx.get(sc, []):
            if cand not in zero_ref_indices:
                zero_ref_indices.add(cand)
                break
        cursor += 1

    cursors: dict[str, int] = defaultdict(int)
    docs: list[dict[str, Any]] = []
    for doc_idx in range(num_docs):
        script = schedule[doc_idx]
        is_zero = doc_idx in zero_ref_indices
        body_paras = _BODY_PARAGRAPHS[script]
        headers = _REF_HEADERS[script]
        backmatter = _BACKMATTER[script]
        pool = pools[script]

        raw_blocks: list[str] = []
        page_num = 5 + (doc_idx % 10)
        journal_hdr = f"Academic Journal Series {100 + doc_idx} | Vol. {10 + (doc_idx % 20)} | p. "

        num_body = rng.randint(8, 16)
        for p_i in range(num_body):
            if p_i > 0 and p_i % 5 == 0:
                page_num += 1
                raw_blocks.append(f"{journal_hdr}{page_num}")
            raw_blocks.append(body_paras[(p_i + doc_idx) % len(body_paras)])

        if is_zero:
            raw_blocks.append(f"Editorial Note ({doc_id_prefix}-{doc_idx:03d}): No references cited.")
            raw_blocks.extend(backmatter)
            gold: dict[str, Any] = {"start": None, "end": None, "ref_starts": []}
        else:
            raw_blocks.append(headers[doc_idx % len(headers)])
            ref_starts: list[int] = []
            n_refs = rng.randint(14, 28)
            for r_i in range(n_refs):
                if r_i > 0 and r_i % 12 == 0:
                    page_num += 1
                    raw_blocks.append(f"{journal_hdr}{page_num}")
                raw_cit = pool[cursors[script] % len(pool)]
                cursors[script] += 1
                num = r_i + 1
                if doc_idx % 3 == 0:
                    formatted = f"[{num}] {raw_cit}"
                elif doc_idx % 3 == 1:
                    formatted = f"{num}. {raw_cit}"
                else:
                    formatted = f"({num}) {raw_cit}"
                ref_starts.append(len(raw_blocks))
                roll = rng.random()
                if roll < 0.25:
                    parts = _wrap_citation_blocks(formatted, 2)
                elif roll < 0.35:
                    parts = _wrap_citation_blocks(formatted, 3)
                else:
                    parts = [formatted]
                raw_blocks.extend(parts)
            ref_end = len(raw_blocks) - 1
            gold = {"start": ref_starts[0], "end": ref_end, "ref_starts": ref_starts}
            if rng.random() < 0.7:
                page_num += 1
                raw_blocks.append(f"{journal_hdr}{page_num}")
                raw_blocks.extend(backmatter)

        visual_blocks = [
            VisualBlock(index=i, page=i // 15, bbox=(50.0, float(i * 18), 540.0, float(i * 18 + 14)), text=txt)
            for i, txt in enumerate(raw_blocks)
        ]
        blocks_text = format_numbered_blocks(visual_blocks)
        docs.append(
            {
                "doc_id": f"{doc_id_prefix}_{doc_idx:03d}",
                "script": script,
                "blocks": visual_blocks,
                "blocks_text": blocks_text,
                "gold": gold,
                "num_blocks": len(visual_blocks),
                "num_gold_refs": len(gold["ref_starts"]),
                "estimated_tokens": estimate_tokens(blocks_text),
            }
        )

    return docs
