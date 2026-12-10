"""OCR engines behind a small protocol, plus script-aware normalisation and CER."""

import logging
import os
import unicodedata
import warnings
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from typing import Literal, Protocol

import numpy as np
from rapidfuzz.distance import Levenshtein

from reread.scene import Script


@dataclass(frozen=True)
class OcrRead:
    """One OCR detection. `quad` is (4, 2) pixel coords TL, TR, BR, BL."""

    text: str
    conf: float
    quad: tuple[tuple[float, float], ...]

    @property
    def quad_np(self) -> np.ndarray:
        return np.asarray(self.quad, dtype=np.float64)

    @property
    def center(self) -> np.ndarray:
        return self.quad_np.mean(0)

    @property
    def height(self) -> float:
        q = self.quad_np
        return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


class OcrEngine(Protocol):
    name: str

    def read(self, frame: np.ndarray, script: Script) -> list[OcrRead]:
        """Detect and recognise all text in an RGB uint8 frame (H, W, 3)."""
        ...


EASYOCR_LANGS: dict[Script, list[str]] = {
    "latin": ["en"],
    "devanagari": ["hi", "en"],
    "han": ["ch_sim", "en"],
    "arabic": ["ar", "en"],
}


@cache
def _easyocr_reader(langs: tuple[str, ...], gpu: bool):
    import easyocr  # ty: ignore[import-not-found]  # optional extra: alt-ocr

    return easyocr.Reader(list(langs), gpu=gpu, verbose=False)


@dataclass
class EasyOcr:
    gpu: bool = True
    name: str = "easyocr"

    def read(self, frame: np.ndarray, script: Script) -> list[OcrRead]:
        reader = _easyocr_reader(tuple(EASYOCR_LANGS[script]), self.gpu)
        out = reader.readtext(frame, paragraph=False, min_size=6, text_threshold=0.6, low_text=0.35)
        return [
            OcrRead(str(text), float(conf), tuple((float(x), float(y)) for x, y in box))
            for box, text, conf in out
            if str(text).strip()
        ]


def _rapidocr(script: Script):
    return _rapidocr_model(script if script in ("devanagari", "arabic") else "latin")


@cache
def _rapidocr_model(script: Script):
    from rapidocr import (  # ty: ignore[import-not-found]  # optional extra: alt-ocr
        LangRec,
        ModelType,
        OCRVersion,
        RapidOCR,
    )

    match script:
        case "devanagari":
            params = {
                "Rec.lang_type": LangRec.DEVANAGARI,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
            }
        case "arabic":
            params = {
                "Rec.lang_type": LangRec.ARABIC,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
            }
        case _:
            params = {}
    threads = int(os.environ.get("REREAD_OCR_THREADS", "0")) or -1
    return RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.use_cls": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            **params,
        }
    )


@dataclass
class RapidOcr:
    """Fast fallback: PP-OCR (v6 ch/en detector+recogniser; v5 Devanagari/Arabic recognisers) via onnxruntime."""

    name: str = "rapidocr"

    def read(self, frame: np.ndarray, script: Script) -> list[OcrRead]:
        out = _rapidocr(script)(frame[..., ::-1].copy())
        if out.boxes is None or out.txts is None or out.scores is None:
            return []
        return [
            OcrRead(str(t), float(c), tuple((float(x), float(y)) for x, y in box))
            for box, t, c in zip(out.boxes, out.txts, out.scores)
            if str(t).strip()
        ]


# Explicit recognisers: once any model name is passed, PaddleOCR stops resolving `lang` and falls back to the Chinese one.
PADDLE_DET_DEFAULT = "PP-OCRv5_mobile_det"  # same CER as server_det on our check at ~half the CPU
PADDLE_REC: dict[Script, str] = {
    "latin": "en_PP-OCRv5_mobile_rec",
    "devanagari": "devanagari_PP-OCRv5_mobile_rec",
    "han": "PP-OCRv5_server_rec",
    "arabic": "arabic_PP-OCRv5_mobile_rec",
}


@cache
def _paddle_model(rec_model: str):
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    logging.getLogger("paddlex").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", message="No ccache found")
    root_level = logging.getLogger().level
    from paddleocr import PaddleOCR

    threads = int(os.environ.get("REREAD_OCR_THREADS", "0")) or None
    model = PaddleOCR(
        device=os.environ.get("REREAD_OCR_DEVICE", "cpu"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_detection_model_name=os.environ.get("REREAD_PADDLE_DET", PADDLE_DET_DEFAULT),
        text_recognition_model_name=rec_model,
        **({"cpu_threads": threads} if threads else {}),
    )
    logging.getLogger().setLevel(root_level)  # paddle resets the root logger to WARNING on import
    return model


def ocr_fingerprint(name: str) -> dict[str, str]:
    """Engine versions and model names that determine OCR output; stamped into results for comparability."""
    if name != "paddleocr":
        return {"engine": name}
    det = os.environ.get("REREAD_PADDLE_DET", PADDLE_DET_DEFAULT)
    return {"paddleocr": version("paddleocr"), "paddlepaddle": version("paddlepaddle"), "det": det, **PADDLE_REC}


@dataclass
class PaddleOcr:
    """PaddleOCR 3.x PP-OCRv5 pipeline (mobile detector; per-script recognisers in PADDLE_REC). Default engine."""

    name: str = "paddleocr"

    def read(self, frame: np.ndarray, script: Script) -> list[OcrRead]:
        (res,) = _paddle_model(PADDLE_REC[script]).predict(frame[..., ::-1].copy())
        return [
            OcrRead(str(t), float(c), tuple((float(x), float(y)) for x, y in poly))
            for poly, t, c in zip(res["rec_polys"], res["rec_texts"], res["rec_scores"])
            if str(t).strip()
        ]


@dataclass
class Ensemble:
    """Union of engines' reads; association later picks the best-matching read per instance."""

    engines: tuple[OcrEngine, ...]
    name: str = "ensemble"

    def read(self, frame: np.ndarray, script: Script) -> list[OcrRead]:
        return [r for e in self.engines for r in e.read(frame, script)]


OcrName = Literal["paddleocr", "rapidocr", "easyocr"]
OCR_ENGINES: tuple[OcrName, ...] = ("paddleocr", "rapidocr", "easyocr")


def get_ocr(name: OcrName) -> OcrEngine:
    match name:
        case "paddleocr":
            return PaddleOcr()
        case "rapidocr":
            return RapidOcr()
        case "easyocr":
            return EasyOcr()


def normalize(text: str, script: Script) -> str:
    """Lenient normalisation: NFC, drop whitespace/punctuation; casefold for Latin."""
    t = unicodedata.normalize("NFC", text)
    t = "".join(ch for ch in t if not (ch.isspace() or unicodedata.category(ch).startswith("P")))
    return t.casefold() if script == "latin" else t


def cer(pred: str, gt: str, script: Script) -> float:
    """Character error rate after normalisation, clipped to [0, 1]."""
    p, g = normalize(pred, script), normalize(gt, script)
    assert g, "ground truth must be non-empty after normalisation"
    return min(1.0, Levenshtein.distance(p, g) / len(g))


def ned(a: str, b: str, script: Script) -> float:
    """Normalised edit distance in [0, 1] between two reads (symmetric)."""
    p, q = normalize(a, script), normalize(b, script)
    if not p and not q:
        return 0.0
    return Levenshtein.distance(p, q) / max(len(p), len(q))


def dominant_script(text: str) -> Script | None:
    """Unicode-block script ID of the majority of letters; None when no letters."""
    counts: dict[Script, int] = {"latin": 0, "devanagari": 0, "han": 0, "arabic": 0}
    for ch in text:
        cp = ord(ch)
        match cp:
            case _ if 0x0900 <= cp <= 0x097F:
                counts["devanagari"] += 1
            case _ if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
                counts["han"] += 1
            case _ if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
                counts["arabic"] += 1
            case _ if ch.isalpha() and cp < 0x0250:
                counts["latin"] += 1
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] else None
