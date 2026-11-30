"""
ChestXStudio-VLM: Unified Inference & Anti-Hallucination Rulebook Auditor
Path: execution/analyze_xray.py

Layer 3 deterministic execution module combining:
  - Stage 1: 4-Model Multi-Resolution Ensemble CAD + 16x16 Spatial CAM (ensemble_cad.py)
  - Stage 2: SmolVLM-500M-Instruct + LoRA medical adapter
      * v1 adapter (OpenI, no `rulebook_v2.json`): free-text commentary, filtered clause-by-clause.
      * v2 adapter (`rulebook_v2.json` present): CAD-Authenticator. It receives the CAD alerts in the
        exact training prompt format, and its Section 2/3 verdict is parsed to mark every CAD finding
        as VLM-confirmed or not-confirmed (Rule 5 phrasing is downgraded on disagreement).
  - 5-Rule Clinical Rulebook report synthesis grounded on Stage 1.
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from PIL import Image

from execution.build_rulebook_dataset import (
    NO_CAD_FINDINGS_SUMMARY,
    PATHOLOGY_ONTOLOGY,
    PURE_USER_PROMPT,
    SYSTEM_RULEBOOK,
    build_cad_prompt,
    canonicalize_label,
    check_report_consistency,
    format_cad_summary,
    is_non_diagnostic_report,
    parse_report_findings,
    system_prompt_for,
    validate_rulebook_compliance,
)
from execution.ensemble_cad import (
    VALID_IMAGE_EXTENSIONS,
    evaluate_single_image,
    load_multi_resolution_ensemble,
    resolve_cnn_device,
    resolve_sensitivity_offset,
)
from execution.imaging import display_rgb, load_xray_image, normalize_cxr_to_rgb

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"
DEFAULT_ADAPTER_PATH = "./chestxray_smolvlm_lora"
DEFAULT_SAMPLE_XRAY = REPO_ROOT / "1002_IM-0004-1001.dcm.png"

__all__ = [
    "SYSTEM_RULEBOOK",
    "ChestXRayPipeline",
    "filter_unverified_vlm_sentences",
    "find_default_xray",
    "synthesize_audited_rulebook_report",
]

ALL_PATHOLOGY_STEMS: dict[str, list[str]] = {
    "Pneumothorax": ["pneumothora"],
    "Effusion": ["effusion", "pleural fluid", "costophrenic blunting", "meniscus"],
    "Consolidation": ["consolidat"],
    "Pneumonia": ["pneumonia"],
    "Edema": ["edema", "congest"],
    "Atelectasis": ["atelecta", "volume loss"],
    "Cardiomegaly": ["cardiomegal", "enlarged heart", "enlarged cardiac"],
    "Enlarged Cardiomediastinum": ["widened mediastin", "enlarged cardiomediastin"],
    "Lung Opacity": ["opacit"],
    "Infiltration": ["infiltrat"],
    "Mass": ["mass"],
    "Nodule": ["nodul"],
    "Lung Lesion": ["lesion"],
    "Emphysema": ["emphysem", "hyperinflat"],
    "Fibrosis": ["fibros", "reticular"],
    "Pleural_Thickening": ["pleural thickening"],
    "Fracture": ["fractur"],
    "Hernia": ["hernia"],
}

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,|;|\bbut\b|\bhowever\b|\balthough\b|\bwhereas\b|\bwhile\b|\band\b)\s*",
    flags=re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|negative for|free of|absence of|absent|clear of|"
    r"unremarkable|within normal limits|normal|ruled out|no evidence of)\b.*",
    flags=re.IGNORECASE,
)
_NORMAL_BIAS_CLAIM_RE = re.compile(
    r"\b(?:no acute cardiopulmonary|no acute disease|no acute abnormality|"
    r"lungs are clear|lung zones are clear|clear bilaterally|clear without|"
    r"normal chest radiograph|unremarkable chest)\b",
    flags=re.IGNORECASE,
)
_PROMPT_ECHO_RE = re.compile(
    r"(?:systematic search:|observation before etiology:|spatial grounding:|"
    r"explicit negatives:|uncertainty calibration:|evaluate airways|"
    r"describe physical visual|verified ensemble cad|format the report|"
    r"clinical rulebook|analyze this chest x-ray step-by-step|"
    r"^\s*step\s+\d+\s*:|\bexamine the\b|\bobserve the\b|\blook at the\b|\bevaluate the\b)",
    flags=re.IGNORECASE,
)
_SECTION_HEADER_RE = re.compile(
    r"^(?:[12345]\.|#|\*\*|visual findings:|clinical impression)",
    flags=re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z]+")

# Rule 5 phrasing ladder (strongest -> weakest)
_CALIBRATION_PHRASES = [
    "Findings are strongly consistent with",
    "Radiographic appearance is consistent with",
    "Mild or borderline radiographic features suggestive of",
]


# =====================================================================
# Device / loading helpers
# =====================================================================
def resolve_llm_device(preferred: str = "auto") -> tuple[str, torch.dtype]:
    """Selects device and a safe dtype (float16 on CUDA/MPS, float32 on CPU)."""
    if preferred == "auto":
        if torch.cuda.is_available():
            preferred = "cuda"
        elif torch.backends.mps.is_available():
            preferred = "mps"
        else:
            preferred = "cpu"
    dtype = torch.float16 if preferred in ("mps", "cuda") else torch.float32
    return preferred, dtype


def _load_hf_with_offline_fallback(loader_fn, model_id: str, **kwargs):
    """Tries the local Hugging Face cache first (avoids DNS timeouts offline), then the Hub."""
    try:
        return loader_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(model_id, local_files_only=False, **kwargs)


def _load_vlm_base(model_id: str, dtype: torch.dtype) -> Any:
    """Loads the base VLM across Transformers 4.x (`torch_dtype`) and 5.x (`dtype`)."""
    from transformers import AutoModelForImageTextToText

    last_exc: Exception | None = None
    for dtype_key in ("dtype", "torch_dtype"):
        try:
            return _load_hf_with_offline_fallback(
                AutoModelForImageTextToText.from_pretrained,
                model_id,
                low_cpu_mem_usage=True,
                **{dtype_key: dtype},
            )
        except TypeError as exc:
            last_exc = exc
    raise RuntimeError(f"Could not load base VLM '{model_id}': {last_exc}")


def resolve_adapter_path(adapter_path: str | os.PathLike[str] | None) -> Path | None:
    """Resolves an adapter dir relative to the CWD first, then to the repository root."""
    if not adapter_path:
        return None
    p = Path(adapter_path).expanduser()
    if p.is_dir():
        return p.resolve()
    if not p.is_absolute() and (REPO_ROOT / p).is_dir():
        return (REPO_ROOT / p).resolve()
    return None


def _empty_device_cache(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


# =====================================================================
# Guardrails & report synthesis
# =====================================================================
_RADIOLOGY_TERM_RE = re.compile(
    r"\b(?:lung|pulmonar|pleura|heart|cardi|mediastin|trache|airway|bronch|rib|bone|osseous|skelet|"
    r"diaphragm|costophrenic|hil(?:ar|um)|aort|opacit|silhouette|thora|chest|apex|apical|bas(?:e|al|ilar)|"
    r"lobe|lobar|zone|parenchym|vascula|clavic|spine|sternum|effusion|pneumo|atelecta|consolidat|edema|"
    r"nodul|mass|lesion|fibros|emphysem|fractur|hernia|calcif|device|catheter|tube|pacemaker|radiograph)",
    flags=re.IGNORECASE,
)


def _looks_like_language(sentence: str) -> bool:
    """
    Rejects degenerate or off-topic generations (token soup, repeated fragments) before they
    reach a report: a kept sentence must be mostly words, not repetitive, and mention at least
    one chest-radiology term.
    """
    words = _WORD_RE.findall(sentence)
    if len(words) < 4:
        return False
    if len(set(w.lower() for w in words)) < 0.5 * len(words):
        return False
    if sum(len(w) for w in words) < 0.6 * len(sentence.replace(" ", "")):
        return False
    return bool(_RADIOLOGY_TERM_RE.search(sentence))


def filter_unverified_vlm_sentences(
    vlm_text: str,
    allowed_raw_labels: set[str],
) -> list[str]:
    """
    Clause-level anti-hallucination guardrail (used for free-text v1 commentary):
      - Splits sentences into clauses BEFORE applying negation masking, so a normal
        first clause ('Heart is normal, and there is pneumothorax') cannot mask an
        unverified pathology in a later clause.
      - Rejects contradicting normal-bias sentences when CAD confirmed abnormalities.
    """
    if not vlm_text:
        return []

    allowed_stems: set[str] = set()
    for lbl in allowed_raw_labels:
        allowed_stems.update(ALL_PATHOLOGY_STEMS.get(lbl, []))
        if lbl in ("Consolidation", "Pneumonia", "Atelectasis", "Edema", "Infiltration"):
            allowed_stems.add("opacit")
        if lbl in ("Mass", "Nodule"):
            allowed_stems.add("lesion")

    kept: list[str] = []
    for raw_sent in re.split(r"(?<=[.!?])\s+", vlm_text):
        s_clean = raw_sent.strip()
        if not s_clean or len(s_clean) <= 15:
            continue
        if _SECTION_HEADER_RE.match(s_clean) or _PROMPT_ECHO_RE.search(s_clean):
            continue
        if not _looks_like_language(s_clean):
            continue

        # Block "normal chest" claims when CAD verified real pathology above Dual-Gate
        if allowed_raw_labels and _NORMAL_BIAS_CLAIM_RE.search(s_clean):
            continue

        hallucinated = False
        contradicts_cad = False
        for clause in _CLAUSE_SPLIT_RE.split(s_clean.lower()):
            clause = clause.strip()
            if not clause:
                continue
            neg_match = _NEGATION_RE.search(clause)
            if neg_match and allowed_raw_labels:
                negated_part = clause[neg_match.start():]
                if any(st in negated_part for st in allowed_stems):
                    contradicts_cad = True
                    break
            unnegated = _NEGATION_RE.sub(" ", clause)
            for _, stems in ALL_PATHOLOGY_STEMS.items():
                if any(st in unnegated for st in stems) and not any(st in allowed_stems for st in stems):
                    hallucinated = True
                    break
            if hallucinated:
                break

        if not hallucinated and not contradicts_cad:
            kept.append(s_clean.rstrip("."))

    return kept[:2]


def verify_findings_against_cad(
    vlm_findings: dict[str, str | None],
    cad_records: list[dict[str, Any]],
) -> dict[str, str]:
    """
    Post-hoc verification layer for VLM-only reports: each asserted finding is looked up in the
    CAD ensemble's image-derived scores (related labels count). Returns {canon: verdict}.
    """
    by_canon: dict[str, list[dict[str, Any]]] = {}
    for rec in cad_records:
        canon = canonicalize_label(rec["raw_label"])
        if canon:
            by_canon.setdefault(canon, []).append(rec)
    verdicts: dict[str, str] = {}
    for canon in vlm_findings:
        support = [r for c in _related_labels(canon) for r in by_canon.get(c, [])]
        if not support:
            verdicts[canon] = "outside CAD coverage (cannot be verified)"
            continue
        best = max(support, key=lambda r: r["cal_prob"])
        if any(r["passed_gate"] for r in support):
            verdicts[canon] = f"supported by CAD ({best['clinical_name']} {best['cal_prob']:.0%})"
        else:
            verdicts[canon] = f"NOT supported by CAD ({best['clinical_name']} {best['cal_prob']:.0%}, below gate)"
    return verdicts


def _calibration_phrase(cal_p: float, raw_p: float, vlm_check: str | None) -> str:
    """Rule 5: probability-calibrated phrasing, downgraded one level when the v2 VLM does not concur."""
    if cal_p >= 0.72 and raw_p >= 0.40:
        level = 0
    elif cal_p >= 0.62:
        level = 1
    else:
        level = 2
    if vlm_check == "not confirmed":
        level = min(level + 1, len(_CALIBRATION_PHRASES) - 1)
    return _CALIBRATION_PHRASES[level]


def synthesize_audited_rulebook_report(
    vlm_raw_text: str,
    cad_findings: list[dict[str, Any]],
    total_cad_models: int,
    use_vlm_commentary: bool = True,
    vlm_only_findings: dict[str, str | None] | None = None,
    vlm_note: str | None = None,
) -> str:
    """
    Constructs a strict 5-Rule Clinical Rulebook report grounded on verified Stage 1 CAD
    observations and spatial CAM localization.

    - `cad_findings[i]["vlm_check"]` ('confirmed' / 'not confirmed' / None) comes from a v2 adapter.
    - `vlm_raw_text` free-text sentences (v1 adapter) are only added after the clause guardrail.
    - `vlm_only_findings` are listed separately as unverified (never mixed into the CAD impression).
    """
    detected_raw_labels = {d["raw_label"] for d in cad_findings}

    acute_checks = [
        ({"Pneumothorax"}, "pneumothorax"),
        ({"Effusion"}, "pleural effusion"),
        ({"Consolidation", "Pneumonia", "Infiltration", "Lung Opacity"}, "focal lobar consolidation"),
        ({"Edema"}, "pulmonary edema"),
        ({"Fracture"}, "acute osseous fracture"),
    ]
    explicit_negatives = [
        neg_name for label_set, neg_name in acute_checks
        if not (label_set & detected_raw_labels)
    ]
    neg_sentence = (
        f"No radiographic evidence of {', '.join(explicit_negatives)}."
        if explicit_negatives else ""
    )

    verified_vlm = (
        filter_unverified_vlm_sentences(vlm_raw_text, detected_raw_labels)
        if use_vlm_commentary and vlm_raw_text
        else []
    )

    if not cad_findings:
        base_obs = [
            "Trachea and central airways are midline and patent",
            "Bilateral lung fields are well-aerated and clear without focal parenchymal opacity",
            "Cardiomediastinal silhouette is within normal limits and bilateral costophrenic angles are sharp",
        ]
        if verified_vlm:
            base_obs.extend(verified_vlm[:1])
        sec1 = ". ".join(base_obs) + ". " + neg_sentence
        sec2 = "Bilateral lung parenchyma, costophrenic angles, pleura, and cardiomediastinal silhouette."
        sec3 = "No acute cardiopulmonary process identified on frontal chest radiograph."
    else:
        obs_sentences: list[str] = []
        loc_entries: list[str] = []
        imp_entries: list[str] = []

        for idx, item in enumerate(cad_findings, start=1):
            loc_lower = item["location"][0].lower() + item["location"][1:]
            obs_sentences.append(
                f"Visual evaluation demonstrates {item['observation']} localized to the {loc_lower}"
            )
            if item["location"] not in loc_entries:
                loc_entries.append(item["location"])

            cal_p = item["cal_prob"]
            raw_p = item["raw_prob"]
            vlm_check = item.get("vlm_check")
            cal_phrase = _calibration_phrase(cal_p, raw_p, vlm_check)
            vlm_tag = f" | VLM visual check: {vlm_check}" if vlm_check else ""
            imp_entries.append(
                f"{idx}. {cal_phrase} {item['clinical_name']} involving the {loc_lower} "
                f"(Ensemble Calibrated: {cal_p:.0%} | Raw Sigmoid: {raw_p:.0%}{vlm_tag})"
            )

        if not ({"Cardiomegaly", "Enlarged Cardiomediastinum"} & detected_raw_labels):
            obs_sentences.append("The cardiac silhouette and central mediastinal contours are within normal limits")

        if verified_vlm:
            obs_sentences.extend(verified_vlm[:1])

        sec1 = ". ".join(obs_sentences) + ". " + neg_sentence
        sec2 = "; ".join(loc_entries) + "."
        sec3 = "\n".join(imp_entries) + "\nClinical correlation is recommended."

    if vlm_only_findings:
        extras = "; ".join(
            f"{PATHOLOGY_ONTOLOGY[c]['clinical_name']}" + (f" ({z})" if z else "")
            for c, z in vlm_only_findings.items()
        )
        sec3 += (
            f"\nAdditional VLM-only observation(s), NOT verified by the CAD ensemble "
            f"(low confidence, review the image): {extras}."
        )
    if vlm_note:
        sec3 += f"\n[{vlm_note}]"

    ensemble_header = (
        f"[Multi-Resolution Ensemble ({total_cad_models} Models: 224x224 + 512x512) + Quorum Dual-Gate Audit]\n"
        + (
            "Status: STRICT NORMAL (All 18 pathologies below Dual-Gate & Quorum threshold)"
            if not cad_findings
            else " | ".join(
                f"{d['clinical_name'].title()}: {d['cal_prob']:.0%} cal / {d['raw_prob']:.0%} raw ({d['location']})"
                for d in cad_findings
            )
        )
    )

    return (
        f"{ensemble_header}\n\n"
        f"1. Systematic Visual Findings:\n{sec1.strip()}\n\n"
        f"2. Spatial Localization:\n{sec2.strip()}\n\n"
        f"3. Clinical Impression:\n{sec3.strip()}"
    )


def _cad_canonical_label(raw_label: str) -> str | None:
    """Maps a TorchXRayVision label (e.g. 'Pleural_Thickening') onto the VLM training ontology."""
    return canonicalize_label(raw_label)


# Labels that describe the same radiographic process at different specificity. A VLM finding in the
# same group counts as agreement with a CAD alert (e.g. CAD "lung opacity" vs VLM "consolidation").
_RELATED_LABEL_GROUPS: list[set[str]] = [
    {"Lung Opacity", "Infiltration", "Consolidation", "Pneumonia"},
    {"Cardiomegaly", "Enlarged Cardiomediastinum"},
    {"Mass", "Nodule", "Lung Lesion"},
    {"Fibrosis", "ILD"},
]


def _related_labels(canon: str | None) -> set[str]:
    related = {canon} if canon else set()
    for group in _RELATED_LABEL_GROUPS:
        if canon in group:
            related |= group
    return related


# =====================================================================
# Pipeline
# =====================================================================
class ChestXRayPipeline:
    """
    Unified ChestXStudio inference pipeline:
      - Stage 1 CAD ensemble (4 multi-resolution models + 16x16 CAM)
      - Stage 2 SmolVLM-500M-Instruct + LoRA adapter (do_image_splitting=False)
      - Audited rulebook synthesis or standalone pure-VLM mode
    """

    def __init__(
        self,
        base_model_id: str = DEFAULT_BASE_MODEL,
        adapter_path: str | None = DEFAULT_ADAPTER_PATH,
        use_lora: bool = True,
        load_cad: bool = True,
        load_vlm: bool = True,
        cnn_device: str = "auto",
        llm_device: str = "auto",
    ):
        self.base_model_id = base_model_id
        resolved_adapter = resolve_adapter_path(adapter_path) if use_lora else None
        if use_lora and resolved_adapter is None:
            print(
                f"[VLM Engine] WARNING: adapter '{adapter_path}' not found -> using the UN-ADAPTED base model. "
                "Reports will NOT reflect any medical fine-tuning."
            )
        self.adapter_path = str(resolved_adapter) if resolved_adapter else None
        self.use_lora = resolved_adapter is not None

        self.adapter_meta: dict[str, Any] = {}
        if self.use_lora and (resolved_adapter / "rulebook_v2.json").is_file():
            try:
                self.adapter_meta = json.loads((resolved_adapter / "rulebook_v2.json").read_text(encoding="utf-8"))
            except Exception:
                self.adapter_meta = {"rulebook_format": "unknown"}
        self.is_rulebook_v2 = bool(self.adapter_meta)  # structured rulebook adapter (v2 or v3)
        self.rulebook_version = int(self.adapter_meta.get("rulebook_version", 2) or 2) if self.is_rulebook_v2 else 1
        self.vlm_image_size = int(self.adapter_meta.get("image_size", 512) or 512)

        self.cnn_device = resolve_cnn_device(cnn_device)
        self.llm_device, self.llm_dtype = resolve_llm_device(llm_device)

        self.ensemble_224: list[dict[str, Any]] = []
        self.resnet_512: dict[str, Any] | None = None
        if load_cad:
            self.ensemble_224, self.resnet_512 = load_multi_resolution_ensemble(device_str=self.cnn_device)

        self.processor = None
        self.llm_model = None
        if load_vlm:
            self._load_vlm()

    # ------------------------------------------------------------------
    @property
    def has_cad(self) -> bool:
        return bool(self.ensemble_224)

    @property
    def has_vlm(self) -> bool:
        return self.llm_model is not None

    @property
    def total_cad_models(self) -> int:
        return len(self.ensemble_224) + (1 if self.resnet_512 is not None else 0)

    def describe(self) -> str:
        """One-line summary of what is loaded (for UIs/logs)."""
        if not self.has_vlm:
            vlm = "VLM: not loaded"
        elif not self.use_lora:
            vlm = "VLM: base model (NO adapter)"
        else:
            kind = (f"v{self.rulebook_version} rulebook/CAD-authenticator" if self.is_rulebook_v2 else "v1 OpenI")
            vlm = f"VLM: {Path(self.adapter_path).name} ({kind})"
        cad = f"CAD: {self.total_cad_models} models on {self.cnn_device.upper()}" if self.has_cad else "CAD: not loaded"
        return f"{cad} | {vlm} on {self.llm_device.upper()}"

    # ------------------------------------------------------------------
    def _load_vlm(self) -> None:
        from transformers import AutoProcessor

        print(f"[VLM Engine] Loading {self.base_model_id} on {self.llm_device.upper()} ({self.llm_dtype})...")
        processor = None
        if self.use_lora:
            try:
                processor = _load_hf_with_offline_fallback(AutoProcessor.from_pretrained, self.adapter_path)
            except Exception:
                processor = None
        if processor is None:
            processor = _load_hf_with_offline_fallback(AutoProcessor.from_pretrained, self.base_model_id)

        processor.image_processor.do_image_splitting = False
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"

        model = _load_vlm_base(self.base_model_id, self.llm_dtype)
        if self.use_lora:
            from peft import PeftModel

            print(f"[VLM Engine] Attaching LoRA medical adapter: {self.adapter_path}")
            model = PeftModel.from_pretrained(model, self.adapter_path)
            try:
                model = model.merge_and_unload()  # plain model -> faster generation, identical outputs
            except Exception as exc:
                print(f"[VLM Engine] Adapter kept unmerged ({exc})")

        self.llm_model = model.to(device=self.llm_device, dtype=self.llm_dtype)
        self.llm_model.eval()
        self.processor = processor
        print(f"[VLM Engine] Ready. {self.describe()}")

    def _prepare_vlm_image(self, image: Image.Image) -> Image.Image:
        if self.is_rulebook_v2:
            # Must match training exactly (build_rulebook_dataset caches images this way).
            return normalize_cxr_to_rgb(image, image_size=self.vlm_image_size)
        if image.mode in ("L", "RGB", "RGBA", "P", "LA"):
            return image.convert("RGB").resize((512, 512))
        return normalize_cxr_to_rgb(image, image_size=512)  # 12/16-bit: avoid PIL saturation

    def _generate_vlm_text(
        self,
        image: Image.Image,
        user_prompt: str,
        max_new_tokens: int = 512,
    ) -> str:
        if not self.has_vlm:
            raise RuntimeError("VLM is not loaded.")
        image_rgb = self._prepare_vlm_image(image)
        if self.is_rulebook_v2 or not self.use_lora:
            system_text = system_prompt_for(self.rulebook_version) if self.is_rulebook_v2 else SYSTEM_RULEBOOK
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_text}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]},
            ]
        else:
            # OpenI v1 adapter was trained without a system role; match its native user prompt.
            native_prompt = (
                f"{user_prompt}\n"
                "Examine this frontal chest X-ray. Provide systematic physical findings first, "
                "followed by the clinical etiology and impression."
            )
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": native_prompt}]},
            ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[prompt], images=[[image_rgb]], return_tensors="pt")
        inputs = {
            k: v.to(device=self.llm_device, dtype=self.llm_dtype) if v.is_floating_point() else v.to(device=self.llm_device)
            for k, v in inputs.items()
        }

        input_len = inputs["input_ids"].shape[1]
        try:
            with torch.inference_mode():
                output_ids = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.08 if self.is_rulebook_v2 else 1.15,
                )
            decoded = self.processor.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()
        finally:
            del inputs
            _empty_device_cache(self.llm_device)
        return decoded

    # ------------------------------------------------------------------
    def analyze(
        self,
        image: Image.Image | str | os.PathLike[str],
        sensitivity_mode: str | float = "balanced",
        use_vlm: bool = True,
        mode: str = "audited",
    ) -> dict[str, Any]:
        """
        Runs end-to-end chest radiograph interpretation.

        Args:
            image: PIL image or path (12/16-bit PNG/TIFF supported)
            sensitivity_mode: 'sensitive' | 'balanced' | 'specific' (UI labels also accepted)
            use_vlm: whether to run the VLM in audited mode
            mode: 'audited' (Stage 1 CAD + Stage 2 VLM) or 'pure_vlm'
        Returns a dict with: report, overlay_img, telemetry_rows, cad_findings, near_misses,
        vlm_raw_text, vlm_findings, format_ok, format_errors, warnings, latency_seconds, mode.
        """
        if image is None:
            raise ValueError("Input image cannot be None.")
        image = load_xray_image(image)
        t0 = time.perf_counter()
        warnings: list[str] = []

        if mode == "pure_vlm" or not self.has_cad:
            if mode != "pure_vlm":
                warnings.append("CAD ensemble not loaded; ran the VLM alone.")
            if not self.has_vlm:
                raise RuntimeError("Neither the CAD ensemble nor the VLM is loaded.")
            raw_report = self._generate_vlm_text(
                image,
                PURE_USER_PROMPT,
                max_new_tokens=512 if self.is_rulebook_v2 else 250,
            )
            fmt_ok, fmt_errs = validate_rulebook_compliance(raw_report)
            vlm_findings = parse_report_findings(raw_report) if self.is_rulebook_v2 else {}
            if self.is_rulebook_v2:
                fmt_errs = fmt_errs + check_report_consistency(raw_report)
                fmt_ok = fmt_ok and not fmt_errs
            if is_non_diagnostic_report(raw_report):
                warnings.append("The VLM judged this image non-diagnostic (no interpretable chest anatomy).")

            overlay = display_rgb(image)
            telemetry_rows: list[list[str]] = []
            verification: dict[str, str] = {}
            report = raw_report
            if self.has_cad and vlm_findings:
                # Post-hoc verification: every VLM-asserted finding is checked against image-derived CAD evidence.
                cad_res = evaluate_single_image(
                    image, ensemble_224=self.ensemble_224, resnet_512=self.resnet_512,
                    sensitivity_offset=resolve_sensitivity_offset(sensitivity_mode), device_str=self.cnn_device,
                )
                verification = verify_findings_against_cad(vlm_findings, cad_res["all_records"])
                overlay = cad_res["overlay_img"]
                telemetry_rows = [list(r) for r in cad_res["telemetry_rows"]]
                report = raw_report.rstrip() + "\n\n[Post-hoc CAD verification of VLM findings]\n" + "\n".join(
                    f"- {PATHOLOGY_ONTOLOGY[c]['clinical_name']}: {v}" for c, v in verification.items()
                )
                unsupported = [c for c, v in verification.items() if v.startswith("NOT supported")]
                if unsupported:
                    warnings.append(
                        "VLM finding(s) not supported by the CAD ensemble: "
                        + ", ".join(PATHOLOGY_ONTOLOGY[c]["clinical_name"] for c in unsupported)
                        + ". Treat as possible hallucination."
                    )
            return {
                "report": report,
                "overlay_img": overlay,
                "telemetry_rows": telemetry_rows,
                "cad_findings": [],
                "near_misses": [],
                "vlm_raw_text": raw_report,
                "vlm_findings": vlm_findings,
                "vlm_verification": verification,
                "format_ok": fmt_ok,
                "format_errors": fmt_errs,
                "warnings": warnings,
                "latency_seconds": round(time.perf_counter() - t0, 2),
                "mode": "pure_vlm",
            }

        cad_res = evaluate_single_image(
            image,
            ensemble_224=self.ensemble_224,
            resnet_512=self.resnet_512,
            sensitivity_offset=resolve_sensitivity_offset(sensitivity_mode),
            device_str=self.cnn_device,
        )
        cad_findings = [dict(d) for d in cad_res["top_findings"]]
        telemetry_rows = [list(r) for r in cad_res["telemetry_rows"]]

        raw_vlm_text = ""
        vlm_findings: dict[str, str | None] = {}
        vlm_only: dict[str, str | None] = {}
        vlm_note: str | None = None
        if use_vlm and not self.has_vlm:
            warnings.append("VLM not loaded; report is CAD-only.")
        elif use_vlm:
            try:
                if self.is_rulebook_v2:
                    cad_summary = format_cad_summary(
                        [{"label": d["raw_label"], "zone": d["location"]} for d in cad_findings]
                    )
                    raw_vlm_text = self._generate_vlm_text(image, build_cad_prompt(cad_summary), max_new_tokens=512)
                    if is_non_diagnostic_report(raw_vlm_text):
                        warnings.append("The VLM judged this image non-diagnostic; verify image quality and that it is a chest radiograph.")
                        vlm_note = "VLM: image judged non-diagnostic; CAD results are unconfirmed"
                        for d in cad_findings:
                            d["vlm_check"] = "image non-diagnostic"
                    else:
                        vlm_findings = parse_report_findings(raw_vlm_text)
                        covered: set[str] = set()
                        for d in cad_findings:
                            related = _related_labels(_cad_canonical_label(d["raw_label"]))
                            covered |= related
                            d["vlm_check"] = "confirmed" if related & set(vlm_findings) else "not confirmed"
                        vlm_only = {c: z for c, z in vlm_findings.items() if c not in covered}
                        fmt_ok, _ = validate_rulebook_compliance(raw_vlm_text)
                        if not fmt_ok or check_report_consistency(raw_vlm_text):
                            vlm_note = "VLM output was malformed or internally inconsistent; its verdict may be unreliable"
                else:
                    if not cad_findings:
                        cad_summary = NO_CAD_FINDINGS_SUMMARY + "."
                    else:
                        cad_summary = "; ".join(
                            "{} at {} (Calibrated: {:.0%})".format(d["clinical_name"], d["location"], d["cal_prob"])
                            for d in cad_findings
                        )
                    user_prompt = f"Verified Ensemble CAD findings: {cad_summary}\n{PURE_USER_PROMPT}"
                    raw_vlm_text = self._generate_vlm_text(image, user_prompt, max_new_tokens=160)
            except Exception as exc:  # CAD report must survive a VLM failure
                traceback.print_exc()
                warnings.append(f"VLM generation failed ({type(exc).__name__}: {exc}); report is CAD-only.")
                raw_vlm_text = ""

        if any("vlm_check" in d for d in cad_findings):
            checks = {d["clinical_name"].title(): d["vlm_check"] for d in cad_findings}
            for row in telemetry_rows:
                row.append(checks.get(row[0], "-"))

        final_report = synthesize_audited_rulebook_report(
            "" if self.is_rulebook_v2 else raw_vlm_text,
            cad_findings,
            total_cad_models=self.total_cad_models,
            use_vlm_commentary=use_vlm and not self.is_rulebook_v2,
            vlm_only_findings=vlm_only,
            vlm_note=vlm_note,
        )
        fmt_ok, fmt_errs = validate_rulebook_compliance(final_report)

        return {
            "report": final_report,
            "overlay_img": cad_res["overlay_img"],
            "telemetry_rows": telemetry_rows,
            "cad_findings": cad_findings,
            "near_misses": cad_res["near_misses"],
            "vlm_raw_text": raw_vlm_text,
            "vlm_findings": vlm_findings,
            "format_ok": fmt_ok,
            "format_errors": fmt_errs,
            "warnings": warnings,
            "latency_seconds": round(time.perf_counter() - t0, 2),
            "mode": "audited",
        }


def find_default_xray(search_dir: str | os.PathLike[str] | None = None) -> str | None:
    """Returns the bundled sample radiograph, or the first image found in `search_dir` (non-recursive)."""
    if search_dir is None and DEFAULT_SAMPLE_XRAY.is_file():
        return str(DEFAULT_SAMPLE_XRAY)
    root = Path(search_dir) if search_dir else REPO_ROOT
    for sub in (root, root / "samples", root / "images", root / "test_images"):
        if sub.is_dir():
            found = sorted(
                f for f in sub.iterdir() if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTENSIONS
            )
            if found:
                return str(found[0])
    return None
