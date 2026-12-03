"""Async job queue, QA summary, CBZ packing, and pipeline backend for MTL service.

Covers both MTL-02 (job queue, pipeline execution, QA summary) and MTL-03
(restart_task, redo_page with preceding-page context, reclean_page).
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import server_common as sc
from mtl_service.params import apply_params_to_config, resolve_params
from mtl_service.workspace import (
    IMAGE_EXTENSIONS,
    ManagedTaskStore,
    TaskNotFoundError,
    natural_sort_key,
    utc_now_iso,
)

GPU_STAGES = {"extract", "render", "pipeline", "restart", "redo_page", "reclean_page"}


class JobNotFoundError(KeyError):
    """Raised when a job_id does not exist."""


class JobCancelledError(RuntimeError):
    """Raised internally when a job observes cancellation."""


@dataclass
class JobRecord:
    job_id: str
    task_id: str
    stage: str
    target_lang: Optional[str] = None
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: float = 0.0
    current_page: int = 0
    total_pages: int = 0
    message: str = "Queued"
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "task_id": self.task_id,
            "stage": self.stage,
            "target_lang": self.target_lang,
            "status": self.status,
            "progress": round(self.progress, 4),
            "current_page": self.current_page,
            "total_pages": self.total_pages,
            "message": self.message,
            "error": self.error,
            "result": self.result,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


ProgressCallback = Callable[[str, float, int, int, str], None]


# ---------------------------------------------------------------------------
# Pure helpers (tested directly without heavy ML deps)
# ---------------------------------------------------------------------------


def build_single_page_redo_context(
    pages_data: List[Dict[str, Any]],
    translations: Dict[str, Any],
    page_index: int,
    context_pages: int = 3,
) -> List[List[str]]:
    """Collect preceding-page ``source => translation`` pairs for single-page Redo.

    Rules (from docs/mcp-server.md §5.4):
      - Walks backwards from ``page_index - 1`` within the same chapter
        (stops when a ``chapter_start`` boundary is crossed).
      - Skips ``no_text`` pages and pages without any translated blocks.
      - Collects at most ``context_pages`` preceding pages, returned in
        chronological reading order (oldest -> most recent).
      - Never includes ``page_index`` itself or any later page (``> page_index``).
    """
    if context_pages <= 0 or page_index <= 0 or page_index >= len(pages_data):
        return []

    # Determine chapter boundary: if page_index itself starts a new chapter,
    # no earlier chapter pages should leak into its context.
    if pages_data[page_index].get("chapter_start"):
        return []

    collected_rev: List[List[str]] = []
    for idx in range(page_index - 1, -1, -1):
        page = pages_data[idx]
        if not page.get("no_text"):
            lines: List[str] = []
            for blk in page.get("blocks") or []:
                bid = blk.get("id")
                src = (blk.get("text") or "").strip()
                if not bid or not src:
                    continue
                tr_entry = translations.get(bid)
                if isinstance(tr_entry, dict):
                    tr_text = (tr_entry.get("text") or "").strip()
                elif isinstance(tr_entry, str):
                    tr_text = tr_entry.strip()
                else:
                    tr_text = ""
                if tr_text:
                    lines.append(f"{src} => {tr_text}")
            if lines:
                collected_rev.append(lines)
                if len(collected_rev) >= context_pages:
                    break
        if page.get("chapter_start"):
            # Included this chapter's first page; do not cross into previous chapter.
            break

    collected_rev.reverse()
    return collected_rev


def pack_dir_to_cbz(img_dir: Path, dest_cbz: Path) -> int:
    """Pack rendered images in ``img_dir`` in natural order into a valid CBZ."""
    files = [
        p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda p: natural_sort_key(p.name))
    if not files:
        raise FileNotFoundError(f"No rendered images found under {img_dir}")

    dest_cbz.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_cbz, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in files:
            zf.write(p, arcname=p.name)
    return len(files)


def compute_qa_summary(task_dir: Path, target_lang: str) -> Dict[str, Any]:
    """Summarize translation coverage and render-report overflow/small-font issues."""
    pages_path = task_dir / "pages.json"
    if not pages_path.is_file():
        return {
            "total_pages": 0,
            "translated_blocks": 0,
            "untranslated_blocks": 0,
            "overflow_blocks": 0,
            "small_font_blocks": 0,
            "problem_pages": [],
        }

    pages_doc = json.loads(pages_path.read_text(encoding="utf-8"))
    pages = pages_doc.get("pages") or []

    trans_map: Dict[str, str] = {}
    if sc.is_safe_lang(target_lang):
        trans_path = task_dir / "translations" / f"{target_lang}.json"
        if trans_path.is_file():
            raw_tr = json.loads(trans_path.read_text(encoding="utf-8"))
            entries = raw_tr.get("entries") if isinstance(raw_tr, dict) and "entries" in raw_tr else raw_tr
            if isinstance(entries, dict):
                for bid, val in entries.items():
                    if isinstance(val, dict):
                        trans_map[bid] = str(val.get("text") or "").strip()
                    elif isinstance(val, str):
                        trans_map[bid] = val.strip()

    report_blocks: Dict[str, Dict[str, Any]] = {}
    report_path = task_dir / "render_report.json"
    if report_path.is_file():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(rep, dict):
                for p_entry in rep.get("pages") or []:
                    for b_entry in (p_entry.get("blocks") or []):
                        bid = b_entry.get("id")
                        if bid:
                            report_blocks[bid] = b_entry
                if isinstance(rep.get("blocks"), dict):
                    report_blocks.update(rep["blocks"])
        except Exception:
            pass

    translated_blocks = 0
    untranslated_blocks = 0
    overflow_blocks = 0
    small_font_blocks = 0
    problem_pages: List[Dict[str, Any]] = []

    for p_idx, page in enumerate(pages):
        page_issues: List[Dict[str, Any]] = []
        for blk in page.get("blocks") or []:
            bid = blk.get("id", "")
            tr_text = trans_map.get(bid, "") or str(blk.get("translation") or "").strip()
            if tr_text:
                translated_blocks += 1
            else:
                untranslated_blocks += 1
                page_issues.append({"block_id": bid, "kind": "untranslated"})

            rep_b = report_blocks.get(bid)
            if isinstance(rep_b, dict):
                if rep_b.get("overflow"):
                    overflow_blocks += 1
                    page_issues.append({"block_id": bid, "kind": "overflow"})
                if rep_b.get("small_font") or rep_b.get("too_small"):
                    small_font_blocks += 1
                    page_issues.append({"block_id": bid, "kind": "small_font"})

        if page_issues:
            problem_pages.append(
                {
                    "page_index": page.get("index", p_idx),
                    "issue_count": len(page_issues),
                    "issues": page_issues,
                }
            )

    return {
        "total_pages": len(pages),
        "translated_blocks": translated_blocks,
        "untranslated_blocks": untranslated_blocks,
        "overflow_blocks": overflow_blocks,
        "small_font_blocks": small_font_blocks,
        "problem_pages": problem_pages,
    }


# ---------------------------------------------------------------------------
# Pipeline Backend (lazy-loads manga_translator_lite only when executing)
# ---------------------------------------------------------------------------


class PipelineBackend:
    """Abstract execution interface so tests can inject a lightweight fake backend."""

    def extract(
        self,
        task_dir: Path,
        params: Dict[str, Any],
        *,
        overwrite: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def translate(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        start_index: Optional[int],
        overwrite: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def review(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        overwrite: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def render(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        pack_cbz: bool,
        check: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def restart_task(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        keep_story: bool,
        keep_edited: bool,
        stop_after: str,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def redo_page(
        self,
        task_dir: Path,
        page_index: int,
        target_lang: str,
        params: Dict[str, Any],
        *,
        context_pages: int,
        retranslate: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def reclean_page(
        self,
        task_dir: Path,
        page_index: int,
        params: Dict[str, Any],
        *,
        redetect: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class MTLPipelineBackend(PipelineBackend):
    """Real backend delegating to ``manga_translator_lite.pipeline.*`` (lazy imported)."""

    def __init__(self, store: ManagedTaskStore, config_path: Optional[Path] = None) -> None:
        self.store = store
        self.config_path = config_path

    def _load_cfg(self, params: Dict[str, Any]):
        from manga_translator_lite.config import Config

        cfg_file = self.config_path
        if cfg_file is None:
            candidate = self.store.data_dir / "config.toml"
            if candidate.is_file():
                cfg_file = candidate
        base_cfg = Config.load(str(cfg_file) if cfg_file and cfg_file.is_file() else None)
        return apply_params_to_config(base_cfg, params)

    def _apply_box_scale(self, task_dir: Path, params: Dict[str, Any]) -> None:
        if "box_scale" not in params:
            return
        pages_path = task_dir / "pages.json"
        if not pages_path.is_file():
            return
        doc = json.loads(pages_path.read_text(encoding="utf-8"))
        doc["box_scale"] = float(params["box_scale"])
        pages_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    def extract(
        self,
        task_dir: Path,
        params: Dict[str, Any],
        *,
        overwrite: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        from manga_translator_lite.config import Detector, Inpainter
        from manga_translator_lite.detection import prepare as prepare_detection
        from manga_translator_lite.inpainting import prepare as prepare_inpainting
        from manga_translator_lite.ocr import prepare as prepare_ocr
        from manga_translator_lite.pipeline.extract import _extract_task, _select_device

        cfg = self._load_cfg(params)
        raw_dir = task_dir / "raw"
        task_name = task_dir.name

        async def _run():
            device = _select_device(cfg.use_gpu)
            await prepare_detection(cfg.detector.detector)
            if (
                cfg.detector.secondary_detector != Detector.none
                and cfg.detector.secondary_detector != cfg.detector.detector
            ):
                await prepare_detection(cfg.detector.secondary_detector)
            await prepare_ocr(cfg.ocr.ocr, device)
            if cfg.inpainter.inpainter != Inpainter.none:
                await prepare_inpainting(cfg.inpainter.inpainter, device)
            return await _extract_task(
                task_name,
                str(raw_dir),
                str(task_dir),
                cfg,
                device,
                verbose=False,
                target_lang=params.get("target_lang"),
                overwrite=overwrite,
            )

        on_progress("extract", 0.05, 0, 0, "Running detection, OCR, and inpainting")
        ws = asyncio.run(_run())
        self._apply_box_scale(task_dir, params)
        target_lang = params.get("target_lang")
        if target_lang and sc.is_safe_lang(str(target_lang)):
            self.store.update_language_status(
                task_dir.name, str(target_lang), {"state": "extracted"}
            )
        on_progress("extract", 1.0, len(ws.pages), len(ws.pages), "Extract complete")
        return {"page_count": len(ws.pages)}

    def translate(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        start_index: Optional[int],
        overwrite: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        from manga_translator_lite.pipeline.schema import load_workspace
        from manga_translator_lite.pipeline.translate import _translate_task

        cfg = self._load_cfg({**params, "target_lang": target_lang})
        ws = load_workspace(str(task_dir))
        ws.target_lang = target_lang
        on_progress("translate", 0.05, 0, len(ws.pages), f"Translating into {target_lang}")
        ws = asyncio.run(
            _translate_task(
                ws,
                cfg,
                overwrite=overwrite,
                start_index=start_index,
                reference_langs=cfg.translator.reference_langs,
            )
        )
        self.store.update_language_status(
            task_dir.name, target_lang, {"state": "ready_for_review"}
        )
        on_progress("translate", 1.0, len(ws.pages), len(ws.pages), "Translate complete")
        return {"target_lang": target_lang, "page_count": len(ws.pages)}

    def review(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        overwrite: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        from manga_translator_lite.pipeline.schema import load_translations, load_workspace
        from manga_translator_lite.pipeline.translate import _run_review_for_task

        cfg = self._load_cfg({**params, "target_lang": target_lang})
        ws = load_workspace(str(task_dir))
        ws.target_lang = target_lang
        translations = load_translations(ws.root, target_lang)
        on_progress("review", 0.1, 0, len(ws.pages), f"Reviewing {target_lang}")
        asyncio.run(_run_review_for_task(ws, translations, cfg, overwrite=overwrite))
        self.store.update_language_status(
            task_dir.name, target_lang, {"state": "reviewed", "reviewed": True}
        )
        on_progress("review", 1.0, len(ws.pages), len(ws.pages), "Review complete")
        return {"target_lang": target_lang, "reviewed": True}

    def render(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        pack_cbz: bool,
        check: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        from manga_translator_lite.pipeline.render import _render_task

        cfg = self._load_cfg({**params, "target_lang": target_lang})
        if params.get("_apply_box_scale"):
            self._apply_box_scale(task_dir, params)
        # Ensure pages.json points target_lang to requested language for render
        pages_path = task_dir / "pages.json"
        if pages_path.is_file():
            doc = json.loads(pages_path.read_text(encoding="utf-8"))
            if doc.get("target_lang") != target_lang:
                doc["target_lang"] = target_lang
                pages_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

        on_progress("render", 0.1, 0, 0, f"Rendering {target_lang}")
        with tempfile.TemporaryDirectory(prefix="mtl_render_") as tmp_dir:
            out_dir = Path(tmp_dir) / "out"
            out_dir.mkdir()
            written = asyncio.run(_render_task(task_dir.name, str(task_dir), str(out_dir), cfg))
            result: Dict[str, Any] = {
                "target_lang": target_lang,
                "rendered_pages": len(written),
            }
            if pack_cbz:
                tmp_cbz = Path(tmp_dir) / f"{target_lang}.cbz"
                pack_dir_to_cbz(out_dir, tmp_cbz)
                saved = self.store.save_export_cbz(task_dir.name, target_lang, tmp_cbz)
                result["export_bytes"] = saved["bytes"]
                result["export_sha256"] = saved["sha256"]
        self.store.update_language_status(task_dir.name, target_lang, {"state": "rendered"})
        on_progress("render", 1.0, len(written), len(written), "Render complete")
        return result

    def restart_task(
        self,
        task_dir: Path,
        target_lang: str,
        params: Dict[str, Any],
        *,
        keep_story: bool,
        keep_edited: bool,
        stop_after: str,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        if not keep_story:
            story_file = task_dir / "story.txt"
            if story_file.is_file():
                story_file.unlink()
            story_dir = task_dir / "story"
            if story_dir.is_dir():
                shutil.rmtree(story_dir, ignore_errors=True)

        if not keep_edited:
            # Wipe existing pages.json & target language translation for a clean restart
            pages_file = task_dir / "pages.json"
            if pages_file.is_file():
                pages_file.unlink()
            clean_dir = task_dir / "clean"
            if clean_dir.is_dir():
                shutil.rmtree(clean_dir, ignore_errors=True)
                clean_dir.mkdir(exist_ok=True)
            trans_file = task_dir / "translations" / f"{target_lang}.json"
            if trans_file.is_file():
                trans_file.unlink()
            layout_file = task_dir / "translations" / f"{target_lang}.layout.json"
            if layout_file.is_file():
                layout_file.unlink()
            reviewed_file = task_dir / "translations" / f"{target_lang}.reviewed"
            if reviewed_file.is_file():
                reviewed_file.unlink()

        res: Dict[str, Any] = {"restarted": True, "target_lang": target_lang}
        res["extract"] = self.extract(
            task_dir,
            params,
            overwrite=True,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        if stop_after in ("translate", "render"):
            res["translate"] = self.translate(
                task_dir,
                target_lang,
                params,
                start_index=None,
                overwrite=not keep_edited,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        if stop_after == "render":
            res["render"] = self.render(
                task_dir,
                target_lang,
                params,
                pack_cbz=True,
                check=False,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        return res

    def redo_page(
        self,
        task_dir: Path,
        page_index: int,
        target_lang: str,
        params: Dict[str, Any],
        *,
        context_pages: int,
        retranslate: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        from manga_translator_lite.config import Detector, Inpainter
        from manga_translator_lite.detection import prepare as prepare_detection
        from manga_translator_lite.inpainting import prepare as prepare_inpainting
        from manga_translator_lite.ocr import prepare as prepare_ocr
        from manga_translator_lite.pipeline.extract import _process_image, _select_device
        from manga_translator_lite.pipeline.schema import (
            Translation,
            load_glossary,
            load_translations,
            load_workspace,
            save_translations,
            save_workspace,
        )
        from manga_translator_lite.pipeline.translate import (
            _block_source_hash,
            _capacity_hint,
            _format_glossary_context,
            _load_story_description,
            _page_image_path,
            _resolve_reference_lang_codes,
        )
        from manga_translator_lite.translators import TranslationItem, build_translator

        cfg = self._load_cfg({**params, "target_lang": target_lang})
        ws = load_workspace(str(task_dir))
        if page_index < 0 or page_index >= len(ws.pages):
            raise ValueError(f"page_index {page_index} out of range (0..{len(ws.pages) - 1})")

        old_page = ws.pages[page_index]
        raw_dir = task_dir / "raw"
        img_path = raw_dir / os.path.basename(old_page.original or old_page.name)
        if not img_path.is_file():
            # Fall back to matching index prefix in raw/
            matches = sorted(raw_dir.glob(f"{page_index:04d}.*"))
            if not matches:
                raise FileNotFoundError(f"Source image for page {page_index} not found in {raw_dir}")
            img_path = matches[0]

        async def _run_redo():
            device = _select_device(cfg.use_gpu)
            await prepare_detection(cfg.detector.detector)
            if (
                cfg.detector.secondary_detector != Detector.none
                and cfg.detector.secondary_detector != cfg.detector.detector
            ):
                await prepare_detection(cfg.detector.secondary_detector)
            await prepare_ocr(cfg.ocr.ocr, device)
            raw_cm = getattr(cfg.inpainter, "cover_mode", "normal")
            cm_val = str(getattr(raw_cm, "value", raw_cm) or "normal").lower()
            skip_inpaint_prep = page_index == 0 and cm_val in ("overlay", "skip")
            if cfg.inpainter.inpainter != Inpainter.none and not skip_inpaint_prep:
                await prepare_inpainting(cfg.inpainter.inpainter, device)

            on_progress("redo_page", 0.25, page_index, len(ws.pages), f"Re-extracting page {page_index}")
            new_page = await _process_image(str(img_path), page_index, cfg, device, ws, verbose=False)
            # Preserve chapter marker from old page
            new_page.chapter_start = old_page.chapter_start
            new_page.chapter_name = old_page.chapter_name

            # Guard against block-ID collisions after page reordering or deletion:
            # _process_image names blocks p{page_index:04d}_b{i:03d}, which may already
            # belong to another page that used to occupy page_index.
            other_ids = {
                blk.id
                for idx, p in enumerate(ws.pages)
                if idx != page_index
                for blk in p.blocks
            }
            if any(blk.id in other_ids for blk in new_page.blocks):
                nonce = secrets.token_hex(3)
                for b_idx, blk in enumerate(new_page.blocks):
                    cand = f"p{page_index:04d}_{nonce}_b{b_idx:03d}"
                    while cand in other_ids:
                        nonce = secrets.token_hex(3)
                        cand = f"p{page_index:04d}_{nonce}_b{b_idx:03d}"
                    blk.id = cand

            ws.pages[page_index] = new_page
            save_workspace(ws)

            translations = load_translations(ws.root, target_lang)
            # Remove stale translation & layout override keys belonging strictly to old_page
            old_block_ids = {old_blk.id for old_blk in old_page.blocks} - other_ids
            for bid in old_block_ids:
                translations.pop(bid, None)
            if old_block_ids:
                trans_dir = task_dir / "translations"
                if trans_dir.is_dir():
                    for lf in trans_dir.glob("*.layout.json"):
                        try:
                            ldoc = json.loads(lf.read_text(encoding="utf-8"))
                            if isinstance(ldoc, dict):
                                blocks_map = ldoc.get("blocks") if isinstance(ldoc.get("blocks"), dict) else ldoc
                                changed = False
                                for bid in old_block_ids:
                                    if bid in blocks_map:
                                        blocks_map.pop(bid, None)
                                        changed = True
                                if changed:
                                    lf.write_text(
                                        json.dumps(ldoc, ensure_ascii=False, indent=2),
                                        encoding="utf-8",
                                    )
                        except Exception:
                            pass

            translated_count = 0
            if retranslate and not new_page.no_text and new_page.blocks:
                on_progress("redo_page", 0.65, page_index, len(ws.pages), f"Re-translating page {page_index} with context")
                pages_raw = json.loads((task_dir / "pages.json").read_text(encoding="utf-8")).get("pages") or []
                tr_dict = {bid: {"text": t.text} for bid, t in translations.items()}
                ctx_pages = build_single_page_redo_context(
                    pages_raw, tr_dict, page_index, context_pages=context_pages
                )

                translator = build_translator(cfg.translator)
                story = _load_story_description(ws.root)
                if story and hasattr(translator, "set_story_context"):
                    translator.set_story_context(story)
                glossary = load_glossary(ws.root)
                g_ctx = _format_glossary_context(glossary, target_lang)
                if g_ctx and hasattr(translator, "set_glossary_context"):
                    translator.set_glossary_context(g_ctx)
                for ctx_lines in ctx_pages:
                    translator.add_context_page(ctx_lines)

                ref_codes = _resolve_reference_lang_codes(ws.root, target_lang, cfg.translator.reference_langs)
                ref_maps = {code: load_translations(ws.root, code) for code in ref_codes}
                img_for_vision = _page_image_path(ws, new_page)

                page_items: List[TranslationItem] = []
                for blk in new_page.blocks:
                    refs = {
                        code: rm[blk.id].text
                        for code, rm in ref_maps.items()
                        if blk.id in rm and rm[blk.id].text
                    }
                    page_items.append(
                        TranslationItem(
                            id=blk.id,
                            text=blk.text,
                            page_index=page_index,
                            image_path=img_for_vision,
                            source_hash=_block_source_hash(blk),
                            kind=blk.kind,
                            speaker=blk.speaker,
                            section_id=blk.section_id,
                            article_id=blk.article_id,
                            direction=blk.direction,
                            bbox=blk.bbox,
                            capacity_hint=_capacity_hint(blk, target_lang),
                            references=refs,
                        )
                    )
                await translator.translate(page_items, add_context=False)
                profile = str(getattr(cfg.translator.profile, "value", cfg.translator.profile))
                for item in page_items:
                    if item.translation:
                        translations[item.id] = Translation(
                            text=item.translation,
                            edited=False,
                            source_hash=item.source_hash,
                            profile=profile,
                        )
                        translated_count += 1

            save_translations(ws.root, target_lang, translations)
            return {
                "page_index": page_index,
                "blocks": len(new_page.blocks),
                "translated_blocks": translated_count,
                "no_text": new_page.no_text,
            }

        res = asyncio.run(_run_redo())
        self.store.update_language_status(task_dir.name, target_lang, {"state": "ready_for_review"})
        on_progress("redo_page", 1.0, page_index + 1, len(ws.pages), f"Page {page_index} redo complete")
        return res

    def reclean_page(
        self,
        task_dir: Path,
        page_index: int,
        params: Dict[str, Any],
        *,
        redetect: bool,
        cancel_event: threading.Event,
        on_progress: ProgressCallback,
    ) -> Dict[str, Any]:
        import cv2
        import numpy as np
        from PIL import Image
        from manga_translator_lite.config import Inpainter
        from manga_translator_lite.detection import prepare as prepare_detection
        from manga_translator_lite.inpainting import (
            dispatch as dispatch_inpainting,
            prepare as prepare_inpainting,
        )
        from manga_translator_lite.pipeline.extract import (
            _dispatch_det,
            _free_vram,
            _select_device,
        )
        from manga_translator_lite.pipeline.schema import load_workspace

        cfg = self._load_cfg(params)
        ws = load_workspace(str(task_dir))
        if page_index < 0 or page_index >= len(ws.pages):
            raise ValueError(f"page_index {page_index} out of range (0..{len(ws.pages) - 1})")

        page = ws.pages[page_index]
        if not page.clean:
            return {"page_index": page_index, "recleaned": False, "reason": "no_clean_image"}

        clean_path = sc.confine(page.clean, task_dir)
        if clean_path is None or not clean_path.is_file():
            raise FileNotFoundError(f"Clean image for page {page_index} not found")

        # Snapshot versioned backup clean.bak.NNN (keep at most 5 backups)
        existing_baks = sorted(
            p for p in task_dir.iterdir() if p.is_dir() and p.name.startswith("clean.bak.")
        )
        next_num = 1
        if existing_baks:
            try:
                next_num = int(existing_baks[-1].name.split(".")[-1]) + 1
            except ValueError:
                next_num = len(existing_baks) + 1
        while len(existing_baks) >= 5:
            shutil.rmtree(existing_baks.pop(0), ignore_errors=True)
        bak_dir = task_dir / f"clean.bak.{next_num:03d}"
        bak_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clean_path, bak_dir / clean_path.name)

        with Image.open(clean_path) as im:
            img_rgb = np.array(im.convert("RGB"))
        h, w = img_rgb.shape[:2]

        async def _run_reclean() -> bool:
            device = _select_device(cfg.use_gpu)
            mask = np.zeros((h, w), dtype=np.uint8)
            if redetect:
                await prepare_detection(cfg.detector.detector)
                _, mask_raw, det_mask = await _dispatch_det(
                    cfg,
                    cfg.detector.detector,
                    img_rgb,
                    device,
                    False,
                    cfg.detector.box_threshold,
                )
                src_mask = det_mask if det_mask is not None else mask_raw
                if src_mask is not None:
                    if src_mask.shape[:2] != (h, w):
                        src_mask = cv2.resize(src_mask, (w, h), interpolation=cv2.INTER_LINEAR)
                    mask[src_mask > 0] = 255
                    mask = cv2.dilate(
                        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    )
            else:
                polys = []
                for blk in page.blocks:
                    if blk.polygon:
                        polys.append(np.array(blk.polygon, dtype=np.int32))
                for er in getattr(page, "erase_regions", None) or []:
                    polys.append(np.array(er, dtype=np.int32))
                if polys:
                    cv2.fillPoly(mask, polys, 255)
                    mask = cv2.dilate(
                        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                    )

            if not mask.any() or cfg.inpainter.inpainter == Inpainter.none:
                return False

            _free_vram(device)
            await prepare_inpainting(cfg.inpainter.inpainter, device)
            inpainted = await dispatch_inpainting(
                cfg.inpainter.inpainter,
                img_rgb,
                mask,
                cfg.inpainter,
                cfg.inpainter.inpainting_size,
                device,
                False,
            )
            Image.fromarray(inpainted).save(clean_path, format="PNG", optimize=True)
            return True

        on_progress("reclean_page", 0.2, page_index, len(ws.pages), f"Recleaning page {page_index}")
        erased = asyncio.run(_run_reclean())
        on_progress("reclean_page", 1.0, page_index + 1, len(ws.pages), f"Page {page_index} reclean complete")
        return {"page_index": page_index, "recleaned": erased}


# ---------------------------------------------------------------------------
# JobManager
# ---------------------------------------------------------------------------


class JobManager:
    """Thread-safe async job queue with separate GPU (serial) and LLM executors."""

    def __init__(
        self,
        store: ManagedTaskStore,
        backend: Optional[PipelineBackend] = None,
        *,
        llm_workers: int = 2,
    ) -> None:
        self.store = store
        self.backend = backend or MTLPipelineBackend(store)
        self._gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mtl-gpu")
        self._llm_pool = ThreadPoolExecutor(
            max_workers=max(1, llm_workers), thread_name_prefix="mtl-llm"
        )
        self._lock = threading.RLock()
        self._jobs: Dict[str, JobRecord] = {}

    def shutdown(self) -> None:
        self._gpu_pool.shutdown(wait=False)
        self._llm_pool.shutdown(wait=False)

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1 for j in self._jobs.values() if j.status in ("queued", "running")
            )

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise JobNotFoundError(f"Job not found: {job_id}")
            return rec.to_dict()

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise JobNotFoundError(f"Job not found: {job_id}")
            if rec.status in ("completed", "failed", "cancelled"):
                return {"cancelled": False, "status": rec.status}
            rec.cancel_event.set()
            if rec.status == "queued":
                rec.status = "cancelled"
                rec.message = "Cancelled before start"
                rec.updated_at = utc_now_iso()
            return {"cancelled": True, "status": rec.status}

    def submit(
        self,
        *,
        task_id: str,
        stage: str,
        target_lang: Optional[str],
        fn: Callable[[JobRecord, ProgressCallback], Dict[str, Any]],
        uses_gpu: bool = True,
    ) -> Dict[str, Any]:
        # Validate task exists upfront
        meta = self.store.get_task(task_id)
        job_id = secrets.token_hex(8)
        rec = JobRecord(
            job_id=job_id,
            task_id=task_id,
            stage=stage,
            target_lang=target_lang,
            total_pages=int(meta.get("page_count") or 0),
        )
        with self._lock:
            self._jobs[job_id] = rec

        def _on_progress(
            st: str, prog: float, cur_page: int, total_pages: int, msg: str
        ) -> None:
            if rec.cancel_event.is_set():
                raise JobCancelledError("Job cancelled")
            with self._lock:
                rec.stage = st or rec.stage
                rec.progress = max(0.0, min(1.0, float(prog)))
                if cur_page:
                    rec.current_page = cur_page
                if total_pages:
                    rec.total_pages = total_pages
                rec.message = msg
                rec.updated_at = utc_now_iso()

        def _worker() -> None:
            with self._lock:
                if rec.cancel_event.is_set() or rec.status == "cancelled":
                    rec.status = "cancelled"
                    rec.updated_at = utc_now_iso()
                    return
                rec.status = "running"
                rec.message = f"Running {stage}"
                rec.updated_at = utc_now_iso()

            try:
                result = fn(rec, _on_progress)
                with self._lock:
                    if rec.cancel_event.is_set():
                        rec.status = "cancelled"
                        rec.message = "Cancelled"
                    else:
                        rec.status = "completed"
                        rec.progress = 1.0
                        rec.result = result
                        rec.message = "Completed"
                    rec.updated_at = utc_now_iso()
            except JobCancelledError:
                with self._lock:
                    rec.status = "cancelled"
                    rec.message = "Cancelled"
                    rec.updated_at = utc_now_iso()
            except Exception as exc:
                with self._lock:
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.message = f"Failed: {exc}"
                    rec.updated_at = utc_now_iso()

        pool = self._gpu_pool if uses_gpu else self._llm_pool
        pool.submit(_worker)
        return rec.to_dict()

    # ------------------------------------------------------------------
    # High-level action dispatchers (shared by MCP and embedded editor)
    # ------------------------------------------------------------------

    def _effective_params(
        self, task_id: str, params: Optional[Dict[str, Any]], persist: bool = True
    ) -> Dict[str, Any]:
        meta = self.store.get_task(task_id)
        resolved = resolve_params(
            meta.get("params") or {},
            params or {},
            data_dir=self.store.data_dir,
        )
        if persist and params:
            self.store.update_task_meta(task_id, {"params": resolved})
        return resolved

    def submit_pipeline(
        self,
        task_id: str,
        target_lang: str,
        *,
        stop_after: str = "translate",
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not sc.is_safe_lang(target_lang):
            raise ValueError(f"Invalid target_lang: {target_lang!r}")
        if stop_after not in ("extract", "translate", "render"):
            raise ValueError("stop_after must be one of: extract, translate, render")
        resolved = self._effective_params(task_id, {**(params or {}), "target_lang": target_lang})
        tdir = self.store.task_dir(task_id)

        def _run(rec: JobRecord, on_prog: ProgressCallback) -> Dict[str, Any]:
            out: Dict[str, Any] = {"target_lang": target_lang, "stop_after": stop_after}
            out["extract"] = self.backend.extract(
                tdir, resolved, overwrite=False, cancel_event=rec.cancel_event, on_progress=on_prog
            )
            if stop_after in ("translate", "render"):
                out["translate"] = self.backend.translate(
                    tdir,
                    target_lang,
                    resolved,
                    start_index=None,
                    overwrite=False,
                    cancel_event=rec.cancel_event,
                    on_progress=on_prog,
                )
            if stop_after == "render":
                out["render"] = self.backend.render(
                    tdir,
                    target_lang,
                    resolved,
                    pack_cbz=True,
                    check=False,
                    cancel_event=rec.cancel_event,
                    on_progress=on_prog,
                )
            return out

        return self.submit(
            task_id=task_id, stage="pipeline", target_lang=target_lang, fn=_run, uses_gpu=True
        )

    def submit_extract(
        self,
        task_id: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        resolved = self._effective_params(task_id, params)
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="extract",
            target_lang=resolved.get("target_lang"),
            fn=lambda rec, prog: self.backend.extract(
                tdir, resolved, overwrite=overwrite, cancel_event=rec.cancel_event, on_progress=prog
            ),
            uses_gpu=True,
        )

    def submit_translate(
        self,
        task_id: str,
        target_lang: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        start_index: Optional[int] = None,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        if not sc.is_safe_lang(target_lang):
            raise ValueError(f"Invalid target_lang: {target_lang!r}")
        resolved = self._effective_params(task_id, {**(params or {}), "target_lang": target_lang})
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="translate",
            target_lang=target_lang,
            fn=lambda rec, prog: self.backend.translate(
                tdir,
                target_lang,
                resolved,
                start_index=start_index,
                overwrite=overwrite,
                cancel_event=rec.cancel_event,
                on_progress=prog,
            ),
            uses_gpu=False,
        )

    def submit_review(
        self,
        task_id: str,
        target_lang: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        if not sc.is_safe_lang(target_lang):
            raise ValueError(f"Invalid target_lang: {target_lang!r}")
        resolved = self._effective_params(task_id, params, persist=False)
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="review",
            target_lang=target_lang,
            fn=lambda rec, prog: self.backend.review(
                tdir,
                target_lang,
                resolved,
                overwrite=overwrite,
                cancel_event=rec.cancel_event,
                on_progress=prog,
            ),
            uses_gpu=False,
        )

    def submit_render(
        self,
        task_id: str,
        target_lang: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        pack_cbz: bool = True,
        check: bool = False,
    ) -> Dict[str, Any]:
        if not sc.is_safe_lang(target_lang):
            raise ValueError(f"Invalid target_lang: {target_lang!r}")
        resolved = self._effective_params(task_id, params, persist=bool(params))
        if params and "box_scale" in params:
            resolved = {**resolved, "_apply_box_scale": True}
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="render",
            target_lang=target_lang,
            fn=lambda rec, prog: self.backend.render(
                tdir,
                target_lang,
                resolved,
                pack_cbz=pack_cbz,
                check=check,
                cancel_event=rec.cancel_event,
                on_progress=prog,
            ),
            uses_gpu=True,
        )

    def submit_restart(
        self,
        task_id: str,
        target_lang: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        keep_story: bool = True,
        keep_edited: bool = False,
        stop_after: str = "translate",
    ) -> Dict[str, Any]:
        if not sc.is_safe_lang(target_lang):
            raise ValueError(f"Invalid target_lang: {target_lang!r}")
        if stop_after not in ("extract", "translate", "render"):
            raise ValueError("stop_after must be one of: extract, translate, render")
        resolved = self._effective_params(task_id, {**(params or {}), "target_lang": target_lang})
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="restart",
            target_lang=target_lang,
            fn=lambda rec, prog: self.backend.restart_task(
                tdir,
                target_lang,
                resolved,
                keep_story=keep_story,
                keep_edited=keep_edited,
                stop_after=stop_after,
                cancel_event=rec.cancel_event,
                on_progress=prog,
            ),
            uses_gpu=True,
        )

    def submit_redo_page(
        self,
        task_id: str,
        page_index: int,
        target_lang: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        context_pages: int = 3,
        retranslate: bool = True,
    ) -> Dict[str, Any]:
        if not sc.is_safe_lang(target_lang):
            raise ValueError(f"Invalid target_lang: {target_lang!r}")
        if not isinstance(page_index, int) or page_index < 0:
            raise ValueError("page_index must be a non-negative integer")
        resolved = self._effective_params(task_id, params, persist=False)
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="redo_page",
            target_lang=target_lang,
            fn=lambda rec, prog: self.backend.redo_page(
                tdir,
                page_index,
                target_lang,
                resolved,
                context_pages=max(0, int(context_pages)),
                retranslate=bool(retranslate),
                cancel_event=rec.cancel_event,
                on_progress=prog,
            ),
            uses_gpu=True,
        )

    def submit_reclean_page(
        self,
        task_id: str,
        page_index: int,
        *,
        redetect: bool = True,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not isinstance(page_index, int) or page_index < 0:
            raise ValueError("page_index must be a non-negative integer")
        resolved = self._effective_params(task_id, params, persist=False)
        tdir = self.store.task_dir(task_id)
        return self.submit(
            task_id=task_id,
            stage="reclean_page",
            target_lang=None,
            fn=lambda rec, prog: self.backend.reclean_page(
                tdir,
                page_index,
                resolved,
                redetect=bool(redetect),
                cancel_event=rec.cancel_event,
                on_progress=prog,
            ),
            uses_gpu=True,
        )
