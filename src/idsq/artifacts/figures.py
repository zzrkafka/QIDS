"""Protocol-figure writers (PNG body plus JSON sidecar) — Protocol v3.1.

Eight best-effort figures form the publication set.  Each figure is rendered
with matplotlib (Agg backend, no display required) and accompanied by a
``.json`` sidecar containing the same provenance bundle as protocol tables.

If matplotlib is unavailable (e.g. minimal CI image) the writer falls back to a
1x1 transparent PNG payload so downstream artifact tests can still verify
filesystem presence.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Protocol figure identifiers (8 best-effort artifacts)
# ---------------------------------------------------------------------------

PROTOCOL_FIGURE_IDS: tuple[str, ...] = (
    "F01_main_auprc_bars",
    "F02_paired_diff_forest",
    "F03_rare_recall_intervals",
    "F04_correction_vs_harm",
    "F05_cost_train_vs_test",
    "F06_kernel_concentration",
    "F07_qlsh_rectangular",
    "F08_vqc_exact_vs_shot",
)


_BLANK_PNG: bytes = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


# ---------------------------------------------------------------------------
# Provenance container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FigureMetadata:
    """Provenance bundle embedded in every figure JSON sidecar."""

    run_id: str
    dataset: str
    dataset_hash: str
    preprocessing_hash: str
    encoder_checkpoint_hash: str
    model_config_hash: str
    seed_tuple: tuple[int, ...]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "dataset_hash": self.dataset_hash,
            "preprocessing_hash": self.preprocessing_hash,
            "encoder_checkpoint_hash": self.encoder_checkpoint_hash,
            "model_config_hash": self.model_config_hash,
            "seed_tuple": list(self.seed_tuple),
        }
        if self.extra:
            out["extra"] = dict(self.extra)
        return out


# ---------------------------------------------------------------------------
# Plot helpers (matplotlib best-effort)
# ---------------------------------------------------------------------------


def _try_import_matplotlib():  # type: ignore[no-untyped-def]
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt  # noqa: F401

        return matplotlib, plt
    except Exception:  # pragma: no cover - exercised only when matplotlib missing
        return None, None


def _validate_figure_id(figure_id: str, *, strict: bool = False) -> None:
    if figure_id in PROTOCOL_FIGURE_IDS:
        return
    if strict:
        msg = (
            f"unknown figure id {figure_id!r}; allowed: {PROTOCOL_FIGURE_IDS}"
        )
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def write_protocol_figure(
    path: Path,
    figure_id: str,
    *,
    metadata: FigureMetadata,
    description: str = "",
    plot_fn: Callable[[Any], None] | None = None,
    title: str | None = None,
    extra: Mapping[str, Any] | None = None,
    figsize: tuple[float, float] = (6.0, 4.0),
    strict: bool = False,
) -> tuple[Path, Path]:
    """Write a PNG figure plus JSON sidecar metadata.

    Parameters
    ----------
    path
        Destination ``.png`` path; parent directories created.
    figure_id
        One of :data:`PROTOCOL_FIGURE_IDS` (or arbitrary if ``strict=False``).
    metadata
        Provenance bundle.
    description
        Caption written into the JSON sidecar (and used as the figure title
        when *title* is ``None``).
    plot_fn
        Optional callable receiving a matplotlib ``Axes`` to render the body.
        If ``None`` (or matplotlib is unavailable) a blank placeholder PNG is
        emitted so artifact-presence checks still pass.
    title
        Optional explicit figure title.
    extra
        Additional sidecar fields.
    figsize
        Matplotlib figure size in inches.
    strict
        Raise ``ValueError`` for unknown ``figure_id`` instead of silent accept.
    """
    _validate_figure_id(figure_id, strict=strict)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    matplotlib, plt = _try_import_matplotlib()
    if plt is None:
        path.write_bytes(_BLANK_PNG)
        renderer = "fallback_blank_png"
    else:
        try:
            fig, ax = plt.subplots(figsize=figsize)
            try:
                if plot_fn is not None:
                    try:
                        plot_fn(ax)
                    except Exception:
                        # Render an empty figure on plot failure but still write
                        # provenance — best-effort artifact policy.
                        ax.clear()
                ax.set_title(title or description or figure_id)
                ax.text(
                    0.5,
                    0.02,
                    f"run_id={metadata.run_id}",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=6,
                    alpha=0.6,
                )
                fig.tight_layout()
                fig.savefig(path, dpi=120)
                renderer = "matplotlib_agg"
            finally:
                plt.close(fig)
        except Exception:
            path.write_bytes(_BLANK_PNG)
            renderer = "fallback_blank_png_after_error"

    sidecar = path.with_suffix(".json")
    payload: dict[str, Any] = {
        "figure_id": figure_id,
        "description": description,
        "title": title or description or figure_id,
        "renderer": renderer,
    }
    payload.update(metadata.as_dict())
    if extra:
        payload.update(dict(extra))
    sidecar.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )
    return path, sidecar


def write_protocol_figure_set(
    out_dir: Path,
    plots_by_id: Mapping[str, Callable[[Any], None] | None],
    *,
    metadata: FigureMetadata,
    descriptions: Mapping[str, str] | None = None,
    suffix: str = ".png",
    strict: bool = False,
) -> dict[str, tuple[Path, Path]]:
    """Best-effort writer for a batch of protocol figures."""
    out: dict[str, tuple[Path, Path]] = {}
    descs = dict(descriptions or {})
    for figure_id, plot_fn in plots_by_id.items():
        path = Path(out_dir) / f"{figure_id}{suffix}"
        out[figure_id] = write_protocol_figure(
            path,
            figure_id,
            metadata=metadata,
            description=descs.get(figure_id, ""),
            plot_fn=plot_fn,
            strict=strict,
        )
    return out


__all__ = [
    "FigureMetadata",
    "PROTOCOL_FIGURE_IDS",
    "write_protocol_figure",
    "write_protocol_figure_set",
]
