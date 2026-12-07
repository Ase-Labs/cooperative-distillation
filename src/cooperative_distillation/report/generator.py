"""Round and experiment reports, plus an automatically derived claim matrix.

Two things are unusual here on purpose.

**The claim matrix is generated, not written.**  Each claim is emitted with the
status the statistics support -- ``Supported``, ``Supported for the tested
configuration``, ``Not supported``, ``Not claimed`` -- and a claim whose
preconditions are missing is emitted as ``Not claimed`` with the reason.  A
hand-written claim table drifts from the numbers; a generated one cannot.

**A simulated run says so at the top, in the largest element on the page.**  The
fastest route to a false result in this project is a simulated run whose report
looks exactly like a real one.

Charts are inline SVG generated in plain Python: no dependency, no CDN, no
network, and the report opens from a USB stick in five years.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["round_report_markdown", "claim_matrix", "experiment_dashboard_html"]

# accessible, colour-blind-safe series colours; identical hues in both themes
_SERIES = ("#2f6f9f", "#c2622d", "#4f8f63", "#8a5a9e", "#a8443c")
_OK, _WARN, _BAD, _MUTED = "#2f7a52", "#a8721f", "#a8443c", "#6b7280"

_STATUS_COLOUR = {
    "ACCEPT": _OK, "REPEAT": "#2f6f9f", "REVISE_DATA": _WARN,
    "REVISE_TRAINING": _WARN, "ROLLBACK": _BAD, "INCONCLUSIVE": _MUTED,
    "BLOCKED": _BAD, "AWAITING_APPROVAL": _MUTED,
}

#: What happened to the adapter, kept visually distinct from the statistical
#: status: a CANDIDATE is not a small ACCEPT.
_DISPOSITION_COLOUR = {
    "ACCEPTED": _OK, "CANDIDATE": "#2f6f9f", "REJECTED": _MUTED,
    "ROLLED_BACK": _BAD, "PENDING": _MUTED,
}


def _pct(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "–"
    return "%+.*f pp" % (digits, 100.0 * float(value))


def _num(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "–"
    return "%.*f" % (digits, float(value))


# --------------------------------------------------------------------------
# markdown round report
# --------------------------------------------------------------------------

def round_report_markdown(payload: Mapping[str, Any]) -> str:
    """``payload`` is the merged round artifact set."""
    decision = payload.get("decision") or {}
    metrics = decision.get("metrics") or {}
    attribution = payload.get("attribution") or decision.get("attribution") or {}
    dataset = payload.get("dataset") or {}
    validation = payload.get("validation") or {}
    training = payload.get("training") or {}
    proposal = payload.get("proposal") or {}
    cooperation = payload.get("cooperation") or {}
    simulated = str(decision.get("evidence_class", "REAL")).upper() == "SIMULATION"

    lines: List[str] = []
    if simulated:
        lines += ["> **SIMULATION — kein Beweis.** Dieser Lauf verwendet das "
                  "Surrogat-Backend. Die Zahlen prüfen die Pipeline, nicht ein Modell.",
                  ""]
    lines += [
        "# Runde %s — Arm %s" % (payload.get("round_index", "?"), payload.get("arm", "?")),
        "",
        "**Status: %s** (%s)" % (decision.get("status", "?"),
                                 ", ".join(decision.get("reason_codes") or [])),
        "",
        "Entwerfer: `%s` · Kritiker: `%s` · Datensatz: %d Beispiele · "
        "Trainingsschritte: %s" % (
            cooperation.get("designer", "?"), cooperation.get("critic", "—"),
            dataset.get("size", 0), training.get("steps", "–")),
        "",
        "## Begründung",
        "",
    ]
    for reason in decision.get("explanation") or []:
        lines.append("- %s" % reason)
    lines += ["", "## Wirkung", "",
              "| Größe | vorher | nachher | Δ | 95-%-Intervall | p (Holm) | "
              "Schwelle erreicht | signifikant |",
              "|---|---|---|---|---|---|---|---|"]
    for key in ("target", "transfer", "retention", "development"):
        row = metrics.get(key)
        if not row:
            continue
        ci = row.get("ci95") or [None, None]
        lines.append("| %s | %s | %s | %s | [%s, %s] | %s | %s | %s |" % (
            key, _num(row.get("score_before")), _num(row.get("score_after")),
            _pct(row.get("delta")), _num(ci[0]), _num(ci[1]),
            _num(row.get("adjusted_p")),
            "ja" if row.get("meets_threshold") else "nein",
            "ja" if row.get("significant") else
            ("nicht-unterlegen" if row.get("noninferior") else "nein")))
    target = metrics.get("target") or {}
    lines += ["",
              "Kleinster nachweisbarer Effekt bei %s Aufgaben: **%s** "
              "(erforderlich wären %s Aufgaben für die Zielschwelle)."
              % (target.get("n", "?"), _num(target.get("minimal_detectable_effect")),
                 target.get("required_n_for_threshold", "?")),
              ""]

    if attribution:
        lines += ["## Ursachenzuordnung", "",
                  "Diagnose: **%s** (Abstand zum zweitbesten: %s)"
                  % (attribution.get("cause"), _num(attribution.get("margin"), 2)), ""]
        posterior = attribution.get("posterior") or {}
        for cause, value in sorted(posterior.items(), key=lambda kv: -kv[1]):
            bar = "█" * max(0, int(round(float(value) * 24)))
            lines.append("- `%-12s` %5.1f %% %s" % (cause, 100.0 * float(value), bar))
        rows = (attribution.get("evidence") or {}).get(attribution.get("cause"), [])
        if rows:
            lines += ["", "Belege:", ""]
            for row in rows[:4]:
                lines.append("- %s (%s = %s, Beitrag %s)"
                             % (row.get("statement"), row.get("signal"),
                                _num(row.get("value")), _num(row.get("contribution"), 2)))
        lines.append("")

    lines += ["## Datensatz und Prüfung", "",
              "- eingereicht: %s, akzeptiert: %s, Annahmequote: %s"
              % ((validation.get("stats") or {}).get("submitted", "?"),
                 validation.get("accepted_count", "?"),
                 _num((validation.get("stats") or {}).get("acceptance_rate"), 2)),
              "- Zusammensetzung: %s" % json.dumps(dataset.get("composition") or {}),
              "- Schwierigkeitsstufen: %s" % json.dumps(dataset.get("difficulty") or {}),
              ]
    diversity = validation.get("diversity") or {}
    if diversity:
        lines += ["- effektive Stichprobengröße: %s von %s (größter Duplikat-Cluster: %s)"
                  % (diversity.get("effective_size"), diversity.get("count"),
                     _num(diversity.get("largest_cluster_share"), 2))]
    contamination = validation.get("contamination") or {}
    if contamination:
        lines += ["- Kontaminationsprüfung: %s (%s Treffer)"
                  % ("sauber" if contamination.get("clean") else "**BELASTET**",
                     contamination.get("hit_count", 0))]
    substance = cooperation.get("review_substance") or {}
    if substance:
        lines += ["- Kritik: %s Einwände, %s Nicht-Annahmen, %s"
                  % (substance.get("objection_count", 0),
                     substance.get("non_accept_verdicts", 0),
                     "substanziell" if substance.get("substantive")
                     else "**ohne Substanz**")]
    for reject in (validation.get("rejected") or [])[:6]:
        lines.append("  - verworfen `%s`: %s" % (reject.get("example_id"),
                                                 "; ".join(reject.get("reasons") or [])))
    lines.append("")

    if training:
        lines += ["## Training", "",
                  "- Verlust: %s → %s (relativer Abfall %s)"
                  % (_num(training.get("train_loss_first")),
                     _num(training.get("train_loss_final")),
                     _num(training.get("train_loss_drop"), 2)),
                  "- Validierungsverlust: %s → %s"
                  % (_num(training.get("val_loss_first")),
                     _num(training.get("val_loss_final"))),
                  "- Gradientennorm-Variationskoeffizient: %s"
                  % _num(training.get("grad_norm_cv"), 2),
                  "- Konfiguration: %s" % json.dumps(training.get("config") or {},
                                                     sort_keys=True),
                  ""]

    if proposal:
        lines += ["## Nächster Schritt", "",
                  "Quelle: `%s` · durchsuchte Blöcke: %s"
                  % (proposal.get("source"), ", ".join(proposal.get("searched_blocks")
                                                       or ["—"])), ""]
        for reason in proposal.get("rationale") or []:
            lines.append("- %s" % reason)
        changed = proposal.get("changed") or {}
        if changed:
            lines += ["", "Änderungen gegenüber der besten bisherigen Runde:", ""]
            for key, value in sorted(changed.items()):
                lines.append("- `%s`: %s → %s" % (key, value.get("from"), value.get("to")))
        lines.append("")

    actions = decision.get("recommended_actions") or []
    if actions:
        lines += ["## Empfohlene Maßnahmen", ""]
        lines += ["- `%s`" % a for a in actions]
        lines.append("")
    lines += ["---", "",
              "Prüfsumme der Entscheidungseingaben: `%s`"
              % decision.get("inputs_digest", "")[:32], ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# claim matrix
# --------------------------------------------------------------------------

@dataclass
class Claim:
    claim: str
    status: str
    evidence: str
    safe_wording: str

    def as_dict(self) -> Dict[str, str]:
        return {"claim": self.claim, "status": self.status, "evidence": self.evidence,
                "safe_wording": self.safe_wording}


def claim_matrix(comparison: Mapping[str, Any], *,
                 thresholds: Mapping[str, Any],
                 repetitions: int = 1,
                 evidence_class: str = "REAL") -> List[Claim]:
    """Derive what may and may not be claimed from the arm comparison."""
    arms = comparison.get("arms") or {}
    noise = float(comparison.get("noise_floor_absolute") or 0.0)
    min_target = float(thresholds.get("minimum_target_gain") or 0.05)
    min_transfer = float(thresholds.get("minimum_transfer_gain") or 0.03)
    max_retention = float(thresholds.get("maximum_retention_loss") or 0.02)

    def metric(arm: str, pool: str, field: str = "delta") -> Optional[float]:
        row = (arms.get(arm, {}).get("deltas", {}) or {}).get(pool)
        return None if row is None else float(row.get(field))

    claims: List[Claim] = []

    if evidence_class.upper() == "SIMULATION":
        return [Claim(
            "Any statement about model learning",
            "Not claimed",
            "the run used the simulated training backend",
            "This run validated the pipeline end to end. It contains no evidence "
            "about any model's learning behaviour.")]

    c_target, c_low = metric("C", "hidden_target"), metric("C", "hidden_target", "ci_low")
    c_transfer = metric("C", "hidden_transfer")
    c_transfer_low = metric("C", "hidden_transfer", "ci_low")
    c_retention = metric("C", "retention")
    b_target, b_transfer = metric("B", "hidden_target"), metric("B", "hidden_transfer")
    d_target = metric("D", "hidden_target")

    # claim 1: the two-teacher variant improves the target skill
    if c_target is None:
        claims.append(Claim("Two cooperating teachers improve the target skill",
                            "Not claimed", "arm C produced no measurement",
                            "Arm C did not complete; nothing is claimed."))
    elif c_target >= min_target and (c_low or 0.0) > 0.0 and c_target > noise:
        claims.append(Claim(
            "Two cooperating teachers improve the target skill",
            "Supported for the tested configuration",
            "arm C target delta %+.3f, 95%% lower bound %+.3f, noise floor %.3f"
            % (c_target, c_low or 0.0, noise),
            "On this student, this skill and these pools, the two-teacher variant "
            "improved the held-out target slice beyond the measured noise floor."))
    else:
        claims.append(Claim(
            "Two cooperating teachers improve the target skill",
            "Not supported",
            "arm C target delta %+.3f (threshold %.3f, noise floor %.3f, lower bound "
            "%+.3f)" % (c_target, min_target, noise, c_low or 0.0),
            "The two-teacher variant did not produce an improvement that clears the "
            "pre-registered threshold and the noise floor."))

    # claim 2: it transfers
    if c_transfer is None:
        claims.append(Claim("The improvement appears on unseen task shapes",
                            "Not claimed", "no transfer slice measured",
                            "Transfer was not measured."))
    elif c_transfer >= min_transfer and (c_transfer_low or 0.0) > 0.0:
        claims.append(Claim(
            "The improvement appears on unseen task shapes",
            "Supported for the tested configuration",
            "transfer delta %+.3f, lower bound %+.3f" % (c_transfer, c_transfer_low or 0.0),
            "The gain also appeared on code shapes and failure categories that no "
            "teacher saw."))
    else:
        claims.append(Claim(
            "The improvement appears on unseen task shapes",
            "Not supported",
            "transfer delta %+.3f (threshold %.3f)" % (c_transfer, min_transfer),
            "Any gain was confined to the shapes the training data resembled."))

    # claim 3: retention held
    if c_retention is None:
        claims.append(Claim("Existing abilities were preserved", "Not claimed",
                            "no retention pool measured",
                            "Side effects were not measured."))
    elif c_retention >= -max_retention:
        claims.append(Claim(
            "Existing abilities were preserved",
            "Supported for the included cases",
            "retention delta %+.3f within the %.3f margin" % (c_retention, max_retention),
            "On the 40 general Python items in the retention pool, performance stayed "
            "inside the pre-registered margin. Other abilities were not measured."))
    else:
        claims.append(Claim("Existing abilities were preserved", "Not supported",
                            "retention delta %+.3f exceeds the %.3f margin"
                            % (c_retention, max_retention),
                            "Training damaged unrelated abilities beyond the allowed "
                            "margin."))

    # claim 4: cooperation beats a single teacher
    if b_target is None or c_target is None:
        claims.append(Claim("Cooperation beats a single teacher", "Not claimed",
                            "arm B or arm C missing",
                            "The single-teacher control was not run, so the specific "
                            "contribution of the critique is unknown."))
    else:
        better = (c_target - b_target) > noise
        transfer_better = (c_transfer is not None and b_transfer is not None
                           and (c_transfer - b_transfer) > noise)
        if better or transfer_better:
            claims.append(Claim(
                "Cooperation beats a single teacher",
                "Supported for the tested configuration",
                "target %+.3f vs %+.3f, transfer %s vs %s, noise floor %.3f"
                % (c_target, b_target, _num(c_transfer), _num(b_transfer), noise),
                "The reviewed dataset outperformed the unreviewed one by more than the "
                "measured noise on at least one slice."))
        else:
            claims.append(Claim(
                "Cooperation beats a single teacher", "Not supported",
                "difference target %+.3f, transfer %s, both within the noise floor %.3f"
                % (c_target - b_target,
                   _num(None if (c_transfer is None or b_transfer is None)
                        else c_transfer - b_transfer), noise),
                "The critique step made no difference that this measurement can "
                "distinguish from noise."))

    # claim 5: tailoring beats generic data
    if d_target is None:
        claims.append(Claim("Tailoring to the observed weakness matters", "Not claimed",
                            "arm D (generic dataset) was not run",
                            "Whether any exception-handling data of the same size would "
                            "have worked equally well is untested."))
    elif c_target is not None and (c_target - d_target) > noise:
        claims.append(Claim("Tailoring to the observed weakness matters",
                            "Supported for the tested configuration",
                            "arm C %+.3f vs arm D %+.3f" % (c_target, d_target),
                            "The tailored dataset outperformed a generic dataset of the "
                            "same size."))
    else:
        claims.append(Claim("Tailoring to the observed weakness matters", "Not supported",
                            "arm C %+.3f vs arm D %+.3f" % (c_target or 0.0, d_target),
                            "A generic dataset of the same size did about as well."))

    # claim 6: replication
    if repetitions >= 2:
        claims.append(Claim("The effect survives repetition", "Supported for the tested "
                            "configuration", "%d independent repetitions recorded"
                            % repetitions,
                            "The result reproduced across %d runs with different seeds."
                            % repetitions))
    else:
        claims.append(Claim("The effect survives repetition", "Not claimed",
                            "only %d run recorded" % repetitions,
                            "Section 19 requires at least one repetition. With a single "
                            "run, no claim about stability is made."))

    claims.append(Claim("The method generalises to other skills or models",
                        "Not claimed",
                        "one student, one skill, one task family",
                        "Nothing here says anything about other skills, other students "
                        "or other model families."))
    return claims


# --------------------------------------------------------------------------
# svg helpers
# --------------------------------------------------------------------------

def _svg_delta_bars(rows: Sequence[Tuple[str, float]], *, threshold: float = 0.0,
                    width: int = 560, row_height: int = 30,
                    title: str = "") -> str:
    if not rows:
        return ""
    height = row_height * len(rows) + 46
    span = max(0.06, max(abs(v) for _, v in rows) * 1.25)
    zero = 190
    scale = (width - zero - 70) / span
    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s" '
             'xmlns="http://www.w3.org/2000/svg" class="chart">'
             % (width, height, html.escape(title or "deltas"))]
    if title:
        parts.append('<text x="0" y="14" class="ct">%s</text>' % html.escape(title))
    parts.append('<line x1="%d" y1="24" x2="%d" y2="%d" class="axis"/>'
                 % (zero, zero, height - 20))
    if threshold:
        x = zero + threshold * scale
        parts.append('<line x1="%.1f" y1="24" x2="%.1f" y2="%d" class="thr"/>'
                     % (x, x, height - 20))
        parts.append('<text x="%.1f" y="%d" class="cl thr-t">Schwelle</text>'
                     % (x + 3, height - 8))
    for i, (label, value) in enumerate(rows):
        y = 30 + i * row_height
        length = value * scale
        colour = _OK if value > 0 else (_BAD if value < 0 else _MUTED)
        x = zero if value >= 0 else zero + length
        parts.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s" '
                     'rx="2"/>' % (x, y, abs(length), row_height - 12, colour))
        parts.append('<text x="%d" y="%d" class="cl" text-anchor="end">%s</text>'
                     % (zero - 8, y + row_height - 18, html.escape(label)))
        parts.append('<text x="%.1f" y="%d" class="cv">%s</text>'
                     % (max(zero, zero + length) + 6, y + row_height - 18,
                        _pct(value)))
    parts.append("</svg>")
    return "".join(parts)


def _svg_line(series: Mapping[str, Sequence[float]], *, width: int = 560,
              height: int = 210, title: str = "", y_label: str = "") -> str:
    values = [v for row in series.values() for v in row if v is not None]
    if not values:
        return ""
    lo, hi = min(values), max(values)
    if abs(hi - lo) < 1e-9:
        lo, hi = lo - 0.5, hi + 0.5
    pad_l, pad_b, pad_t, pad_r = 46, 26, 26, 96
    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s" '
             'xmlns="http://www.w3.org/2000/svg" class="chart">'
             % (width, height, html.escape(title or "series"))]
    if title:
        parts.append('<text x="0" y="14" class="ct">%s</text>' % html.escape(title))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" class="axis"/>'
                 % (pad_l, pad_t, pad_l, height - pad_b))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" class="axis"/>'
                 % (pad_l, height - pad_b, width - pad_r, height - pad_b))
    parts.append('<text x="0" y="%d" class="cl">%s</text>' % (pad_t + 4, _num(hi, 2)))
    parts.append('<text x="0" y="%d" class="cl">%s</text>' % (height - pad_b, _num(lo, 2)))
    if y_label:
        parts.append('<text x="%d" y="%d" class="cl">%s</text>'
                     % (pad_l + 4, pad_t - 6, html.escape(y_label)))
    for index, (name, row) in enumerate(sorted(series.items())):
        colour = _SERIES[index % len(_SERIES)]
        points: List[str] = []
        n = max(1, len(row) - 1)
        for i, value in enumerate(row):
            if value is None:
                continue
            x = pad_l + (width - pad_l - pad_r) * (i / n if n else 0)
            y = (height - pad_b) - (height - pad_b - pad_t) * ((value - lo) / (hi - lo))
            points.append("%.1f,%.1f" % (x, y))
        if points:
            parts.append('<polyline points="%s" fill="none" stroke="%s" '
                         'stroke-width="2"/>' % (" ".join(points), colour))
            parts.append('<circle cx="%s" cy="%s" r="3" fill="%s"/>'
                         % (points[-1].split(",")[0], points[-1].split(",")[1], colour))
        parts.append('<text x="%d" y="%d" class="cl" fill="%s">%s</text>'
                     % (width - pad_r + 6, pad_t + 12 + index * 16, colour,
                        html.escape(name)))
    parts.append("</svg>")
    return "".join(parts)


_CSS = """
:root{--bg:#fbfaf8;--fg:#1f2328;--mut:#5c6370;--line:#dcdad5;--card:#ffffff;
--warn-bg:#fdf3e3;--bad-bg:#fbeceb;--ok-bg:#eef6f1}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e8e6e3;--mut:#9aa1ac;
--line:#2a2e35;--card:#1b1e24;--warn-bg:#2b2415;--bad-bg:#2c1a19;--ok-bg:#16241d}}
*{box-sizing:border-box}
body{margin:0;padding:28px 22px 60px;background:var(--bg);color:var(--fg);
font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:34px 0 10px}
h3{font-size:15px;margin:22px 0 6px}
p.sub{color:var(--mut);margin:0 0 22px}
.banner{padding:14px 16px;border-radius:8px;margin:0 0 22px;font-weight:600}
.banner.sim{background:var(--bad-bg);border:1px solid #a8443c}
.banner.real{background:var(--ok-bg);border:1px solid #2f7a52}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:16px 18px;margin:0 0 16px}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(210px,1fr))}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.tile .k{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.tile .v{font-size:24px;font-variant-numeric:tabular-nums;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);
vertical-align:top}
th{font-weight:600;color:var(--mut);font-size:12px;text-transform:uppercase;
letter-spacing:.04em}
td.n{font-variant-numeric:tabular-nums;text-align:right}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--bg);
padding:1px 4px;border-radius:4px}
.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;
font-weight:600;color:#fff}
.chart{width:100%;height:auto;margin:6px 0 2px}
.chart .axis{stroke:var(--line);stroke-width:1}
.chart .thr{stroke:#a8721f;stroke-width:1;stroke-dasharray:4 3}
.chart text{fill:var(--fg)} .chart .cl{font-size:11px;fill:var(--mut)}
.chart .cv{font-size:11px;fill:var(--fg);font-variant-numeric:tabular-nums}
.chart .ct{font-size:12px;fill:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.chart .thr-t{fill:#a8721f}
ul{margin:6px 0 0;padding-left:20px} li{margin:3px 0}
.muted{color:var(--mut)} .small{font-size:13px}
footer{margin-top:40px;color:var(--mut);font-size:12px}
"""


def experiment_dashboard_html(*, title: str, comparison: Mapping[str, Any],
                              claims: Sequence[Claim],
                              rounds: Sequence[Mapping[str, Any]],
                              profile: Mapping[str, Any],
                              separation: Mapping[str, Any],
                              panel: Optional[Mapping[str, Any]] = None,
                              evidence_class: str = "REAL",
                              budgets: Optional[Mapping[str, Any]] = None,
                              generated_at: str = "") -> str:
    simulated = evidence_class.upper() == "SIMULATION"
    arms = comparison.get("arms") or {}
    noise = float(comparison.get("noise_floor_absolute") or 0.0)

    delta_rows: List[Tuple[str, float]] = []
    for arm in sorted(arms):
        for pool in ("hidden_target", "hidden_transfer", "retention"):
            row = (arms[arm].get("deltas") or {}).get(pool)
            if row is not None:
                delta_rows.append(("%s · %s" % (arm, pool.replace("hidden_", "")),
                                   float(row.get("delta"))))

    series: Dict[str, List[float]] = {}
    for record in rounds:
        arm = str(record.get("arm", "?"))
        metrics = ((record.get("decision") or {}).get("metrics") or {})
        value = (metrics.get("target") or {}).get("delta")
        if value is not None:
            series.setdefault("Arm %s · Ziel" % arm, []).append(float(value))
        value = (metrics.get("transfer") or {}).get("delta")
        if value is not None:
            series.setdefault("Arm %s · Transfer" % arm, []).append(float(value))

    parts: List[str] = [
        "<!doctype html><html lang=de><head><meta charset=utf-8>",
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>%s</title><style>%s</style></head><body><main>" % (
            html.escape(title), _CSS),
    ]
    if simulated:
        parts.append('<div class="banner sim">SIMULATION — dieser Bericht enthält '
                     'keinen Beweis über ein Modell. Das Trainings-Backend war das '
                     'Surrogat; die Zahlen prüfen ausschließlich die Pipeline.</div>')
    else:
        parts.append('<div class="banner real">Echter Lauf. Alle Zahlen stammen aus '
                     'ausgeführtem Code, nicht aus Modellurteilen.</div>')
    parts.append("<h1>%s</h1>" % html.escape(title))
    parts.append('<p class="sub">%s · Rauschgrenze (Arm A, ohne Training): '
                 "<strong>%s</strong></p>"
                 % (html.escape(generated_at or ""), _pct(noise)))

    tiles: List[Tuple[str, str]] = [
        ("Runden gesamt", str(len(rounds))),
        ("Akzeptiert", str(sum(1 for r in rounds
                               if (r.get("decision") or {}).get("status") == "ACCEPT"))),
        ("Rauschgrenze", _pct(noise)),
        ("Belegte Behauptungen", "%d / %d" % (
            sum(1 for c in claims if c.status.startswith("Supported")), len(claims))),
    ]
    parts.append('<div class="grid">')
    for key, value in tiles:
        parts.append('<div class="tile"><div class="k">%s</div><div class="v">%s</div>'
                     "</div>" % (html.escape(key), html.escape(value)))
    parts.append("</div>")

    if delta_rows:
        parts.append('<div class="card"><h2>Wirkung je Arm</h2>%s</div>'
                     % _svg_delta_bars(delta_rows, threshold=0.05,
                                       title="Δ Bestehensquote gegenüber Start"))
    if series:
        parts.append('<div class="card"><h2>Verlauf über die Runden</h2>%s</div>'
                     % _svg_line(series, title="Δ je Runde", y_label="Δ"))

    parts.append('<div class="card"><h2>Behauptungsmatrix</h2>'
                 "<table><tr><th>Behauptung</th><th>Status</th><th>Beleg</th>"
                 "<th>Zulässige Formulierung</th></tr>")
    for claim in claims:
        colour = (_OK if claim.status.startswith("Supported")
                  else (_MUTED if claim.status == "Not claimed" else _BAD))
        parts.append("<tr><td>%s</td><td><span class=pill style='background:%s'>%s"
                     "</span></td><td class=small>%s</td><td class=small>%s</td></tr>"
                     % (html.escape(claim.claim), colour, html.escape(claim.status),
                        html.escape(claim.evidence), html.escape(claim.safe_wording)))
    parts.append("</table></div>")

    parts.append('<div class="card"><h2>Runden</h2><table>'
                 "<tr><th>Arm</th><th>#</th><th>Quelle</th><th>Status</th>"
                 "<th>Adapter</th><th>Ursache</th><th>Δ Ziel</th><th>Δ Transfer</th>"
                 "<th>Δ Erhalt</th><th>n</th><th>Gründe</th></tr>")
    for record in rounds:
        decision = record.get("decision") or {}
        metrics = decision.get("metrics") or {}
        status = str(decision.get("status") or record.get("status") or "?")
        disposition = str(record.get("disposition")
                          or decision.get("disposition") or "PENDING")
        source = str(record.get("dataset_source") or "–")
        parts.append("<tr><td>%s</td><td class=n>%s</td><td class=small>%s</td>"
                     "<td><span class=pill style='background:%s'>%s</span></td>"
                     "<td><span class=pill style='background:%s'>%s</span></td>"
                     "<td>%s</td><td class=n>%s</td><td class=n>%s</td>"
                     "<td class=n>%s</td><td class=n>%s</td><td class=small>%s</td></tr>"
                     % (html.escape(str(record.get("arm", "?"))),
                        html.escape(str(record.get("round_index", "?"))),
                        html.escape(source),
                        _STATUS_COLOUR.get(status, _MUTED), html.escape(status),
                        _DISPOSITION_COLOUR.get(disposition, _MUTED),
                        html.escape(disposition),
                        html.escape(str((record.get("attribution") or {}).get("cause")
                                        or "–")),
                        _pct((metrics.get("target") or {}).get("delta")),
                        _pct((metrics.get("transfer") or {}).get("delta")),
                        _pct((metrics.get("retention") or {}).get("delta")),
                        html.escape(str((metrics.get("target") or {}).get("n", "–"))),
                        html.escape(", ".join(decision.get("reason_codes") or []))))
    parts.append("</table><p class='small muted'>ACCEPTED = bestätigt und in der "
                 "Hauptkette · CANDIDATE = positiv, aber nicht abgesichert, "
                 "isolierter Zweig, keine Erfolgsbehauptung · REJECTED = verworfen · "
                 "ROLLED BACK = Verschlechterung, zurückgesetzt</p></div>")

    if budgets:
        parts.append('<div class="card"><h2>Vergleichbarkeit der Arme</h2>'
                     "<p class=small>%s · Toleranzen: %s</p><table>"
                     "<tr><th>Arm</th><th>Beispiele</th><th>Trainingstoken</th>"
                     "<th>Anzahl / Median</th><th>Token / Median</th>"
                     "<th>Δ Schwierigkeit</th><th>Δ Typen</th><th>im Rahmen</th></tr>"
                     % ("vergleichbar" if budgets.get("comparable")
                        else "<strong>NICHT vergleichbar: %s</strong>"
                             % ", ".join(budgets.get("outliers") or []),
                        html.escape(json.dumps(budgets.get("tolerances") or {}))))
        reference = str(budgets.get("reference_arm") or "")
        for arm, row in sorted((budgets.get("arms") or {}).items()):
            parts.append("<tr><td>%s</td><td class=n>%s</td><td class=n>%s</td>"
                         "<td class=n>%s</td><td class=n>%s</td><td class=n>%s</td>"
                         "<td class=n>%s</td><td>%s</td></tr>"
                         % (html.escape(arm), int(row.get("examples") or 0),
                            int(row.get("tokens") or 0),
                            _num(row.get("count_ratio_vs_median"), 2),
                            _num(row.get("token_ratio_vs_median"), 2),
                            _num(row.get("difficulty_distance_vs_%s" % reference), 2),
                            _num(row.get("type_distance_vs_%s" % reference), 2),
                            "ja" if row.get("within_tolerance") else "<strong>nein"
                                                                    "</strong>"))
        parts.append("</table></div>")

    observations = profile.get("observations") or []
    parts.append('<div class="card"><h2>Empirisches Lernprofil</h2><ul>')
    for observation in observations:
        parts.append("<li>%s</li>" % html.escape(str(observation)))
    parts.append("</ul><p class='small muted'>%s</p></div>"
                 % html.escape(str(profile.get("caution") or "")))

    parts.append('<div class="card"><h2>Trennung der Aufgabenbestände</h2>'
                 "<p class=small>%s · größte Kreuzähnlichkeit %s · "
                 "%s Verletzungen</p><table><tr><th>Bestand</th><th>Aufgaben</th>"
                 "<th>Prüfsumme</th></tr>"
                 % ("sauber" if separation.get("clean") else "<strong>NICHT SAUBER"
                    "</strong>", _num(separation.get("max_cross_similarity"), 2),
                    separation.get("violation_count", 0)))
    for pool, count in sorted((separation.get("pools") or {}).items()):
        parts.append("<tr><td>%s</td><td class=n>%s</td><td><code>%s</code></td></tr>"
                     % (html.escape(pool), count,
                        html.escape(str((separation.get("digests") or {}).get(pool, ""))[:16])))
    parts.append("</table></div>")

    if panel:
        parts.append('<div class="card"><h2>Lehrer-Gremium</h2><p class=small>'
                     "Modus <code>%s</code> · Modellwechsel: %s · Mitglieder: %s</p>"
                     % (html.escape(str(panel.get("mode", "?"))),
                        panel.get("swaps", 0),
                        html.escape(", ".join(str(m.get("label"))
                                              for m in (panel.get("members") or [])))))
        coresidency = panel.get("coresidency") or {}
        if coresidency:
            parts.append("<p class=small muted>%s</p>"
                         % html.escape(str(coresidency.get("reason", ""))))
        parts.append("</div>")

    for line in comparison.get("verdict") or []:
        parts.append('<p class="small">%s</p>' % html.escape(str(line)))
    parts.append('<footer>%s</footer>' % html.escape(str(comparison.get("caution") or "")))
    parts.append("</main></body></html>")
    return "".join(parts)
