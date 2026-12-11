"""Build the static report (site/index.html) from results/. No model or key needed."""
import html
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
T = pd.read_csv(os.path.join(ROOT, "results", "trajectories.csv.gz"))
S = R["summary"]

# Names I gave each signature after reading its top transitions. The check below fails if a rerun reorders them.
LABELS = {
    "S1": ("Reading file after file", ("VIEW_FILE", "VIEW_FILE")),
    "S2": ("Edit, run, crash, repeat", ("EDIT", "RUN_SCRIPT_ERR")),
    "S3": ("Reproduce, confirm, finish", ("START", "VIEW_FILE")),
    "S4": ("Edit after edit", ("EDIT", "EDIT")),
    "S5": ("Edit, run cleanly", ("EDIT", "RUN_SCRIPT_OK")),
    "S6": ("Stuck repeating the same call", ("REPEAT", "REPEAT")),
    "S7": ("Search, then open", ("SEARCH", "VIEW_FILE")),
    "S8": ("Read, then edit", ("VIEW_FILE", "EDIT")),
}
for s in R["signatures"]:
    a, b, _ = s["top_transitions"][0]
    assert (a, b) == LABELS[s["signature"]][1], (s["signature"], a, b)


def max_repeat(tokens):
    best = cur = 0
    for x in str(tokens).split():
        cur = cur + 1 if x == "REPEAT" else 0
        best = max(best, cur)
    return best


T["loop3"] = T.tokens.apply(max_repeat) >= 3
T["outcome"] = "Patch, not resolved"
T.loc[T.resolved, "outcome"] = "Resolved"
T.loc[T.empty_patch, "outcome"] = "No patch"
loops = T.groupby("outcome").agg(n=("loop3", "size"), share=("loop3", "mean"))
loops = loops.loc[["Resolved", "Patch, not resolved", "No patch"]]
loops.to_csv(os.path.join(ROOT, "results", "loops_by_outcome.csv"))

pct = lambda x, d=0: f"{100 * x:.{d}f}%"
esc = html.escape


def hbar(rows, vmax, unit_fmt):
    """Single-series horizontal bars. rows = [(label, value, tooltip)]."""
    W, lw, bh, gap = 560, 170, 22, 14
    H = len(rows) * (bh + gap) + 10
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" width="100%">']
    for i, (lab, v, tip) in enumerate(rows):
        y = 5 + i * (bh + gap)
        w = max(2, (W - lw - 70) * v / vmax)
        out.append(f'<g class="mark"><title>{esc(tip)}</title>'
                   f'<rect x="{lw}" y="{y - 4}" width="{W - lw}" height="{bh + 8}" fill="transparent"/>'
                   f'<text x="{lw - 10}" y="{y + bh * 0.7}" text-anchor="end" class="lab">{esc(lab)}</text>'
                   f'<rect x="{lw}" y="{y}" width="{w:.1f}" height="{bh}" rx="4" class="bar"/>'
                   f'<text x="{lw + w + 8:.1f}" y="{y + bh * 0.7}" class="val">{unit_fmt(v)}</text></g>')
    out.append(f'<line x1="{lw}" x2="{lw}" y1="0" y2="{H}" class="axis"/></svg>')
    return "".join(out)


def dots(rows, vmax):
    """Two dots per row: resolved vs not resolved (same task)."""
    W, lw, rh = 560, 220, 30
    H = len(rows) * rh + 30
    x = lambda v: lw + (W - lw - 20) * v / vmax
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" width="100%">']
    for t in [0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        if t <= vmax:
            out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="0" y2="{H - 22}" class="grid"/>'
                       f'<text x="{x(t):.1f}" y="{H - 6}" text-anchor="middle" class="tick">{int(t * 100)}%</text>')
    for i, (lab, a, b, tip) in enumerate(rows):
        y = 15 + i * rh
        out.append(f'<g class="mark"><title>{esc(tip)}</title>'
                   f'<rect x="0" y="{y - 13}" width="{W}" height="{rh - 2}" fill="transparent"/>'
                   f'<text x="{lw - 12}" y="{y + 4}" text-anchor="end" class="lab">{esc(lab)}</text>'
                   f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}" class="conn"/>'
                   f'<circle cx="{x(b):.1f}" cy="{y}" r="6" class="d2"/>'
                   f'<circle cx="{x(a):.1f}" cy="{y}" r="6" class="d1"/></g>')
    out.append("</svg>")
    return "".join(out)


loop_svg = hbar([(k, r.share, f"{k}: {pct(r.share, 1)} of {int(r.n)} runs had 3+ identical calls in a row")
                 for k, r in loops.iterrows()], 1.0, lambda v: pct(v))

wt = R["within_task"]
sig_rows = []
for s in R["signatures"]:
    w = wt[s["signature"]]
    name = LABELS[s["signature"]][0]
    sig_rows.append((name, w["mean_resolved"], w["mean_unresolved"],
                     f"{name}: {pct(w['mean_resolved'], 1)} of activity in resolved runs vs "
                     f"{pct(w['mean_unresolved'], 1)} in failed runs of the same tasks; resolved higher in "
                     f"{pct(w['frac_tasks_resolved_higher'])} of tasks, lower in {pct(w['frac_tasks_resolved_lower'])} "
                     f"(Wilcoxon p={w['wilcoxon_p']:.2g})"))
sig_rows.sort(key=lambda r: r[1] - r[2], reverse=True)
sig_svg = dots(sig_rows, 0.25)

P = R["prediction"]
K = R["K"]
pred_names = [
    ("length_only", "Number of actions only"),
    ("repeat_and_error_rates", "Repeat rate + crash rate + length"),
    ("unigram_plus_length", "Action mix (16 types) + length"),
    (f"nmf_k{K}_plus_length", f"{K} signatures + length"),
    ("bigram_plus_length", "All 272 transitions + length"),
    (f"first{R['prefix_len']}_unigram", f"First {R['prefix_len']} actions only"),
]
pred_rows = "".join(
    f"<tr><td>{n}</td><td>{P[k]['auroc']:.3f}</td><td>{P[k]['ci95'][0]:.3f} to {P[k]['ci95'][1]:.3f}</td>"
    f"<td>{P[k]['n']:,} ({P[k]['n_pos']} resolved)</td></tr>" for k, n in pred_names)

sig_table = "".join(
    f"<tr><td>{s['signature']}</td><td>{esc(LABELS[s['signature']][0])}</td><td>"
    + ", ".join(f"{a}→{b} ({w:.2f})" for a, b, w in s["top_transitions"][:3])
    + f"</td><td>{pct(wt[s['signature']]['mean_resolved'], 1)}</td><td>{pct(wt[s['signature']]['mean_unresolved'], 1)}</td>"
      f"<td>{wt[s['signature']]['wilcoxon_p']:.2g}</td></tr>" for s in R["signatures"])

s7 = wt["S7"]
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>trajsig: behavior signatures of coding-agent runs</title>
<style>
:root{{--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--s1:#257de0;--s2:#f47230;--grid:#e6e6e6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--s1:#338ced;--s2:#e76624;--grid:#333}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:760px;margin:0 auto;padding:32px 20px 60px}}
h1{{font-size:28px;margin:0 0 6px}} h2{{font-size:20px;margin:36px 0 8px}}
.sub{{color:var(--ink2);margin:0 0 20px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:20px 0}}
.tile{{background:var(--card);border-radius:10px;padding:14px 16px}}
.tile b{{display:block;font-size:26px}} .tile span{{color:var(--ink2);font-size:14px}}
.card{{background:var(--card);border-radius:10px;padding:16px 18px;margin:12px 0}}
.lab,.val,.tick{{fill:var(--ink);font-size:13px}} .tick{{fill:var(--ink2);font-size:11px}}
.bar{{fill:var(--s1)}} .axis{{stroke:var(--ink2);stroke-width:1}} .grid{{stroke:var(--grid);stroke-width:1}}
.d1{{fill:var(--s1);stroke:var(--card);stroke-width:2}} .d2{{fill:var(--s2);stroke:var(--card);stroke-width:2}} .conn{{stroke:var(--ink2);stroke-width:2}}
.mark:hover .lab{{font-weight:600}}
.legend{{font-size:14px;color:var(--ink2)}} .sw{{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 6px 0 14px}}
.cap{{color:var(--ink2);font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid)}}
code{{font-size:14px}}
</style></head><body><main>
<h1>Behavior signatures of coding-agent runs</h1>
<p class="sub">I split {S['n_trajectories']:,} public open-source coding-agent runs into recurring "behavior signatures" with NMF, the same math used to find mutational signatures in tumor genomes, and asked which ones go with fixing the bug.</p>

<div class="tiles">
<div class="tile"><b>{S['n_trajectories']:,}</b><span>agent runs on {S['n_tasks']:,} real GitHub issues (SWE-Gym)</span></div>
<div class="tile"><b>{pct(S['resolved_rate'], 1)}</b><span>of runs resolved the issue</span></div>
<div class="tile"><b>{pct(S['repeat_share'], 1)}</b><span>of all {S['n_actions_total']:,} actions repeated the call right before it</span></div>
<div class="tile"><b>{S['token_totals']['RUN_TESTS']}</b><span>actions ran the project's own test suite</span></div>
</div>

<h2>Runs that never produced a patch were usually stuck in a loop</h2>
<div class="card">{loop_svg}
<p class="cap">Share of runs with 3 or more identical tool calls in a row, by outcome. {pct(S['empty_patch_rate'])} of all runs produced no patch, and only {pct(S['empty_patch_finished_rate'])} of those ever called "finish". Hover a bar for counts.</p></div>

<h2>Within the same task, winning runs searched more and repeated less</h2>
<div class="card">
<div class="legend"><span class="sw" style="background:var(--s1)"></span>Resolved runs<span class="sw" style="background:var(--s2)"></span>Failed runs of the same tasks</div>
{sig_svg}
<p class="cap">Average share of each run's activity per signature, over the {s7['n_tasks']} tasks that had both a resolved and a failed run with a patch. Comparing inside a task controls for how hard the task is. "Search, then open" was higher in the resolved run for {pct(s7['frac_tasks_resolved_higher'])} of tasks (Wilcoxon p = {s7['wilcoxon_p']:.1g}). Hover a row for details.</p></div>

<h2>Can you predict success from behavior?</h2>
<div class="card"><table><tr><th>Features</th><th>AUROC</th><th>95% CI</th><th>Runs</th></tr>{pred_rows}</table>
<p class="cap">Logistic regression, 5-fold cross-validation grouped by task so no task is in both train and test. NMF is refit inside each training fold. CIs come from resampling tasks. Only runs that produced a patch. Run length alone does most of the work; the signatures add a little. The first {R['prefix_len']} actions alone are a weak early warning.</p></div>

<h2>The {K} signatures</h2>
<div class="card"><table><tr><th></th><th>My name for it</th><th>Top transitions (weight)</th><th>Resolved</th><th>Failed</th><th>p</th></tr>{sig_table}</table>
<p class="cap">Each run became a vector of 272 action-to-action transitions (17 "from" states x 16 actions), like the 96 mutation contexts. k = {K} was the largest k from 2 to 8 whose bootstrap stability (mean cosine) was at least 0.95. Every k passed, so the rule picked the top of the range.</p></div>

<h2>Limits</h2>
<div class="card"><ul>
<li>These are late-2024 runs (gpt-4o and Claude 3.5 Sonnet, CodeAct agent v2.1, 30 or 50 step limits) from the SWE-Gym dataset. Today's agents may behave differently.</li>
<li>Patterns go with success; they don't prove they cause it. A run might search more because it already understood the bug.</li>
<li>Some repeats may come from the environment returning unhelpful output, not just the model.</li>
<li>I sorted actions with simple rules (e.g. "pytest" means running tests). They will misfile some commands.</li>
</ul></div>
<p class="cap">Data: <a href="https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories">SWE-Gym/OpenHands-Sampled-Trajectories</a> (public). Every number on this page is read from <code>results/results.json</code>, produced by <code>scripts/run_all.py</code>.</p>
</main></body></html>"""
os.makedirs(os.path.join(ROOT, "site"), exist_ok=True)
open(os.path.join(ROOT, "site", "index.html"), "w", encoding="utf-8").write(page)
print("wrote site/index.html")
print(loops)
