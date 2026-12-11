"""Run the full analysis and write everything to results/.

Usage: python scripts/run_all.py [data_dir]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trajsig.actions import TOKENS, tokenize  # noqa: E402
from trajsig.features import BIGRAMS, bigram_counts, to_proportions, unigram_counts  # noqa: E402
from trajsig.predict import bootstrap_auroc_ci, grouped_auroc  # noqa: E402
from trajsig.signatures import fit_nmf, nmf_split_transform, stability  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results")
PREFIX = 10
K_RANGE = range(2, 9)
STAB_CUTOFF = 0.95  # rule fixed before looking at results: largest k with mean bootstrap cosine >= 0.95
os.makedirs(OUT, exist_ok=True)


def load():
    files = sorted(glob.glob(os.path.join(DATA, "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["tokens"] = [tokenize(m) for m in df["messages"]]
    df["empty_patch"] = [bool((tr.get("report") or {}).get("empty_generation")) for tr in df["test_result"]]
    df["model"] = df["run_id"].str.split("_").str[0]
    df["n_actions"] = df["tokens"].str.len()
    df["finished"] = df["tokens"].apply(lambda t: "FINISH" in t)
    return df.drop(columns=["messages", "tools"])


def main():
    df = load()
    df[["instance_id", "run_id", "model", "resolved", "empty_patch", "n_actions", "finished"]].assign(
        tokens=df["tokens"].str.join(" ")).to_csv(os.path.join(OUT, "trajectories.csv.gz"), index=False)

    summary = {
        "n_trajectories": int(len(df)),
        "n_tasks": int(df.instance_id.nunique()),
        "resolved_rate": float(df.resolved.mean()),
        "n_resolved": int(df.resolved.sum()),
        "empty_patch_rate": float(df.empty_patch.mean()),
        "runs": df.run_id.value_counts().to_dict(),
        "token_totals": dict(zip(TOKENS, unigram_counts(sum(df.tokens, [])).astype(int).tolist())),
        "median_actions": float(df.n_actions.median()),
    }
    # empty-patch runs: did the agent even finish?
    summary["empty_patch_finished_rate"] = float(df[df.empty_patch].finished.mean())
    summary["nonempty_finished_rate"] = float(df[~df.empty_patch].finished.mean())
    all_tokens = sum(df.tokens, [])
    summary["n_actions_total"] = int(len(all_tokens))
    summary["repeat_share"] = float(all_tokens.count("REPEAT") / len(all_tokens))
    summary["run_tests_share"] = float(all_tokens.count("RUN_TESTS") / len(all_tokens))
    summary["run_script_share"] = float((all_tokens.count("RUN_SCRIPT_OK") + all_tokens.count("RUN_SCRIPT_ERR")) / len(all_tokens))
    def max_run(t, tok="REPEAT"):
        best = cur = 0
        for x in t:
            cur = cur + 1 if x == tok else 0
            best = max(best, cur)
        return best
    df["max_repeat_run"] = df.tokens.apply(max_run)
    summary["frac_with_3plus_repeats_in_a_row"] = float((df.max_repeat_run >= 3).mean())
    summary["frac_with_3plus_repeats_empty_patch"] = float((df[df.empty_patch].max_repeat_run >= 3).mean())
    summary["frac_with_3plus_repeats_resolved"] = float((df[df.resolved].max_repeat_run >= 3).mean())

    # main analysis set: runs that produced a patch (empty patches can never be resolved)
    d = df[~df.empty_patch].reset_index(drop=True)
    y = d.resolved.values.astype(int)
    g = d.instance_id.values
    B = to_proportions(np.vstack([bigram_counts(t) for t in d.tokens]))
    U = to_proportions(np.vstack([unigram_counts(t) for t in d.tokens]))
    loglen = np.log1p(d.n_actions.values)
    summary.update({"analysis_n": int(len(d)), "analysis_tasks": int(len(set(g))),
                    "analysis_resolved_rate": float(y.mean()), "analysis_resolved": int(y.sum())})

    # --- choose k ---
    ksel = []
    for k in K_RANGE:
        _, _, err = fit_nmf(B, k)
        m, mn = stability(B, k, n_boot=10)
        ksel.append({"k": k, "recon_err": err, "stab_mean": m, "stab_min": mn})
        print("k", k, round(err, 3), round(m, 3), round(mn, 3), flush=True)
    ok = [r["k"] for r in ksel if r["stab_mean"] >= STAB_CUTOFF]
    K = max(ok) if ok else 3
    pd.DataFrame(ksel).to_csv(os.path.join(OUT, "k_selection.csv"), index=False)

    W, H, _ = fit_nmf(B, K)
    E = to_proportions(W)
    sigs = []
    for i in range(K):
        top = np.argsort(-H[i])[:6]
        sigs.append({"signature": f"S{i+1}",
                     "top_transitions": [[BIGRAMS[j][0], BIGRAMS[j][1], float(H[i, j])] for j in top],
                     "mean_exposure": float(E[:, i].mean()),
                     "mean_exposure_resolved": float(E[y == 1, i].mean()),
                     "mean_exposure_unresolved": float(E[y == 0, i].mean())})
    pd.DataFrame(H, columns=[f"{a}>{b}" for a, b in BIGRAMS], index=[s["signature"] for s in sigs]).to_csv(
        os.path.join(OUT, "signatures.csv"))
    pd.DataFrame(E, columns=[s["signature"] for s in sigs]).assign(
        instance_id=g, resolved=y, model=d.model.values).to_csv(os.path.join(OUT, "exposures.csv.gz"), index=False)

    # --- prediction, grouped by task ---
    models = {}
    def run(name, X, transform=None, yy=y, gg=g):
        auc, pred = grouped_auroc(X, yy, gg, transform=transform)
        lo, hi = bootstrap_auroc_ci(yy, pred, gg)
        models[name] = {"auroc": auc, "ci95": [lo, hi], "n": int(len(yy)), "n_pos": int(yy.sum())}
        print(name, round(auc, 3), (round(lo, 3), round(hi, 3)), flush=True)
    run("length_only", loglen[:, None])
    run("unigram_plus_length", np.c_[U, loglen])
    run(f"nmf_k{K}_plus_length", np.c_[B, loglen], transform=nmf_split_transform(K))
    run("bigram_plus_length", np.c_[B, loglen])
    run("repeat_and_error_rates", np.c_[U[:, TOKENS.index("REPEAT")], U[:, TOKENS.index("RUN_SCRIPT_ERR")], loglen])

    # early warning: first PREFIX actions only (no length, no FINISH available)
    long_enough = d.n_actions.values >= PREFIX + 1
    Up = to_proportions(np.vstack([unigram_counts(t[:PREFIX]) for t in d.tokens[long_enough]]))
    Bp = to_proportions(np.vstack([bigram_counts(t[:PREFIX]) for t in d.tokens[long_enough]]))
    run(f"first{PREFIX}_unigram", Up, yy=y[long_enough], gg=g[long_enough])
    run(f"first{PREFIX}_bigram", Bp, yy=y[long_enough], gg=g[long_enough])

    # robustness: gpt-4o only
    m4 = (d.model.values == "gpt-4o-2024-08-06")
    run("gpt4o_only_unigram_plus_length", np.c_[U, loglen][m4], yy=y[m4], gg=g[m4])

    # --- within-task comparison (controls for task difficulty) ---
    mixed = d.groupby("instance_id").resolved.agg(lambda s: 0 < s.mean() < 1)
    mixed_ids = set(mixed[mixed].index)
    feats = {s["signature"]: E[:, i] for i, s in enumerate(sigs)}
    feats.update({"REPEAT_rate": U[:, TOKENS.index("REPEAT")],
                  "RUN_SCRIPT_ERR_rate": U[:, TOKENS.index("RUN_SCRIPT_ERR")],
                  "EDIT_rate": U[:, TOKENS.index("EDIT")],
                  "VIEW_FILE_rate": U[:, TOKENS.index("VIEW_FILE")],
                  "n_actions": d.n_actions.values.astype(float),
                  "finished": d.finished.values.astype(float)})
    within = {}
    sel = d.instance_id.isin(mixed_ids).values
    for name, v in feats.items():
        t = pd.DataFrame({"g": g[sel], "y": y[sel], "v": v[sel]}).groupby(["g", "y"]).v.mean().unstack()
        diff = (t[1] - t[0]).values
        p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        within[name] = {"n_tasks": int(len(diff)), "mean_resolved": float(t[1].mean()),
                        "mean_unresolved": float(t[0].mean()), "median_diff": float(np.median(diff)),
                        "frac_tasks_resolved_higher": float(np.mean(diff > 0)),
                        "frac_tasks_resolved_lower": float(np.mean(diff < 0)), "wilcoxon_p": p}
        print("within", name, within[name], flush=True)

    json.dump({"summary": summary, "k_selection": ksel, "K": K, "signatures": sigs,
               "prediction": models, "within_task": within, "prefix_len": PREFIX,
               "prefix_n": int(long_enough.sum())},
              open(os.path.join(OUT, "results.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1)[:1500])


if __name__ == "__main__":
    main()
