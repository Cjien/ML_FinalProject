"""Train a model and write its predictions for the three periods of the report.

    python3 run.py nn          neural network            -> out/neural_network.csv
    python3 run.py two_layer   two-layer ensemble        -> out/two_layer_ensemble.csv

Train / Validation: fitted once on the days before 2026-06-01.  Test: refitted for every day on all earlier labelled days.
Options: --workers N (default 4), --quick (Validation only)."""
import os, sys, time, argparse
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"): os.environ.setdefault(k, "2")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model", choices=["nn", "two_layer"]); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("out", exist_ok=True)
sys.argv = ["run.py", "data_base", "data_final", "-", "out"]          # the modules read the data folders from here
if not (os.path.exists("data_base/data/info.json") and os.path.isdir("data_final/data/market")): sys.exit("course data not found: see README.md")
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, multiprocessing as mp, evalkit as ek, nn
MODEL, NAME = {"nn": (nn.BaggedNN, "neural_network"), "two_layer": (ek.GB2v5, "two_layer_ensemble")}[a.model]
ctx = ek.Ctx(with_lr=False)
if a.model == "two_layer": ek.GB2v5.prepare(ctx)
T = ctx.t50; test = T[(T.date >= "2026-11-16") & (T.date <= "2026-12-24")]


def job(cut):
    t = time.time(); m = MODEL().fit(ctx, cut); out = []
    parts = {"test": test[test.date == cut]} if cut != "2026-06-01" else {"validation": T[(T.date >= cut) & (T.date <= "2026-09-30")]} | ({} if a.quick else {"train": T[T.date < cut]})
    for period, te in parts.items(): out.append(te[["date", "id"]].assign(pred=m.predict(ctx, te)["pred"], period=period))
    print("done", cut, round(time.time() - t), "s", flush=True); return pd.concat(out)


if __name__ == "__main__":
    cuts = ["2026-06-01"] + ([] if a.quick else sorted(test.date.unique()))
    with mp.get_context("fork").Pool(a.workers) as pool: R = pd.concat(pool.map(job, cuts, chunksize=1))
    R["period"] = pd.Categorical(R.period, ["train", "validation", "test"]); R = R.sort_values(["period", "date", "id"]); R.to_csv(f"out/{NAME}.csv", index=False)
    S = pd.read_csv(f"predictions/{NAME}.csv", dtype={"id": str}).set_index(["date", "id"]).pred.reindex(pd.MultiIndex.from_frame(R[["date", "id"]]))
    print(f"wrote out/{NAME}.csv; predictions different from the stored ones: {int((S.values != R.pred.values).sum())} of {len(R)}")
