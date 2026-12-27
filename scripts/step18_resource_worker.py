
from pathlib import Path
import gc, hashlib, json, platform, sys, threading, time, warnings
import numpy as np
import pandas as pd
import duckdb, joblib, sklearn, scipy, psutil, threadpoolctl
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits, threadpool_info

root, name, repeat = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
plan_path = root / "config/step18_resource_plan.json"
plan_bytes = plan_path.read_bytes()
plan = json.loads(plan_bytes)
plan_hash = hashlib.sha256(plan_bytes).hexdigest()
actual_versions = {"sklearn": sklearn.__version__, "numpy": np.__version__,
    "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__,
    "python": platform.python_version(), "psutil": psutil.__version__,
    "threadpoolctl": threadpoolctl.__version__, "duckdb": duckdb.__version__}
assert actual_versions == plan["software"], "Worker software differs."
data = joblib.load(root / "data_processed/step18_trial_inputs.joblib")
record = json.loads((root / f"models/step17/{name}.json").read_text())
classes = {"poisson": PoissonRegressor, "random_forest": RandomForestRegressor,
           "hist_gradient_boosting": HistGradientBoostingRegressor}
templates = joblib.load(root / "models/preprocessing_templates.joblib")
pipeline = Pipeline([("preprocessing", clone(templates[name + "__F3"])),
    ("model", classes[name](**record["policy"]["parameters"]))])

def measured(function):
    gc.collect()
    process = psutil.Process()
    initial = process.memory_info().rss
    peak, samples, failures = [initial], [1], []
    stop = threading.Event()
    def sample():
        while not stop.wait(0.01):
            try:
                peak[0] = max(peak[0], process.memory_info().rss)
                samples[0] += 1
            except Exception as exc:
                failures.append(str(exc))
                return
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        result = function()
    finally:
        seconds = time.perf_counter() - started
        peak[0] = max(peak[0], process.memory_info().rss)
        samples[0] += 1
        stop.set()
        monitor.join()
    assert not failures, "Memory sampling failed."
    return result, {"seconds": seconds, "start_rss_mib": initial / 2**20,
                    "peak_rss_mib": peak[0] / 2**20, "samples": samples[0]}

with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
    warnings.simplefilter("always")
    assert all(p["num_threads"] == 1 for p in threadpool_info())
    _, fit = measured(lambda: pipeline.fit(data["X_train"], data["y_train"]))
    prediction, predict = measured(lambda: pipeline.predict(data["X_valid"]))
    assert np.isfinite(prediction).all() and (prediction >= 0).all()

    # Reload checks happen after the measured phases.
    loaded = joblib.load(root / f"models/step17/{name}.joblib")
    reloaded_prediction = loaded.predict(data["X_valid"])
    with duckdb.connect(config={"threads": 1, "TimeZone": "UTC"}) as db:
        original = db.execute("SELECT * FROM read_parquet(?) ORDER BY hour_utc, station_id",
            [str(root / f"outputs/predictions/step17_{name}_2025-06_01m_F3.parquet")]).fetchdf()
    assert data["keys"].equals(original[["station_id", "hour_utc"]])
    assert np.array_equal(data["y_valid"], original.actual.to_numpy())
    refit_ok = bool(np.allclose(prediction, original.prediction, rtol=1e-8, atol=1e-10))
    reload_ok = bool(np.allclose(reloaded_prediction, original.prediction, rtol=1e-8, atol=1e-10))
messages = list(dict.fromkeys(w.category.__name__ + ": " + str(w.message) for w in caught))
review_warnings = [str(w.message) for w in caught
                   if not issubclass(w.category, (DeprecationWarning, FutureWarning))]
result = {"plan_sha256": plan_hash, "model": name, "repeat": repeat,
    "training_rows": len(data["X_train"]), "prediction_rows": len(prediction),
    "fit_seconds": fit["seconds"], "predict_seconds": predict["seconds"],
    "fit_start_rss_mib": fit["start_rss_mib"], "fit_peak_rss_mib": fit["peak_rss_mib"],
    "predict_start_rss_mib": predict["start_rss_mib"], "predict_peak_rss_mib": predict["peak_rss_mib"],
    "fit_samples": fit["samples"], "predict_samples": predict["samples"],
    "refit_matches": refit_ok, "reload_matches": reload_ok,
    "maximum_refit_difference": float(np.max(np.abs(prediction-original.prediction.to_numpy()))),
    "maximum_reload_difference": float(np.max(np.abs(reloaded_prediction-original.prediction.to_numpy()))),
    "model_file_mib": (root / f"models/step17/{name}.joblib").stat().st_size / 2**20,
    "warnings": " | ".join(messages),
    "review_warnings": " | ".join(dict.fromkeys(review_warnings)),
    "status": "PASS" if refit_ok and reload_ok and not review_warnings else "REVIEW"}
path = root / f"logs/step18/{name}_run{repeat}.json"
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
temporary.replace(path)
