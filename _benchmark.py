import joblib, numpy as np, time

rf = joblib.load('model/rf_model.pkl')
rf.n_jobs = 1
sc = joblib.load('model/scaler.pkl')
iso = joblib.load('model/isolation_forest.pkl')
rul = joblib.load('model/rul_model.pkl')

f = np.array([[2.5, 85.0, 3.0, 1500.0]])
lats = []

for _ in range(20):
    t0 = time.perf_counter()
    proba = rf.predict_proba(f)[0]
    fs = sc.transform(f)
    iso.score_samples(fs)
    rul.predict(np.hstack([f, proba.reshape(1, -1)]))
    t1 = time.perf_counter()
    lats.append((t1 - t0) * 1000)

print(f"Full pipeline latency (4 models, 20 runs):")
print(f"  Min:  {min(lats):.3f} ms")
print(f"  Avg:  {sum(lats)/len(lats):.3f} ms")
print(f"  Max:  {max(lats):.3f} ms")
