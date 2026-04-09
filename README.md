# ⚙️ Edge AI Predictive Maintenance System

## 📌 What is This Project?

This project simulates a **real-time machine health monitoring system** that runs on an **edge device** (a small computer placed next to a factory machine).

In factories, machines like motors, pumps, and turbines can **break down unexpectedly**, causing costly downtime. This system predicts problems **before they happen** by reading sensor data and using **Machine Learning (ML)** to classify the machine's health as:

| Status | Meaning |
|--------|---------|
| 🟢 **Normal** | Machine is healthy, no action needed |
| 🟡 **Warning** | Early signs of wear — schedule maintenance soon |
| 🔴 **Failure** | Critical condition — shut down immediately |

The entire inference (prediction) happens **locally on the device** — no cloud needed — which is why it's called **"Edge AI"**.

---

## 📊 How Are the Sensor Values Generated?

Since we don't have a real machine, we **simulate** sensor data. The dashboard generates random readings for **4 sensors** every tick (cycle):

| Sensor | Unit | Normal Range | Warning Range | Failure Range |
|--------|------|-------------|---------------|---------------|
| **Vibration** | g (gravity) | 0.5 – 2.0 | 2.0 – 4.0 | 4.0 – 8.0 |
| **Temperature** | °C | 60 – 85 | 85 – 100 | 100 – 130 |
| **Pressure** | bar | 1.0 – 3.0 | 3.0 – 4.5 | 4.5 – 7.0 |
| **RPM** | revolutions/min | 1200 – 1800 | 800–1200 or 1800–2200 | 400–800 or 2200–2800 |

### How the simulation works:

- **First 30 ticks:** The machine is mostly healthy (85% Normal readings).
- **Ticks 30–60:** Degradation begins (50% Normal, 35% Warning, 15% Failure).
- **After 60 ticks:** The machine is deteriorating (25% Normal, 35% Warning, 40% Failure).

This mimics how a real machine gradually wears down over time.

---

## 🧠 How Does the ML Model Make Decisions?

### The Model: Random Forest Classifier

We use a **Random Forest** — a collection of 25 small decision trees that each "vote" on the answer. The final prediction is the **majority vote**.

Think of it like asking 25 mechanics to look at the same sensor readings. Each one gives their opinion (Normal, Warning, or Failure), and we go with whatever most of them agree on.

### Step-by-Step Decision Process:

```
Sensor Reading Comes In
        │
        ▼
┌─────────────────────────┐
│  4 values are fed into  │
│  the model:             │
│  • Vibration            │
│  • Temperature          │
│  • Pressure             │
│  • RPM                  │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  25 Decision Trees each │
│  cast a vote:           │
│  "Normal" / "Warning"   │
│  / "Failure"            │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Majority vote wins     │
│  + Confidence score     │
│  is calculated          │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Threshold check:       │
│  Is the confidence high │
│  enough to trust?       │
└──────────┬──────────────┘
           │
           ▼
    Final Status Shown
    on Dashboard
```

### What is Confidence?

**Confidence** = the percentage of trees that agreed on the prediction.

- If 23 out of 25 trees say "Failure" → Confidence = 92%
- If 14 out of 25 trees say "Warning" → Confidence = 56%

Higher confidence means the model is more sure about its answer.

### What is the Anomaly Score?

The anomaly score is a simple number that represents **how abnormal** the machine state is:

| Predicted Status | Anomaly Score |
|-----------------|---------------|
| Normal | **0.0** (everything is fine) |
| Warning | **0.5** (something is off) |
| Failure | **1.0** (critical problem) |

This score is plotted on the **Anomaly Score History chart** so you can visually track how the machine's health changes over time.

---

## ⚡ How is Latency Calculated?

**Latency** = the time it takes for the ML model to make one prediction.

We measure it like this:

```
1. Record the clock time BEFORE the prediction  →  start_time
2. Run the model's predict function
3. Record the clock time AFTER the prediction   →  end_time

Latency (ms) = (end_time - start_time) × 1000
```

We use Python's `time.perf_counter()` which is a high-precision timer accurate to microseconds.

### Why Does Latency Matter?

On an **edge device** (factory floor), decisions must be made in **real-time**. If a machine is about to explode, you can't wait 500ms for a prediction.

| Latency | Quality |
|---------|---------|
| **0 – 5 ms** | ✅ Excellent (our system achieves this) |
| **5 – 20 ms** | ✅ Good for most edge devices |
| **20 – 50 ms** | ⚠️ Acceptable |
| **50 – 100 ms** | ❌ Too slow for critical machinery |
| **100+ ms** | ❌ Unacceptable for edge deployment |

Our model is optimized for edge inference:
- **25 trees** (lightweight, not 100+)
- **Single-threaded** (no multiprocessing overhead for 1 sample)
- **Single prediction call** (we only call `predict_proba` once, not `predict` separately)

---

## 🎛️ Dashboard Parameters — How to Adjust & Why

The sidebar in the dashboard has several controls. Here's what each one does and when to adjust it:

### 1. 🏭 Machine Selector

**What it does:** Selects which machine you're monitoring (Machine A, B, or C).

**Note:** This is a cosmetic label in the simulation. In a real deployment, this would switch between actual machines.

---

### 2. ⚠️ Warning Threshold (default: 0.40)

**What it does:** Sets the **minimum confidence** needed to treat a "Warning" prediction as real.

**How it works:**
- If the model predicts "Warning" with 60% confidence and threshold is 40% → ✅ Show Warning
- If the model predicts "Warning" with 30% confidence and threshold is 40% → ❌ Downgrade to Normal

**When to adjust:**
| Adjust To | When | Effect |
|-----------|------|--------|
| **Lower (e.g., 0.20)** | You want to catch every possible issue, even uncertain ones | More warnings (some may be false alarms) |
| **Higher (e.g., 0.60)** | You only want high-confidence warnings | Fewer warnings (but might miss early signs) |

---

### 3. 🔴 Failure Threshold (default: 0.70)

**What it does:** Sets the **minimum confidence** needed to treat a "Failure" prediction as real.

**How it works:**
- If the model predicts "Failure" with 85% confidence and threshold is 70% → ✅ Show Failure alert
- If the model predicts "Failure" with 55% confidence and threshold is 70% → ❌ Downgrade to Warning

**When to adjust:**
| Adjust To | When | Effect |
|-----------|------|--------|
| **Lower (e.g., 0.50)** | Critical equipment where any suspicion of failure should trigger shutdown | More failure alerts, safer but more downtime |
| **Higher (e.g., 0.85)** | Non-critical equipment where false shutdowns are costly | Fewer failure alerts, but risk of missing real failures |

---

### 4. ⏱️ Simulation Speed (default: 1.0 second)

**What it does:** Controls how fast new sensor readings are generated.

**When to adjust:**
| Adjust To | When | Effect |
|-----------|------|--------|
| **Faster (0.5s)** | You want to quickly see how the system behaves over many ticks | Dashboard updates rapidly |
| **Slower (2-3s)** | You want time to read each result carefully | Dashboard updates slowly |

**Note:** This does NOT affect the latency measurement. Latency only measures the ML prediction time, not the simulation delay.

---

## 🗂️ Project Structure

```
predictive_maintenance/
├── main.py                  # Full pipeline: generate data → train → instructions
├── generate_data.py         # Script to generate synthetic sensor CSV
├── train.py                 # Train the Random Forest model
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── app/
│   └── dashboard.py         # Streamlit real-time dashboard
│
├── data/
│   └── sensor_data.csv      # Generated synthetic sensor data (1000 rows)
│
├── model/
│   ├── rf_model.pkl          # Trained Random Forest model (25 trees)
│   └── label_encoder.pkl     # Label encoder (Normal=0, Warning=1, Failure=2)
│
└── utils/
    ├── __init__.py
    ├── data_generator.py     # Sensor data generation logic
    └── alert_handler.py      # Alert evaluation and threshold logic
```

---

## 🚀 How to Run

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Generate data + Train model
python main.py

# Step 3: Launch the dashboard
streamlit run app/dashboard.py
```

The dashboard opens at **http://localhost:8501**. Click **▶ Start** in the sidebar to begin the simulation.

---

## 🔑 Key Takeaways

1. **Edge AI** means running ML models locally on the device, not in the cloud — this gives ultra-low latency (~2-5ms).
2. **Random Forest** is ideal for edge because it's lightweight, fast, and doesn't need a GPU.
3. **Thresholds** let you balance between **safety** (catch everything) and **efficiency** (avoid false alarms).
4. **Anomaly Score** gives a quick numeric summary: 0 = fine, 0.5 = concern, 1.0 = critical.
5. The system simulates **gradual machine degradation**, just like real-world equipment wear.
