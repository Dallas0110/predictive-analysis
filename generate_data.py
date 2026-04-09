"""
Generate Synthetic Sensor Data.

This script generates synthetic IoT sensor data and saves it to data/sensor_data.csv.
Run this as the first step in the predictive maintenance pipeline.
"""

import os
from utils.data_generator import generate_sensor_data


def run_data_generation():
    """Generate sensor data and save to CSV."""
    print("=" * 60)
    print("  STEP 1: Generating Synthetic Sensor Data")
    print("=" * 60)

    # Generate the data
    df = generate_sensor_data(n_samples=1000)

    # Ensure the data directory exists
    os.makedirs("data", exist_ok=True)

    # Save to CSV
    output_path = os.path.join("data", "sensor_data.csv")
    df.to_csv(output_path, index=False)

    # Print summary
    print(f"\n✅ Data generated successfully!")
    print(f"   → File saved to: {output_path}")
    print(f"   → Total rows: {len(df)}")
    print(f"\n   Label distribution:")
    for label, count in df["label"].value_counts().items():
        pct = count / len(df) * 100
        print(f"     {label:>10s}: {count:4d} ({pct:.1f}%)")

    print(f"\n   Feature ranges:")
    for col in ["vibration", "temperature", "pressure", "rpm"]:
        print(f"     {col:>12s}: {df[col].min():.2f} – {df[col].max():.2f}")

    print("=" * 60)
    return df


if __name__ == "__main__":
    run_data_generation()
