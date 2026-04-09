"""
Main Entry Point — Edge AI Predictive Maintenance Pipeline.

Runs the full pipeline in sequence:
  1. Generate synthetic sensor data
  2. Train the Random Forest classifier
  3. Print instructions for launching the dashboard
"""

from generate_data import run_data_generation
from train import run_training


def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Edge AI Predictive Maintenance — Full Pipeline        ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # Step 1: Generate synthetic sensor data
    run_data_generation()
    print()

    # Step 2: Train the model
    model, le, accuracy = run_training()
    print()

    # Step 3: Instructions for dashboard
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   ✅ Pipeline Complete!                                  ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║                                                          ║")
    print("║   To launch the dashboard, run:                          ║")
    print("║                                                          ║")
    print("║     streamlit run app/dashboard.py                       ║")
    print("║                                                          ║")
    print("║   The dashboard will open in your browser at:            ║")
    print("║     http://localhost:8501                                 ║")
    print("║                                                          ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


if __name__ == "__main__":
    main()
