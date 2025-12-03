"""
Run Model Performance Dashboard

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script launches the Streamlit model performance dashboard.
"""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    dashboard_path = Path(__file__).parent / "web" / "frontend" / "model_performance.py"
    
    if not dashboard_path.exists():
        print(f"Error: Dashboard file not found at {dashboard_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("Model Performance Dashboard")
    print("Author: Shashank Raj")
    print("=" * 70)
    print(f"\nLaunching dashboard: {dashboard_path}")
    print("\nThe dashboard will open in your default web browser.")
    print("Press Ctrl+C to stop the server.\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", str(dashboard_path),
            "--server.port", "8502",
            "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\n\nDashboard stopped.")
        sys.exit(0)

