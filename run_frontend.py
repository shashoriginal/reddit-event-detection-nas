"""
Script to run the Streamlit frontend

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

Usage:
    streamlit run run_frontend.py [--server.port PORT]
    
    Or:
    python -m streamlit run web/frontend/app.py
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if __name__ == "__main__":
    import subprocess
    
    frontend_path = os.path.join(project_root, "web", "frontend", "app.py")
    
    print("=" * 70)
    print("Starting Streamlit Frontend")
    print("=" * 70)
    print(f"Frontend file: {frontend_path}")
    print()
    print("The app will open in your browser automatically.")
    print("Press Ctrl+C to stop the server.")
    print("=" * 70)
    print()
    
    # Run streamlit
    subprocess.run([
        "streamlit", "run", frontend_path,
        "--server.headless", "false"
    ])

