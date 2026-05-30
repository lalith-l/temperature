"""
Convenience launcher: run all three services in parallel.
Usage: python run.py [--skip-training]
"""
import sys
import subprocess
import argparse
from pathlib import Path

ROOT = Path(__file__).parent


def run_training():
    print("\n🔧 Step 1/3 — Training models (this may take a few minutes) …\n")
    result = subprocess.run(
        [sys.executable, "training/train_pipeline.py", "--epochs", "60"],
        cwd=ROOT,
    )
    if result.returncode != 0:
        print("❌ Training failed. Check error above.")
        sys.exit(1)
    print("✅ Training complete!\n")


def start_api():
    print("🚀 Starting FastAPI on http://localhost:8000 …")
    return subprocess.Popen(
        ["uvicorn", "api.main:app", "--reload", "--port", "8000"],
        cwd=ROOT,
    )


def start_dashboard():
    print("📊 Starting Streamlit dashboard on http://localhost:8501 …")
    return subprocess.Popen(
        ["streamlit", "run", "dashboard/app.py",
         "--server.port", "8501", "--server.headless", "true"],
        cwd=ROOT,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip training and use existing models")
    args = parser.parse_args()

    if not args.skip_training:
        run_training()

    api_proc   = start_api()
    dash_proc  = start_dashboard()

    print("\n" + "═" * 55)
    print("  ✅ All services running!")
    print("═" * 55)
    print("  📚 API Docs    → http://localhost:8000/docs")
    print("  📊 Dashboard   → http://localhost:8501")
    print("  💚 Health      → http://localhost:8000/health")
    print("═" * 55)
    print("  Press Ctrl+C to stop all services.")
    print("═" * 55)

    try:
        api_proc.wait()
    except KeyboardInterrupt:
        print("\n🛑 Stopping services …")
        api_proc.terminate()
        dash_proc.terminate()


if __name__ == "__main__":
    main()
