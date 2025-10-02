#!/usr/bin/env python3
"""
Laptop deployment script for Wearable Training System
Run this file to start the application on your laptop
"""

import os
import sys
import subprocess
import webbrowser
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Error: Python 3.8 or higher required")
        print(f"   Current version: {sys.version}")
        sys.exit(1)
    print(f"✅ Python version: {sys.version.split()[0]}")

def install_requirements():
    """Install required packages"""
    print("📦 Installing requirements...")
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], check=True, capture_output=True)
        print("✅ Requirements installed successfully")
    except subprocess.CalledProcessError as e:
        print("❌ Error installing requirements:")
        print(e.stderr.decode())
        print("Trying to continue anyway...")

def create_directories():
    """Create necessary directories"""
    directories = [
        "data/templates",
        "data/logs", 
        "logs",
        "static",
        "templates"
    ]

    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

    print("✅ Directories created")

def start_application():
    """Start the FastAPI application"""
    print("🚀 Starting Wearable Training System...")
    print("📍 Application will be available at: http://localhost:8000")
    print("🔗 Opening browser...")

    # Add current directory to Python path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)

    # Set environment variable for Python path
    os.environ["PYTHONPATH"] = current_dir + os.pathsep + os.environ.get("PYTHONPATH", "")

    # Open browser after a short delay
    import threading
    import time

    def open_browser():
        time.sleep(3)  # Wait for server to start
        webbrowser.open('http://localhost:8000')

    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()

    # Start the application using subprocess for better error handling
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = current_dir + os.pathsep + env.get("PYTHONPATH", "")

        subprocess.run([
            sys.executable, "-m", "uvicorn", "app:app", 
            "--host", "0.0.0.0", 
            "--port", "8000", 
            "--reload"
        ], env=env)
    except KeyboardInterrupt:
        print("\n👋 Application stopped")
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        print("\nTrying alternative startup method...")
        try:
            # Alternative method - import and run directly
            os.chdir(current_dir)
            import app
            import uvicorn
            uvicorn.run(app.app, host="0.0.0.0", port=8000)
        except Exception as e2:
            print(f"❌ Alternative method also failed: {e2}")
            sys.exit(1)

def main():
    """Main deployment function"""
    print("🏃‍♂️ Wearable Training System - Laptop Deployment")
    print("=" * 50)

    # Check Python version
    check_python_version()

    # Install requirements
    install_requirements()

    # Create directories
    create_directories()

    # Start application
    start_application()

if __name__ == "__main__":
    main()
