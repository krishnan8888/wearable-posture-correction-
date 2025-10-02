#!/usr/bin/env python3
"""
Simple startup script - alternative to run.py
"""
import os
import sys

# Add current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Import and run the app
import uvicorn

if __name__ == "__main__":
    print("🚀 Starting Wearable Training System...")
    print("📍 Available at: http://localhost:8000")

    uvicorn.run(
        "app:app",
        host="localhost",
        port=8000,
        reload=False,  # Disable reload to avoid multiprocessing issues
        log_level="info"
    )
