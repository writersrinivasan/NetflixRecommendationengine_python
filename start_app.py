#!/usr/bin/env python3
"""
Netflix Recommendation Engine - Startup Script
This script checks dependencies and starts the application
"""

import subprocess
import sys
import os

def check_python_environment():
    """Check if we're in the virtual environment"""
    venv_path = os.path.join(os.getcwd(), '.venv', 'bin', 'python')
    if os.path.exists(venv_path):
        return venv_path
    else:
        return sys.executable

def run_dependency_check(python_cmd):
    """Run dependency check"""
    print("🔍 Checking dependencies...")
    try:
        result = subprocess.run([python_cmd, 'check_dependencies.py'], 
                              capture_output=True, text=True, cwd=os.getcwd())
        print(result.stdout)
        if result.stderr:
            print("Warnings:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"Error checking dependencies: {e}")
        return False

def run_tests(python_cmd):
    """Run component tests"""
    print("\n🧪 Running component tests...")
    try:
        result = subprocess.run([python_cmd, 'test_components.py'], 
                              capture_output=True, text=True, cwd=os.getcwd())
        print(result.stdout)
        if result.stderr:
            print("Warnings:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"Error running tests: {e}")
        return False

def start_application(python_cmd):
    """Start the Streamlit application"""
    print("\n🚀 Starting Netflix Recommendation Engine...")
    print("The application will be available at: http://localhost:8501")
    print("Press Ctrl+C to stop the application")
    
    try:
        subprocess.run([python_cmd, '-m', 'streamlit', 'run', 'app.py'], cwd=os.getcwd())
    except KeyboardInterrupt:
        print("\n👋 Application stopped. Thank you for using Netflix Recommendation Engine!")
    except Exception as e:
        print(f"Error starting application: {e}")

def main():
    """Main startup sequence"""
    print("🎬 Netflix Recommendation Engine - Startup")
    print("=" * 50)
    
    # Get Python command
    python_cmd = check_python_environment()
    print(f"Using Python: {python_cmd}")
    
    # Check dependencies
    if not run_dependency_check(python_cmd):
        print("❌ Dependency check failed. Please install missing packages.")
        return
    
    # Run tests
    if not run_tests(python_cmd):
        print("⚠️  Some tests failed, but the application might still work.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Start application
    start_application(python_cmd)

if __name__ == "__main__":
    main()
