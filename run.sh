#!/bin/bash

# Netflix Recommendation Engine - Setup Script
# This script sets up the environment and runs the application

echo "🎬 Netflix Recommendation Engine Setup"
echo "======================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed."
    echo "Please install Python 3.8 or higher and try again."
    exit 1
fi

echo "✅ Python 3 found"

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 is required but not installed."
    echo "Please install pip3 and try again."
    exit 1
fi

echo "✅ pip3 found"

# Create virtual environment (optional but recommended)
echo "🔧 Setting up virtual environment..."
python3 -m venv netflix_env
source netflix_env/bin/activate

# Install dependencies
echo "📦 Installing dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi

# Generate sample data
echo "📊 Generating sample data..."
python3 generate_sample_data.py

# Launch the application
echo "🚀 Starting the Netflix Recommendation Engine..."
echo "The application will open in your default web browser."
echo "If it doesn't open automatically, go to: http://localhost:8501"
echo ""
echo "To stop the application, press Ctrl+C"
echo ""

streamlit run app.py
