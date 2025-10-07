#!/usr/bin/env python3
"""
Simple dependency verification script
"""

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("🔍 Checking Netflix Recommendation Engine Dependencies...")
    print("=" * 60)
    
    dependencies = [
        ('streamlit', 'Streamlit web framework'),
        ('pandas', 'Data manipulation'),
        ('numpy', 'Numerical computing'),
        ('sklearn', 'Machine learning'),
        ('plotly', 'Interactive visualization'),
        ('seaborn', 'Statistical visualization'),
        ('matplotlib', 'Plotting library'),
        ('scipy', 'Scientific computing'),
        ('requests', 'HTTP library')
    ]
    
    failed_imports = []
    
    for package, description in dependencies:
        try:
            __import__(package)
            print(f"✅ {package:<12} - {description}")
        except ImportError as e:
            print(f"❌ {package:<12} - FAILED: {e}")
            failed_imports.append(package)
    
    # Test TensorFlow separately as it might have version issues
    try:
        import tensorflow as tf
        print(f"✅ {'tensorflow':<12} - Deep learning framework (v{tf.__version__})")
    except ImportError as e:
        print(f"⚠️  {'tensorflow':<12} - Optional: {e}")
        print("   Note: TensorFlow is optional for neural collaborative filtering")
    
    print("\n" + "=" * 60)
    
    if not failed_imports:
        print("🎉 All core dependencies are installed successfully!")
        print("✅ You can now run the Netflix Recommendation Engine:")
        print("   streamlit run app.py")
        return True
    else:
        print(f"❌ Missing dependencies: {', '.join(failed_imports)}")
        print("Please install missing packages with:")
        print(f"   pip3 install {' '.join(failed_imports)}")
        return False

if __name__ == "__main__":
    check_dependencies()
