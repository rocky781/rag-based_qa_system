"""
Setup script for RAG system.
"""

import os
import sys
import subprocess


def check_python_version():
    """Check Python version."""
    print("Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("Error: Python 3.8+ required")
        return False
    
    print(f"Python {version.major}.{version.minor}.{version.micro} - OK")
    return True


def install_dependencies():
    """Install required dependencies."""
    print("\nInstalling dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        return False


def check_openai_key():
    """Check OpenAI API key."""
    print("\nChecking OpenAI API key...")
    
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if api_key:
        print("OPENAI_API_KEY is set - OK")
        return True
    else:
        print("Warning: OPENAI_API_KEY not set")
        print("Set it with: export OPENAI_API_KEY=your_key_here")
        return False


def create_data_directory():
    """Create data directory."""
    print("\nCreating data directory...")
    
    os.makedirs("data", exist_ok=True)
    print("Data directory created")
    return True


def run_tests():
    """Run basic tests."""
    print("\nRunning tests...")
    
    try:
        from langchain_core.documents import Document
        from langchain_community.vectorstores import Chroma
        print("LangChain imports - OK")
        return True
    except ImportError as e:
        print(f"Import error: {e}")
        return False


def main():
    """Main setup function."""
    print("=" * 50)
    print("RAG System Setup")
    print("=" * 50)
    
    checks = [
        ("Python version", check_python_version),
        ("Dependencies", install_dependencies),
        ("Data directory", create_data_directory),
        ("LangChain imports", run_tests),
    ]
    
    results = []
    
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"Error in {name}: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 50)
    print("Setup Summary")
    print("=" * 50)
    
    for name, result in results:
        status = "OK" if result else "FAILED"
        print(f"{name}: {status}")
    
    print("\n" + "=" * 50)
    print("Next Steps")
    print("=" * 50)
    print("1. Set your OPENAI_API_KEY in .env file")
    print("2. Run: python demo.py")
    print("3. Or try: python examples.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
