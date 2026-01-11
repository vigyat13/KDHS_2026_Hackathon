#!/bin/bash
# setup.sh - Automated setup for MasterMinds KDSH 2026 Submission
# Usage: bash setup.sh

set -e  # Exit on error

echo "═══════════════════════════════════════════════════════"
echo "  Kharagpur Data Science Hackathon 2026"
echo "  Team MasterMinds - Setup Script"
echo "═══════════════════════════════════════════════════════"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "  Found: Python $python_version"

# Check if Python 3.8+
if ! python3 -c 'import sys; exit(0 if sys.version_info >= (3,8) else 1)' 2>/dev/null; then
    echo "  ✗ Python 3.8+ required!"
    exit 1
fi
echo "  ✓ Python version OK"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "  ⚠ venv already exists, skipping creation"
else
    python3 -m venv venv
    echo "  ✓ Created venv"
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "  ✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet
echo "  ✓ pip upgraded"
echo ""

# Install requirements
echo "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt --quiet
echo "  ✓ Dependencies installed"
echo ""

# Check API keys
echo "Checking API keys..."
api_keys_set=false

if [ -n "$OPENROUTER_API_KEY" ]; then
    echo "  ✓ OPENROUTER_API_KEY is set"
    api_keys_set=true
fi

if [ -n "$GROQ_API_KEY" ]; then
    echo "  ✓ GROQ_API_KEY is set"
    api_keys_set=true
fi

if [ "$api_keys_set" = false ]; then
    echo "  ✗ No API keys found!"
    echo ""
    echo "IMPORTANT: You must export API keys before running:"
    echo ""
    echo "  export OPENROUTER_API_KEY=\"your-key-here\""
    echo "  export GROQ_API_KEY=\"your-key-here\""
    echo ""
    echo "Then run: python main.py"
    exit 1
fi
echo ""

# Check data directory
echo "Checking data directory..."
if [ ! -d "data" ]; then
    echo "  ✗ data/ directory not found!"
    echo "  Please create it and add your datasets"
    exit 1
fi

if [ ! -f "data/test.csv" ]; then
    echo "  ✗ data/test.csv not found!"
    exit 1
fi

if [ ! -d "data/narratives" ]; then
    echo "  ✗ data/narratives/ directory not found!"
    exit 1
fi

echo "  ✓ Data directory structure OK"
echo ""

echo "═══════════════════════════════════════════════════════"
echo "  Setup Complete!"
echo "═══════════════════════════════════════════════════════"
echo ""
echo "To run the analysis:"
echo "  1. Activate venv: source venv/bin/activate"
echo "  2. Run pipeline: python main.py"
echo ""
echo "Output will be saved to:"
echo "  - results.csv (submission file)"
echo "  - results_detailed.json (full analysis)"
echo "  - analysis.log (execution logs)"
echo ""
echo "═══════════════════════════════════════════════════════"