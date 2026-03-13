#!/bin/bash
# Setup script for local embedding search

echo "Creating virtual environment..."
python3 -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing dependencies..."
pip install pandas numpy scikit-learn sentence-transformers

echo ""
echo "Setup complete!"
echo "To activate the environment in the future, run:"
echo "  source venv/bin/activate"
echo ""
echo "Then run the script with:"
echo "  python search_thesaurus.py"
