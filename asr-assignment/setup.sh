#!/bin/bash

# Installation script for ASR Assignment
# Usage: bash setup.sh

echo "📦 Installing dependencies..."
pip install -r requirements.txt

echo "✅ Setup complete!"
echo ""
echo "🚀 To start the FastAPI server:"
echo "   cd scripts"
echo "   python -m uvicorn app:app --reload"
echo ""
echo "📊 To run evaluation:"
echo "   python scripts/full_evaluation.py --json_file data/hindi.json --audio_dir data/raw"
