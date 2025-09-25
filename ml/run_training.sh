#!/bin/bash

# ML Training Pipeline Script
# Runs the complete ML training pipeline from data preparation to model evaluation

set -e  # Exit on any error

echo "🚀 Starting ML Training Pipeline..."

# Check if we're in the correct directory
if [ ! -f "ml/data_prep.py" ]; then
    echo "❌ Error: Please run this script from the project root directory"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "ml/venv" ]; then
    echo "📦 Creating Python virtual environment..."
    python -m venv ml/venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source ml/venv/bin/activate || source ml/venv/Scripts/activate

# Install requirements
echo "📥 Installing ML requirements..."
pip install -r ml/ml_requirements.txt

# Step 1: Data Preparation
echo "📊 Step 1: Preparing training data..."
cd ml
python data_prep.py

# Check if data was created successfully
if [ ! -f "data/train.csv" ]; then
    echo "❌ Error: Training data not created. Check data_prep.py"
    exit 1
fi

echo "✅ Data preparation completed"

# Step 2: Model Training
echo "🤖 Step 2: Training BERT model..."
python train_bert.py

# Check if model was trained successfully
if [ ! -f "../inference/model/pytorch_model.bin" ]; then
    echo "❌ Error: Model training failed. Check train_bert.py"
    exit 1
fi

echo "✅ Model training completed"

# Step 3: Model Evaluation
echo "📈 Step 3: Evaluating model performance..."
python evaluate_model.py

# Check if evaluation was completed
if [ ! -f "evaluation/evaluation_report.md" ]; then
    echo "❌ Error: Model evaluation failed. Check evaluate_model.py"
    exit 1
fi

echo "✅ Model evaluation completed"

# Return to project root
cd ..

echo "🎉 ML Training Pipeline completed successfully!"
echo ""
echo "📋 Summary:"
echo "  ✅ Training data prepared in ml/data/"
echo "  ✅ Model trained and saved in inference/model/"
echo "  ✅ Evaluation results saved in ml/evaluation/"
echo ""
echo "🔍 Next steps:"
echo "  1. Review evaluation report: ml/evaluation/evaluation_report.md"
echo "  2. Check model performance: ml/evaluation/detailed_results.json"
echo "  3. View visualizations: ml/evaluation/*.png"
echo "  4. Start the inference server: cd inference && python serve.py"