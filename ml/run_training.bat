@echo off
REM ML Training Pipeline Script for Windows
REM Runs the complete ML training pipeline from data preparation to model evaluation

echo 🚀 Starting ML Training Pipeline...

REM Check if we're in the correct directory
if not exist "ml\data_prep.py" (
    echo ❌ Error: Please run this script from the project root directory
    exit /b 1
)

REM Create virtual environment if it doesn't exist
if not exist "ml\venv" (
    echo 📦 Creating Python virtual environment...
    python -m venv ml\venv
)

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call ml\venv\Scripts\activate.bat

REM Install requirements
echo 📥 Installing ML requirements...
pip install -r ml\ml_requirements.txt

REM Step 1: Data Preparation
echo 📊 Step 1: Preparing training data...
cd ml
python data_prep.py

REM Check if data was created successfully
if not exist "data\train.csv" (
    echo ❌ Error: Training data not created. Check data_prep.py
    exit /b 1
)

echo ✅ Data preparation completed

REM Step 2: Model Training
echo 🤖 Step 2: Training BERT model...
python train_bert.py

REM Check if model was trained successfully
if not exist "..\inference\model\pytorch_model.bin" (
    echo ❌ Error: Model training failed. Check train_bert.py
    exit /b 1
)

echo ✅ Model training completed

REM Step 3: Model Evaluation
echo 📈 Step 3: Evaluating model performance...
python evaluate_model.py

REM Check if evaluation was completed
if not exist "evaluation\evaluation_report.md" (
    echo ❌ Error: Model evaluation failed. Check evaluate_model.py
    exit /b 1
)

echo ✅ Model evaluation completed

REM Return to project root
cd ..

echo 🎉 ML Training Pipeline completed successfully!
echo.
echo 📋 Summary:
echo   ✅ Training data prepared in ml\data\
echo   ✅ Model trained and saved in inference\model\
echo   ✅ Evaluation results saved in ml\evaluation\
echo.
echo 🔍 Next steps:
echo   1. Review evaluation report: ml\evaluation\evaluation_report.md
echo   2. Check model performance: ml\evaluation\detailed_results.json
echo   3. View visualizations: ml\evaluation\*.png
echo   4. Start the inference server: cd inference ^&^& python serve.py

pause