# Experiment 10: Industry Algorithm Selection & Local Deployment

End-to-end **Telco Customer Churn Prediction** mini-project with algorithm comparison, hyperparameter tuning (`GridSearchCV`), model persistence (`joblib`), and a local **Streamlit** web application.

## Files in This Folder

| File | Description |
| :--- | :--- |
| `telco_churn.csv` | Real-world IBM Telco Customer Churn dataset (`7,043` rows, `21` columns) |
| `Experiment_10_Industry_Algorithm_Selection_and_Deployment.ipynb` | Complete experiment notebook (EDA, 5-model comparison, tuning, justification, saving model) |
| `train.py` | Standalone training script to generate `churn_model.pkl` & `model_info.json` locally |
| `app.py` | Local Streamlit prediction web interface |
| `requirements.txt` | Python dependencies |

## How to Run

### Option A: Train in Google Colab + Deploy Locally
1. Upload `Experiment_10_Industry_Algorithm_Selection_and_Deployment.ipynb` and `telco_churn.csv` to Google Colab.
2. Run all cells.
3. Download the generated `churn_model.pkl` and `model_info.json` into this `Exp 10` folder.
4. In your VS Code terminal inside `Exp 10`:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

### Option B: Run Everything Locally in VS Code
```bash
cd "e:\Third Year\R&C Algorithm\Experiment\Exp 10"
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Open the URL printed by Streamlit (typically `http://localhost:8501`) to test predictions interactively.
