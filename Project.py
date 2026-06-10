# ============================================================
#   STUDENT MARKS PREDICTOR - UPGRADED VERSION
#   Models: Linear Regression, Decision Tree, Random Forest
#   Metrics: R², MAE, MSE, RMSE, Cross-Validation
#   Features: Model Saving/Loading, Dashboard, Viva-Ready
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
df = pd.read_csv("data.csv")

X = df[['study_hours', 'attendance', 'previous_marks']]
y = df['marks']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─────────────────────────────────────────────
# 2. TRAIN & COMPARE MULTIPLE MODELS
# ─────────────────────────────────────────────
models = {
    "Linear Regression":  LinearRegression(),
    "Decision Tree":      DecisionTreeRegressor(random_state=42),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42),
}

results = {}

print("\n" + "="*65)
print(f"{'MODEL':<22} {'R²':>6} {'MAE':>7} {'MSE':>8} {'RMSE':>8} {'CV R²':>7}")
print("="*65)

for name, m in models.items():
    m.fit(X_train, y_train)
    preds = m.predict(X_test)

    r2   = r2_score(y_test, preds)
    mae  = mean_absolute_error(y_test, preds)
    mse  = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    cv   = cross_val_score(m, X, y, cv=5, scoring='r2').mean()

    results[name] = {
        "model": m, "preds": preds,
        "r2": r2, "mae": mae, "mse": mse, "rmse": rmse, "cv": cv
    }

    print(f"{name:<22} {r2:>6.4f} {mae:>7.4f} {mse:>8.4f} {rmse:>8.4f} {cv:>7.4f}")

print("="*65)

# ─────────────────────────────────────────────
# 3. PICK BEST MODEL (by CV R²)
# ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["cv"])
best      = results[best_name]
model     = best["model"]
y_pred    = best["preds"]

print(f"\n✅ Best Model Selected: {best_name} (CV R² = {best['cv']:.4f})")

# ─────────────────────────────────────────────
# 4. SAVE THE BEST MODEL
# ─────────────────────────────────────────────
joblib.dump(model, "best_model.pkl")
print("💾 Model saved as 'best_model.pkl'")

# ─────────────────────────────────────────────
# 5. USER INPUT WITH VALIDATION
# ─────────────────────────────────────────────
def get_input(prompt, min_val, max_val):
    while True:
        try:
            val = float(input(prompt))
            if min_val <= val <= max_val:
                return val
            else:
                print(f"  ⚠️  Please enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  ⚠️  Invalid input. Please enter a number.")

print("\n" + "─"*40)
print("📋 ENTER STUDENT DETAILS")
print("─"*40)
study_hours    = get_input("Study Hours     (0–24)  : ", 0, 24)
attendance     = get_input("Attendance      (0–100) : ", 0, 100)
previous_marks = get_input("Previous Marks  (0–100) : ", 0, 100)

# ─────────────────────────────────────────────
# 6. PREDICTION
# ─────────────────────────────────────────────
# Load saved model (demonstrates save/load workflow)
loaded_model = joblib.load("best_model.pkl")

input_df   = pd.DataFrame(
    [[study_hours, attendance, previous_marks]],
    columns=['study_hours', 'attendance', 'previous_marks']
)
prediction = loaded_model.predict(input_df)[0]
prediction = max(0, min(100, prediction))   # clamp to valid range

# Grade logic
if   prediction >= 90: grade = "A+"
elif prediction >= 80: grade = "A"
elif prediction >= 70: grade = "B"
elif prediction >= 60: grade = "C"
elif prediction >= 50: grade = "D"
else:                  grade = "Fail"

print("\n" + "─"*40)
print(f"🎯 Predicted Marks : {prediction:.2f}")
print(f"📊 Grade           : {grade}")
print(f"🤖 Model Used      : {best_name}")
print("─"*40)

# ─────────────────────────────────────────────
# 7. FEATURE IMPORTANCE (Random Forest)
#    + Coefficients (Linear Regression)
# ─────────────────────────────────────────────
print("\n📌 FEATURE IMPACT")
print("─"*40)

if best_name == "Random Forest":
    importances = model.feature_importances_
    for feat, imp in zip(X.columns, importances):
        print(f"  {feat:<20}: {imp:.4f}")
elif best_name == "Linear Regression":
    for feat, coef in zip(X.columns, model.coef_):
        print(f"  {feat:<20}: {coef:.4f}")
else:
    # Decision Tree
    importances = model.feature_importances_
    for feat, imp in zip(X.columns, importances):
        print(f"  {feat:<20}: {imp:.4f}")

# ─────────────────────────────────────────────
# 8. DASHBOARD — 6 PLOTS
# ─────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(f"Student Marks Predictor — Dashboard\nBest Model: {best_name}", 
             fontsize=15, fontweight='bold', y=1.01)

# ── Plot 1: Study Hours vs Marks ──
ax = axes[0, 0]
ax.scatter(df['study_hours'], df['marks'], alpha=0.6, color='steelblue', edgecolors='white', s=60)
m_coef = np.polyfit(df['study_hours'], df['marks'], 1)
x_line = np.linspace(df['study_hours'].min(), df['study_hours'].max(), 100)
ax.plot(x_line, np.polyval(m_coef, x_line), color='tomato', linewidth=2, label='Trend')
ax.set_xlabel("Study Hours"); ax.set_ylabel("Marks")
ax.set_title("Study Hours vs Marks"); ax.legend()

# ── Plot 2: Actual vs Predicted ──
ax = axes[0, 1]
ax.scatter(y_test, y_pred, alpha=0.7, color='mediumseagreen', edgecolors='white', s=60)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
ax.plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
ax.set_xlabel("Actual Marks"); ax.set_ylabel("Predicted Marks")
ax.set_title("Actual vs Predicted"); ax.legend()

# ── Plot 3: Residual Plot ──
ax = axes[0, 2]
residuals = y_test - y_pred
ax.scatter(y_pred, residuals, alpha=0.6, color='mediumpurple', edgecolors='white', s=60)
ax.axhline(0, color='red', linestyle='--', linewidth=2)
ax.set_xlabel("Predicted Marks"); ax.set_ylabel("Residuals")
ax.set_title("Residual Plot")

# ── Plot 4: Marks Distribution ──
ax = axes[1, 0]
ax.hist(df['marks'], bins=15, color='cornflowerblue', edgecolor='white', alpha=0.85)
ax.set_xlabel("Marks"); ax.set_ylabel("Frequency")
ax.set_title("Marks Distribution")

# ── Plot 5: Model Comparison (R² Bar Chart) ──
ax = axes[1, 1]
model_names = list(results.keys())
r2_scores   = [results[n]['r2'] for n in model_names]
colors      = ['tomato' if n == best_name else 'steelblue' for n in model_names]
bars = ax.bar(model_names, r2_scores, color=colors, edgecolor='white', alpha=0.9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("R² Score"); ax.set_title("Model Comparison (R²)")
for bar, val in zip(bars, r2_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# ── Plot 6: Correlation Heatmap ──
ax = axes[1, 2]
corr = df[['study_hours', 'attendance', 'previous_marks', 'marks']].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax,
            linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("Dashboard.png", dpi=150, bbox_inches='tight')
plt.show()
print("\n📸 Dashboard saved as 'Dashboard.png'")

# ─────────────────────────────────────────────
# 9. FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*65)
print("📊 FINAL MODEL SUMMARY")
print("="*65)
print(f"  Best Model : {best_name}")
print(f"  R² Score   : {best['r2']:.4f}   ← variance explained")
print(f"  MAE        : {best['mae']:.4f}   ← avg error in marks")
print(f"  RMSE       : {best['rmse']:.4f}   ← penalises big errors")
print(f"  CV R²      : {best['cv']:.4f}   ← generalisation score")
print("="*65)
