import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

#paths
MAIN_CSV = "results/personalization_main.csv"
FL_TESTONLY = "results/predicted_sales_FL_testonly_combined.csv"
PERS_TESTONLY = "results/predicted_sales_personalized_testonly_combined.csv"

OUT_DIR = "results/figures_personalized"
os.makedirs(OUT_DIR, exist_ok=True)

#bar chart: Global vs Personalized MAE per SME (best fine-tune row)
df= pd.read_csv(MAIN_CSV)
#pick best personalized row per SME (lowest personal_mae)
best= df.loc[df.groupby("sme")["personal_mae"].idxmin()].sort_values("sme")

smes= best["sme"].astype(int).tolist()
global_mae= best["global_mae"].to_numpy()
personal_mae= best["personal_mae"].to_numpy()

plt.figure(figsize=(8,4))
x= np.arange(len(smes))
w= 0.35
plt.bar(x - w/2, global_mae, width=w, label="Global (FedAvg)")
plt.bar(x + w/2, personal_mae, width=w, label="Personalized (Fine-tune best)")

plt.xticks(x, [f"SME{s}" for s in smes])
plt.ylabel("MAE")
plt.title("Global vs Personalized MAE (best epoch per SME)")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
out_path= os.path.join(OUT_DIR, "bar_global_vs_personalized_mae.png")
plt.savefig(out_path, dpi=200)
plt.close()
print("Saved:", out_path)

#line chart: Fine-tune epochs vs MAE (per SME)
plt.figure(figsize=(8,4))
for sme_id, g in df.groupby("sme"):
    g= g.sort_values("ft_epochs")
    plt.plot(g["ft_epochs"], g["personal_mae"], marker="o", label=f"SME{sme_id}")

plt.xlabel("Fine-tune epochs")
plt.ylabel("Personalized MAE")
plt.title("Personalized MAE vs Fine-tuning epochs")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
out_path= os.path.join(OUT_DIR, "line_mae_vs_finetune_epochs.png")
plt.savefig(out_path, dpi=200)
plt.close()
print("Saved:", out_path)

#load prediction files for SME2 plots
fl= pd.read_csv(FL_TESTONLY, parse_dates=["Date"])
pers= pd.read_csv(PERS_TESTONLY, parse_dates=["Date"])

#filter SME2
fl2= fl[fl["SME"] == 2].copy()
p2= pers[pers["SME"] == 2].copy()

#merge to align rows (Date+Store+ActualSales safest)
keys= ["Date", "Store", "ActualSales"]
m= fl2.merge(p2[keys + ["PredictedSales_Personalized"]], on=keys, how="inner")

if m.empty:
    raise ValueError("Merge between FL and Personalized SME2 predictions is empty. Check key columns.")

y= m["ActualSales"].to_numpy()
y_fl= m["PredictedSales_FL"].to_numpy()
y_p= m["PredictedSales_Personalized"].to_numpy()

#scatter: SME2 Actual vs Predicted (Global vs Personalized)
#subsample if huge (scatter can be heavy)
max_points= 6000
if len(m) > max_points:
    m_sample= m.sample(max_points, random_state=0)
    y_s= m_sample["ActualSales"].to_numpy()
    y_fl_s= m_sample["PredictedSales_FL"].to_numpy()
    y_p_s= m_sample["PredictedSales_Personalized"].to_numpy()
else:
    y_s, y_fl_s, y_p_s = y, y_fl, y_p

lo= float(np.min([y_s.min(), y_fl_s.min(), y_p_s.min()]))
hi= float(np.max([y_s.max(), y_fl_s.max(), y_p_s.max()]))

plt.figure(figsize=(6,6))
plt.scatter(y_s, y_fl_s, s=8, alpha=0.25, label="Global (FedAvg)")
plt.scatter(y_s, y_p_s,  s=8, alpha=0.25, label="Personalized")
plt.plot([lo, hi], [lo, hi], linestyle="--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("SME2: Actual vs Predicted (Test-only)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
out_path = os.path.join(OUT_DIR, "scatter_sme2_global_vs_personalized.png")
plt.savefig(out_path, dpi=200)
plt.close()
print("Saved:", out_path)

#error distribution: SME2 |error| (Global vs Personalized)
abs_err_fl= np.abs(y - y_fl)
abs_err_p= np.abs(y - y_p)

#clip to 98th percentile for nicer view (avoid huge tail dominating)
clip= np.quantile(np.concatenate([abs_err_fl, abs_err_p]), 0.98)
abs_err_fl_c= abs_err_fl[abs_err_fl <= clip]
abs_err_p_c= abs_err_p[abs_err_p <= clip]

plt.figure(figsize=(8,4))
plt.hist(abs_err_fl_c, bins=50, alpha=0.6, label="Global (FedAvg)")
plt.hist(abs_err_p_c,  bins=50, alpha=0.6, label="Personalized")
plt.xlabel("|Error|")
plt.ylabel("Count")
plt.title("SME2: Absolute error distribution (clipped at 98th percentile)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
out_path= os.path.join(OUT_DIR, "hist_sme2_abs_error.png")
plt.savefig(out_path, dpi=200)
plt.close()
print("Saved:", out_path)

print("\nAll personalization figures saved to:", OUT_DIR)