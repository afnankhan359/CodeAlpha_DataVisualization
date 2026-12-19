import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Professional visual theme
sns.set_theme(style="whitegrid", palette="Set2")

# Dataset load karein (Seaborn built-in Titanic dataset)
df = sns.load_dataset("titanic")
df.to_csv("titanic_dataset.csv", index=False)

# ==========================================================
# 1. COMBINED EXECUTIVE DASHBOARD (2x2 Grid)
# ==========================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Titanic Survival Insights — Data Visualization Dashboard", fontsize=16, fontweight="bold")

# Panel 1: Survival Rate by Gender
sns.barplot(x="sex", y="survived", data=df, ax=axes[0, 0], palette="coolwarm", errorbar=None)
axes[0, 0].set_title("1. Survival Rate by Gender")
axes[0, 0].set_xlabel("Gender")
axes[0, 0].set_ylabel("Survival Rate")
axes[0, 0].set_ylim(0, 1)

# Panel 2: Survival Rate by Passenger Class & Gender
sns.barplot(x="pclass", y="survived", hue="sex", data=df, ax=axes[0, 1], errorbar=None)
axes[0, 1].set_title("2. Survival Rate by Class & Gender")
axes[0, 1].set_xlabel("Passenger Class (1st, 2nd, 3rd)")
axes[0, 1].set_ylabel("Survival Rate")
axes[0, 1].set_ylim(0, 1)

# Panel 3: Age Distribution by Survival Status
sns.kdeplot(data=df, x="age", hue="survived", fill=True, common_norm=False, ax=axes[1, 0], palette=["#e74c3c", "#2ecc71"])
axes[1, 0].set_title("3. Age Distribution: Survived vs Not Survived")
axes[1, 0].set_xlabel("Age")
axes[1, 0].set_ylabel("Density")

# Panel 4: Survival Rate by Embarkation Port
sns.barplot(x="embark_town", y="survived", data=df, ax=axes[1, 1], palette="viridis", errorbar=None)
axes[1, 1].set_title("4. Survival Rate by Embarkation Town")
axes[1, 1].set_xlabel("Embarkation Town")
axes[1, 1].set_ylabel("Survival Rate")
axes[1, 1].set_ylim(0, 1)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("1_executive_dashboard.png", dpi=300)
plt.show()

# ==========================================================
# 2. CORRELATION HEATMAP
# ==========================================================
plt.figure(figsize=(8, 6))
numeric_cols = df.select_dtypes(include=["number"])
corr_matrix = numeric_cols.corr()

sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap of Titanic Numerical Features", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("2_correlation_heatmap.png", dpi=300)
plt.show()

# ==========================================================
# 3. PASSENGER FARE vs AGE SCATTER PLOT (Storytelling)
# ==========================================================
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="age",
    y="fare",
    hue="survived",
    style="pclass",
    alpha=0.8,
    palette={0: "#e74c3c", 1: "#2ecc71"}
)
plt.title("Fare vs Age by Survival Status & Passenger Class", fontsize=13, fontweight="bold")
plt.xlabel("Age")
plt.ylabel("Ticket Fare")
plt.legend(title="Legend")
plt.tight_layout()
plt.savefig("3_fare_vs_age_scatter.png", dpi=300)
plt.show()

print("Data Visualization Completed Successfully!")
print("Saved files: 1_executive_dashboard.png, 2_correlation_heatmap.png, 3_fare_vs_age_scatter.png")