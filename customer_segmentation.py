"""
Customer Segmentation Analysis
Navyan Data Analytics Internship - Project 2
Author : Kashish Tomar
Email  : kashishtomar36@gmail.com
GitHub : https://github.com/kashish0101
Dataset: Mall Customer Segmentation | 200 customers | 5 features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import json
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH   = "customers.csv"
OUTPUT_JSON = "segmentation_data.json"
N_CLUSTERS  = 5
RANDOM_SEED = 42

# ─────────────────────────────────────────────
# STEP 1: GENERATE / LOAD DATA
# ─────────────────────────────────────────────
def generate_data() -> pd.DataFrame:
    """Generate realistic mall customer dataset."""
    print("[1/6] Generating customer dataset ...")
    np.random.seed(RANDOM_SEED)
    n = 200

    customer_ids = [f"C{str(i).zfill(4)}" for i in range(1, n+1)]
    ages = np.concatenate([
        np.random.randint(18, 35, 80),
        np.random.randint(35, 55, 80),
        np.random.randint(55, 70, 40)
    ])
    np.random.shuffle(ages)
    genders = np.random.choice(["Male", "Female"], n, p=[0.44, 0.56])

    # Create realistic income-spending clusters
    incomes, scores = [], []
    patterns = [
        (25, 80, 15, 15, 40),   # low income, high spending
        (55, 55, 20, 20, 40),   # medium income, medium spending
        (85, 15, 15, 15, 40),   # high income, low spending
        (85, 80, 15, 15, 40),   # high income, high spending
        (25, 20, 15, 15, 40),   # low income, low spending
    ]
    for mean_i, mean_s, std_i, std_s, count in patterns:
        incomes.extend(np.clip(np.random.normal(mean_i, std_i, count), 15, 120).tolist())
        scores.extend(np.clip(np.random.normal(mean_s, std_s, count), 1, 100).tolist())

    idx = list(range(200))
    np.random.shuffle(idx)
    incomes = [incomes[i] for i in idx]
    scores  = [scores[i]  for i in idx]

    df = pd.DataFrame({
        "CustomerID"   : customer_ids,
        "Gender"       : genders,
        "Age"          : ages,
        "Annual Income": np.round(incomes, 1),
        "Spending Score": np.round(scores, 1)
    })
    df.to_csv(DATA_PATH, index=False)
    print(f"    → {len(df)} customers generated and saved to {DATA_PATH}")
    return df


def load_data(path: str) -> pd.DataFrame:
    print(f"[1/6] Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"    → {len(df):,} rows × {len(df.columns)} columns loaded")
    return df


# ─────────────────────────────────────────────
# STEP 2: CLEAN & PREPROCESS
# ─────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Cleaning and preprocessing data ...")
    original = len(df)

    df = df.drop_duplicates()
    df = df.dropna(subset=["Annual Income", "Spending Score", "Age"])
    df = df[df["Annual Income"] > 0]
    df = df[df["Spending Score"].between(1, 100)]
    df = df[df["Age"].between(18, 100)]

    # Standardize Gender values
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].str.strip().str.capitalize()

    removed = original - len(df)
    print(f"    → {removed} invalid rows removed. {len(df):,} clean rows remain.")
    return df


# ─────────────────────────────────────────────
# STEP 3: EXPLORE DATA
# ─────────────────────────────────────────────
def explore(df: pd.DataFrame) -> dict:
    print("[3/6] Exploring data distributions ...")
    stats = {
        "total_customers" : len(df),
        "avg_age"         : round(df["Age"].mean(), 1),
        "avg_income"      : round(df["Annual Income"].mean(), 1),
        "avg_spending"    : round(df["Spending Score"].mean(), 1),
        "gender_split"    : df["Gender"].value_counts().to_dict(),
        "age_groups"      : {
            "18-30": int((df["Age"] < 30).sum()),
            "30-45": int(((df["Age"] >= 30) & (df["Age"] < 45)).sum()),
            "45-60": int(((df["Age"] >= 45) & (df["Age"] < 60)).sum()),
            "60+"  : int((df["Age"] >= 60).sum()),
        }
    }
    print(f"    → {stats['total_customers']} customers | "
          f"Avg Age: {stats['avg_age']} | "
          f"Avg Income: ${stats['avg_income']}K | "
          f"Avg Score: {stats['avg_spending']}")
    return stats


# ─────────────────────────────────────────────
# STEP 4: K-MEANS CLUSTERING
# ─────────────────────────────────────────────
CLUSTER_LABELS = {
    0: "Impulsive Spenders",
    1: "Standard Customers",
    2: "Careful Spenders",
    3: "Target Customers",
    4: "Sensible Customers",
}
CLUSTER_COLORS = ["#E74C3C", "#3498DB", "#2ECC71", "#9B59B6", "#F39C12"]

def cluster(df: pd.DataFrame):
    print("[4/6] Applying K-Means clustering ...")

    features = df[["Annual Income", "Spending Score"]].copy()
    scaler   = StandardScaler()
    scaled   = scaler.fit_transform(features)

    # Find optimal k using elbow method
    inertias = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        km.fit(scaled)
        inertias.append(km.inertia_)

    # Fit final model
    km_final = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_SEED, n_init=10)
    df["Cluster"] = km_final.fit_predict(scaled)

    # Assign cluster labels based on income/spending means
    cluster_means = df.groupby("Cluster")[["Annual Income","Spending Score"]].mean()
    order = cluster_means.sort_values(["Spending Score","Annual Income"]).index.tolist()
    label_map = {old: new for new, old in enumerate(order)}
    df["Cluster"] = df["Cluster"].map(label_map)
    df["Segment"] = df["Cluster"].map(CLUSTER_LABELS)

    print(f"    → {N_CLUSTERS} clusters identified:")
    for c in sorted(df["Cluster"].unique()):
        count = (df["Cluster"] == c).sum()
        avg_i = df[df["Cluster"]==c]["Annual Income"].mean()
        avg_s = df[df["Cluster"]==c]["Spending Score"].mean()
        print(f"       Cluster {c} — {CLUSTER_LABELS[c]}: "
              f"{count} customers | Income: ${avg_i:.1f}K | Score: {avg_s:.1f}")

    return df, inertias


# ─────────────────────────────────────────────
# STEP 5: VISUALISE
# ─────────────────────────────────────────────
BG_COLOR = "#F8F9FA"

def visualise(df: pd.DataFrame, stats: dict, inertias: list):
    print("[5/6] Generating visualisations ...")
    sns.set_theme(style="whitegrid", font_scale=1.0)

    fig = plt.figure(figsize=(22, 18), facecolor=BG_COLOR)
    fig.suptitle(
        "Customer Segmentation Analysis  —  Kashish Tomar\n"
        "Navyan Data Analytics Internship  |  Mall Customer Dataset  |  K-Means Clustering",
        fontsize=18, fontweight="bold", color="#1B2631", y=0.98
    )
    gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.38)

    # ── 1. Main Scatter: Income vs Spending (full width top) ──
    ax1 = fig.add_subplot(gs[0, :])
    for c in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == c]
        ax1.scatter(
            subset["Annual Income"], subset["Spending Score"],
            c=CLUSTER_COLORS[c], label=CLUSTER_LABELS[c],
            s=80, alpha=0.85, edgecolors="white", linewidths=0.5
        )
    # Plot cluster centroids
    for c in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == c]
        cx, cy = subset["Annual Income"].mean(), subset["Spending Score"].mean()
        ax1.scatter(cx, cy, c=CLUSTER_COLORS[c], s=250,
                    marker="*", edgecolors="black", linewidths=1, zorder=5)
        ax1.annotate(CLUSTER_LABELS[c], (cx, cy),
                     textcoords="offset points", xytext=(8, 6),
                     fontsize=8, fontweight="bold", color=CLUSTER_COLORS[c])
    ax1.set_xlabel("Annual Income ($K)", fontsize=11)
    ax1.set_ylabel("Spending Score (1–100)", fontsize=11)
    ax1.set_title("Customer Segments: Annual Income vs Spending Score", fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax1.set_facecolor(BG_COLOR)

    # ── 2. Elbow Curve ────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(range(2, 11), inertias, "o-", color="#2D6A4F", linewidth=2, markersize=6)
    ax2.axvline(x=N_CLUSTERS, color="#E74C3C", linestyle="--",
                linewidth=1.5, label=f"Optimal k={N_CLUSTERS}")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Inertia")
    ax2.set_title("Elbow Method — Optimal k", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.set_facecolor(BG_COLOR)

    # ── 3. Cluster Size Bar Chart ─────────────
    ax3 = fig.add_subplot(gs[1, 1])
    cluster_counts = df["Cluster"].value_counts().sort_index()
    bars = ax3.bar(
        [CLUSTER_LABELS[c] for c in cluster_counts.index],
        cluster_counts.values,
        color=[CLUSTER_COLORS[c] for c in cluster_counts.index],
        width=0.55
    )
    ax3.set_title("Customers per Segment", fontweight="bold")
    ax3.set_ylabel("Count")
    ax3.set_facecolor(BG_COLOR)
    plt.setp(ax3.get_xticklabels(), rotation=25, ha="right", fontsize=8)
    for bar, val in zip(bars, cluster_counts.values):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5, str(val),
                 ha="center", fontsize=9, fontweight="bold")

    # ── 4. Gender Distribution (donut) ────────
    ax4 = fig.add_subplot(gs[1, 2])
    gender = stats["gender_split"]
    ax4.pie(
        list(gender.values()), labels=list(gender.keys()),
        colors=["#3498DB", "#E91E8C"],
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"width": 0.55},
        textprops={"fontsize": 10}
    )
    ax4.set_title("Gender Distribution", fontweight="bold")

    # ── 5. Income Distribution by Cluster ─────
    ax5 = fig.add_subplot(gs[2, 0])
    for c in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == c]["Annual Income"]
        ax5.hist(subset, bins=12, alpha=0.65,
                 color=CLUSTER_COLORS[c], label=CLUSTER_LABELS[c])
    ax5.set_xlabel("Annual Income ($K)")
    ax5.set_ylabel("Count")
    ax5.set_title("Income Distribution by Segment", fontweight="bold")
    ax5.legend(fontsize=7)
    ax5.set_facecolor(BG_COLOR)

    # ── 6. Age vs Spending Score scatter ──────
    ax6 = fig.add_subplot(gs[2, 1])
    for c in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == c]
        ax6.scatter(subset["Age"], subset["Spending Score"],
                    c=CLUSTER_COLORS[c], s=50, alpha=0.75,
                    edgecolors="white", linewidths=0.3)
    patches = [mpatches.Patch(color=CLUSTER_COLORS[c],
               label=CLUSTER_LABELS[c]) for c in range(N_CLUSTERS)]
    ax6.legend(handles=patches, fontsize=7, loc="upper right")
    ax6.set_xlabel("Age")
    ax6.set_ylabel("Spending Score")
    ax6.set_title("Age vs Spending Score by Segment", fontweight="bold")
    ax6.set_facecolor(BG_COLOR)

    # ── 7. Cluster Summary Heatmap ────────────
    ax7 = fig.add_subplot(gs[2, 2])
    heatmap_data = df.groupby("Cluster")[["Age","Annual Income","Spending Score"]].mean()
    heatmap_data.index = [CLUSTER_LABELS[c] for c in heatmap_data.index]
    sns.heatmap(
        heatmap_data.T, annot=True, fmt=".1f", cmap="YlGn",
        ax=ax7, linewidths=0.5, cbar_kws={"shrink": 0.8}
    )
    ax7.set_title("Segment Avg Profile", fontweight="bold")
    ax7.tick_params(axis="x", labelsize=7, rotation=25)

    plt.savefig("segmentation_dashboard.png", dpi=150,
                bbox_inches="tight", facecolor=BG_COLOR)
    plt.show()
    print("    → Chart saved as: segmentation_dashboard.png")


# ─────────────────────────────────────────────
# STEP 6: EXPORT JSON
# ─────────────────────────────────────────────
def export_json(df: pd.DataFrame, stats: dict):
    print(f"[6/6] Exporting data → {OUTPUT_JSON}")
    cluster_summary = []
    for c in sorted(df["Cluster"].unique()):
        subset = df[df["Cluster"] == c]
        cluster_summary.append({
            "cluster"   : int(c),
            "label"     : CLUSTER_LABELS[c],
            "color"     : CLUSTER_COLORS[c],
            "count"     : int(len(subset)),
            "avg_age"   : round(float(subset["Age"].mean()), 1),
            "avg_income": round(float(subset["Annual Income"].mean()), 1),
            "avg_score" : round(float(subset["Spending Score"].mean()), 1),
        })
    output = {
        "stats"           : stats,
        "cluster_summary" : cluster_summary,
        "customers"       : df[["CustomerID","Gender","Age",
                                 "Annual Income","Spending Score",
                                 "Cluster","Segment"]].to_dict(orient="records")
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print("    → Export complete.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    # Generate or load data
    import os
    if not os.path.exists(DATA_PATH):
        df = generate_data()
    else:
        df = load_data(DATA_PATH)

    df    = clean_data(df)
    stats = explore(df)
    df, inertias = cluster(df)

    print("\n" + "═" * 50)
    print("   CUSTOMER SEGMENTATION SUMMARY")
    print("═" * 50)
    print(f"   Total Customers  : {stats['total_customers']:>10,}")
    print(f"   Average Age      : {stats['avg_age']:>10.1f} years")
    print(f"   Average Income   : ${stats['avg_income']:>9.1f}K")
    print(f"   Average Score    : {stats['avg_spending']:>10.1f} / 100")
    print(f"   Clusters Found   : {N_CLUSTERS:>10}")
    print("═" * 50 + "\n")

    visualise(df, stats, inertias)
    export_json(df, stats)
    print("\n✅ All done! Open customer_dashboard.html in your browser.")

if __name__ == "__main__":
    main()
