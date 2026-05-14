import pandas as pd
from sklearn.cluster import KMeans
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Load data — matches notebook Cell 1
try:
    df1 = pd.read_csv("Mall_Customers.csv")
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit(1)

# 2 features — matches notebook Cell 8
X = df1[["Annual Income (k$)", "Spending Score (1-100)"]]

# Train model — matches notebook Cell 14 (km1, no random_state to match notebook)
km1 = KMeans(n_clusters=5)
km1.fit(X)
df1["label"] = km1.labels_

# Use the same colors as notebook Cell 15
# palette=['green','orange','brown','dodgerblue','red']
COLORS = ['green', 'orange', 'brown', 'dodgerblue', 'red']


def predict_segment(income, spending):
    # Predict cluster for the input point
    input_df = pd.DataFrame(
        [[income, spending]],
        columns=["Annual Income (k$)", "Spending Score (1-100)"]
    )
    cluster = km1.predict(input_df)[0]

    # --- Build the scatter plot exactly like notebook Cell 15 ---
    fig, ax = plt.subplots(figsize=(10, 6))

    for lbl in sorted(df1["label"].unique()):
        subset = df1[df1["label"] == lbl]
        ax.scatter(
            subset["Annual Income (k$)"],
            subset["Spending Score (1-100)"],
            color=COLORS[lbl % len(COLORS)],
            label=f"Cluster {lbl}",
            s=60
        )

    # Plot the user's input point as a large star
    ax.scatter(
        income, spending,
        color=COLORS[cluster % len(COLORS)],
        marker="*",
        s=400,
        edgecolors="black",
        linewidths=1.2,
        zorder=5,
        label=f"Your Input → Cluster {cluster}"
    )

    # Annotate the point
    ax.annotate(
        f"  You are here\n  (Cluster {cluster})",
        xy=(income, spending),
        fontsize=10,
        fontweight="bold",
        color="black",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8)
    )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.set_title("Spending Score (1-100) vs Annual Income (k$)")
    ax.legend(title="label", loc="lower right")
    fig.tight_layout()

    return fig


interface = gr.Interface(
    fn=predict_segment,
    inputs=[
        gr.Number(label="Annual Income (k$)", value=50),
        gr.Number(label="Spending Score (1-100)", value=50),
    ],
    outputs=gr.Plot(label="Customer Position on Cluster Graph"),
    title="Mall Customer Segmentation Predictor",
    description=(
        "Enter Annual Income and Spending Score.\n"
        "Your position will be shown on the cluster scatter plot — same as the notebook graph.\n"
        "The star (*) marks your customer's location."
    )
)

if __name__ == "__main__":
    print("Starting Gradio server...")
    interface.launch(server_name="127.0.0.1")
