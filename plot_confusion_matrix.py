import os
import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from cf_engine import ForwardChainingCF
from train_model import train_and_evaluate


def generate_confusion_matrix_panel(
    test_path="credit_risk_test_20.csv",
    artifacts_path="model_artifacts.joblib",
    output_image="hasil_confusion_matrix.png",
):
    if not os.path.exists(artifacts_path):
        artifacts = train_and_evaluate(output_path=artifacts_path)
    else:
        artifacts = joblib.load(artifacts_path)

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=["loan_status"])
    y_test = test_df["loan_status"]

    xgb_model = artifacts["xgb_model"]
    svm_model = artifacts["svm_model"]

    y_pred_xgb = xgb_model.predict(X_test)
    y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
    y_pred_svm = svm_model.predict(X_test)

    cf_engine = ForwardChainingCF()
    hybrid_preds = []
    for idx, row in X_test.iterrows():
        res = cf_engine.infer(row.to_dict(), ml_prob=float(y_prob_xgb[idx]))
        hybrid_preds.append(1 if res["final_risk_cf"] >= 0.50 else 0)
    y_pred_hybrid = np.array(hybrid_preds)

    cms = [
        ("XGBoost", "Confusion Matrix - XGBoost", confusion_matrix(y_test, y_pred_xgb)),
        ("SVM (RBF)", "Confusion Matrix - SVM (RBF)", confusion_matrix(y_test, y_pred_svm)),
        ("Hybrid (ML + FC-CF)", "Confusion Matrix - Hybrid (ML + FC-CF)", confusion_matrix(y_test, y_pred_hybrid)),
    ]

    fig = plt.figure(figsize=(15, 7.2), dpi=300)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 100)
    ax_bg.set_ylim(0, 100)
    ax_bg.axis("off")

    grad = np.linspace(0, 1, 256).reshape(256, 1)
    navy_cmap = LinearSegmentedColormap.from_list("navy_bg", ["#041933", "#0a3361", "#051d3b"])
    ax_bg.imshow(grad, aspect="auto", cmap=navy_cmap, extent=[0, 100, 0, 100], zorder=0)

    outer_panel = patches.FancyBboxPatch(
        (1.8, 3.0),
        96.4,
        86.0,
        boxstyle="round,pad=0.3,rounding_size=2.5",
        facecolor="#07254a",
        edgecolor="#16467d",
        linewidth=1.5,
        alpha=0.65,
        zorder=1,
    )
    ax_bg.add_patch(outer_panel)

    banner = patches.FancyBboxPatch(
        (21.0, 84.5),
        58.0,
        10.5,
        boxstyle="round,pad=0.2,rounding_size=4.8",
        facecolor="#5e17eb",
        edgecolor="#7c3aed",
        linewidth=1.5,
        zorder=3,
    )
    ax_bg.add_patch(banner)
    ax_bg.text(
        50.0,
        89.75,
        "Hasil Confusion Matrix",
        color="white",
        fontsize=24,
        fontweight="bold",
        ha="center",
        va="center",
        family="DejaVu Sans",
        zorder=4,
    )

    card_xs = [3.6, 35.6, 67.6]
    card_w = 28.8
    card_y = 8.5
    card_h = 65.0

    pill_w = 23.4
    pill_h = 7.4
    pill_y = card_y + card_h - 3.6

    for idx, (pill_title, plot_title, cm) in enumerate(cms):
        cx = card_xs[idx]
        card = patches.FancyBboxPatch(
            (cx, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.2,rounding_size=2.2",
            facecolor="#ffffff",
            edgecolor="#e2e8f0",
            linewidth=1.2,
            zorder=2,
        )
        ax_bg.add_patch(card)

        px = cx + (card_w - pill_w) / 2.0
        pill = patches.FancyBboxPatch(
            (px, pill_y),
            pill_w,
            pill_h,
            boxstyle="round,pad=0.15,rounding_size=2.6",
            facecolor="#c59143",
            edgecolor="#e0b060",
            linewidth=1.2,
            zorder=5,
        )
        ax_bg.add_patch(pill)
        ax_bg.text(
            px + pill_w / 2.0,
            pill_y + pill_h / 2.0,
            pill_title,
            color="white",
            fontsize=13.5,
            fontweight="bold",
            ha="center",
            va="center",
            family="DejaVu Sans",
            zorder=6,
        )

        left = (cx + 6.8) / 100.0
        bottom = (card_y + 7.5) / 100.0
        width = (card_w - 9.2) / 100.0
        height = (card_h - 17.5) / 100.0

        ax_cm = fig.add_axes([left, bottom, width, height], zorder=4)
        ax_cm.imshow(cm, cmap="viridis", aspect="equal")
        ax_cm.set_title(plot_title, fontsize=9.8, fontweight="bold", color="#1e293b", pad=8)
        ax_cm.set_xlabel("Predicted", fontsize=9.0, fontweight="bold", color="#1e293b", labelpad=5)
        ax_cm.set_ylabel("Actual", fontsize=9.0, fontweight="bold", color="#1e293b", labelpad=4)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["0 (Lancar)", "1 (Gagal)"], fontsize=8.0, color="#1e293b")
        ax_cm.set_yticklabels(["0 (Lancar)", "1 (Gagal)"], fontsize=8.0, color="#1e293b")

        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                txt_color = "#0f172a" if val > thresh else "#ffffff"
                ax_cm.text(
                    c,
                    r,
                    f"{val:,}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=11.5,
                    fontweight="bold",
                )

        for spine in ax_cm.spines.values():
            spine.set_edgecolor("#475569")
            spine.set_linewidth(0.8)

    plt.savefig(output_image, dpi=300)
    plt.close(fig)
    print(f"Panel visual berhasil disimpan ke: {output_image}")
    for pill_title, _, cm in cms:
        print(f"- {pill_title}: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")


if __name__ == "__main__":
    generate_confusion_matrix_panel()
