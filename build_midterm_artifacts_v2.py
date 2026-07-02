"""
Script chạy toàn bộ thực nghiệm phân loại văn bản Thể thao / Công nghệ.
Đọc dữ liệu từ CSV, chạy pipeline đúng chuẩn, xuất kết quả và biểu đồ.

Cách chạy:
    cd output_hoan_thien
    python build_midterm_artifacts_v2.py
"""

import json
import os
import re
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

# ============================================================
# CẤU HÌNH
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
LABELS = ["cong_nghe", "the_thao"]
LABEL_NAMES = {"cong_nghe": "Công nghệ", "the_thao": "Thể thao"}

ROOT = Path(".")
DATA_FILE = ROOT / "du_lieu_phan_loai_v2.csv"

IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(exist_ok=True)

# Font tiếng Việt cho matplotlib
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["font.size"] = 12

np.random.seed(RANDOM_STATE)


# ============================================================
# HÀM TIỀN XỬ LÝ
# ============================================================
def tien_xu_ly(text: str) -> str:
    """Tiền xử lý văn bản tiếng Việt cơ bản.
    - Chuyển chữ thường
    - Chuẩn hóa khoảng trắng
    - Loại bỏ ký tự đặc biệt (giữ lại chữ cái tiếng Việt và số)
    """
    text = str(text).lower()
    text = re.sub(r"[^a-zA-ZÀ-ỹ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ============================================================
# TẠO MÔ HÌNH (Pipeline: TF-IDF + Classifier)
# ============================================================
def tao_pipelines():
    """Tạo dictionary các pipeline model."""
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=2)),
            ("clf", MultinomialNB(alpha=1.0)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, C=1.0)),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=2)),
            ("clf", LinearSVC(max_iter=10000, random_state=RANDOM_STATE, C=1.0)),
        ]),
    }


def tao_baselines():
    """Tạo baseline models."""
    return {
        "Dummy most_frequent": Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "Dummy stratified": Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        ]),
    }


# ============================================================
# HÀM TÍNH METRICS
# ============================================================
def tinh_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


# ============================================================
# VẼ BIỂU ĐỒ
# ============================================================
def ve_phan_bo_du_lieu(df, save_path):
    counts = df["label"].value_counts()
    display_labels = [LABEL_NAMES.get(l, l) for l in counts.index]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#2F80ED", "#F2994A"]
    bars = ax[0].bar(display_labels, counts.values, color=colors, edgecolor="black", linewidth=0.8)
    ax[0].set_title("Phân bố số lượng mẫu theo nhãn", fontweight="bold", fontsize=13)
    ax[0].set_ylabel("Số mẫu")
    for i, v in enumerate(counts.values):
        ax[0].text(i, v + 1, str(v), ha="center", fontweight="bold", fontsize=11)
    ax[1].pie(counts.values, labels=display_labels, autopct="%1.1f%%", colors=colors,
              startangle=90, wedgeprops={"edgecolor": "black", "linewidth": 0.8})
    ax[1].set_title("Tỷ lệ phân bố dữ liệu", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def ve_phan_bo_do_dai(df, save_path):
    df_plot = df.copy()
    df_plot["do_dai"] = df_plot["text_clean"].str.split().apply(len)
    df_plot["label_vn"] = df_plot["label"].map(LABEL_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"Công nghệ": "#2F80ED", "Thể thao": "#F2994A"}
    for label, color in colors.items():
        subset = df_plot[df_plot["label_vn"] == label]["do_dai"]
        axes[0].hist(subset, bins=15, alpha=0.6, label=label, color=color, edgecolor="black")
    axes[0].set_title("Phân bố độ dài văn bản theo nhãn", fontweight="bold", fontsize=13)
    axes[0].set_xlabel("Số từ")
    axes[0].set_ylabel("Số câu")
    axes[0].legend()
    sns.boxplot(data=df_plot, x="label_vn", y="do_dai", palette=colors, ax=axes[1])
    axes[1].set_title("Boxplot độ dài văn bản", fontweight="bold", fontsize=13)
    axes[1].set_xlabel("Nhãn")
    axes[1].set_ylabel("Số từ")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def ve_top_tu(X_clean, y, label, top_n, save_path):
    mask = y == label
    vec = CountVectorizer(ngram_range=(1, 2), min_df=2)
    mat = vec.fit_transform(X_clean[mask])
    freqs = np.asarray(mat.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    top_idx = freqs.argsort()[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_n), freqs[top_idx][::-1], color="#2F80ED" if label == "cong_nghe" else "#F2994A",
            edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(terms[top_idx][::-1])
    ax.set_xlabel("Tần suất")
    ax.set_title(f"Top {top_n} từ/cụm từ phổ biến - {LABEL_NAMES[label]}",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def ve_so_sanh_cv(cv_results, save_path):
    names = list(cv_results.keys())
    acc_means = [cv_results[n]["accuracy_mean"] * 100 for n in names]
    acc_stds = [cv_results[n]["accuracy_std"] * 100 for n in names]
    f1_means = [cv_results[n]["macro_f1_mean"] * 100 for n in names]
    f1_stds = [cv_results[n]["macro_f1_std"] * 100 for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - 0.2, acc_means, 0.35, yerr=acc_stds, label="Accuracy", color="#2F80ED",
           capsize=5, edgecolor="black", linewidth=0.5)
    ax.bar(x + 0.2, f1_means, 0.35, yerr=f1_stds, label="Macro F1", color="#27AE60",
           capsize=5, edgecolor="black", linewidth=0.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Điểm (%)")
    ax.set_title("So sánh Cross-Validation (5-fold) trên tập train", fontweight="bold", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names])
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for i in range(len(names)):
        ax.text(i - 0.2, acc_means[i] + acc_stds[i] + 1.5, f"{acc_means[i]:.1f}%",
                ha="center", fontsize=9)
        ax.text(i + 0.2, f1_means[i] + f1_stds[i] + 1.5, f"{f1_means[i]:.1f}%",
                ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def ve_so_sanh_test(test_results, save_path):
    model_names = ["Naive Bayes", "Logistic Regression", "Linear SVM"]
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    colors = ["#2F80ED", "#27AE60", "#F2994A", "#EB5757"]

    x = np.arange(len(model_names))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (m, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [test_results[n][m] * 100 for n in model_names]
        bars = ax.bar(x + i * width - 1.5 * width, vals, width, label=label,
                      color=color, edgecolor="black", linewidth=0.5)
        for j, v in enumerate(vals):
            ax.text(x[j] + i * width - 1.5 * width, v + 0.5, f"{v:.1f}",
                    ha="center", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Điểm (%)")
    ax.set_title("So sánh các chỉ số trên tập test", fontweight="bold", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in model_names])
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def ve_confusion_matrix(test_results, save_path):
    model_names = ["Naive Bayes", "Logistic Regression", "Linear SVM"]
    display_labels = [LABEL_NAMES.get(l, l) for l in LABELS]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, name in zip(axes, model_names):
        cm = np.array(test_results[name]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=display_labels, yticklabels=display_labels,
                    cbar=False, linewidths=1, linecolor="black",
                    annot_kws={"size": 14})
        ax.set_title(name, fontweight="bold", fontsize=12)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thực tế")
    fig.suptitle("Ma trận nhầm lẫn trên tập test", fontweight="bold", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ============================================================
# CHẠY CHÍNH
# ============================================================
def main():
    print("=" * 60)
    print("PHÂN LOẠI VĂN BẢN TIẾNG VIỆT: THỂ THAO vs CÔNG NGHỆ")
    print("=" * 60)

    # --- Đọc dữ liệu ---
    print("\n[1] Đọc dữ liệu...")
    if not DATA_FILE.exists():
        print(f"  LỖI: Không tìm thấy {DATA_FILE}")
        sys.exit(1)
    df = pd.read_csv(DATA_FILE, encoding="utf-8")
    print(f"  Tổng mẫu: {len(df)}")
    print(f"  Phân bố nhãn:\n{df['label'].value_counts().to_string()}")

    # --- Kiểm tra dữ liệu ---
    print("\n[2] Kiểm tra dữ liệu...")
    n_missing_text = int(df["text"].isna().sum() + (df["text"].str.strip() == "").sum())
    n_missing_label = int(df["label"].isna().sum())
    n_dup_raw = int(df.duplicated(subset=["text"]).sum())
    print(f"  Văn bản rỗng/thiếu: {n_missing_text}")
    print(f"  Nhãn thiếu: {n_missing_label}")
    print(f"  Duplicate text: {n_dup_raw}")

    # --- Tiền xử lý ---
    print("\n[3] Tiền xử lý...")
    df["text_clean"] = df["text"].apply(tien_xu_ly)
    n_dup_clean = int(df.duplicated(subset=["text_clean"]).sum())
    print(f"  Duplicate sau chuẩn hóa: {n_dup_clean}")

    # Loại bỏ duplicate nếu có
    if n_dup_clean > 0:
        df = df.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)
        print(f"  Sau loại duplicate: {len(df)} mẫu")

    X = df["text_clean"].values
    y = df["label"].values

    # --- Thống kê ---
    token_lengths = df["text_clean"].str.split().apply(len)
    vocab = set(" ".join(df["text_clean"]).split())

    audit_data = {
        "dataset": {
            "total_samples": len(df),
            "class_counts": df["label"].value_counts().to_dict(),
            "avg_tokens": round(float(token_lengths.mean()), 2),
            "min_tokens": int(token_lengths.min()),
            "max_tokens": int(token_lengths.max()),
            "median_tokens": float(token_lengths.median()),
            "vocabulary_size": len(vocab),
            "missing_text": n_missing_text,
            "missing_label": n_missing_label,
            "duplicate_raw": n_dup_raw,
            "duplicate_normalized": n_dup_clean,
        }
    }

    # Thống kê theo lớp
    for label in LABELS:
        mask = y == label
        lengths = token_lengths[df["label"] == label]
        audit_data["dataset"][f"avg_tokens_{label}"] = round(float(lengths.mean()), 2)
        audit_data["dataset"][f"std_tokens_{label}"] = round(float(lengths.std()), 2)

    # --- Vẽ biểu đồ phân bố ---
    print("\n[4] Vẽ biểu đồ...")
    ve_phan_bo_du_lieu(df, IMAGES_DIR / "phan_bo_du_lieu_v2.png")
    ve_phan_bo_do_dai(df, IMAGES_DIR / "phan_bo_do_dai_van_ban.png")
    ve_top_tu(X, y, "the_thao", 20, IMAGES_DIR / "top_tu_the_thao.png")
    ve_top_tu(X, y, "cong_nghe", 20, IMAGES_DIR / "top_tu_cong_nghe.png")

    # --- Top terms ---
    top_terms = {}
    for label in LABELS:
        vec = CountVectorizer(ngram_range=(1, 2), min_df=2)
        mat = vec.fit_transform(X[y == label])
        freqs = np.asarray(mat.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = freqs.argsort()[::-1][:15]
        top_terms[label] = terms[top_idx].tolist()
    audit_data["dataset"]["top_terms"] = top_terms

    # --- Chia train/test ---
    print("\n[5] Chia train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"  Train phân bố: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"  Test phân bố: {pd.Series(y_test).value_counts().to_dict()}")

    audit_data["split"] = {
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratify": True,
        "train_count": len(X_train),
        "test_count": len(X_test),
        "train_class_counts": pd.Series(y_train).value_counts().to_dict(),
        "test_class_counts": pd.Series(y_test).value_counts().to_dict(),
    }

    # --- Cross-validation trên tập train ---
    print("\n[6] Cross-validation (5-fold) trên tập train...")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}

    for name, pipeline in tao_pipelines().items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
            return_train_score=False
        )
        cv_results[name] = {
            "accuracy_mean": float(np.mean(scores["test_accuracy"])),
            "accuracy_std": float(np.std(scores["test_accuracy"])),
            "macro_precision_mean": float(np.mean(scores["test_precision_macro"])),
            "macro_precision_std": float(np.std(scores["test_precision_macro"])),
            "macro_recall_mean": float(np.mean(scores["test_recall_macro"])),
            "macro_recall_std": float(np.std(scores["test_recall_macro"])),
            "macro_f1_mean": float(np.mean(scores["test_f1_macro"])),
            "macro_f1_std": float(np.std(scores["test_f1_macro"])),
            "fold_accuracies": scores["test_accuracy"].tolist(),
        }
        print(f"  {name}: Accuracy={cv_results[name]['accuracy_mean']*100:.2f}% "
              f"± {cv_results[name]['accuracy_std']*100:.2f}%  |  "
              f"Macro F1={cv_results[name]['macro_f1_mean']*100:.2f}% "
              f"± {cv_results[name]['macro_f1_std']*100:.2f}%")

    audit_data["cv_results"] = cv_results
    ve_so_sanh_cv(cv_results, IMAGES_DIR / "so_sanh_cross_validation.png")

    # --- Chọn mô hình tốt nhất dựa trên CV ---
    best_model_name = max(cv_results, key=lambda n: cv_results[n]["macro_f1_mean"])
    print(f"\n  Mô hình tốt nhất (theo Macro F1 CV): {best_model_name}")
    audit_data["best_model_cv"] = best_model_name

    # --- Huấn luyện và đánh giá trên test ---
    print("\n[7] Đánh giá trên tập test (chỉ 1 lần)...")
    test_results = {}
    predictions = {}
    reports = {}

    # Baseline
    for name, pipeline in tao_baselines().items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        test_results[name] = tinh_metrics(y_test, pred)
        predictions[name] = pred.tolist()

    # Models chính
    for name, pipeline in tao_pipelines().items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        test_results[name] = tinh_metrics(y_test, pred)
        predictions[name] = pred.tolist()
        reports[name] = classification_report(y_test, pred, labels=LABELS,
                                              target_names=[LABEL_NAMES[l] for l in LABELS],
                                              zero_division=0)
        print(f"\n  === {name} ===")
        print(reports[name])

    audit_data["test_results"] = test_results
    audit_data["classification_reports"] = reports

    ve_so_sanh_test(test_results, IMAGES_DIR / "so_sanh_metrics_test.png")
    ve_confusion_matrix(test_results, IMAGES_DIR / "confusion_matrix_v2.png")

    # --- Phân tích lỗi ---
    print("\n[8] Phân tích lỗi...")
    errors = []
    for name in ["Naive Bayes", "Logistic Regression", "Linear SVM"]:
        pred = np.array(predictions[name])
        wrong_idx = np.where(pred != y_test)[0]
        for idx in wrong_idx:
            errors.append({
                "mo_hinh": name,
                "van_ban": X_test[idx],
                "nhan_that": LABEL_NAMES.get(y_test[idx], y_test[idx]),
                "nhan_du_doan": LABEL_NAMES.get(pred[idx], pred[idx]),
            })

    if errors:
        df_errors = pd.DataFrame(errors)
        df_errors.to_csv(ROOT / "du_doan_sai.csv", index=False, encoding="utf-8-sig")
        print(f"  Tổng dự đoán sai: {len(errors)}")
        print(f"  Saved: du_doan_sai.csv")
    else:
        pd.DataFrame(columns=["mo_hinh", "van_ban", "nhan_that", "nhan_du_doan"]).to_csv(
            ROOT / "du_doan_sai.csv", index=False, encoding="utf-8-sig"
        )
        print("  Không có dự đoán sai trên tập test")

    audit_data["error_analysis"] = {
        "total_errors": len(errors),
        "errors_by_model": {},
    }
    for name in ["Naive Bayes", "Logistic Regression", "Linear SVM"]:
        model_errors = [e for e in errors if e["mo_hinh"] == name]
        audit_data["error_analysis"]["errors_by_model"][name] = len(model_errors)

    # --- Bảng so sánh mô hình ---
    print("\n[9] Tạo bảng so sánh mô hình...")
    rows = []
    for name in ["Naive Bayes", "Logistic Regression", "Linear SVM"]:
        cv = cv_results[name]
        test = test_results[name]
        rows.append({
            "Mo_hinh": name,
            "CV_Accuracy_mean": round(cv["accuracy_mean"] * 100, 2),
            "CV_Accuracy_std": round(cv["accuracy_std"] * 100, 2),
            "CV_MacroF1_mean": round(cv["macro_f1_mean"] * 100, 2),
            "CV_MacroF1_std": round(cv["macro_f1_std"] * 100, 2),
            "Test_Accuracy": round(test["accuracy"] * 100, 2),
            "Test_MacroF1": round(test["macro_f1"] * 100, 2),
            "Test_MacroPrecision": round(test["macro_precision"] * 100, 2),
            "Test_MacroRecall": round(test["macro_recall"] * 100, 2),
        })
    df_compare = pd.DataFrame(rows)
    df_compare.to_csv(ROOT / "bang_so_sanh_mo_hinh.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved: bang_so_sanh_mo_hinh.csv")
    print(df_compare.to_string(index=False))



    # --- Lưu kết quả JSON ---
    print("\n[11] Lưu kết quả...")
    json_path = ROOT / "ket_qua_kiem_toan_v2.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {json_path}")

    # --- Classification report dạng text ---
    report_path = ROOT / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        for name in ["Naive Bayes", "Logistic Regression", "Linear SVM"]:
            f.write(f"{'='*60}\n{name}\n{'='*60}\n")
            f.write(reports[name])
            f.write("\n\n")
    print(f"  Saved: {report_path}")

    # --- Tóm tắt ---
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    print(f"\nDữ liệu: {len(df)} mẫu ({df['label'].value_counts().to_dict()})")
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"\nMô hình tốt nhất (CV): {best_model_name}")
    print(f"  CV Macro F1: {cv_results[best_model_name]['macro_f1_mean']*100:.2f}% "
          f"± {cv_results[best_model_name]['macro_f1_std']*100:.2f}%")
    print(f"  Test Accuracy: {test_results[best_model_name]['accuracy']*100:.2f}%")
    print(f"  Test Macro F1: {test_results[best_model_name]['macro_f1']*100:.2f}%")
    print(f"\nFile đầu ra:")
    print(f"  - images/phan_bo_du_lieu_v2.png")
    print(f"  - images/phan_bo_do_dai_van_ban.png")
    print(f"  - images/top_tu_the_thao.png")
    print(f"  - images/top_tu_congnghe.png")
    print(f"  - images/so_sanh_cross_validation.png")
    print(f"  - images/so_sanh_metrics_test.png")
    print(f"  - images/confusion_matrix_v2.png")
    print(f"  - ket_qua_kiem_toan_v2.json")
    print(f"  - bang_so_sanh_mo_hinh.csv")
    print(f"  - du_doan_sai.csv")
    print(f"  - classification_report.txt")


if __name__ == "__main__":
    main()
