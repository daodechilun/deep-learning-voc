"""评估指标：mAP（11-point interpolation）、mIoU、Dice。"""
from typing import List, Optional
import numpy as np


def compute_ap_11point(
    recalls: np.ndarray, precisions: np.ndarray, *, eps: float = 1e-12
) -> float:
    """计算单类的 AP（Pascal VOC 11-point interpolation）。

    Args:
        recalls: 排序后的召回率数组。
        precisions: 排序后的精确率数组。
        eps: 数值稳定项。

    Returns:
        11-point 插值 AP。
    """
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        # 取 recall >= t 时的最大 precision
        mask = recalls >= t
        if mask.any():
            ap += precisions[mask].max() / 11.0
    return ap


def compute_map(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.5,
    eps: float = 1e-12,
) -> dict:
    """计算多标签分类的 mAP。

    Args:
        y_true: (N, C) 二值标签, dtype=int。
        y_score: (N, C) 预测概率, dtype=float。
        threshold: 二值化阈值。
        eps: 数值稳定项。

    Returns:
        dict with keys: map, per_class_ap
    """
    n_classes = y_true.shape[1]
    per_class_ap = []
    for c in range(n_classes):
        t = y_true[:, c]
        s = y_score[:, c]
        # 按置信度降序
        order = np.argsort(-s)
        t_sorted = t[order]
        tp = np.cumsum(t_sorted)
        fp = np.cumsum(1 - t_sorted)
        recalls = tp / max(t.sum(), eps)
        precisions = tp / np.maximum(tp + fp, eps)
        ap = compute_ap_11point(recalls, precisions)
        per_class_ap.append(ap)
    per_class_ap = np.array(per_class_ap)
    return {"map": float(np.mean(per_class_ap)), "per_class_ap": per_class_ap.tolist()}


def compute_precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict:
    """计算 Precision, Recall, F1（micro / macro）。

    Args:
        y_true: (N, C) 二值标签。
        y_pred: (N, C) 二值预测。
        eps: 数值稳定项。

    Returns:
        dict with per-class and macro averages.
    """
    n_classes = y_true.shape[1]
    # 转为 bool 数组，避免 numpy int 类型不支持 & 运算
    y_true_b = y_true.astype(bool)
    y_pred_b = y_pred.astype(bool)
    per_class = {"precision": [], "recall": [], "f1": []}
    for c in range(n_classes):
        tp = (y_true_b[:, c] & y_pred_b[:, c]).sum()
        fp = (~y_true_b[:, c] & y_pred_b[:, c]).sum()
        fn = (y_true_b[:, c] & ~y_pred_b[:, c]).sum()
        p = tp / max(tp + fp, eps)
        r = tp / max(tp + fn, eps)
        f1 = 2 * p * r / max(p + r, eps)
        per_class["precision"].append(float(p))
        per_class["recall"].append(float(r))
        per_class["f1"].append(float(f1))
    return {
        "precision_macro": float(np.mean(per_class["precision"])),
        "recall_macro": float(np.mean(per_class["recall"])),
        "f1_macro": float(np.mean(per_class["f1"])),
        "per_class": per_class,
    }


def compute_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict:
    """计算多标签分类的 Accuracy。

    多标签分类中 Accuracy 有两种定义：
    1. subset accuracy（所有标签完全匹配才算对）—— 通常极低
    2. per-label accuracy（每个标签分别算准确率取平均）—— 更合理

    本函数返回两者。

    Args:
        y_true: (N, C) 二值标签。
        y_pred: (N, C) 二值预测。
        eps: 数值稳定项。

    Returns:
        dict with keys: subset_acc, per_label_acc, per_class_acc
    """
    n_classes = y_true.shape[1]
    # 子集准确率：所有标签完全匹配
    subset_acc = float((y_true == y_pred).all(axis=1).mean())
    # 每标签准确率
    per_class_acc = []
    for c in range(n_classes):
        correct = (y_true[:, c] == y_pred[:, c]).sum()
        per_class_acc.append(float(correct / max(len(y_true), eps)))
    per_label_acc = float(np.mean(per_class_acc))
    return {
        "subset_accuracy": subset_acc,
        "per_label_accuracy": per_label_acc,
        "per_class_accuracy": per_class_acc,
    }


def compute_iou(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, eps: float = 1e-12
) -> np.ndarray:
    """计算每个类别的 IoU。

    Args:
        y_true: (H, W) 真实标签。
        y_pred: (H, W) 预测标签。
        num_classes: 类别数。
        eps: 数值稳定项。

    Returns:
        (num_classes,) IoU 数组。
    """
    ious = []
    for c in range(num_classes):
        pred_c = y_pred == c
        true_c = y_true == c
        intersection = (pred_c & true_c).sum()
        union = (pred_c | true_c).sum()
        ious.append(intersection / max(union, eps))
    return np.array(ious)


def compute_miou(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    ignore_bg: bool = True,
    eps: float = 1e-12,
) -> dict:
    """计算 mIoU。

    Args:
        y_true: (H, W) 真实标签。
        y_pred: (H, W) 预测标签。
        num_classes: 类别数。
        ignore_bg: 是否排除背景 (class 0)。
        eps: 数值稳定项。

    Returns:
        dict with keys: miou, per_class_iou
    """
    ious = compute_iou(y_true, y_pred, num_classes, eps)
    classes_to_avg = range(1, num_classes) if ignore_bg else range(num_classes)
    miou = float(np.mean(ious[list(classes_to_avg)]))
    return {"miou": miou, "per_class_iou": ious.tolist()}


def compute_error_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    *,
    eps: float = 1e-12,
) -> dict:
    """分析每类的分类错误模式。

    Args:
        y_true: (N, C) 二值标签。
        y_pred: (N, C) 二值预测。
        class_names: 类别名列表。
        eps: 数值稳定项。

    Returns:
        {
            "per_class": {cls: {tp, fp, fn, tn, fpr, fnr, precision, recall}},
            "worst_recall": [(cls, recall), ...],   # Recall 最低的 5 类
            "worst_precision": [(cls, precision), ...],
            "most_missed": [(cls, fn_rate), ...],    # 漏检率最高的 5 类
            "most_false_alarm": [(cls, fp_rate), ...], # 误报率最高的 5 类
        }
    """
    y_true_b = y_true.astype(bool)
    y_pred_b = y_pred.astype(bool)
    n_classes = y_true.shape[1]
    per_class = {}
    for c in range(n_classes):
        tp = (y_true_b[:, c] & y_pred_b[:, c]).sum()
        fp = (~y_true_b[:, c] & y_pred_b[:, c]).sum()
        fn = (y_true_b[:, c] & ~y_pred_b[:, c]).sum()
        tn = (~y_true_b[:, c] & ~y_pred_b[:, c]).sum()
        total = tp + fp + fn + tn
        fnr = fn / max(fn + tp, eps)  # 漏检率 (false negative rate / miss rate)
        fpr = fp / max(fp + tn, eps)  # 误报率 (false positive rate)
        precision = tp / max(tp + fp, eps)
        recall = tp / max(tp + fn, eps)
        per_class[class_names[c]] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "fnr": float(fnr), "fpr": float(fpr),
            "precision": float(precision), "recall": float(recall),
        }
    # 排序找出最差的类
    sorted_by_recall = sorted(per_class.items(), key=lambda x: x[1]["recall"])
    sorted_by_precision = sorted(per_class.items(), key=lambda x: x[1]["precision"])
    sorted_by_fnr = sorted(per_class.items(), key=lambda x: -x[1]["fnr"])
    sorted_by_fpr = sorted(per_class.items(), key=lambda x: -x[1]["fpr"])
    return {
        "per_class": per_class,
        "worst_recall": [(c, d["recall"]) for c, d in sorted_by_recall[:5]],
        "worst_precision": [(c, d["precision"]) for c, d in sorted_by_precision[:5]],
        "most_missed": [(c, d["fnr"]) for c, d in sorted_by_fnr[:5]],
        "most_false_alarm": [(c, d["fpr"]) for c, d in sorted_by_fpr[:5]],
    }


def compute_dice(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, eps: float = 1e-12
) -> np.ndarray:
    """计算每个类别的 Dice 系数。"""
    dices = []
    for c in range(num_classes):
        pred_c = y_pred == c
        true_c = y_true == c
        intersection = (pred_c & true_c).sum()
        dices.append(
            2 * intersection / max(pred_c.sum() + true_c.sum(), eps)
        )
    return np.array(dices)
