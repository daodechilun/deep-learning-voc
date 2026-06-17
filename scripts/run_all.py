"""整体运行入口 —— 一键执行全部消融实验。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    """运行全部实验：分类消融 + 分割消融 + 联动分析。"""
    print("=" * 60)
    print("Pascal VOC 2012: 分类 + 分割 消融实验")
    print("=" * 60)

    # ============================================================
    # Part 1: 分类消融实验 (4 组)
    # ============================================================
    print("\n" + "=" * 40)
    print("Part 1: 多标签分类消融实验")
    print("=" * 40)

    from src.classification.train import train

    ablation_cls = [
        # (model, use_focal, use_aug, label)
        ("resnet50", False, False, "E1: ResNet-50 + BCE + no Aug"),
        ("resnet50", False, True, "E2: ResNet-50 + BCE + Aug"),
        ("resnet50", True, True, "E3: ResNet-50 + Focal + Aug"),
        ("efficientnet_b0", True, True, "E4: EfficientNet-B0 + Focal + Aug"),
    ]

    cls_results = []
    for model_name, use_focal, use_aug, label in ablation_cls:
        print(f"\n--- {label} ---")
        result = train(
            model_name=model_name,
            use_focal=use_focal,
            use_augmentation=use_aug,
        )
        cls_results.append({**result, "label": label})

    # 打印分类消融表格
    print("\n" + "=" * 40)
    print("Category ablation summary:")
    print(f"{'#':4s} | {'mAP':8s} | {'F1 (macro)':10s} | {'Config'}")
    print("-" * 60)
    for r in cls_results:
        best_map = r["best_map"]
        # get F1 from history
        best_f1 = max(h.get("f1_macro", 0) for h in r.get("history", [{"f1_macro": 0}]))
        print(f"{r['label']:40s} | {best_map:.4f}   | {best_f1:.4f}      | {r['model']}+{'Focal' if r['loss']=='focal' else 'BCE'}+{'Aug' if r['augmentation'] else 'noAug'}")

    # ============================================================
    # Part 2: 分割消融实验 (4 组)
    # ============================================================
    print("\n" + "=" * 40)
    print("Part 2: Semantic segmentation ablation")
    print("=" * 40)

    # 先跑传统基线
    print("\n--- E1: Traditional baseline (Otsu + KMeans) ---")
    from src.segmentation.baseline import evaluate_baseline
    baseline_result = evaluate_baseline()

    from src.segmentation.train import train as seg_train

    ablation_seg = [
        ("unet", False, False, "E2: U-Net + no pretrain + train set"),
        ("unet", True, False, "E3: U-Net + pretrain + train set"),
        ("unet", True, True, "E3b: U-Net + pretrain + SBD"),
        ("deeplabv3", True, True, "E4: DeepLabV3 + pretrain + SBD"),
    ]

    seg_results = [{"label": "E1: Otsu+KMeans", "miou": baseline_result["miou"]}]
    for model_name, pretrained, use_sbd, label in ablation_seg:
        print(f"\n--- {label} ---")
        result = seg_train(
            model_name=model_name,
            use_sbd=use_sbd,
        )
        seg_results.append({**result, "label": label})

    # 打印分割消融表格
    print("\n" + "=" * 40)
    print("Seg ablation summary:")
    print(f"{'#':40s} | {'mIoU':8s} | {'Config'}")
    print("-" * 70)
    for r in seg_results:
        miou = r.get("miou", r.get("best_miou", 0))
        model = r.get("model", "traditional")
        print(f"{r['label']:40s} | {miou:.4f}   | {model}")

    # ============================================================
    # Part 3: 联动分析
    # ============================================================
    print("\n" + "=" * 40)
    print("Part 3: Joint analysis")
    print("=" * 40)

    from src.analysis.correlation import compute_correlation
    compute_correlation(cls_model_name="resnet50", seg_model_name="unet")

    from src.analysis.gradcam import generate_gradcam_samples
    generate_gradcam_samples(model_name="resnet50", num_samples=8)

    print("\n" + "=" * 60)
    print("All done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
