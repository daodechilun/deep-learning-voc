"""下载 VOC 2012 数据集（使用 torchvision 自动下载）。"""
from pathlib import Path
from torchvision.datasets import VOCSegmentation


def download_voc(root: str = "data") -> bool:
    """下载 VOC 2012 数据集。

    Args:
        root: 数据根目录。

    Returns:
        是否成功。
    """
    root_path = Path(root)
    voc_root = root_path / "VOCdevkit" / "VOC2012"

    # 检查是否已存在
    if voc_root.exists():
        jpeg_dir = voc_root / "JPEGImages"
        if jpeg_dir.exists() and len(list(jpeg_dir.glob("*.jpg"))) > 1000:
            print(f"VOC 2012 已存在于: {voc_root}")
            print(f"  图像数: {len(list(jpeg_dir.glob('*.jpg')))}")
            return True

    print("正在下载 VOC 2012 分割数据集...")
    try:
        _ = VOCSegmentation(
            root=str(root_path),
            year="2012",
            image_set="train",
            download=True,
        )
        print("下载完成！")
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动下载：http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar")
        return False


if __name__ == "__main__":
    download_voc()
