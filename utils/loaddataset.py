from torchvision.datasets import ImageFolder


class PreDataset(ImageFolder):
    """第一阶段 MAE 预训练数据集。

    MAE 只需要增强后的图片本身；标签不参与重建损失。
    """

    def __getitem__(self, item):
        path, target = self.samples[item]
        img = self.loader(path)

        # 每次读取图片时做一次随机增强，再进入 MAE 重建任务。
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 直接运行本文件时，把项目根目录加入搜索路径，方便导入 config。
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import config
    from utils import run_utils

    train_data = PreDataset(root=config.train_data_path, transform=config.train_transform)
    img, target = train_data[0]
    run_utils.log_info(f"[Dataset] samples={len(train_data)} classes={train_data.classes}")
    run_utils.log_info(f"[Dataset] image_shape={tuple(img.shape)} target={target}")
