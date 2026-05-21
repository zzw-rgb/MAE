import argparse
import os
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

import config
from model import MAE
from utils import run_utils


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def show_dataset(index):
    """简单查看测试集中的某张图片和类别，方便调试数据是否读对。"""
    eval_dataset = ImageFolder(root=config.test_data_path)
    run_utils.log_info(f"[Dataset] samples={len(eval_dataset)} classes={eval_dataset.classes}")
    run_utils.log_info(f"[Dataset] class_to_idx={eval_dataset.class_to_idx}")
    img, target = eval_dataset[index][0], eval_dataset[index][1]

    import matplotlib.pyplot as plt

    plt.figure(str(target))
    plt.imshow(img)
    plt.show()


def get_device(gpu=None):
    """优先使用命令行指定的 GPU；没有 CUDA 时自动回退到 CPU。"""
    return run_utils.get_device(gpu)


def load_stage2_model(args, num_class, device):
    """构建 MAE 分类模型，并加载第二阶段训练好的权重。"""
    # 默认就是 weights/model_stage2_best.pth。
    pre_model = run_utils.resolve_model_path(args.pre_model, "stage2")
    if not os.path.exists(pre_model):
        raise FileNotFoundError(f"cannot find stage2 weights: {pre_model}. Please run trainstage2.py first.")
    run_utils.log_info(f"[Predict] load_stage2={pre_model}")

    model = MAE.MAEStage2(
        num_class=num_class,
        image_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    ).to(device)
    state_dict = run_utils.load_weights(pre_model)
    run_utils.check_mae_weights(state_dict, pre_model)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def predict_image(model, device, image_path, index2class, transform):
    """读取一张图片，完成预处理、模型预测，并把预测类别写到原图上。"""
    ori_img = cv2.imread(str(image_path), 1)
    if ori_img is None:
        raise ValueError(f"OpenCV failed to read image: {image_path}")

    # OpenCV 读入的是 BGR，而 torchvision/PIL transform 按 RGB 处理。
    rgb_img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    img = transform(pil_img).unsqueeze(dim=0).to(device, non_blocking=True)

    with torch.no_grad():
        pred = model(img)
        prediction = pred.argmax(dim=-1)

    label = index2class[prediction.item()]
    cv2.putText(ori_img, "this is " + label, (30, 30), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 1)
    return label, ori_img


def collect_image_paths(input_path, mode, recursive):
    """根据输入路径和模式，收集需要推理的图片文件。"""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"cannot find input path: {input_path}")

    if mode == "auto":
        mode = "folder" if input_path.is_dir() else "image"

    if mode == "image":
        if not input_path.is_file():
            raise ValueError(f"--mode image needs a file path: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"--mode folder needs a folder path: {input_path}")

    pattern = "**/*" if recursive else "*"
    image_paths = [
        path for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    image_paths.sort()
    if not image_paths:
        raise FileNotFoundError(f"no images found in folder: {input_path}")
    return image_paths


def unique_path(path):
    """如果目标文件已存在，就自动追加编号，避免覆盖之前的预测结果。"""
    path = Path(path)
    if not path.exists():
        return path

    index = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def save_result(result_img, image_path, input_path, save_dir):
    """保存带预测文字的图片；文件夹推理时保留相对目录结构。"""
    save_dir = Path(save_dir)
    input_path = Path(input_path)

    if input_path.is_dir():
        relative_path = image_path.resolve().relative_to(input_path.resolve())
    else:
        relative_path = image_path.name

    save_path = unique_path(save_dir / relative_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), result_img)
    return save_path


def main(args):
    # 兼容旧参数 --img_path；新代码推荐使用 --input_path。
    input_path = args.input_path or args.img_path
    if input_path is None:
        raise ValueError("please set --input_path or --img_path.")

    # 类别顺序必须和训练分类头时一致，这里从 train 目录读取 ImageFolder 的类别顺序。
    class_dataset = ImageFolder(root=config.train_data_path)
    index2class = class_dataset.classes
    run_utils.log_info(f"[Predict] classes={index2class}")

    device = get_device(args.gpu)
    model = load_stage2_model(args, len(index2class), device)
    image_paths = collect_image_paths(input_path, args.mode, args.recursive)
    transform = config.build_test_transform(args.image_size)
    run_utils.log_info(f"[Predict] images={len(image_paths)} device={device}")

    for index, image_path in enumerate(image_paths, start=1):
        label, result_img = predict_image(model, device, image_path, index2class, transform)
        run_utils.log_info(
            f"[Predict] progress={run_utils.progress_text(index, len(image_paths))} "
            f"{image_path}: {label}"
        )

        if args.save_dir:
            save_path = save_result(result_img, image_path, input_path, args.save_dir)
            run_utils.log_info(f"[Predict] saved={save_path}")

        if not args.no_show:
            cv2.imshow("prediction", result_img)
            key = cv2.waitKey(0)
            if key in (27, ord("q"), ord("Q")):
                break

    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAE image prediction")
    parser.add_argument(
        "--pre_model",
        default=config.stage2_best_model,
        type=str,
        help="stage2 weights path, default weights/model_stage2_best.pth",
    )
    parser.add_argument("--input_path", default=None, type=str, help="image or folder path")
    parser.add_argument("--img_path", default="img_path", type=str, help="compatible alias for input path")
    parser.add_argument("--mode", default="auto", choices=["auto", "image", "folder"], help="prediction mode")
    parser.add_argument("--recursive", action="store_true", help="scan folders recursively")
    parser.add_argument("--save_dir", default=None, type=str, help="optional output folder for labeled images")
    parser.add_argument("--no_show", action="store_true", help="do not open OpenCV windows")
    parser.add_argument("--gpu", default=config.gpu_name, type=str, help="GPU id to use, e.g. 0/1; use cpu or -1 for CPU")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")
    parser.add_argument("--patch_size", default=config.patch_size, type=int, help="patch size")
    parser.add_argument("--embed_dim", default=192, type=int, help="transformer width")
    parser.add_argument("--depth", default=6, type=int, help="number of transformer blocks")
    parser.add_argument("--num_heads", default=3, type=int, help="number of attention heads")
    parser.add_argument("--mlp_ratio", default=4.0, type=float, help="MLP expansion ratio")
    parser.add_argument("--dropout", default=0.0, type=float, help="dropout rate")

    args = parser.parse_args()
    main(args)
