import argparse
import os

import torch
from torchvision.datasets import ImageFolder

import config
from model import MAE
from utils import run_utils


def get_device(gpu=None):
    """优先使用命令行指定的 GPU；没有 CUDA 时自动回退到 CPU。"""
    return run_utils.get_device(gpu)


def test(args):
    device = get_device(args.gpu)
    run_utils.log_info(f"[Test] device={device}")

    # 测试集保持确定性预处理，不做随机增强。
    test_dataset = ImageFolder(
        root=config.test_data_path,
        transform=config.build_test_transform(args.image_size),
    )
    test_data = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 构建和第二阶段训练时一致的 MAE 分类模型。
    # 如果训练时改过 image_size、patch_size、embed_dim 等参数，测试时也要传同样的值。
    model = MAE.MAEStage2(
        num_class=len(test_dataset.classes),
        image_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    ).to(device)

    # 默认读取 weights/model_stage2_best.pth。
    args.pre_model = run_utils.resolve_model_path(args.pre_model, "stage2")
    if not os.path.exists(args.pre_model):
        raise FileNotFoundError(f"cannot find stage2 weights: {args.pre_model}. Please run trainstage2.py first.")
    run_utils.log_info(f"[Test] load_stage2={args.pre_model}")
    state_dict = run_utils.load_weights(args.pre_model)
    run_utils.check_mae_weights(state_dict, args.pre_model)
    model.load_state_dict(state_dict, strict=False)

    total_correct_1, total_correct_5, total_num = 0.0, 0.0, 0.0

    # 类别数少于 5 时，top5 自动退化为 topK，避免索引越界。
    topk = min(5, len(test_dataset.classes))

    model.eval()
    with torch.no_grad():
        for batch, (data, target) in enumerate(test_data):
            step = batch + 1
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            pred = model(data)

            # 只取需要的 topK，比完整排序更省。
            total_num += data.size(0)
            prediction = pred.topk(topk, dim=-1).indices
            top1_acc = torch.sum((prediction[:, 0:1] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            top5_acc = torch.sum((prediction[:, 0:topk] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            total_correct_1 += top1_acc
            total_correct_5 += top5_acc

            if run_utils.should_print_step(step, len(test_data), args.print_interval):
                run_utils.log_info(
                    f"[Test] progress={run_utils.progress_text(step, len(test_data))} "
                    f"top1={total_correct_1 / total_num * 100:.3f}% "
                    f"top5={total_correct_5 / total_num * 100:.3f}%"
                )

        run_utils.log_info(
            "[Test] "
            f"top1={total_correct_1 / total_num * 100:.3f}% "
            f"top5={total_correct_5 / total_num * 100:.3f}% "
            f"samples={int(total_num)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test MAE classifier")
    parser.add_argument("--batch_size", default=128, type=int, help="batch size")
    parser.add_argument(
        "--pre_model",
        default=config.stage2_best_model,
        type=str,
        help="stage2 weights path, default weights/model_stage2_best.pth",
    )
    parser.add_argument("--gpu", default=config.gpu_name, type=str, help="GPU id to use, e.g. 0/1; use cpu or -1 for CPU")
    parser.add_argument("--num_workers", default=0, type=int, help="data loader workers")
    parser.add_argument("--print_interval", default=1, type=int, help="print one progress log every N batches, 0 disables batch logs")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")
    parser.add_argument("--patch_size", default=config.patch_size, type=int, help="patch size")
    parser.add_argument("--embed_dim", default=192, type=int, help="transformer width")
    parser.add_argument("--depth", default=6, type=int, help="number of transformer blocks")
    parser.add_argument("--num_heads", default=3, type=int, help="number of attention heads")
    parser.add_argument("--mlp_ratio", default=4.0, type=float, help="MLP expansion ratio")
    parser.add_argument("--dropout", default=0.0, type=float, help="dropout rate")

    args = parser.parse_args()
    test(args)
