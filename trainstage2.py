import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import config
from model import MAE
from utils import run_utils


def get_device(gpu=None):
    """优先使用命令行指定的 GPU；没有 CUDA 时自动回退到 CPU。"""
    return run_utils.get_device(gpu)


def evaluate(model, eval_data, device, num_classes, print_interval=1):
    """在验证/测试集上计算 top1 和 topK 准确率。"""
    model.eval()
    total_correct_1, total_correct_5, total_num = 0.0, 0.0, 0
    topk = min(5, num_classes)

    with torch.no_grad():
        for batch, (data, target) in enumerate(eval_data):
            step = batch + 1
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            pred = model(data)

            total_num += data.size(0)
            prediction = pred.topk(topk, dim=-1).indices
            top1_acc = torch.sum((prediction[:, 0:1] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            top5_acc = torch.sum((prediction[:, 0:topk] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            total_correct_1 += top1_acc
            total_correct_5 += top5_acc

            if run_utils.should_print_step(step, len(eval_data), print_interval):
                run_utils.log_info(
                    f"[Stage2] eval progress={run_utils.progress_text(step, len(eval_data))} "
                    f"top1={total_correct_1 / total_num * 100:.3f}% "
                    f"top5={total_correct_5 / total_num * 100:.3f}%"
                )

    top1 = total_correct_1 / total_num * 100
    top5 = total_correct_5 / total_num * 100
    return top1, top5


def train(args):
    device = get_device(args.gpu)
    run_utils.log_info(f"[Stage2] device={device}")

    # 第二阶段使用有标签数据，训练分类头或微调整个 encoder。
    train_dataset = ImageFolder(
        root=config.train_data_path,
        transform=config.build_train_transform(args.image_size),
    )
    train_data = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    eval_dataset = ImageFolder(
        root=config.test_data_path,
        transform=config.build_test_transform(args.image_size),
    )
    eval_data = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if len(train_data) == 0:
        raise ValueError("training set is empty, please check dataset/train.")
    if len(eval_data) == 0:
        raise ValueError("test set is empty, please check dataset/test.")

    # 默认只训练线性分类头；加 --train_encoder 后会微调整个 MAE encoder。
    model = MAE.MAEStage2(
        num_class=len(train_dataset.classes),
        image_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        freeze_encoder=not args.train_encoder,
    ).to(device)

    # 默认加载第一阶段 MAE encoder 权重。
    args.pre_model = run_utils.resolve_model_path(args.pre_model, "stage1")
    if not os.path.exists(args.pre_model):
        raise FileNotFoundError(f"cannot find stage1 weights: {args.pre_model}. Please run trainstage1.py first.")
    state_dict = run_utils.load_weights(args.pre_model)
    run_utils.check_mae_weights(state_dict, args.pre_model)
    if "decoder_pred.weight" not in state_dict:
        raise ValueError(f"{args.pre_model} is not a stage1 MAE weight file. Please run trainstage1.py first.")
    incompatible = model.load_state_dict(state_dict, strict=False)
    run_utils.log_info(
        f"[Stage2] load_stage1={args.pre_model} "
        f"missing_keys={len(incompatible.missing_keys)} unexpected_keys={len(incompatible.unexpected_keys)}"
    )

    loss_criterion = torch.nn.CrossEntropyLoss()

    # encoder 冻结时只更新 fc；微调时更新全部可训练参数。
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # 每次训练创建一个新的时间戳目录，不覆盖之前的运行结果。
    run_dir = run_utils.create_run_dir("stage2")
    run_utils.log_info(f"[Stage2] run_dir={run_dir}")
    run_utils.log_info(
        f"[Stage2] train_samples={len(train_dataset)} eval_samples={len(eval_dataset)} "
        f"train_batches={len(train_data)} eval_batches={len(eval_data)} "
        f"batch_size={args.batch_size} train_encoder={args.train_encoder}"
    )
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={
            "classes": train_dataset.classes,
            "best_metric": "max_top1_acc",
            "method": "MAE linear evaluation" if not args.train_encoder else "MAE fine tuning",
        },
    )

    losses = []
    top1_values = []
    top5_values = []
    best_top1 = -1.0
    best_loss = float("inf")
    best_model_path = run_dir / "model_stage2_best.pth"
    latest_model_path = run_dir / "model_stage2_latest.pth"

    # 优先按 eval top1 选择 best；不评估时退化为按 loss 选择。
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        run_utils.log_info(f"[Stage2] epoch {epoch}/{args.max_epoch} start")
        total_loss = 0.0
        for batch, (data, target) in enumerate(train_data):
            step = batch + 1
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            pred = model(data)

            loss = loss_criterion(pred, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if run_utils.should_print_step(step, len(train_data), args.print_interval):
                run_utils.log_info(
                    f"[Stage2] epoch {epoch}/{args.max_epoch} "
                    f"train_progress={run_utils.progress_text(step, len(train_data))} "
                    f"loss={loss.item():.6f}"
                )

        epoch_loss = total_loss / len(train_data)
        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage2_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage2 Loss", "loss", run_dir / "stage2_loss.png")

        # latest 和 best 保存在本次 run 目录里；best 额外同步到 weights。
        torch.save(model.state_dict(), latest_model_path)

        should_eval = args.eval_interval > 0 and (epoch % args.eval_interval == 0 or epoch == args.max_epoch)
        if should_eval:
            top1, top5 = evaluate(model, eval_data, device, len(train_dataset.classes), args.print_interval)
            top1_values.append(top1)
            top5_values.append(top5)
            run_utils.write_values(run_dir / "stage2_top1_acc.txt", top1_values)
            run_utils.write_values(run_dir / "stage2_top5_acc.txt", top5_values)
            run_utils.plot_curve(top1_values, "Stage2 Top1 Accuracy", "top1 acc (%)", run_dir / "stage2_top1_acc.png")
            run_utils.plot_curve(top5_values, "Stage2 Top5 Accuracy", "top5 acc (%)", run_dir / "stage2_top5_acc.png")
            is_best = top1 > best_top1 or (top1 == best_top1 and epoch_loss < best_loss)
        else:
            top1, top5 = None, None
            is_best = best_top1 < 0 and epoch_loss < best_loss

        weights_best_path = None
        if is_best:
            if top1 is not None:
                best_top1 = top1
            best_loss = epoch_loss
            torch.save(model.state_dict(), best_model_path)
            weights_best_path, weights_run_path = run_utils.mirror_best_to_weights("stage2", best_model_path)
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"best_top1_acc: {best_top1 if best_top1 >= 0 else 'not_evaluated'}",
                    f"best_top5_acc: {top5 if top5 is not None else 'not_evaluated'}",
                    f"run_weights_path: {best_model_path}",
                    f"weights_path: {weights_best_path}",
                    f"weights_run_path: {weights_run_path}",
                ],
            )

        message = f"[Stage2] epoch {epoch}/{args.max_epoch} loss={epoch_loss:.6f}"
        if top1 is not None:
            message += f" top1={top1:.3f}% top5={top5:.3f}%"
        if best_top1 >= 0:
            message += f" best_top1={best_top1:.3f}%"
        else:
            message += f" best_loss={best_loss:.6f}"
        if is_best:
            message += f" saved={weights_best_path} run_copy={weights_run_path}"
        run_utils.log_info(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MAE stage2 classifier")
    parser.add_argument("--batch_size", default=128, type=int, help="batch size")
    parser.add_argument("--max_epoch", default=200, type=int, help="classifier training epochs")
    parser.add_argument("--pre_model", default=config.stage1_model, type=str, help="stage1 weights path")
    parser.add_argument("--gpu", default=config.gpu_name, type=str, help="GPU id to use, e.g. 0/1; use cpu or -1 for CPU")
    parser.add_argument("--num_workers", default=0, type=int, help="data loader workers")
    parser.add_argument("--eval_interval", default=1, type=int, help="evaluate every N epochs, 0 means loss only")
    parser.add_argument("--print_interval", default=1, type=int, help="print one progress log every N batches, 0 disables batch logs")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")
    parser.add_argument("--patch_size", default=config.patch_size, type=int, help="patch size")
    parser.add_argument("--embed_dim", default=192, type=int, help="transformer width")
    parser.add_argument("--depth", default=6, type=int, help="number of transformer blocks")
    parser.add_argument("--num_heads", default=3, type=int, help="number of attention heads")
    parser.add_argument("--mlp_ratio", default=4.0, type=float, help="MLP expansion ratio")
    parser.add_argument("--dropout", default=0.0, type=float, help="dropout rate")
    parser.add_argument("--train_encoder", action="store_true", help="fine tune the encoder instead of freezing it")
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument("--weight_decay", default=0.05, type=float, help="weight decay")

    args = parser.parse_args()
    train(args)
