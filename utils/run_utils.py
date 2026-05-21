import json
import shutil
from datetime import datetime
from pathlib import Path

import torch

import config


def log_info(message):
    print(message, flush=True)


def load_weights(path):
    """读取权重文件，并兼容不同 PyTorch 版本的安全加载参数。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def check_mae_weights(state_dict, path):
    """避免把旧结构权重静默加载到 MAE 模型。"""
    legacy_prefixes = ("encoder.mask_token", "encoder.pos_embed", "reconstruct_head")
    legacy_keys = [key for key in state_dict if key.startswith(legacy_prefixes)]
    if legacy_keys:
        raise ValueError(f"{path} 不是 MAE 权重，请重新运行对应阶段训练。")


def progress_text(current, total):
    if total <= 0:
        return f"{current}/{total}"
    percent = current / total * 100
    return f"{current}/{total} ({percent:.1f}%)"


def _resolve(path):
    """把相对路径统一解析成绝对路径，避免从不同工作目录运行时路径混乱。"""
    return Path(path).resolve()


def get_device(gpu=None):
    """根据命令行参数选择 GPU；传入 cpu/-1 时强制使用 CPU。"""
    if gpu is None:
        gpu = config.gpu_name

    gpu_text = str(gpu).strip().lower()
    if gpu_text in {"cpu", "none", "-1"}:
        return torch.device("cpu")

    if not config.use_gpu or not torch.cuda.is_available():
        return torch.device("cpu")

    if gpu_text.startswith("cuda:"):
        gpu_text = gpu_text.split(":", 1)[1]

    try:
        gpu_index = int(gpu_text)
    except ValueError as exc:
        raise ValueError("--device/--gpu must be an integer GPU id, cuda:N, cpu, or -1") from exc

    device_count = torch.cuda.device_count()
    if gpu_index < 0 or gpu_index >= device_count:
        raise ValueError(f"--device/--gpu {gpu_index} is invalid, available GPU ids: 0-{device_count - 1}")

    torch.cuda.set_device(gpu_index)
    torch.backends.cudnn.benchmark = True
    return torch.device(f"cuda:{gpu_index}")


def create_run_dir(stage_name):
    """为一次训练创建新的时间戳目录，不删除也不覆盖旧结果。"""
    run_root = _resolve(config.run_path) / stage_name
    run_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = run_root / timestamp
    index = 1
    while run_dir.exists():
        run_dir = run_root / f"{timestamp}_{index}"
        index += 1

    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def reset_run_dir(stage_name):
    # 兼容旧代码里的函数名；现在不再 reset，而是创建一个新的 run 目录。
    return create_run_dir(stage_name)


def save_model_structure(run_dir, model, args=None, extra=None):
    """保存模型结构和本次运行参数，方便之后复现实验。"""
    run_dir = Path(run_dir)
    with open(run_dir / "model_structure.txt", "w", encoding="utf-8") as f:
        f.write(str(model))
        f.write("\n")

    metadata = {}
    if args is not None:
        metadata["args"] = vars(args)
    if extra is not None:
        metadata["extra"] = extra

    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def write_values(path, values):
    """把 loss/acc 这类曲线数据写成一行文本。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(v) for v in values))
        if values:
            f.write("\n")


def plot_curve(values, title, ylabel, path):
    """把训练过程中的 loss 或 accuracy 保存成曲线图。"""
    if not values:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(1, len(values) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(x, values, marker="o", linewidth=1.8)
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _run_dirs(stage_name):
    """按目录时间从新到旧列出 stage1/stage2 的运行目录。"""
    run_root = _resolve(config.run_path) / stage_name
    if not run_root.exists():
        return []

    return sorted(
        [path for path in run_root.iterdir() if path.is_dir()],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )


def _legacy_candidates(stage_name):
    """兼容旧版本保存到 weights 或旧 runs 目录中的权重。"""
    names = [
        f"model_{stage_name}_best.pth",
        f"model_{stage_name}_latest.pth",
    ]
    candidates = []
    weights_root = _resolve(config.save_path)
    for pattern in [*names, f"model_{stage_name}_best_*.pth", f"model_{stage_name}_latest_*.pth"]:
        candidates.extend(weights_root.glob(pattern))

    legacy_run_root = _resolve(config.run_path) / stage_name
    if legacy_run_root.exists():
        for name in names:
            candidates.extend(legacy_run_root.glob(f"**/{name}"))

    return [path for path in candidates if path.is_file()]


def find_latest_model(stage_name):
    weights_best = _resolve(config.save_path) / f"model_{stage_name}_best.pth"
    if weights_best.is_file():
        return weights_best

    """优先返回最新 run 里的 best 权重；没有 best 时再使用 latest。"""
    for run_dir in _run_dirs(stage_name):
        best_path = run_dir / f"model_{stage_name}_best.pth"
        if best_path.is_file():
            return best_path

        latest_path = run_dir / f"model_{stage_name}_latest.pth"
        if latest_path.is_file():
            return latest_path

    candidates = _legacy_candidates(stage_name)
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime)


def resolve_model_path(path, stage_name):
    """解析命令行传入的权重路径。

    支持三种情况：
    1. auto / auto:stage1 / auto:stage2：自动找最新权重；
    2. 直接传入 .pth 文件；
    3. 传入某个 run 目录，从目录里找 best/latest 权重。
    """
    if path is None:
        path = f"auto:{stage_name}"

    path_text = str(path)
    if path_text.lower() in {"auto", f"auto:{stage_name}"}:
        latest = find_latest_model(stage_name)
        if latest is not None:
            return str(latest)
        return str(_resolve(config.run_path) / stage_name / f"model_{stage_name}_best.pth")

    model_path = Path(path_text)
    if model_path.is_file():
        return str(model_path)

    if model_path.is_dir():
        candidates = [
            model_path / f"model_{stage_name}_best.pth",
            model_path / f"model_{stage_name}_latest.pth",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)

        pth_files = sorted(model_path.glob("**/*.pth"), key=lambda item: item.stat().st_mtime, reverse=True)
        if pth_files:
            return str(pth_files[0])

    return path_text


def write_best_summary(run_dir, lines):
    """把本次训练的 best epoch、best loss/acc 和权重路径写到 best.txt。"""
    with open(Path(run_dir) / "best.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def mirror_best_to_weights(stage_name, source_path):
    """把当前 run 的 best 权重同步到 weights。

    同时维护两个文件：
    1. weights/model_stage*_best.pth：固定入口，后续训练/测试默认加载它；
    2. weights/model_stage*_best_<run_id>.pth：每次训练各留一份，避免旧 run 的 best 被覆盖。
    """
    source_path = Path(source_path)
    weights_root = _resolve(config.save_path)
    weights_root.mkdir(parents=True, exist_ok=True)

    fixed_weights_path = weights_root / f"model_{stage_name}_best.pth"
    run_weights_path = weights_root / f"model_{stage_name}_best_{source_path.parent.name}.pth"

    for weights_path in (fixed_weights_path, run_weights_path):
        if source_path.resolve() != weights_path.resolve():
            shutil.copy2(source_path, weights_path)

    return fixed_weights_path, run_weights_path


def should_print_step(step, total_steps, print_interval):
    """控制 batch 级日志打印频率，减少终端输出对训练速度的影响。"""
    if print_interval <= 0:
        return False

    return step == 1 or step == total_steps or step % print_interval == 0
