# MAE 图像分类代码

这是一个两阶段 MAE 项目：

1. `trainstage1.py`：使用 MAE 做自监督重建预训练。
2. `trainstage2.py`：加载第一阶段 encoder，训练分类头；加 `--train_encoder` 可以微调整个 encoder。
3. `test.py`：在 `dataset/test` 上评估分类准确率。
4. `main.py`：对单张图片或文件夹图片做推理。

训练结果会保存到带时间戳的 `runs/` 子目录，同时把当前最优权重同步到 `weights/`，方便下一阶段默认加载。

```text
runs/
├── stage1/
│   └── 20260519_173000_123456/
│       ├── model_stage1_best.pth
│       ├── model_stage1_latest.pth
│       ├── model_structure.txt
│       ├── run_config.json
│       ├── best.txt
│       └── stage1_loss.png
└── stage2/
    └── 20260519_174000_123456/
        ├── model_stage2_best.pth
        ├── model_stage2_latest.pth
        ├── model_structure.txt
        ├── run_config.json
        ├── best.txt
        └── stage2_loss.png

weights/
├── model_stage1_best.pth
├── model_stage1_best_20260519_173000_123456.pth
├── model_stage2_best.pth
└── model_stage2_best_20260519_174000_123456.pth
```

## 数据集

数据集使用 `ImageFolder` 结构，`train` 和 `test` 下的类别文件夹要一致：

```text
dataset/
├── train/
│   ├── butterfly/
│   ├── cow/
│   ├── elephant/
│   ├── sheep/
│   └── squirrel/
└── test/
    ├── butterfly/
    ├── cow/
    ├── elephant/
    ├── sheep/
    └── squirrel/
```

## 安装

```powershell
pip install -r requirements.txt
```

模型中的 ViT 组件使用 `timm`，安装依赖时会一起安装。

## 第一阶段预训练

```powershell
python trainstage1.py --batch_size 64 --max_epoch 5
```

常用参数：

```powershell
python trainstage1.py --gpu 0
python trainstage1.py --gpu cpu
python trainstage1.py --mask_ratio 0.75
python trainstage1.py --print_interval 20
```

## 第二阶段分类

默认加载 `weights/model_stage1_best.pth`：

```powershell
python trainstage2.py --batch_size 64 --max_epoch 5
```

只训练分类头时速度更快；如果想微调整个 encoder：

```powershell
python trainstage2.py --train_encoder
```

## 测试

默认加载 `weights/model_stage2_best.pth`：

```powershell
python test.py --batch_size 128
```

## 推理

识别单张图片：

```powershell
python main.py --input_path your_image.jpg --mode image
```

批量识别文件夹并保存结果：

```powershell
python main.py --input_path img_path --mode folder --save_dir result --no_show
```
