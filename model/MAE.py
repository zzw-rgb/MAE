import torch
import torch.nn as nn
import torch.nn.functional as F

# timm 提供了标准 ViT 组件，能少写很多容易出错的 Attention/MLP 样板代码。
from timm.layers import PatchEmbed
from timm.models.vision_transformer import Block


def _sincos_1d(pos, dim):
    """生成一维正弦位置编码。

    输入是一组位置坐标，输出是 sin/cos 交替组成的位置向量。
    这里使用固定位置编码，不参与训练，和 MAE 论文中的默认做法一致。
    """
    if dim % 2 != 0:
        raise ValueError("position embedding dim must be even")

    omega = torch.arange(dim // 2, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (dim / 2)))
    out = pos.reshape(-1, 1) * omega.reshape(1, -1)
    return torch.cat([out.sin(), out.cos()], dim=1)


def build_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=True):
    """生成二维固定位置编码。

    patch 来自二维图像网格，所以分别给横向、纵向坐标编码，再拼成一个向量。
    如果使用 cls_token，就在最前面补一个全 0 位置，专门对应 cls token。
    """
    if embed_dim % 4 != 0:
        raise ValueError("2D sin-cos position embedding requires embed_dim divisible by 4")

    if isinstance(grid_size, tuple):
        if grid_size[0] != grid_size[1]:
            raise ValueError("only square patch grids are supported")
        grid_size = grid_size[0]

    grid_h, grid_w = torch.meshgrid(
        torch.arange(grid_size, dtype=torch.float32),
        torch.arange(grid_size, dtype=torch.float32),
        indexing="ij",
    )
    pos_embed = torch.cat(
        [
            _sincos_1d(grid_w.reshape(-1), embed_dim // 2),
            _sincos_1d(grid_h.reshape(-1), embed_dim // 2),
        ],
        dim=1,
    )
    if cls_token:
        pos_embed = torch.cat([torch.zeros(1, embed_dim), pos_embed], dim=0)
    return pos_embed.unsqueeze(0)


def _make_blocks(depth, dim, num_heads, mlp_ratio, dropout):
    """用 timm 的 ViT Block 组装 Transformer 主体。

    encoder 和 decoder 都是标准 Transformer block，只是宽度和层数不同，
    所以这里抽成一个小函数，避免两处重复写同样的参数。
    """
    return nn.Sequential(
        *[
            Block(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                proj_drop=dropout,
                attn_drop=dropout,
                norm_layer=nn.LayerNorm,
            )
            for _ in range(depth)
        ]
    )


class MAEEncoder(nn.Module):
    """MAE 编码器：只处理未遮挡的可见 patch。

    MAE 的关键效率来自这里：被 mask 的 patch 不送进 encoder，
    encoder 只看少量可见 patch，decoder 再负责补回完整序列并重建。
    """

    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        # PatchEmbed 输出形状为 [B, N, D]：
        # B 是 batch size，N 是 patch 数量，D 是 token 维度。
        self.patch_embed = PatchEmbed(
            img_size=image_size,
            patch_size=patch_size,
            in_chans=in_channels,
            embed_dim=embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches
        self.patch_dim = in_channels * patch_size * patch_size
        self.embed_dim = embed_dim
        # cls_token 在第二阶段分类时作为整张图片的全局表征。
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 固定位置编码注册为 buffer：会跟着模型移动到 GPU，但不会被优化器更新。
        self.register_buffer(
            "pos_embed",
            build_2d_sincos_pos_embed(embed_dim, self.patch_embed.grid_size),
            persistent=False,
        )

        self.blocks = _make_blocks(depth, embed_dim, num_heads, mlp_ratio, dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        """初始化 token、patch 投影和 Transformer 中的线性层。"""
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # timm 的 PatchEmbed 本质是一个 Conv2d，这里按线性投影的方式初始化。
        nn.init.xavier_uniform_(self.patch_embed.proj.weight.view(self.patch_embed.proj.weight.size(0), -1))
        if self.patch_embed.proj.bias is not None:
            nn.init.zeros_(self.patch_embed.proj.bias)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def random_masking(self, x, mask_ratio):
        """每张图独立随机遮挡 patch。

        返回值：
        - x：只保留可见 patch 后的 token，形状 [B, len_keep, D]；
        - mask：完整 patch 序列的遮挡标记，0 表示可见，1 表示被遮挡；
        - ids_restore：decoder 用它把可见 token 和 mask token 还原到原图顺序。
        """
        batch_size, num_patches, embed_dim = x.shape
        len_keep = int(num_patches * (1 - mask_ratio))
        len_keep = max(0, min(num_patches, len_keep))

        # 对每张图生成一组随机数，排序后取前 len_keep 个位置作为可见 patch。
        noise = torch.rand(batch_size, num_patches, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, embed_dim))

        # mask 先按打乱后的顺序构造，再用 ids_restore 还原到原始 patch 顺序。
        mask = torch.ones(batch_size, num_patches, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x, mask, ids_restore

    def forward_features(self, x, mask_ratio=0.0):
        """输出 encoder 特征，以及 decoder 还原序列需要的 mask 信息。"""
        # 图片先切成 patch token，再加 patch 位置编码。
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:]

        if mask_ratio > 0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        else:
            # 分类或测试 encoder 表征时不做 mask，此时序列顺序本来就是原图顺序。
            batch_size, num_patches, _ = x.shape
            mask = torch.zeros(batch_size, num_patches, device=x.device)
            ids_restore = torch.arange(num_patches, device=x.device).unsqueeze(0).repeat(batch_size, 1)

        # cls token 不参与随机遮挡，始终放在序列最前面。
        cls_token = self.cls_token + self.pos_embed[:, :1]
        cls_token = cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.blocks(x)
        x = self.norm(x)
        return x, mask, ids_restore

    def forward(self, x):
        x, _, _ = self.forward_features(x, mask_ratio=0.0)
        return x[:, 0]


class MAEStage1(nn.Module):
    """第一阶段：MAE 自监督重建预训练。

    流程是：图片 -> patch -> 随机遮挡 -> encoder 编码可见 patch ->
    decoder 补回 mask token -> 重建每个 patch 的像素值。
    """

    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.0,
        decoder_embed_dim=96,
        decoder_depth=3,
        decoder_num_heads=3,
        mask_ratio=0.75,
        norm_pix_loss=True,
    ):
        super().__init__()
        if decoder_embed_dim % decoder_num_heads != 0:
            raise ValueError("decoder_embed_dim must be divisible by decoder_num_heads")

        self.encoder = MAEEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        # decoder 通常比 encoder 更轻量，先把 encoder token 映射到 decoder 宽度。
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)

        # decoder 中被遮挡的位置用同一个可学习 mask token 占位。
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        # decoder 看到的是完整 patch 序列，所以它需要完整长度的位置编码。
        self.register_buffer(
            "decoder_pos_embed",
            build_2d_sincos_pos_embed(decoder_embed_dim, self.encoder.patch_embed.grid_size),
            persistent=False,
        )

        self.decoder_blocks = _make_blocks(decoder_depth, decoder_embed_dim, decoder_num_heads, mlp_ratio, dropout)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        # 每个 decoder token 输出一个 patch 的像素向量，长度为 C * patch_size * patch_size。
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.encoder.patch_dim)

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_patches = self.encoder.num_patches
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for module in [self.decoder_embed, self.decoder_blocks, self.decoder_norm, self.decoder_pred]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.trunc_normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                elif isinstance(layer, nn.LayerNorm):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def patchify(self, imgs):
        """把图片变成 [B, N, patch_dim]，作为重建目标。

        这里的 patch 顺序必须和 PatchEmbed 的顺序一致：从上到下、从左到右。
        """
        batch_size, channels, height, width = imgs.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError("input image size must match model image_size")

        p = self.patch_size
        g = self.image_size // p
        x = imgs.reshape(batch_size, channels, g, p, g, p)
        x = x.permute(0, 2, 4, 3, 5, 1)
        return x.reshape(batch_size, g * g, p * p * channels)

    def unpatchify(self, patches):
        """把 patch 序列还原成图片，便于可视化重建结果。"""
        batch_size = patches.size(0)
        p = self.patch_size
        g = self.image_size // p
        x = patches.reshape(batch_size, g, g, p, p, self.in_channels)
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(batch_size, self.in_channels, self.image_size, self.image_size)

    def forward_decoder(self, x, ids_restore):
        """把 encoder 的可见 token 还原成完整 patch 序列并预测像素。"""
        x = self.decoder_embed(x)
        cls_token = x[:, :1]
        x_without_cls = x[:, 1:]

        # encoder 只输出可见 patch，这里补齐被 mask 的位置。
        mask_tokens = self.mask_token.repeat(x.size(0), ids_restore.size(1) - x_without_cls.size(1), 1)
        x = torch.cat([x_without_cls, mask_tokens], dim=1)

        # 按 ids_restore 恢复原始 patch 顺序，保证预测值能和 target 对齐。
        x = torch.gather(x, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x.size(2)))

        # decoder 也保留 cls token，但最终重建时只使用 patch token。
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.decoder_pos_embed
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)
        return self.decoder_pred(x[:, 1:])

    def forward_loss(self, imgs, pred, mask):
        """计算 MAE 重建损失。

        MAE 只在被遮挡 patch 上计算 MSE，这样模型不能靠复制可见区域取巧。
        norm_pix_loss 会对每个 patch 内部做标准化，减弱亮度和对比度差异的影响。
        """
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) / (var + 1e-6).sqrt()

        loss = F.mse_loss(pred, target, reduction="none").mean(dim=-1)
        if mask.sum() == 0:
            return loss.mean(), target
        return (loss * mask).sum() / mask.sum(), target

    def forward(self, x, mask_ratio=None):
        """返回 loss、预测 patch、目标 patch 和 mask，训练脚本主要使用 loss。"""
        if mask_ratio is None:
            mask_ratio = self.mask_ratio

        latent, mask, ids_restore = self.encoder.forward_features(x, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss, target = self.forward_loss(x, pred, mask)
        return loss, pred, target, mask.bool()


class MAEStage2(nn.Module):
    """第二阶段：加载 MAE encoder，接线性分类头。

    预训练结束后丢掉 decoder，只保留 encoder 提特征。
    默认冻结 encoder 做线性评估；传入 train_encoder 时可以微调整个 encoder。
    """

    def __init__(
        self,
        num_class,
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4.0,
        dropout=0.0,
        freeze_encoder=True,
    ):
        super().__init__()
        self.encoder = MAEEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.fc = nn.Linear(embed_dim, num_class)
        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            # 线性评估时只训练分类头，encoder 参数保持不变。
            for param in self.encoder.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            # 冻结 encoder 时保持 eval 状态，避免 dropout 等训练态行为影响特征。
            self.encoder.eval()
        return self

    def forward(self, x):
        return self.fc(self.encoder(x))
