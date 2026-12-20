import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        # 原理:求最后一维的均值,keepdims 保留维度以便广播回减。
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        # 原理:中心化——每个特征减去均值。
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        # 原理:对中心化后的值求平方的平均,得到方差。
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        # 原理:除以标准差(方差开方 + 1e-5 防除零),完成标准化。
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        # 原理:乘以可学习缩放 weight 再加偏置 bias,完成仿射变换。
        return normalized * self.weight + self.bias


class MultiHeadAttention:   
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # Heads are contiguous slices of the feature axis: 
        # feature f belongs to head f // dh, so reshaping the last axis is already the correct cut.
        # 原理:把特征维 D 拆成 (H, head_dim),每个头是特征轴上连续的一段切片,
        # 特征 f 属于头 f//head_dim,所以直接 reshape 最后一维即完成正确切分。
        batch, tokens, width = x.shape
        split = x.reshape(batch, tokens, self.heads, self.head_dim)

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # Each head keeps its own token sequence in the original order.
        # 原理:把 head 轴移到 batch 之后,得到 [B,H,L,64],便于后续按头并行计算注意力。
        return split.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # Original OpenCLIP linear weights are [out,in], so use weight.T.
        # 原理:一次矩阵乘同时算出 Q/K/V 三个投影(拼在最后一维),权重按 [out,in] 存放故需转置。
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # 原理:3D 维按顺序切出 Q、K、V 三段,每段 D 维。
        q = qkv[:, :, :self.width]
        k = qkv[:, :, self.width:2 * self.width]
        v = qkv[:, :, 2 * self.width:]

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        # 原理:把 Q、K、V 各自拆成 H 个头,方便并行计算每个头的注意力。
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # 原理:转置 K 的后两维,使 Q·K^T 能做矩阵乘([B,H,L,64] x [B,H,64,L] -> [B,H,L,L])。
        k = k.transpose(0, 1, 3, 2)

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # 原理:注意力分数 = Q·K^T / sqrt(head_dim);除以 sqrt(64) 把方差拉回 1,避免 softmax 梯度饱和。
        scores = q @ k / np.sqrt(self.head_dim)

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.
        # 原理:本 checkpoint 无 padding 掩码,靠因果注意力阻止未来 PAD 影响 EOT。

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        # 原理:因果掩码——位置 i 的查询只能看到 0~i 的 key,把 i+1 之后的分数置 -1e9(softmax 后为 0)。
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # 原理:softmax 前减行最大值,提升数值稳定性,防止 exp 溢出。
        scores = scores - scores.max(axis=-1, keepdims=True)

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        # 原理:对平移后的分数取指数,得到非负权重。
        exp_scores = np.exp(scores)

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # 原理:除以每行指数和,使权重归一化为概率(每行和为 1)。
        attn = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # 原理:注意力加权求和,每个 token 的输出是 V 各行按概率加权的结果。
        context = attn @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        # 原理:把 head 轴移回 token 轴之后,准备合并回单一特征维。
        context = context.transpose(0, 2, 1, 3)

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        # 原理:把 (H,64) 折叠回 D,恢复 [B,L,D]。
        batch, tokens, heads, head_dim = context.shape
        context = context.reshape(batch, tokens, heads * head_dim)

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # 原理:输出投影(权重 [out,in] 需转置)把多头结果映射回模型宽度。
        return context @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        # 原理:把数组展平成一维,便于用普通 Python 循环逐个访问标量。
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        # 原理:对每个标量计算 erf(x/√2),math.erf 是标准库函数(精确,非近似)。
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        # 原理:把结果恢复成原始形状和 float32 类型。
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        # 原理:GELU = 0.5·x·(1 + erf(x/√2)),与真实权重严格一致。
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        # 原理:pre-norm,先把输入做 LayerNorm 再进注意力,主残差路径保持干净恒等映射。
        normalized = self.norm1(x)

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        # 原理:在归一化后的特征上计算注意力(图像 causal=False,文本 causal=True)。
        attention_out = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        # 原理:第一次残差连接,加的是"未归一化"的原始 x,而非 norm1(x)。
        x = x + attention_out

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        # 原理:第二个 LayerNorm,为 MLP 做准备。
        normalized = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        # 原理:MLP 第一层升维到 4D(图像塔 3072),权重 [out,in] 需转置。
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        # 原理:用精确 erf GELU(非近似)做非线性激活。
        activated = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        # 原理:MLP 第二层降维回 D,权重 [out,in] 需转置。
        mlp_out = activated @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        # 原理:第二次残差连接,把 MLP 输出加回 x,得到本层最终输出。
        return x + mlp_out

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072].""" # ([B,C,H,W] -> [C,H,W])
        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        batch = images.shape[0]
        patches = 224 // 32     # 7

        # cut H and W into (grid, patch) pairs. 
        # The axis order becomes [B, C, 7, 32, 7, 32]; no data moves, only the indexing changes.
        # 原理:把 H、W 各切成 (网格数, patch尺寸) 两段,得到 [B,C,7,32,7,32],数据不动只改分组。
        grid = images.reshape(batch, 3, patches, 32, patches, 32)


        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # reorder to [B, 7, 7, C, 32, 32].
        # Row-major grid order (grid_h then grid_w) gives left-to-right, then top-to-bottom tokens
        # 原理:把网格轴(7,7)提到像素轴之前,按行优先得到从左到右、从上到下的 patch 顺序。
        grid = grid.transpose(0, 2, 4, 1, 3, 5)     # [B, 7, 7, 3, 32, 32].


        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # 原理:把 (7,7) 折叠成 49 个 token 行,把 (C,32,32) 折叠成 3072 个特征,得到 [B,49,3072]。
        return grid.reshape(batch, patches * patches, 3 * 32 * 32)    # [B, 49, 3072]
    
    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        # 原理:调用 patchify 把图像切成 49 个 patch 向量。
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # The original patch convolution has no bias and uses [out,in] weights.
        # 原理:patch 线性投影,无偏置;patch_weight 形状 [768,3072]=[out,in],需转置。
        projected = patches @ self.patch_weight.T

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        # 原理:把单个 CLS token 沿 batch 维复制,使每张图都有各自的 CLS。
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        # 原理:沿 token 轴(axis=1)把 CLS 拼到 patch 序列之前,CLS 成为第 0 个 token。
        tokens = np.concatenate([cls, projected], axis=1)

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        # 原理:加上可学习位置编码(在 batch 维广播),让模型感知 token 的空间顺序。
        return tokens + self.position

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        # 原理:调用 embed 构建 patch/CLS 嵌入序列。
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        # 原理:进入 Transformer 前先做 pre-norm,稳定输入分布。
        x = self.pre_norm(x)

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        # 原理:依次通过 12 个 TransformerBlock;图像无因果约束,所有 token 互相可见。
        for block in self.blocks:
            x = block(x)

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        # 原理:取出第 0 个 token(CLS),作为整张图的聚合表示。
        cls = x[:, 0, :]

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # visual.proj is already [in,out], so do NOT transpose it.
        # 原理:先 post-norm,再投影到共享语义空间;visual.proj 已是 [in,out],直接乘不转置。
        output = self.post_norm(cls) @ self.projection

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        # 原理:求每个向量的 L2 范数(每行平方和再开方),用于单位化。
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        # 原理:把过小的长度钳制到 1e-12,避免除以零。
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        # 原理:除以长度完成单位化,抹去幅度只保留方向,使点积等于余弦相似度。
        return output / lengths

