import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        # 原理:按 token ID 查词嵌入表,为每个 token 取出 512 维向量。
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        # 原理:加上可学习位置编码(在 batch 维广播),让模型感知 token 顺序。
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        # 原理:查词向量表得到每个 token 的 512 维向量,再加位置编码。
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        # 原理:依次通过 12 层 Transformer,文本塔用因果注意力(causal=True),
        # 每个 token 只能看到它自己和之前的 token,无法"偷看"未来。
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        # 原理:对全部输出 token 做最终 LayerNorm,稳定进入投影前的分布。
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        # 原理:EOT 是整句信息的汇聚点;找出每行第一个 EOT 的位置(最大 token ID 49407)。
        eot_positions = []
        for row in tokens:
            eot_positions.append(int(np.argmax(row == 49407)))

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        # 原理:按找到的位置取出每个样本的 EOT 向量,并堆叠成 [B,512]。
        eot = np.stack([x[i, eot_positions[i]] for i in range(x.shape[0])])

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.
        # 原理:把 EOT 向量投影到共享语义空间;text_projection 已是 [in,out],直接乘不转置。
        output = eot @ self.projection

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        # 原理:求每个向量 L2 范数(平方和再开方)。
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        # 原理:把过小长度钳制到 1e-12,避免除以零。
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        # 原理:除以长度完成单位化,抹去幅度只留方向,使点积等于余弦相似度。
        return output / lengths
