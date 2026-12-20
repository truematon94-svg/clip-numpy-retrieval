import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        # 原理:转置文本向量,使 [N,512] x [512,M] 的矩阵乘可行,得到 [N,M]。
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # 原理:图/文向量都已单位化,点积即余弦相似度,得到 [N,M] 的相似度矩阵。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # 原理:用 self.similarity 算 batch 内所有图-文配对的余弦相似度,得到 [B,B]。
        logits = self.similarity(images, texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        # 原理:logit_scale 是学到的"温度倒数"的对数,取指数得到放大系数 scale。
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # 原理:乘以温度倒数(scale)锐化相似度差异,得到最终 logits。
        logits = logits * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        # 原理:两个方向各算一遍——图->文用 logits,文->图用 logits.T;对角线是正确配对。
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            # 原理:softmax 前减行最大值,提升数值稳定性。
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # 原理:对平移后的 logits 取指数并沿候选维求和,得到每行的归一化分母。
            exp_shifted = np.exp(shifted)
            sums = exp_shifted.sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # 原理:交叉熵 = log(sum) - 正确配对的 logit(对角线元素)。
            correct_logits = shifted[np.arange(direction.shape[0]), np.arange(direction.shape[0])]
            row_losses = np.log(sums) - correct_logits

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 原理:对该方向的各行损失取平均。
            losses.append(row_losses.mean())

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 原理:两个方向(图->文、文->图)损失取平均,得到对称 CLIP 损失并转成 Python 标量。
        return float(np.mean(losses))

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        # 原理:生成候选索引序列 [0,1,...,N-1]。
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        # 原理:按分数降序对索引排序(分数相同保持原顺序),得到从最相关到最不相关的排名。
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        # 原理:返回 int64 索引数组;order[:k] 即 Top-k。
        return np.array(order, dtype='int64')
