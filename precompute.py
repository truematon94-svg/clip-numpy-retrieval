"""预计算图库特征，生成 features.npz，供 web 服务直接加载。

一次性把 demo_data 里 10 张演示图片的图像特征、以及它们的 caption 文本
特征用纯 NumPy CLIP 算好并落盘。Web 服务启动时只做 np.load，不再现场
跑 Transformer，从而把"第一次搜索很慢"的耗时移到构建阶段。

运行方式（在 P4-delivery 目录下）：
    python precompute.py

产物：
    webapp/features.npz
        - image_features  : [N, 512] float32，图库图片特征
        - text_features   : [N, 512] float32，caption 文本特征
        - gallery         : JSON 字符串，gallery 元信息（含 image/caption/headline/url/topic）
"""
import json
import os
import numpy as np

from clip import CLIP

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    print("加载 CLIP 模型（585MB 权重，纯 NumPy）...")
    model = CLIP()

    with open(os.path.join(BASE, "demo_data", "cases.json"), encoding="utf-8") as f:
        demo = json.load(f)
    gallery = demo["gallery"]
    image_root = os.path.join(BASE, "demo_data")

    print(f"编码 {len(gallery)} 张图库图片...")
    image_feats = np.concatenate([
        model.encode_image(os.path.join(image_root, row["image"]))
        for row in gallery
    ], axis=0).astype("float32")

    print("编码 caption 文本...")
    text_feats = np.concatenate([
        model.encode_text([row["text"] for row in gallery])
    ], axis=0).astype("float32")

    out = os.path.join(BASE, "webapp", "features.npz")
    np.savez(
        out,
        image_features=image_feats,
        text_features=text_feats,
        gallery=json.dumps(gallery, ensure_ascii=False),
    )
    print(f"完成 -> {out}")
    print(f"  image_features  shape: {image_feats.shape}")
    print(f"  text_features   shape: {text_feats.shape}")


if __name__ == "__main__":
    main()
