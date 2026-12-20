# P4：NumPy 图文编码与检索（CLIP ViT-B-32 复现）

用纯 NumPy（不使用深度学习框架、不使用 GPU）复现真实 OpenCLIP ViT-B-32 的图像编码、文本编码、图文相似度与对称对比损失，完成一个可端到端运行的图文双向检索系统。模型输出与官方微调权重（教师 FP32 参考）在数值上严格一致。

> 本项目为课程项目四（Final Project）。全部 45 处练习空位（TODO-01 至 TODO-09）均已填写完成，通过完整检查（10/10 检索案例命中）。

---

## 1. 项目结构

```
project4-multimodal-student/
├── image_encoder.py       # 图像编码器（ViT-B-32：patchify、多头注意力、Transformer、CLS 读出）
├── text_encoder.py        # 文本编码器（因果注意力、EOT 池化）
├── clip.py                # 余弦相似度 + 对称对比损失（InfoNCE）
├── preprocess_image.py    # 图像预处理（224×224 归一化）
├── preprocess_text.py     # 文本预处理（BPE 分词，77 token）
├── helpers.py             # P1 数值辅助代码
├── test.py                # 检查 / 检索 / 交互入口
├── precompute.py          # 预计算图库特征（生成 webapp/features.npz）
├── openclip.npz           # 完整微调权重（图像 + 文本参数 + BPE merges）
├── data.csv               # 原始 20,000 条记录
├── demo_data/             # 10 条演示案例（图片 + 数据 + 教师参考特征）
├── webapp/                # Django 图文检索 Web 应用
│   ├── manage.py          # Django 管理入口
│   ├── features.npz       # 预计算的图库图像/文本特征（Web 启动加速）
│   ├── webapp/            # 项目配置（settings / urls / wsgi）
│   └── retrieval/         # 检索应用（views / urls / templates）
├── requirements.txt       # 依赖：numpy、Pillow、django
└── README.md
```

**待填写的 45 处空位分布：**

| 练习 | 文件 · 方法 | 空位 | 内容 |
| --- | --- | ---: | --- |
| TODO-01 | `image_encoder.py` · `ImageEncoder.patchify` | 3 | Patch 分块与轴顺序 |
| TODO-02 | `image_encoder.py` · `MultiHeadAttention.split_heads` | 2 | 多头拆分 |
| TODO-03 | `image_encoder.py` · `MultiHeadAttention.__call__` | 11 | Q/K/V、注意力分数与输出 |
| TODO-04 | `image_encoder.py` · `TransformerBlock.__call__` | 8 | Norm、MLP 与两次残差 |
| TODO-05 | `image_encoder.py` · `ImageEncoder.embed` | 3 | Patch 投影、CLS 与位置 |
| TODO-06 | `image_encoder.py` · `ImageEncoder.__call__` | 7 | 图像编码与单位化 |
| TODO-07 | `text_encoder.py` · `TextEncoder.__call__` | 4 | 因果文本编码与 EOT 池化 |
| TODO-08 | `clip.py` · `CLIP.similarity` | 1 | 图文相似度 |
| TODO-09 | `clip.py` · `CLIP.contrastive_loss` | 6 | 对称 CLIP 目标函数 |

每一处空位均保留了原始英文 `# Step N` 题示，并在实现前补充了中文原理注释。

---

## 2. 环境与运行

使用 Python 3.9 或更新版本，仅需 NumPy 和 Pillow，无需 GPU。

```bash
# 1. 安装依赖
python -m pip install -r requirements.txt

# 2. 完整检查（须 10/10 PASS）
python -B test.py --check

# 3. 文搜图
python -B test.py --text "a person riding a bicycle"

# 4. 图搜文
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 5. 交互式检索（输入 q 退出）
python -B test.py --interactive

# 6. 导出结果到 results/ 目录
python -B test.py --text "a basketball player" --output results
```

- 文搜图返回最佳图片路径；图搜文返回最佳 caption 与 headline。
- 全部运行使用本地文件，无需联网。

### 2.1 启动 Web 检索应用（Django）

在命令行之外，项目还提供了一个网页版图文检索界面，把上面的检索能力封装成可交互的网页应用：

```bash
# 0. 确认权重文件 openclip.npz 位于仓库根目录（见第 6 节）

# 1. 安装依赖（含 Django）
python -m pip install -r requirements.txt

# 2. 进入 webapp 目录，启动开发服务器
cd webapp
python manage.py runserver 127.0.0.1:8000

# 3. 浏览器打开 http://127.0.0.1:8000
```

打开后：

- **文搜图**：在输入框输入一段文字，点击「搜索」，返回最匹配的 5 张图片及相似度分数；
- **图搜文**：上传一张图片，点击「搜索」，返回最匹配的 5 条标题（caption）与说明（headline）。

Web 应用复用同一套模型代码（`clip.py` 等 7 个文件），检索逻辑与命令行入口完全一致，未做改动。

#### 关于启动速度（预计算特征）

Web 应用在**首次搜索**时不再现场遍历 10 张图跑 Transformer。图库的图像特征与 caption 文本特征已由 `precompute.py` 提前算好、存成 `webapp/features.npz`（约 74 KB），服务启动时一次性读入内存，检索只做向量点积。

- 若你**替换了 `demo_data` 里的图片或 caption**，需要重新生成特征文件：
  ```bash
  python precompute.py
  ```
- 若 `webapp/features.npz` 缺失，`views.py` 会自动回退到现场计算（首次搜索会稍慢，但结果一致）。

---

## 3. 检查结果

运行 `python -B test.py --check` 输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.292e-05
T2I-01 PASS ... T2I-05 PASS
I2T-01 PASS ... I2T-05 PASS
Passed 10/10 curated examples
```

- 图像 / 文本特征与教师 FP32 参考一致（容差 rtol=5e-4, atol=5e-5）
- 对称 CLIP 损失为有限非负值（1.292e-05）
- 10 个精选案例（5 个文搜图 + 5 个图搜文）全部命中

---

## 4. 模型规格

- 图像输入 `[B,3,224,224]`，文本输入 `[B,77]`；图像与文本各输出归一化的 `[B,512]` 向量
- 图像塔：12 层 Transformer，宽度 768，12 头（每头 64 维）
- 文本塔：12 层 Transformer，宽度 512，8 头（每头 64 维），因果注意力 + EOT 池化
- 相似度：归一化点积（余弦相似度）；损失：对称 InfoNCE（图→文 + 文→图）

---

## 5. 个人贡献

45 处空位全部独立填写，主要技术处理包括：

1. **轴变换**：`patchify` 先用 `reshape` 拆出网格轴与像素轴，再 `transpose` 把网格轴前置，最后 flatten；
2. **权重排列约定**：OpenCLIP 线性层权重为 `[out,in]`，做矩阵乘需 `x @ weight.T`；而 `visual.proj`、`text_projection` 已是 `[in,out]`，不做转置；
3. **数值稳定性**：softmax 前减行最大值防溢出；向量长度低于 1e-12 时 clamp 再除，避免除零；
4. **因果掩码**：文本塔 softmax 前把注意力矩阵上三角置 -1e9，屏蔽未来 token。

---

## 6. 关于权重文件

`openclip.npz`（约 585 MB）为完整微调权重（图像塔 + 文本塔 + BPE merges），是模型运行所必需的。由于超出 GitHub 单文件 100 MB 限制，**本仓库不直接托管该文件**。

拿到本仓库后，按以下任一方式取得权重，放到仓库根目录（与 `clip.py` 同级）即可运行：

1. **从课程/助教处获取**：`openclip.npz` 由课程统一分发，直接拷贝到本目录；
2. **使用 Git LFS 自行管理**（若你有该文件）：
   ```bash
   git lfs install
   git lfs track "*.npz"
   git add .gitattributes openclip.npz
   git commit -m "add model weights via LFS"
   git push
   ```

权重文件已加入 `.gitignore`，不会被普通 `git add .` 提交。放置后运行 `python -B test.py --check` 即可验证（应得到 10/10 PASS）。
