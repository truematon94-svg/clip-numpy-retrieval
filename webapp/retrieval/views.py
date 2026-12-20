"""图文检索的视图函数。

复用项目四学生包里的模型代码（clip.py 等 7 个文件），它们位于本
webapp 目录的上一级。这里把上一级目录加入 sys.path，从而直接 import
已经填写完成的 CLIP 类，检索逻辑与命令行 test.py 完全一致、未做改动。

性能设计：图库（10 张演示图）的图像特征与 caption 文本特征由
precompute.py 提前算好、存成 webapp/features.npz。服务启动时一次性
np.load 进内存，检索只做点积，避免每次现场跑 Transformer。
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

# 模型代码在 webapp/ 的上一级目录（P4-delivery 根目录）
_BASE = Path(__file__).resolve().parent.parent.parent
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

from clip import CLIP  # noqa: E402

# 全局缓存：进程启动后加载一次，检索时复用
_MODEL = None
_GALLERY = None
_IMAGE_FEATURES = None
_TEXT_FEATURES = None
_IMAGE_ROOT = None
_FEATURES_PATH = Path(__file__).resolve().parent.parent / 'features.npz'


def _load():
    """加载预计算特征与模型（幂等，只执行一次）。"""
    global _MODEL, _GALLERY, _IMAGE_FEATURES, _TEXT_FEATURES, _IMAGE_ROOT
    if _MODEL is not None:
        return

    _IMAGE_ROOT = _BASE / 'demo_data'

    # 1) 加载预计算的图库特征（不跑模型，几乎瞬时）
    if _FEATURES_PATH.exists():
        with np.load(_FEATURES_PATH, allow_pickle=False) as data:
            _IMAGE_FEATURES = data['image_features'].astype('float32')
            _TEXT_FEATURES = data['text_features'].astype('float32')
            _GALLERY = json.loads(str(data['gallery']))
    else:
        # 兜底：特征文件缺失时回退到现场计算
        _MODEL = CLIP()
        with (_BASE / 'demo_data/cases.json').open(encoding='utf-8') as f:
            demo = json.load(f)
        _GALLERY = demo['gallery']
        _IMAGE_FEATURES = np.concatenate([
            _MODEL.encode_image(_IMAGE_ROOT / row['image']) for row in _GALLERY
        ], axis=0)
        _TEXT_FEATURES = _MODEL.encode_text([row['text'] for row in _GALLERY])

    # 2) 模型实例用于编码"查询文本"和"上传图片"
    if _MODEL is None:
        _MODEL = CLIP()


def _format_results(results, kind):
    """把检索结果整理成前端可展示的字典列表。"""
    out = []
    for r in results:
        out.append({
            'score': round(r['score'], 4),
            'image': r['image'],
            'caption': r['caption'],
            'headline': r['headline'],
            'url': r['url'],
            'topic': r.get('topic', ''),
        })
    return out


def index(request):
    """首页：展示检索界面。"""
    return render(request, 'retrieval/index.html')


@csrf_exempt
def search_text(request):
    """文搜图：POST 一个 query 文本，返回最匹配的图片列表。"""
    _load()
    query = request.POST.get('query', '').strip()
    if not query:
        return JsonResponse({'error': '请输入要搜索的文字'}, status=400)
    scores = _MODEL.similarity(_IMAGE_FEATURES, _MODEL.encode_text(query))[:, 0]
    top = _MODEL.rank(scores)[:5]
    results = [_gallery_item(int(i), float(scores[i])) for i in top]
    return JsonResponse({'results': results})


@csrf_exempt
def search_image(request):
    """图搜文：POST 上传一张图片，返回最匹配的 caption 列表。"""
    _load()
    image = request.FILES.get('image')
    if image is None:
        return JsonResponse({'error': '请先上传一张图片'}, status=400)
    tmp = _BASE / 'demo_data' / ('_upload_' + image.name)
    with open(tmp, 'wb') as f:
        for chunk in image.chunks():
            f.write(chunk)
    try:
        vec = _MODEL.encode_image(tmp)
        scores = _MODEL.similarity(vec, _TEXT_FEATURES)[0]
        top = _MODEL.rank(scores)[:5]
        results = [_gallery_item(int(i), float(scores[i])) for i in top]
        return JsonResponse({'results': results})
    finally:
        if tmp.exists():
            tmp.unlink()


def _gallery_item(index, score):
    """按 gallery 下标构造一条结果字典。"""
    row = _GALLERY[index]
    return {
        'score': round(score, 4),
        'image': str(_IMAGE_ROOT / row['image']),
        'caption': row['caption'],
        'headline': row['headline'],
        'url': row['url'],
        'topic': row.get('topic', ''),
    }
