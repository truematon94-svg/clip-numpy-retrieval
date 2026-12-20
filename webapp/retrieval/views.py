"""图文检索的视图函数。

复用项目四学生包里的模型代码（clip.py 等 7 个文件），它们位于本
webapp 目录的上一级。这里把上一级目录加入 sys.path，从而直接 import
已经填写完成的 CLIP 类，检索逻辑与命令行 test.py 完全一致、未做改动。
"""
import os
import sys
from pathlib import Path

from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

# 模型代码在 webapp/ 的上一级目录（P4-delivery 根目录）
_BASE = Path(__file__).resolve().parent.parent.parent
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

from clip import CLIP  # noqa: E402

# 全局只加载一次模型（权重文件较大，避免每个请求重复加载）
_MODEL = None
_GALLERY = None
_IMAGE_FEATURES = None
_TEXT_FEATURES = None
_IMAGE_ROOT = None


def _get_model():
    """惰性加载：首次请求时加载模型，并预计算图库的特征。"""
    global _MODEL, _GALLERY, _IMAGE_FEATURES, _TEXT_FEATURES, _IMAGE_ROOT
    if _MODEL is None:
        import json
        import numpy as np
        _MODEL = CLIP()
        _IMAGE_ROOT = _BASE / 'demo_data'
        # 读取 10 张演示图片的 caption 定义
        with (_BASE / 'demo_data/cases.json').open(encoding='utf-8') as f:
            demo = json.load(f)
        _GALLERY = demo['gallery']
        # 预计算图库中所有图片与文本的特征向量，检索时只做点积
        _IMAGE_FEATURES = np.concatenate([
            _MODEL.encode_image(_IMAGE_ROOT / row['image']) for row in _GALLERY
        ])
        _TEXT_FEATURES = _MODEL.encode_text([row['text'] for row in _GALLERY])
    return _MODEL


def _format_results(results, kind):
    """把检索结果整理成前端可展示的字典列表。"""
    out = []
    for r in results:
        # 图片以相对 demo_data 的路径展示，便于前端用 /static/ 访问
        rel = r['image']
        out.append({
            'score': round(r['score'], 4),
            'image': rel,
            'caption': r['caption'],
            'headline': r['headline'],
            'url': r['url'],
        })
    return out


def index(request):
    """首页：展示检索界面。"""
    return render(request, 'retrieval/index.html')


@csrf_exempt
def search_text(request):
    """文搜图：POST 一个 query 文本，返回最匹配的图片列表。"""
    _get_model()
    import numpy as np
    query = request.POST.get('query', '').strip()
    if not query:
        return JsonResponse({'error': '请输入要搜索的文字'}, status=400)
    # 用模型编码查询文本，与图库图片特征做点积，再排序
    scores = _MODEL.similarity(_IMAGE_FEATURES, _MODEL.encode_text(query))[:, 0]
    top = _MODEL.rank(scores)[:5]
    results = [dict(
        score=float(scores[i]),
        image=str(_IMAGE_ROOT / _GALLERY[int(i)]['image']),
        caption=_GALLERY[int(i)]['caption'],
        headline=_GALLERY[int(i)]['headline'],
        url=_GALLERY[int(i)]['url'],
    ) for i in top]
    return JsonResponse({'results': _format_results(results, 'text')})


@csrf_exempt
def search_image(request):
    """图搜文：POST 上传一张图片，返回最匹配的 caption 列表。"""
    _get_model()
    import numpy as np
    image = request.FILES.get('image')
    if image is None:
        return JsonResponse({'error': '请先上传一张图片'}, status=400)
    # 上传的图片先存到临时文件，再用模型编码
    tmp = _BASE / 'demo_data' / ('_upload_' + image.name)
    with open(tmp, 'wb') as f:
        for chunk in image.chunks():
            f.write(chunk)
    try:
        vec = _MODEL.encode_image(tmp)
        scores = _MODEL.similarity(vec, _TEXT_FEATURES)[0]
        top = _MODEL.rank(scores)[:5]
        results = [dict(
            score=float(scores[i]),
            image=str(_IMAGE_ROOT / _GALLERY[int(i)]['image']),
            caption=_GALLERY[int(i)]['caption'],
            headline=_GALLERY[int(i)]['headline'],
            url=_GALLERY[int(i)]['url'],
        ) for i in top]
        return JsonResponse({'results': _format_results(results, 'image')})
    finally:
        if tmp.exists():
            tmp.unlink()
