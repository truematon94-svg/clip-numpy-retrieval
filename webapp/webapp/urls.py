"""项目路由：把根路径交给 retrieval 应用处理，并托管演示图片。"""
from django.conf import settings
from django.conf.urls.static import static
from django.urls import path, include

urlpatterns = [
    path('', include('retrieval.urls')),
]

# 开发环境下，把 demo_data/images 目录映射到 /static/images/，供前端展示结果图
urlpatterns += static(
    settings.DEMO_IMAGES_URL,
    document_root=settings.DEMO_IMAGES_ROOT,
)
