"""项目路由：把根路径交给 retrieval 应用处理。"""
from django.urls import path, include

urlpatterns = [
    path('', include('retrieval.urls')),
]
