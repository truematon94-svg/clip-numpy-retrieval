"""retrieval 应用的路由。"""
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('search-text/', views.search_text, name='search_text'),
    path('search-image/', views.search_image, name='search_image'),
]
