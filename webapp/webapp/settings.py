"""Django 项目配置。图文检索 Web 应用。"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-clip-retrieval-demo-key'

DEBUG = True

ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.staticfiles',
    'retrieval',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
]

ROOT_URLCONF = 'webapp.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
            ],
        },
    },
]

WSGI_APPLICATION = 'webapp.wsgi.application'

# 本应用只做检索演示，不涉及数据库
DATABASES = {}

STATIC_URL = '/static/'

# 演示图片目录：demo_data 位于 webapp 的上一级（P4-delivery 根目录）。
# 把它加入 STATICFILES_DIRS，则 /static/images/<文件名> 会映射到
# demo_data/images/<文件名>，前端展示检索结果图即可正常加载。
STATICFILES_DIRS = [
    BASE_DIR.parent / 'demo_data',
]

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
