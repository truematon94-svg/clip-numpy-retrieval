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

# 演示图片目录（demo_data/images），开发时通过 /static/images/ 访问
DEMO_IMAGES_URL = '/static/images/'
DEMO_IMAGES_ROOT = BASE_DIR / 'demo_data' / 'images'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
