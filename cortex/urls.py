"""Project URL routing — delegates everything to the `core` app."""
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("core.urls")),  # all Cortex pages live in core/urls.py
]
