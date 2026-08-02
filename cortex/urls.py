"""Project URL routing — delegates everything to the `core` app."""
from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("core.urls")),  # all Cortex pages live in core/urls.py
]

# In development, let Django serve uploaded files (images, PDFs) from MEDIA_ROOT.
# In production a real web server would do this instead.
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
