from django.contrib import admin
from django.urls import path
from django.views.generic import RedirectView
from ninja import NinjaAPI
from apps.core.api import router as core_router
from django.conf import settings
from django.conf.urls.static import static

# Initialize the main API engine
api = NinjaAPI(title="Enterprise Agentic Data Analyst MVP")

# Mount your core sub-router
api.add_router("/core/", core_router)

urlpatterns = [
    path('', RedirectView.as_view(url='/api/', permanent=False)),
    path('api/', RedirectView.as_view(url='/api/docs', permanent=False)),
    path('admin/', admin.site.urls),
    path('api/', api.urls),  # All API routes now live under /api/
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)