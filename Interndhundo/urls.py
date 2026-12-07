from django.urls import path
from django.views.generic import RedirectView

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("health/", views.health, name="health"),
    path("login/", views.login_page, name="login"),
    path("auth/clerk/callback/", views.clerk_callback, name="clerk_callback"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("application/", views.application_page, name="application"),
    path("application/parse-resume/", views.parse_resume, name="parse_resume"),
    path("register/", views.register, name="register"),
    path("submit-application/", views.submit_application, name="submit_application"),
    path(
        "regenerate-recommendations/",
        views.regenerate_recommendations,
        name="regenerate_recommendations",
    ),
    path(
        "recommendations/generate/",
        views.generate_recommendations_async,
        name="generate_recommendations_async",
    ),
    path("internships/", views.browse_internships, name="browse_internships"),
    path(
        "internships/<int:external_id>/track/",
        views.track_internship,
        name="track_internship",
    ),
    # Legacy static-export path redirects
    path("Pages/login.html", RedirectView.as_view(pattern_name="login", permanent=False)),
    path("Pages/dashboard.html", RedirectView.as_view(pattern_name="dashboard", permanent=False)),
    path("Pages/application.html", RedirectView.as_view(pattern_name="application", permanent=False)),
    path("Pages/register.html", RedirectView.as_view(pattern_name="register", permanent=False)),
]
