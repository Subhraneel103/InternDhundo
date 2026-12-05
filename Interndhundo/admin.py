from django.contrib import admin
from .models import Application, Recommendation


@admin.register(Application)
class ApplicationAdmin(admin.ModelAdmin):
    list_display = ("full_name", "email", "user", "degree", "city", "created_at")
    search_fields = ("full_name", "email", "skills", "interested_roles", "city")
    list_filter = ("degree", "gender", "created_at")


@admin.register(Recommendation)
class RecommendationAdmin(admin.ModelAdmin):
    list_display = ("title", "application", "match_score_pct", "pipeline_mode", "created_at")
    list_filter = ("pipeline_mode", "created_at")
    search_fields = ("title", "application__full_name", "required_skills")
