from django.contrib import admin
from .models import Application, Internship, InternshipTracker, Recommendation


@admin.register(InternshipTracker)
class InternshipTrackerAdmin(admin.ModelAdmin):
    list_display = ("user", "title", "company", "status", "updated_at")
    list_filter = ("status", "updated_at")
    search_fields = ("user__username", "title", "company")


@admin.register(Internship)
class InternshipAdmin(admin.ModelAdmin):
    list_display = ("external_id", "title", "company", "location", "is_remote", "stipend", "is_active")
    list_filter = ("is_remote", "is_active", "source")
    search_fields = ("title", "company", "location", "required_skills")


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
