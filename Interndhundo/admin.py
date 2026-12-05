from django.contrib import admin
from .models import Application


@admin.register(Application)
class ApplicationAdmin(admin.ModelAdmin):
    list_display = ("full_name", "email", "user", "degree", "city", "created_at")
    search_fields = ("full_name", "email", "skills", "interested_roles", "city")
    list_filter = ("degree", "gender", "created_at")
