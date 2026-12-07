from django.db import models
from django.contrib.auth.models import User

class Application(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True) # Added for user linking

    # ... all your other fields ...
    full_name = models.CharField(max_length=255)
    email = models.EmailField()
    phone = models.CharField(max_length=20, blank=True, null=True)
    dob = models.DateField(blank=True, null=True)
    address = models.TextField(blank=True, null=True)
    gender = models.CharField(max_length=10, blank=True, null=True)
    marital_status = models.CharField(max_length=20, blank=True, null=True)
    nationality = models.CharField(max_length=50, blank=True, null=True)
    linkedin = models.URLField(blank=True, null=True)
    father_name = models.CharField(max_length=255, blank=True, null=True)
    mother_name = models.CharField(max_length=255, blank=True, null=True)
    religion = models.CharField(max_length=50, blank=True, null=True)
    languages = models.CharField(max_length=255, blank=True, null=True)
    degree = models.CharField(max_length=255, blank=True, null=True)
    interested_roles = models.TextField(blank=True, null=True)
    achievements = models.TextField(blank=True, null=True)
    preference = models.CharField(max_length=255, blank=True, null=True)
    city = models.CharField(max_length=100, blank=True, null=True)
    experience = models.TextField(blank=True, null=True)
    skills = models.TextField(blank=True, null=True) # Renamed from 'skillsets' to 'skills' to match your form
    profile_hash = models.CharField(max_length=64, blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Application by {self.full_name} ({self.user.username if self.user else 'Guest'})"


class Internship(models.Model):
    external_id = models.IntegerField(unique=True)
    title = models.CharField(max_length=255)
    company = models.CharField(max_length=255, blank=True, default="")
    location = models.CharField(max_length=150, blank=True, default="Remote")
    is_remote = models.BooleanField(default=True)
    stipend = models.CharField(max_length=100, blank=True, default="")
    duration = models.CharField(max_length=100, blank=True, default="")
    required_skills = models.TextField(blank=True, default="")
    description = models.TextField(blank=True, default="")
    apply_url = models.URLField(blank=True, default="")
    source = models.CharField(max_length=64, blank=True, default="catalog")
    is_active = models.BooleanField(default=True)
    posted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-posted_at", "external_id"]

    def __str__(self):
        company_part = f" at {self.company}" if self.company else ""
        return f"{self.title}{company_part} ({self.location})"


class Recommendation(models.Model):
    application = models.ForeignKey(
        Application, on_delete=models.CASCADE, related_name="recommendations"
    )
    internship_id = models.IntegerField()
    title = models.CharField(max_length=255)
    company = models.CharField(max_length=255, blank=True, default="")
    location = models.CharField(max_length=150, blank=True, default="")
    is_remote = models.BooleanField(default=True)
    stipend = models.CharField(max_length=100, blank=True, default="")
    apply_url = models.URLField(blank=True, default="")
    description = models.TextField(blank=True)
    required_skills = models.TextField(blank=True)
    match_score = models.FloatField(default=0.0)
    match_score_pct = models.IntegerField(default=0)
    match_reason = models.TextField(blank=True)
    skill_gaps = models.JSONField(default=list, blank=True)
    pipeline_mode = models.CharField(max_length=32, default="genai")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-match_score", "id"]

    def __str__(self):
        return f"{self.title} ({self.match_score_pct}%) for {self.application.full_name}"


class InternshipTracker(models.Model):
    STATUS_CHOICES = [
        ("saved", "Saved"),
        ("applied", "Applied"),
        ("interviewing", "Interviewing"),
        ("offer", "Offer"),
        ("rejected", "Rejected"),
    ]

    user = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="tracked_internships"
    )
    internship = models.ForeignKey(
        Internship, on_delete=models.SET_NULL, null=True, blank=True
    )
    external_id = models.IntegerField()
    title = models.CharField(max_length=255)
    company = models.CharField(max_length=255, blank=True, default="")
    location = models.CharField(max_length=150, blank=True, default="")
    apply_url = models.URLField(blank=True, default="")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="saved")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["user", "external_id"], name="unique_user_internship_track"
            )
        ]

    def __str__(self):
        return f"{self.user.username}: {self.title} [{self.status}]"