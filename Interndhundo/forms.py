from datetime import date

from django import forms
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password


class RegisterForm(forms.Form):
    """Validates user registration inputs including password strength."""

    username = forms.CharField(max_length=150, required=True)
    email = forms.EmailField(required=True)
    password = forms.CharField(widget=forms.PasswordInput, required=True)
    confirmPassword = forms.CharField(widget=forms.PasswordInput, required=True)

    def clean_username(self):
        username = self.cleaned_data["username"].strip()
        if User.objects.filter(username__iexact=username).exists():
            raise forms.ValidationError("Username already exists.")
        return username

    def clean_email(self):
        email = self.cleaned_data["email"].strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists.")
        return email

    def clean(self):
        cleaned = super().clean()
        password = cleaned.get("password")
        confirm = cleaned.get("confirmPassword")
        if password and confirm and password != confirm:
            self.add_error("confirmPassword", "Passwords do not match.")
        if password:
            validate_password(password)
        return cleaned


class ApplicationForm(forms.Form):
    """Validates and normalizes application submission payloads."""

    fullName = forms.CharField(max_length=255, required=True)
    email = forms.EmailField(required=True)
    phone = forms.CharField(max_length=20, required=False)
    dob = forms.DateField(required=False)
    address = forms.CharField(required=False)
    gender = forms.CharField(max_length=10, required=False)
    maritalStatus = forms.CharField(max_length=20, required=False)
    nationality = forms.CharField(max_length=50, required=False)
    linkedin = forms.URLField(required=False, assume_scheme="https")
    fatherName = forms.CharField(max_length=255, required=False)
    motherName = forms.CharField(max_length=255, required=False)
    religion = forms.CharField(max_length=50, required=False)
    languages = forms.CharField(max_length=255, required=False)
    degree = forms.CharField(max_length=255, required=False)
    interestedRoles = forms.CharField(required=False)
    achievements = forms.CharField(required=False)
    preference = forms.CharField(max_length=255, required=False)
    city = forms.CharField(max_length=100, required=False)
    experience = forms.CharField(required=False)
    skills = forms.CharField(required=False)

    def clean_dob(self):
        dob = self.cleaned_data.get("dob")
        if dob and dob > date.today():
            raise forms.ValidationError("Date of birth cannot be in the future.")
        return dob

    def to_model_kwargs(self) -> dict:
        data = self.cleaned_data
        return {
            "full_name": data["fullName"],
            "email": data["email"],
            "phone": data.get("phone") or None,
            "dob": data.get("dob"),
            "address": data.get("address") or None,
            "gender": data.get("gender") or None,
            "marital_status": data.get("maritalStatus") or None,
            "nationality": data.get("nationality") or None,
            "linkedin": data.get("linkedin") or None,
            "father_name": data.get("fatherName") or None,
            "mother_name": data.get("motherName") or None,
            "religion": data.get("religion") or None,
            "languages": data.get("languages") or None,
            "degree": data.get("degree") or None,
            "interested_roles": data.get("interestedRoles") or None,
            "achievements": data.get("achievements") or None,
            "preference": data.get("preference") or None,
            "city": data.get("city") or None,
            "experience": data.get("experience") or None,
            "skills": data.get("skills") or None,
        }
