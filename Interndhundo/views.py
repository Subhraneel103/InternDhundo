from django.contrib import messages
from django.contrib.auth import authenticate, login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.utils.http import url_has_allowed_host_and_scheme

from .forms import ApplicationForm, RegisterForm
from .ml_model.matcher import recommend_internships
from .models import Application, Recommendation


def _application_to_form_values(application: Application) -> dict:
    return {
        "fullName": application.full_name or "",
        "email": application.email or "",
        "phone": application.phone or "",
        "dob": application.dob.isoformat() if application.dob else "",
        "address": application.address or "",
        "gender": application.gender or "",
        "maritalStatus": application.marital_status or "",
        "nationality": application.nationality or "",
        "linkedin": application.linkedin or "",
        "fatherName": application.father_name or "",
        "motherName": application.mother_name or "",
        "religion": application.religion or "",
        "languages": application.languages or "",
        "degree": application.degree or "",
        "interestedRoles": application.interested_roles or "",
        "achievements": application.achievements or "",
        "preference": application.preference or "remote",
        "city": application.city or "",
        "experience": application.experience or "",
        "skills": application.skills or "",
    }


def _generate_and_save_recommendations(request, application: Application) -> None:
    recommendations = recommend_internships(
        application, top_n=5, user_id=request.user.id
    )
    if recommendations is None:
        messages.warning(request, "AI model not loaded. Cannot provide recommendations.")
        return

    if recommendations and recommendations[0].get("pipeline_mode") == "rate_limited":
        messages.info(
            request,
            "Daily/minute AI quota reached; showing fast local keyword matches instead.",
        )

    application.recommendations.all().delete()
    Recommendation.objects.bulk_create(
        [
            Recommendation(
                application=application,
                internship_id=item["internship_id"],
                title=item["title"],
                company=item.get("company", ""),
                location=item.get("location", ""),
                is_remote=item.get("is_remote", True),
                stipend=item.get("stipend", ""),
                apply_url=item.get("apply_url", ""),
                description=item["description"],
                required_skills=item["required_skills"],
                match_score=item["match_score"],
                match_score_pct=item["match_score_pct"],
                match_reason=item["match_reason"],
                skill_gaps=item.get("skill_gaps", []),
                pipeline_mode=item.get("pipeline_mode", "genai"),
            )
            for item in recommendations
        ]
    )


def index(request):
    return render(request, "index.html")


def health(request):
    return JsonResponse({"status": "ok"})


def login_page(request):
    if request.method == "POST":
        username = (request.POST.get("username") or "").strip()
        password = request.POST.get("password") or ""
        if not username or not password:
            messages.error(request, "Both username and password are required.")
            return render(request, "login.html", status=400)

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, f"Welcome back, {user.username}!")
            next_url = request.POST.get("next") or request.GET.get("next")
            if next_url and url_has_allowed_host_and_scheme(
                next_url, allowed_hosts={request.get_host()}
            ):
                return redirect(next_url)
            return redirect("dashboard")

        messages.error(request, "Invalid username or password.")
        return render(request, "login.html", status=401)
    return render(request, "login.html")


@login_required(login_url="login")
def dashboard(request):
    latest_application = (
        Application.objects.filter(user=request.user).order_by("-id").first()
    )
    recommendations_data = (
        list(latest_application.recommendations.all())
        if latest_application is not None
        else []
    )

    return render(
        request,
        "dashboard.html",
        {
            "recommendations": recommendations_data,
            "application": latest_application,
        },
    )


@login_required(login_url="login")
def application_page(request):
    latest_application = (
        Application.objects.filter(user=request.user).order_by("-id").first()
    )
    form_values = (
        _application_to_form_values(latest_application)
        if latest_application is not None
        else {}
    )
    return render(request, "application.html", {"form_values": form_values})


@login_required(login_url="login")
def submit_application(request):
    if request.method != "POST":
        return HttpResponse("Invalid request method", status=405)

    form = ApplicationForm(request.POST)
    if not form.is_valid():
        for field, errs in form.errors.items():
            for err in errs:
                messages.error(request, f"{field}: {err}")
        return render(
            request,
            "application.html",
            {"form": form, "form_values": request.POST},
            status=400,
        )

    latest_application = (
        Application.objects.filter(user=request.user).order_by("-id").first()
    )
    kwargs = form.to_model_kwargs()
    if latest_application is not None:
        for attr, value in kwargs.items():
            setattr(latest_application, attr, value)
        latest_application.save()
        application = latest_application
        messages.success(
            request, "Profile updated! Your AI recommendations have been refreshed."
        )
    else:
        application = Application.objects.create(user=request.user, **kwargs)
        messages.success(
            request, "Application submitted successfully! See your AI recommendations below."
        )

    _generate_and_save_recommendations(request, application)
    return redirect("dashboard")


@login_required(login_url="login")
def regenerate_recommendations(request):
    if request.method != "POST":
        return HttpResponse("Invalid request method", status=405)

    latest_application = (
        Application.objects.filter(user=request.user).order_by("-id").first()
    )
    if latest_application is None:
        messages.warning(request, "Please submit an application first.")
        return redirect("application")

    _generate_and_save_recommendations(request, latest_application)
    messages.success(request, "AI recommendations regenerated!")
    return redirect("dashboard")


def register(request):
    if request.method == "POST":
        form = RegisterForm(request.POST)
        if not form.is_valid():
            for field, errs in form.errors.items():
                for err in errs:
                    messages.error(request, err if field == "__all__" else f"{field}: {err}")
            return render(
                request,
                "register.html",
                {"form": form, "form_values": request.POST},
                status=400,
            )

        User.objects.create_user(
            username=form.cleaned_data["username"],
            email=form.cleaned_data["email"],
            password=form.cleaned_data["password"],
        )
        messages.success(request, "Account created successfully! Please log in.")
        return redirect("login")

    return render(request, "register.html")
