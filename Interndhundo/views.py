import hashlib
import json

from asgiref.sync import sync_to_async
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.paginator import Paginator
from django.db.models import Q
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.utils.http import url_has_allowed_host_and_scheme

from .clerk_auth import get_clerk_frontend_api, sync_django_user, verify_clerk_token
from .forms import ApplicationForm, RegisterForm
from .ml_model.matcher import (
    _load_catalog,
    recommend_internships,
    recommend_internships_async,
)
from .ml_model.resume_parser import RateLimitExceededError, parse_resume_pdf
from .models import Application, Internship, InternshipTracker, Recommendation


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


def compute_profile_hash(application: Application) -> str:
    payload = {
        "degree": (application.degree or "").strip().lower(),
        "interested_roles": (application.interested_roles or "").strip().lower(),
        "skills": (application.skills or "").strip().lower(),
        "experience": (application.experience or "").strip().lower(),
        "achievements": (application.achievements or "").strip().lower(),
        "preference": (application.preference or "").strip().lower(),
        "city": (application.city or "").strip().lower(),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _persist_recommendations(
    application: Application, recommendations: list[dict], new_hash: str
) -> None:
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
    application.profile_hash = new_hash
    application.save(update_fields=["profile_hash"])


def _generate_and_save_recommendations(
    request, application: Application, force: bool = False
) -> None:
    new_hash = compute_profile_hash(application)
    if (
        not force
        and application.profile_hash == new_hash
        and application.recommendations.exists()
    ):
        messages.info(
            request,
            "Matching profile unchanged — showing your cached recommendations.",
        )
        return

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

    _persist_recommendations(application, recommendations, new_hash)


def index(request):
    return render(request, "index.html")


def health(request):
    return JsonResponse({"status": "ok"})


def _clerk_context() -> dict:
    return {
        "clerk_publishable_key": getattr(settings, "CLERK_PUBLISHABLE_KEY", ""),
        "clerk_frontend_api": get_clerk_frontend_api(),
    }


def login_page(request):
    if request.method == "POST":
        username = (request.POST.get("username") or "").strip()
        password = request.POST.get("password") or ""
        if not username or not password:
            messages.error(request, "Both username and password are required.")
            return render(request, "login.html", _clerk_context(), status=400)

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
        return render(request, "login.html", _clerk_context(), status=401)
    return render(request, "login.html", _clerk_context())


def clerk_callback(request):
    """Verify a Clerk session JWT and log the corresponding Django user in."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed."}, status=405)

    try:
        body = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    token = (body.get("token") or "").strip()
    if not token:
        return JsonResponse({"error": "Missing Clerk token."}, status=400)

    try:
        claims = verify_clerk_token(token)
        user = sync_django_user(claims)
    except RuntimeError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except Exception:
        return JsonResponse({"error": "Invalid or expired Clerk session."}, status=401)

    login(request, user)
    next_url = body.get("next") or ""
    if not next_url or not url_has_allowed_host_and_scheme(
        next_url, allowed_hosts={request.get_host()}
    ):
        next_url = "/dashboard/"

    return JsonResponse({"status": "ok", "redirect": next_url})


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
    tracked_list = list(InternshipTracker.objects.filter(user=request.user))
    tracked_statuses = {item.external_id: item.status for item in tracked_list}
    for rec in recommendations_data:
        rec.tracked_status = tracked_statuses.get(rec.internship_id, "")

    return render(
        request,
        "dashboard.html",
        {
            "recommendations": recommendations_data,
            "application": latest_application,
            "tracked_internships": tracked_list,
            **_clerk_context(),
        },
    )


@login_required(login_url="login")
def browse_internships(request):
    query = (request.GET.get("q") or "").strip()
    remote_only = request.GET.get("remote") == "1"
    city = (request.GET.get("city") or "").strip()

    qs = Internship.objects.filter(is_active=True)
    if qs.exists():
        if query:
            qs = qs.filter(
                Q(title__icontains=query)
                | Q(company__icontains=query)
                | Q(required_skills__icontains=query)
                | Q(description__icontains=query)
            )
        if remote_only:
            qs = qs.filter(is_remote=True)
        if city:
            qs = qs.filter(location__icontains=city)
        items = list(qs)
    else:
        # Fallback to CSV catalog if DB table has not been seeded yet
        loaded = _load_catalog()
        items = []
        if loaded is not None:
            catalog_df = loaded[0]
            for _, row in catalog_df.iterrows():
                title = str(row.get("title", ""))
                company = str(row.get("company", ""))
                skills = str(row.get("required_skills", ""))
                desc = str(row.get("description", ""))
                location = str(row.get("location", "Remote"))
                is_remote = bool(row.get("is_remote", True))
                if query and query.lower() not in f"{title} {company} {skills} {desc}".lower():
                    continue
                if remote_only and not is_remote:
                    continue
                if city and city.lower() not in location.lower():
                    continue
                items.append(
                    {
                        "external_id": int(row["internship_id"]),
                        "title": title,
                        "company": company,
                        "location": location,
                        "is_remote": is_remote,
                        "stipend": str(row.get("stipend", "")),
                        "required_skills": skills,
                        "description": desc,
                        "apply_url": str(row.get("apply_url", "")),
                    }
                )

    paginator = Paginator(items, 12)
    page_obj = paginator.get_page(request.GET.get("page"))
    tracked_statuses = dict(
        InternshipTracker.objects.filter(user=request.user).values_list(
            "external_id", "status"
        )
    )
    for item in page_obj:
        ext_id = item["external_id"] if isinstance(item, dict) else item.external_id
        status = tracked_statuses.get(ext_id, "")
        if isinstance(item, dict):
            item["tracked_status"] = status
        else:
            item.tracked_status = status

    return render(
        request,
        "internships.html",
        {
            "page_obj": page_obj,
            "query": query,
            "remote_only": remote_only,
            "city": city,
        },
    )


@login_required(login_url="login")
def track_internship(request, external_id: int):
    if request.method != "POST":
        return HttpResponse("Invalid request method", status=405)

    action = (request.POST.get("status") or "saved").strip().lower()
    next_url = request.POST.get("next") or ""
    if not next_url or not url_has_allowed_host_and_scheme(
        next_url, allowed_hosts={request.get_host()}
    ):
        next_url = "dashboard"

    if action == "remove":
        InternshipTracker.objects.filter(
            user=request.user, external_id=external_id
        ).delete()
        messages.info(request, "Removed internship from your tracker.")
        return redirect(next_url)

    valid_statuses = {choice[0] for choice in InternshipTracker.STATUS_CHOICES}
    if action not in valid_statuses:
        action = "saved"

    internship_obj = Internship.objects.filter(external_id=external_id).first()
    title = (request.POST.get("title") or (internship_obj.title if internship_obj else "")).strip()
    company = (request.POST.get("company") or (internship_obj.company if internship_obj else "")).strip()
    location = (request.POST.get("location") or (internship_obj.location if internship_obj else "")).strip()
    apply_url = (request.POST.get("apply_url") or (internship_obj.apply_url if internship_obj else "")).strip()

    if not title:
        messages.error(request, "Could not identify internship to track.")
        return redirect(next_url)

    InternshipTracker.objects.update_or_create(
        user=request.user,
        external_id=external_id,
        defaults={
            "internship": internship_obj,
            "title": title,
            "company": company,
            "location": location,
            "apply_url": apply_url,
            "status": action,
        },
    )
    messages.success(request, f"Marked '{title}' as {action.title()}.")
    return redirect(next_url)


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
def parse_resume(request):
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed."}, status=405)

    uploaded = request.FILES.get("resume")
    if uploaded is None:
        return JsonResponse({"error": "Please select a PDF resume file."}, status=400)

    filename = (uploaded.name or "").lower()
    if not filename.endswith(".pdf"):
        return JsonResponse({"error": "Only PDF files (.pdf) are supported."}, status=400)

    try:
        fields = parse_resume_pdf(uploaded, user_id=request.user.id)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except RateLimitExceededError as exc:
        return JsonResponse({"error": str(exc)}, status=429)
    except RuntimeError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except Exception:
        return JsonResponse(
            {"error": "Could not parse resume right now. Please fill fields manually."},
            status=500,
        )

    return JsonResponse({"fields": fields})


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

    _generate_and_save_recommendations(request, latest_application, force=True)
    messages.success(request, "AI recommendations regenerated!")
    return redirect("dashboard")


async def generate_recommendations_async(request):
    """Non-blocking ASGI endpoint for regenerating AI recommendations."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed."}, status=405)

    user_id = await sync_to_async(
        lambda: request.user.id if request.user.is_authenticated else None
    )()
    if user_id is None:
        return JsonResponse({"error": "Authentication required."}, status=401)

    latest_application = await sync_to_async(
        lambda: Application.objects.filter(user_id=user_id).order_by("-id").first()
    )()
    if latest_application is None:
        return JsonResponse({"error": "Please submit an application first."}, status=400)

    recommendations = await recommend_internships_async(
        latest_application, top_n=5, user_id=user_id
    )
    if recommendations is None:
        return JsonResponse({"error": "AI model catalog unavailable."}, status=503)

    new_hash = compute_profile_hash(latest_application)
    await sync_to_async(_persist_recommendations)(
        latest_application, recommendations, new_hash
    )
    mode = recommendations[0].get("pipeline_mode", "genai") if recommendations else "none"
    return JsonResponse(
        {"status": "ok", "count": len(recommendations), "pipeline_mode": mode}
    )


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
                {"form": form, "form_values": request.POST, **_clerk_context()},
                status=400,
            )

        User.objects.create_user(
            username=form.cleaned_data["username"],
            email=form.cleaned_data["email"],
            password=form.cleaned_data["password"],
        )
        messages.success(request, "Account created successfully! Please log in.")
        return redirect("login")

    return render(request, "register.html", _clerk_context())
