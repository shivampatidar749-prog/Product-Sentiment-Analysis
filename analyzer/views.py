import json

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods, require_POST

from .forms import ReviewForm
from .ml_model import get_evaluation_summary, predict_sentiment


@require_http_methods(["GET", "POST"])
def home(request: HttpRequest) -> HttpResponse:
    """Render the sentiment analyzer page and handle review submissions."""
    prediction = None

    if request.method == "POST":
        form = ReviewForm(request.POST)
        if form.is_valid():
            prediction = predict_sentiment(form.cleaned_data["review"])
    else:
        form = ReviewForm()

    context = {
        "form": form,
        "prediction": prediction,
        "evaluation": get_evaluation_summary(),
    }
    return render(request, "analyzer/index.html", context)


@require_POST
def predict_api(request: HttpRequest) -> JsonResponse:
    """JSON endpoint to predict sentiment for a submitted product review."""
    review = ""
    if request.content_type == "application/json":
        try:
            payload = json.loads(request.body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return JsonResponse({"error": "Invalid JSON payload."}, status=400)
        if not isinstance(payload, dict):
            return JsonResponse({"error": "JSON body must be an object."}, status=400)
        raw_review = payload.get("review", "")
        if not isinstance(raw_review, str):
            return JsonResponse({"error": "'review' must be a string."}, status=400)
        review = raw_review
    else:
        review = request.POST.get("review", "")

    try:
        result = predict_sentiment(review)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    return JsonResponse(result)
