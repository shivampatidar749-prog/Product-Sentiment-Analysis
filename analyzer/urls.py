from django.urls import path

from . import views

app_name = "analyzer"

urlpatterns = [
    path("", views.home, name="home"),
    path("api/predict/", views.predict_api, name="predict_api"),
]
