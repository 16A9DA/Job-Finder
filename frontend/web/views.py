from django.shortcuts import render


def home(request):
    return render(request, "web/home.html", {"active": "home", "title": "AI Assistant"})


def profile(request):
    return render(request, "web/profile.html", {"active": "profile", "title": "Career Profile"})
