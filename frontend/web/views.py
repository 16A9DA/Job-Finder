from django.shortcuts import render

SEEKER_CHIPS = [
    "Find remote product engineering roles in Europe",
    "Compare my profile with a job description",
    "Improve my resume for a specific position",
    "Help me prepare for an interview",
]


def home(request):
    return render(
        request,
        "web/home.html",
        {"active": "home", "title": "AI Assistant", "chips": SEEKER_CHIPS},
    )


def profile(request):
    return render(request, "web/profile.html", {"active": "profile", "title": "Career Profile"})
