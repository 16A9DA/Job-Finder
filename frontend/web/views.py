from django.shortcuts import render

SEEKER_CHIPS = [
    "Find remote product engineering roles in Europe",
    "Compare my profile with a job description",
    "Improve my resume for a specific position",
    "Help me prepare for an interview",
]

# Sample data only. Replace with the FastAPI /uploadfile response when connected.
PROFILE = {
    "initials": "AM",
    "name": "Alex Morgan",
    "title": "Product-minded Software Engineer",
    "location": "Budapest, Hungary",
    "availability": "Open to remote",
    "about": (
        "Software engineer focused on creating useful, thoughtful digital products. "
        "I enjoy working across engineering, design, and product to turn complex ideas "
        "into clear experiences."
    ),
    "experience": [
        {
            "title": "Senior Software Engineer",
            "subtitle": "Orbit Labs · Full-time",
            "date": "2022 — Present",
            "body": "Leading frontend architecture and product engineering for a collaborative planning platform.",
        },
        {
            "title": "Frontend Engineer",
            "subtitle": "Kite Systems · Full-time",
            "date": "2019 — 2022",
            "body": "Built customer-facing workflows and established the company’s first shared design system.",
        },
    ],
    "projects": [
        {"title": "Workspace design system", "body": "Shared component platform adopted across four product teams."},
        {"title": "Realtime planning canvas", "body": "Collaborative workflow used by 18,000 monthly teams."},
    ],
    "education": {
        "title": "BSc, Computer Science",
        "subtitle": "Budapest University of Technology",
        "date": "2015 — 2019",
    },
    "skills": ["TypeScript", "React", "Node.js", "Design systems", "Product strategy", "PostgreSQL"],
    "preferences": [
        ("Target roles", "Senior Engineer, Product Engineer"),
        ("Work style", "Remote or hybrid"),
        ("Location", "Europe"),
        ("Employment", "Full-time"),
    ],
    "languages": [("English", "Professional"), ("Hungarian", "Native")],
}


def home(request):
    return render(
        request,
        "web/home.html",
        {"active": "home", "title": "AI Assistant", "chips": SEEKER_CHIPS},
    )


def profile(request):
    return render(
        request,
        "web/profile.html",
        {"active": "profile", "title": "Career Profile", "p": PROFILE},
    )
