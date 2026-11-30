import operator
from typing import Annotated, TypedDict


class State(TypedDict, total=False):
    request: str
    role: str
    location: str
    cv_text: str
    profile: dict
    jobs: list
    matches: list
    requirements: list
    have: list
    missing: list
    confirmed: list
    target: str
    draft: str
    improve_input: str
    issues: list
    dropped: list
    decision: str
    package: dict
    status: str
    log: Annotated[list, operator.add]
