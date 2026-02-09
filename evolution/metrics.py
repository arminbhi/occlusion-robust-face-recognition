def weakness_level(sim, severe_lt=0.40, medium_lt=0.70):
    if sim < severe_lt:
        return "severe"
    if sim < medium_lt:
        return "medium"
    return "low"
