from __future__ import annotations


def summarize_identity_health(counters: dict, minimum_fraction: float = .05) -> dict:
    frames = int(counters["frames"])
    confirmed = int(counters["confirmed_frames"])
    fraction = confirmed / frames if frames else 0.
    warning = ""
    if not frames:
        warning = "No frames processed; goalkeeper identity cannot be evaluated."
    elif fraction < minimum_fraction or confirmed == 0:
        warning = (f"Goalkeeper identity coverage is critically low: "
                   f"{confirmed}/{frames} confirmed frames ({fraction:.2%}). "
                   "Highlight results may be incomplete; inspect identity diagnostics.")
    elif counters["ball_frames"] and not counters["event_ball_frames"]:
        warning = "No observed ball passed the goalkeeper event gate; inspect ball association."
    return {**counters, "confirmed_fraction": fraction,
            "minimum_confirmed_fraction": minimum_fraction, "warning": warning}
