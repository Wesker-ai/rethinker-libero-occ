"""Version-one task admission using calibrated headroom and independent physical starts."""

from fractions import Fraction

BYPASS_RATE = Fraction(7, 8)
MIN_INITIALS = 3
MIN_SCORE = 40


def native_bypass(successes, episodes):
    if episodes < 1 or not 0 <= successes <= episodes:
        raise ValueError("invalid native calibration counts")
    return Fraction(successes, episodes) >= BYPASS_RATE


def assess_task(successes, episodes, supported_initials=(), rescue_initials=()):
    bypass = native_bypass(successes, episodes)
    supports = set(supported_initials)
    rescues = set(rescue_initials)
    if not rescues <= supports:
        raise ValueError("rescue must have a verified stage window")
    head = 45 * (episodes - successes) / episodes
    u = 0 if bypass else len(supports)
    r = 0 if bypass else len(rescues)
    support = 35 * min(u, 5) / 5
    rescue = 20 * min(r, 2) / 2
    score = head + support + rescue
    if bypass:
        reason = "native_high"
    elif u < MIN_INITIALS:
        reason = "few_initials"
    elif score < MIN_SCORE:
        reason = "low_score"
    else:
        reason = "admit"
    return dict(
        native=successes,
        total=episodes,
        headroom_points=head,
        support_points=support,
        rescue_points=rescue,
        score=score,
        admit=reason == "admit",
        reason=reason,
        support_assessed=not bypass,
        supports=u,
        rescues=r,
    )


def promote_candidate(rescues, harms):
    return len(rescues) > len(harms) and len(harms) <= 1
