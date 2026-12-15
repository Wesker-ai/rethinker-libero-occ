from experience_memory.manipulation_review import ReviewWindow


def sample(step, **states):
    return {
        "step": step,
        "phase": "transport",
        "held": "soup",
        "completed": [],
        "foreign_contact": False,
        "receiver_changed": False,
        "downward_error": False,
        "grip_closed": True,
        "receiver_distance": 0.2,
        "target_xyz": [0.0, 0.0, 0.6],
        **states,
    }


def test_bottle_contact_reopens_as_placement_problem():
    monitor = ReviewWindow()
    assert monitor.observe(sample(72)) is None
    assert monitor.observe(sample(96, phase="place", foreign_contact=True)) is None
    assert monitor.observe(sample(100, phase="place", foreign_contact=True)) == "foreign_contact"


def test_lifting_and_release_into_goal_are_progress():
    monitor = ReviewWindow()
    for step, height in ((4, 0.55), (8, 0.58), (12, 0.63)):
        assert monitor.observe(sample(step, target_xyz=[0.0, 0.0, height])) is None
    assert monitor.observe(sample(16, phase="release", held=None, completed=["soup"])) is None
    assert monitor.observe(sample(28, phase="approach", held=None, completed=["soup"])) is None


def test_missing_final_deposit_gets_a_review():
    monitor = ReviewWindow()
    monitor.observe(sample(100, phase="place"))
    assert monitor.observe(sample(104, phase="release", held=None)) is None
    assert monitor.observe(sample(112, phase="release", held=None)) == "release_without_deposit"


def test_successful_regrasp_clears_old_failed_release():
    monitor = ReviewWindow()
    monitor.observe(sample(100, phase="place"))
    monitor.observe(sample(104, phase="release", held=None))
    monitor.observe(sample(108, phase="transport", held="soup"))
    assert monitor.observe(sample(116, phase="place")) is None


def test_confirmed_empty_close_and_review_cooldown():
    monitor = ReviewWindow()

    def p(step):
        return sample(step, phase="grasp", held=None)

    assert monitor.observe(p(16)) is None
    assert monitor.observe(p(20)) is None
    assert monitor.observe(p(24)) == "grasp_without_lift"
    monitor.requested(p(24))
    assert monitor.observe(p(28)) is None
    assert monitor.observe(p(52)) == "grasp_without_lift"
