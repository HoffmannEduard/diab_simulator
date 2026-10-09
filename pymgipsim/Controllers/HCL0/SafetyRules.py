
class BaselineSafetyRules:
    """
    Baseline-Safety-Regeln ohne Meal-/Activity-Kontext.

    Zweistufige Bewertung:
    1. Physiologischer Safety State
    2. Vorgeschlagene Insulinaktion im jeweiligen State

    WARNING:
        BG zwischen Target und Safety-Grenze.
        Zusätzlich müssen Trend und IOB_excess auf ein
        mögliches Risiko hinweisen.

    CRITICAL:
        BG außerhalb der definierten Safety-Grenzen.
        Die Erkennung ist unabhängig von Trend und IOB.

    Noch keine aktive Mitigation.
    """

    # Numerische Toleranz
    INSULIN_EPS = 1e-4 # mU/min

    # Physiologische Zustände
    STATE_NORMAL = "NORMAL"
    STATE_HYPO_WARNING = "HYPO_WARNING"
    STATE_HYPO_CRITICAL = "HYPO_CRITICAL"
    STATE_HYPER_WARNING = "HYPER_WARNING"
    STATE_HYPER_CRITICAL = "HYPER_CRITICAL"

    # Bewertung der vorgeschlagenen Aktion
    ACTION_SAFE = "SAFE_ACTION"
    ACTION_UNSAFE_OVERDELIVERY = "UNSAFE_OVERDELIVERY"
    ACTION_UNSAFE_UNDERDELIVERY = "UNSAFE_UNDERDELIVERY"

    def __init__(
        self,
        bg_target=110.0,
        bg_low_threshold=70.0,
        bg_high_threshold=180.0,
        max_insulin_rate_mU_min=None
    ):
        self.bg_target = float(bg_target)
        self.bg_low_threshold = float(bg_low_threshold)
        self.bg_high_threshold = float(bg_high_threshold)
        self.max_insulin_rate_mU_min=max_insulin_rate_mU_min

        if not (
            self.bg_low_threshold
            < self.bg_target
            < self.bg_high_threshold
        ):
            raise ValueError(
                "Es muss gelten: BG_low < BG_target < BG_high."
            )

    def assess_state(self, state):
        """
        Bewertet ausschließlich den physiologischen Zustand.
        """

        bg = state.bg
        bg_rate = state.bg_rate
        iob_excess = state.iob_excess

        # Critical hat Vorrang vor Warning.
        # Trend und IOB werden hierfür nicht benötigt.
        if bg < self.bg_low_threshold:
            return self.STATE_HYPO_CRITICAL

        if bg > self.bg_high_threshold:
            return self.STATE_HYPER_CRITICAL

        # Ohne BG-Trend ist keine Warning-Bewertung möglich.
        if bg_rate is None:
            return self.STATE_NORMAL

        # Hypo Warning:
        # BG unter Target, aber noch nicht unter der Safety-Grenze.
        if (
            self.bg_low_threshold <= bg < self.bg_target
            and bg_rate < 0.0
            and iob_excess > 0.0
        ):
            return self.STATE_HYPO_WARNING

        # Hyper Warning:
        # BG über Target, aber noch innerhalb der Safety-Grenze.
        if (
            self.bg_target < bg <= self.bg_high_threshold
            and bg_rate > 0.0
            and iob_excess < 0.0
        ):
            return self.STATE_HYPER_WARNING

        return self.STATE_NORMAL

    def assess_action(self, state, safety_state):
        """
        Bewertet die vorgeschlagene Aktion im Safety State.

        Die Critical-Zustände bedeuten nicht automatisch,
        dass die aktuelle Controlleraktion unsafe ist.
        """

        proposed_insulin = state.proposed_insulin
        proposed_excess = state.proposed_excess

        # 1. Zustandsunabhängige/technische Obergrenze
        if (
            self.max_insulin_rate_mU_min is not None
            and proposed_insulin > self.max_insulin_rate_mU_min
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # 2. Hypo-Critical: positive Insulingabe
        if safety_state == self.STATE_HYPO_CRITICAL:
            if proposed_insulin > self.INSULIN_EPS:
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 3. Hypo-Warning: Insulin über Basal
        if safety_state == self.STATE_HYPO_WARNING:
            if proposed_excess > 0.0:
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 3. Hyper Warning/Critical: Insulin unter Basal
        if safety_state in (
            self.STATE_HYPER_WARNING,
            self.STATE_HYPER_CRITICAL,
        ):
            if proposed_excess < 0.0:
                return self.ACTION_UNSAFE_UNDERDELIVERY

        return self.ACTION_SAFE

    def assess(self, state):
        """
        Returns:
            (safety_state, action_assessment)
        """

        safety_state = self.assess_state(state)

        action_assessment = self.assess_action(
            state=state,
            safety_state=safety_state,
        )

        return safety_state, action_assessment
