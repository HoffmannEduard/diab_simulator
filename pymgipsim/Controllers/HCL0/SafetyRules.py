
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
    # Mindestbetrag eines relevanten BG-Trends
    BG_RATE_EPS = 0.1  # mg/dL/min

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
        max_insulin_rate_mU_min=None,
        safety_bg_reference=70.0,
        correction_factor=None,
        basal_rate_U_hr=None,
    ):
        self.bg_target = float(bg_target)
        self.bg_low_threshold = float(bg_low_threshold)
        self.bg_high_threshold = float(bg_high_threshold)
        self.max_insulin_rate_mU_min=max_insulin_rate_mU_min
        self.safety_bg_reference = float(safety_bg_reference)
        self.correction_factor = (
            None if correction_factor is None
            else float(correction_factor)
        )
        self.basal_rate_U_hr = (
            None if basal_rate_U_hr is None
            else float(basal_rate_U_hr)
        )

        if not (
            self.bg_low_threshold
            <= self.safety_bg_reference
            < self.bg_target
        ):
            raise ValueError(
                "Es muss gelten: BG_low <= Safety-Referenz < BG_target."
            )

        if self.correction_factor is None or self.correction_factor <= 0:
            raise ValueError("correction_factor muss positiv sein.")

        if self.basal_rate_U_hr is None or self.basal_rate_U_hr < 0:
            raise ValueError("basal_rate_U_hr muss nichtnegativ sein.")

    def calculate_safety_iob_allowance(self, bg, iob_excess):
        """
        Experimentelle, IOB-basierte Zusatzinsulingrenze.

        Ergebnis:
            Maximal zusätzlich zulässige Insulinmenge
            über Basal in U.

        Verwendet den Hovorka-basierten Depotüberschuss als IOB-Proxy.
        """

        glucose_allowance_U = (
            float(bg) - self.safety_bg_reference
        ) / self.correction_factor

        positive_iob_excess_U = max(
            float(iob_excess), 0.0
        )

        return max(
            glucose_allowance_U - positive_iob_excess_U,
            0.0,
        )

    def calculate_dynamic_insulin_limit(
        self,
        bg,
        iob_excess,
        interval_minutes=5.0,
    ):
        """
        Berechnet die experimentelle Obergrenze für die Insulinrate in mU/min.
        """

        dt = float(interval_minutes)

        if dt <= 0:
            raise ValueError("interval_minutes muss positiv sein.")

        allowance_U = self.calculate_safety_iob_allowance(
            bg=bg,
            iob_excess=iob_excess,
        )

        basal_rate_mU_min = (self.basal_rate_U_hr * 1000.0 / 60.0)
        dynamic_limit = (basal_rate_mU_min + allowance_U * 1000.0 / dt)

        if self.max_insulin_rate_mU_min is not None:
            dynamic_limit = min(
                dynamic_limit,
                self.max_insulin_rate_mU_min,
            )

        return dynamic_limit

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
            and bg_rate < -self.BG_RATE_EPS
            and iob_excess > 0.0
        ):
            return self.STATE_HYPO_WARNING

        # Hyper Warning:
        # BG über Target, aber noch innerhalb der Safety-Grenze.
        if (
            self.bg_target < bg <= self.bg_high_threshold
            and bg_rate > self.BG_RATE_EPS
            and iob_excess < 0.0
        ):
            return self.STATE_HYPER_WARNING

        return self.STATE_NORMAL

    
    def assess_action(self, state, safety_state):
        """
        Bewertet die vorgeschlagene Controlleraktion
        im aktuellen physiologischen Safety State.
        """

        proposed_insulin = state.proposed_insulin
        proposed_excess = state.proposed_excess
        eps = self.INSULIN_EPS

        # 1. Technische Obergrenze
        if (
            self.max_insulin_rate_mU_min is not None
            and proposed_insulin >
                self.max_insulin_rate_mU_min + eps
        ):
            return self.ACTION_UNSAFE_OVERDELIVERY

        # 2. Hypo-Critical
        if safety_state == self.STATE_HYPO_CRITICAL:
            if proposed_insulin > eps:
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 3. Hypo-Warning
        if safety_state == self.STATE_HYPO_WARNING:
            if proposed_excess > eps:
                return self.ACTION_UNSAFE_OVERDELIVERY

        # 4. Hyper-Warning / Hyper-Critical
        if safety_state in (
            self.STATE_HYPER_WARNING,
            self.STATE_HYPER_CRITICAL,
        ):
            if proposed_excess < -eps:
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
