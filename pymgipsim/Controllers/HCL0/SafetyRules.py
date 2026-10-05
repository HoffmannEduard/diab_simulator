class BaselineSafetyRules:
    """
    Vorläufige PoC-Regeln für die Safety-Bewertung.

    Die konkreten Grenzwerte werden später aus der Literatur abgeleitet.
    """

    HAZARD_HYPO = "H1_HYPO_RISK"
    HAZARD_HYPER = "H2_HYPER_RISK"

    UCA_OVERDELIVERY = "R1_OVERDELIVERY"
    UCA_UNDERDELIVERY = "R2_UNDERDELIVERY"

    def __init__(
        self,
        bg_low_threshold=75.0,
        bg_high_threshold=180.0,
    ):
        self.bg_low_threshold = float(bg_low_threshold)
        self.bg_high_threshold = float(bg_high_threshold)

    def assess(self, state):
        """
        Returns
        -------
        tuple[bool, str | None]
            (unsafe, rule_id)
        """

        if state.bg_rate is None:
            return False, None

        # ------------------------------------------------------
        # H1: Hypoglykämie-Risiko / gefährlicher Zustand
        # ------------------------------------------------------
        if (
            state.bg < self.bg_low_threshold
            and state.bg_rate < 0.0
        ):
            return True, self.HAZARD_HYPO

        # ------------------------------------------------------
        # H2: Hyperglykämie-Risiko / gefährlicher Zustand
        # ------------------------------------------------------
        if (
            state.bg > self.bg_high_threshold
            and state.bg_rate > 0.0
        ):
            return True, self.HAZARD_HYPER

        # ------------------------------------------------------
        # R1: Unsafe Overdelivery
        #
        # Noch kein Hazard, aber fallender BG + überschüssiges
        # Insulin + weitere Insulinzufuhr.
        # ------------------------------------------------------
        if (
            state.bg < self.bg_low_threshold
            and state.bg_rate < 0.0
            and state.iob_excess > 0.0
            and state.proposed_excess > 0.0
        ):
            return True, self.UCA_OVERDELIVERY

        # ------------------------------------------------------
        # R2: Unsafe Underdelivery
        # ------------------------------------------------------
        if (
            state.diob_dt is not None
            and state.bg > self.bg_high_threshold
            and state.bg_rate > 0.0
            and state.iob_excess < 0.0
            and state.diob_dt <= 0.0
            and state.proposed_excess < 0.0
        ):
            return True, self.UCA_UNDERDELIVERY

        return False, None