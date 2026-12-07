"""All lexicons live here so every rule is transparent and editable (this is part of the XAI story)."""
import re

POSITIVE = set("""good great positive success successful benefit benefits improve improved improvement gain gains
support supported progress win won strong stronger safe safer better best help helpful helps relief hope hopeful
praise praised welcome welcomed secure growth boost boosted thrive efficient affordable fair effective commend
commended landmark historic victory triumph bold visionary reliable clean cleaner shorter modern promising
benefited celebrate celebrated pleased""".split())

NEGATIVE = set("""bad worse worst negative fail failed failure failing crisis harm harmful loss losses lose lost cost
costly burden burdens risk risks threat threats danger dangerous angry anger fear fears criticism criticized critics
oppose opposed opposition delay delayed cut cuts decline declined drop dropped problem problems poor weak unfair
controversial concern concerns concerned worry worried uncertain unrest chaos scandal corrupt waste wasteful hike
protest backlash overcrowded slow rushed ignoring ignored force forced warned warning drain brushed""".split())

NEGATORS = {"not", "no", "never", "without", "hardly", "neither", "nor", "cannot", "n't", "didn't", "isn't",
            "wasn't", "won't", "doesn't", "don't"}
INTENSIFIERS = {"very", "extremely", "highly", "deeply", "really", "incredibly", "hugely", "totally",
                "absolutely", "so", "far", "razor-thin"}

EMOTION_LEXICON = {
    "anger": "angry anger furious outrage outraged outrageous slam slammed slams blast blasted fury rage resent "
             "resentment hostile condemn condemned lashed protest backlash".split(),
    "fear": "fear fears afraid threat threaten threatened alarming panic crisis danger dangerous risk worry worried "
            "anxious concern concerns terrifying looming warned warning".split(),
    "sadness": "sad sadness loss lost grief mourn tragic tragedy disappointed disappointing unfortunate struggling "
               "suffer suffering hardship despair long-suffering overcrowded".split(),
    "joy": "joy happy celebrate celebrated celebration delighted pleased welcome welcomed hope hopeful triumph "
           "victory cheer cheered thrilled relief hailed".split(),
    "disgust": "disgusting shameful scandal corrupt corruption sham shameless appalling".split(),
    "surprise": "surprising surprise shocking shocked unexpected sudden stunning stunned unprecedented".split(),
}

# category -> terms / phrases (matched case-insensitively with simple suffix tolerance)
LOADED_LEXICON = {
    "hyperbole": ["shocking", "devastating", "catastrophic", "staggering", "unprecedented", "dramatic", "sweeping",
                  "explosive", "massive", "huge", "enormous", "skyrocketing", "soaring", "plunging", "crushing",
                  "disastrous", "historic", "landmark", "stunning", "dire", "drastic", "extreme", "brutal",
                  "razor-thin", "fierce"],
    "accusatory": ["scandal", "corrupt", "corruption", "cover-up", "reckless", "fiasco", "blunder", "boondoggle",
                   "sham", "scheme", "cronies", "power grab", "backroom deal", "mismanagement", "incompetent",
                   "incompetence", "betrayal", "betrayed", "fleece", "rubber-stamp", "ram through", "rammed through",
                   "pushed through", "steamroll", "steamrolled", "brushed aside", "ignoring"],
    "alarmist": ["crisis", "chaos", "panic", "alarming", "terrifying", "looming", "peril", "menace", "nightmare",
                 "meltdown", "collapse", "chilling", "ominous", "angry"],
    "praise / positive spin": ["triumph", "victory", "visionary", "bold", "groundbreaking", "game-changing",
                               "lifeline", "long-awaited", "celebrated", "hailed", "heroic", "champion", "champions",
                               "championed", "win-win", "transformative", "milestone", "breakthrough", "overdue",
                               "much-needed", "long-suffering"],
    "conflict verbs": ["slammed", "blasted", "lashed out", "ripped", "torched", "fumed", "blistering", "scathing",
                       "slams", "blasts", "rips"],
    "loaded attribution": ["claimed", "admitted", "conceded", "insisted", "boasted", "confessed", "brazenly",
                           "admits", "claims", "insists"],
    "euphemism / dysphemism": ["tax grab", "tax hike", "slush fund", "handout", "handouts", "windfall", "bailout",
                               "giveaway", "freebie", "tax burden", "dressed up as"],
    "delegitimizing": ["so-called", "self-styled", "regime", "radical", "extremist", "elites", "special interests"],
}


def _compile():
    out = []
    for cat, terms in LOADED_LEXICON.items():
        for t in terms:
            pat = re.escape(t).replace(r"\ ", r"[\s\-]+")
            out.append((cat, t, re.compile(r"(?<![A-Za-z])" + pat + r"(?:s|es|ed|d|ing)?(?![A-Za-z])", re.I)))
    return out


LOADED_PATTERNS = _compile()

# Semetko & Valkenburg (2000)-style generic news frames, plus a procedural frame
FRAME_LEXICON = {
    "conflict": "dispute clash clashed conflict battle fight fought oppose opposed opposition criticism critic critics "
                "slam slammed divide divided split rift controversy controversial backlash protest protesters heated "
                "argue argued blast rebuke tension objections objection angry".split(),
    "economic": "cost costs tax taxes levy budget fund funding million billion price prices spending revenue economic "
                "economy jobs wages afford affordable deficit investment fee fees household households savings "
                "inflation dollars raise drain burden".split(),
    "human interest": "family families residents commuters riders rider workers students seniors elderly children "
                      "parents neighbors lives life struggle struggling daily personally emotional heartfelt "
                      "long-suffering".split(),
    "morality": "moral ethical ethics right wrong justice injustice fair unfair fairness deserve duty shameful "
                "betrayal honest dishonest integrity values principle equity progress".split(),
    "responsibility": "blame blamed responsible accountability accountable fault failure failed leadership "
                      "mismanagement negligence demanded must solution solve fix urged urge guarantee ignoring "
                      "warned warnings".split(),
    "procedural": "vote voted council committee ordinance bill resolution session meeting approved passed amendment "
                  "motion hearing member members chair agenda comment legislation regulation board reviewed "
                  "review reports".split(),
}
