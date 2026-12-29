"""Survey structure taken from the 2024 FEVS codebook and Indices & Dimensions Guide.

Nothing here is a result. These are definitions, fixed before looking at outcomes.
"""

# 5-point items. Q73-Q85 are not in the public release file.
LIKERT_ITEMS: list[str] = (
    [f"Q{i}" for i in range(1, 16)]
    + [f"Q{i}" for i in range(17, 73)]
    + [f"Q{i}" for i in range(86, 91)]
)
# Q16 is "select all that apply": six 0/1 columns, excluded from indices.
MULTI_SELECT_ITEMS: list[str] = [f"Q16_{i}" for i in range(1, 7)]
TELEWORK_ITEM = "Q91"  # nominal 1-4, not a scale

# Employee Engagement Index (Indices guide; Technical Report 2024, p.12).
EEI_SUBINDICES: dict[str, list[str]] = {
    "leaders_lead": ["Q57", "Q58", "Q59", "Q61", "Q62"],
    "supervisors": ["Q48", "Q50", "Q51", "Q52", "Q54"],
    "intrinsic_work_experience": ["Q2", "Q3", "Q4", "Q6", "Q7"],
}

# Shared-ownership constructs, defined before any outcome analysis.
# Autonomy and Voice are OPM's own performance dimensions.
# Coaching is our grouping; Q48 and Q50 also sit in the EEI Supervisors subindex.
CONSTRUCTS: dict[str, list[str]] = {
    "autonomy": ["Q13", "Q14"],
    "voice": ["Q25", "Q66", "Q67"],
    "coaching": ["Q48", "Q50", "Q55", "Q56"],
}
# A respondent's construct score is the mean of the items they answered,
# provided they answered at least this share of the items.
CONSTRUCT_MIN_ANSWERED = 0.5
# Bands on the 1-5 mean score: below 3 = disagrees on average, 4+ = agrees on average.
CONSTRUCT_BANDS: list[tuple[str, float, float]] = [
    ("low", 1.0, 3.0),  # [1, 3)
    ("mid", 3.0, 4.0),  # [3, 4)
    ("high", 4.0, 5.01),  # [4, 5]
]

# Raw column -> readable silver column.
DEMOGRAPHICS: dict[str, str] = {
    "DRNO": "race",
    "DHISP": "hispanic",
    "DDIS": "disability",
    "DAGEGRP": "age_group",
    "DSUPER": "supervisor_status",
    "DFEDTEN": "federal_tenure",
    "DSEX": "sex",
    "DMIL": "military_service",
}
TARGET_RAW = "DLEAVING"
LEAVE_ANY_CODES = {"B", "C", "D"}  # any intent to leave
LEAVE_GOV_CODES = {"D"}  # leave for a job outside federal government

# Columns never used as model features, and why.
EXCLUDED_FROM_FEATURES: dict[str, str] = {
    "RandomID": "Row identifier with no meaning; would let a model memorise rows.",
    "DLEAVING": "This is the target itself.",
}

# Published reference values, copied from OPM reports (not computed by us).
OPM_PUBLISHED_2024 = {
    "source": (
        "OPM, 2024 FEVS Governmentwide Management Report, 'Employee Engagement Index "
        "Score Comparisons', p.6. https://www.opm.gov/fevs/reports/governmentwide-reports/"
        "governmentwide-reports/governmentwide-management-report/2024/"
        "2024-governmentwide-management-report.pdf"
    ),
    "precision": "whole percentage points",
    "eei": 73,
    "leaders_lead": 63,
    "supervisors": 81,
    "intrinsic_work_experience": 75,
    "respondents": 674207,
}
