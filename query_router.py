# query_router.py
# Classifies incoming user queries by intent and routes them accordingly.
#
# Route 1 — Eligibility Check:
#   Detects income + credit score + loan type → deterministic rule extraction
#
# Route 2 — Max Amount Lookup:
#   Detects "maximum amount" + loan type → regex extraction from context
#
# Route 3 — General Q&A (default):
#   All other queries → pass to LLM-based LCEL generation pipeline

import re

# Intent labels
ROUTE_ELIGIBILITY = "eligibility"
ROUTE_MAX_AMOUNT = "max_amount"
ROUTE_GENERAL = "general"


def classify_query(query: str) -> dict:
    """
    Analyses the query and extracts intent + any structured entities.

    Returns a dict:
    {
        "route":      str  — one of ROUTE_* constants above
        "loan_type":  str | None
        "user_income": int | None
        "user_score": int | None
    }
    """
    query_lower = query.lower()

    income_match = re.search(r"income\s+of\s+([\d,]+)", query, re.IGNORECASE)
    score_match = re.search(r"credit\s+score\s+of\s+([\d,]+)", query, re.IGNORECASE)
    loan_match = re.search(r"(personal|home|auto|education)\s+loan", query, re.IGNORECASE)
    max_match = re.search(r"maximum\s+amount|max\s+amount|how\s+much.*loan", query, re.IGNORECASE)

    user_income = int(income_match.group(1).replace(",", "")) if income_match else None
    user_score = int(score_match.group(1).replace(",", "")) if score_match else None
    loan_type = loan_match.group(1).lower() if loan_match else None

    if user_income is not None and user_score is not None and loan_type is not None:
        route = ROUTE_ELIGIBILITY
    elif max_match and loan_type is not None:
        route = ROUTE_MAX_AMOUNT
    else:
        route = ROUTE_GENERAL

    return {
        "route": route,
        "loan_type": loan_type,
        "user_income": user_income,
        "user_score": user_score,
    }


def resolve_eligibility(intent: dict, context: str) -> str:
    """
    Deterministically checks loan eligibility by extracting thresholds
    from retrieved context and comparing against user-provided values.
    """
    loan_type = intent["loan_type"]
    user_income = intent["user_income"]
    user_score = intent["user_score"]

    req_income_match = re.search(r"MinIncome\s*:\s*([\d,]+)", context, re.IGNORECASE)
    req_score_match = re.search(r"MinCreditScore\s*:\s*([\d,]+)", context, re.IGNORECASE)

    req_income = int(req_income_match.group(1).replace(",", "")) if req_income_match else None
    req_score = int(req_score_match.group(1).replace(",", "")) if req_score_match else None

    if req_income is None or req_score is None:
        return (
            f"I could not find the specific eligibility thresholds for a {loan_type} loan "
            f"in the uploaded documents. Please ensure the eligibility data is loaded."
        )

    reasons = []
    if user_income < req_income:
        reasons.append(
            f"your income of ₹{user_income:,} is below the minimum required ₹{req_income:,}"
        )
    if user_score < req_score:
        reasons.append(
            f"your credit score of {user_score} is below the minimum required {req_score}"
        )

    if not reasons:
        return (
            f"✅ You are eligible for a {loan_type} loan. "
            f"Your income of ₹{user_income:,} and credit score of {user_score} meet the requirements."
        )
    else:
        return (
            f"❌ You are not eligible for a {loan_type} loan because "
            + " and ".join(reasons) + "."
        )


def resolve_max_amount(intent: dict, context: str) -> str:
    """
    Extracts the maximum loan amount for a given loan type from retrieved context.
    """
    loan_type = intent["loan_type"]

    pattern = re.compile(
        rf"{loan_type}\s*[,:].*?MaxAmount\s*:\s*([\d,]+)", re.IGNORECASE | re.DOTALL
    )
    match = pattern.search(context)

    if match:
        amount = int(match.group(1).replace(",", ""))
        return f"The maximum loan amount for a {loan_type} loan is ₹{amount:,}."
    else:
        return (
            f"I could not find the maximum amount for a {loan_type} loan "
            f"in the uploaded documents."
        )
