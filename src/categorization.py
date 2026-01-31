# src/categorization.py
def get_issue_category(cleaned_text: str) -> str:
    """
    Keyword-based categorization (case-insensitive).
    Returns one primary category.
    Order matters — first match wins.
    """
    text = cleaned_text.lower()

    # Payment related
    if any(word in text for word in [
        'payment', 'deduct', 'deducted', 'charged', 'refund', 'bill', 'money',
        'transaction', 'paid', 'pay', 'debit', 'credit card'
    ]):
        return "PAYMENT"

    # Access / Login related
    if any(word in text for word in [
        'access', 'login', 'locked', 'password', 'cant login', 'blocked',
        'sign in', 'log in', 'account', 'forgot password'
    ]):
        return "ACCESS"

    # Technical / Bug related
    if any(word in text for word in [
        'crash', 'bug', 'error', 'freeze', 'technical', 'not working',
        'app crash', 'loading', 'slow', 'glitch', 'broken'
    ]):
        return "TECHNICAL"

    # Content / Quality related
    if any(word in text for word in [
        'content', 'quality', 'outdated', 'boring', 'poor quality',
        'bad material', 'useless', 'not useful'
    ]):
        return "CONTENT_QUALITY"

    # Delivery / Shipping related
    if any(word in text for word in [
        'delivery', 'late', 'ship', 'arrive', 'package', 'damaged',
        'delayed', 'not delivered'
    ]):
        return "DELIVERY"

    # Default
    return "GENERAL"


def get_priority(sentiment: str, category: str) -> str:
    """
    Priority rules (from project doc):
    - Negative + Payment/Access → HIGH
    - Negative + other → MEDIUM
    - Neutral → MEDIUM
    - Positive → LOW
    """
    sentiment = sentiment.upper()

    if sentiment == "NEGATIVE":
        if category in ["PAYMENT", "ACCESS"]:
            return "HIGH"
        return "MEDIUM"

    elif sentiment == "NEUTRAL":
        return "MEDIUM"

    else:  # POSITIVE
        return "LOW"


def get_recommended_action(priority: str) -> str:
    """
    Action mapping based on priority.
    """
    actions = {
        "HIGH": "Immediate support intervention required – escalate to senior team",
        "MEDIUM": "Review and respond within 24 hours – assign to relevant team",
        "LOW": "Monitor for trends – no immediate action needed"
    }
    return actions.get(priority, "No action defined")

if __name__ == "__main__":
    test_cases = [
        ("Payment deducted twice but course not unlocked!", "NEGATIVE"),
        ("App is great, love the features!", "POSITIVE"),
        ("Login issue again and again, very frustrating.", "NEGATIVE"),
        ("App keeps crashing on Android.", "NEGATIVE"),
        ("Content is outdated and not worth the price.", "NEGATIVE"),
        ("Product arrived damaged and late.", "NEGATIVE"),
        ("Everything is fine, just normal usage.", "NEUTRAL"),
    ]

    print("Day 4 – Categorization & Priority Test\n")
    for text, sent in test_cases:
        cat = get_issue_category(text)
        pri = get_priority(sent, cat)
        act = get_recommended_action(pri)
        print(f"Text: {text}")
        print(f"Sentiment: {sent}")
        print(f"→ Category: {cat} | Priority: {pri} | Action: {act}")
        print("-" * 70)