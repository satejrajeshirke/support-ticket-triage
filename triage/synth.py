"""Template-based synthetic training tickets (the held-out test set is hand-written separately)."""

from __future__ import annotations

import random

TEMPLATES = {
    "billing": [
        "I was charged {amt} twice for my {plan} plan this month",
        "please refund the {amt} deducted from my card",
        "my invoice shows the wrong amount for {plan}",
        "why did my bill go up to {amt}",
        "payment of {amt} failed but money was debited",
        "how do I get a GST invoice for my {plan} subscription",
        "cancel my {plan} subscription and stop auto renewal charges",
        "coupon code was not applied, I paid {amt} extra",
    ],
    "technical": [
        "the app crashes when I open {feature}",
        "{feature} is not loading, it shows error {code}",
        "I get error {code} when I try to use {feature}",
        "the website is very slow and {feature} times out",
        "notifications stopped working after the latest update",
        "sync between my phone and laptop is broken for {feature}",
        "the export to pdf button does nothing in {feature}",
        "api returns {code} for every request since morning",
    ],
    "account": [
        "I cannot log in to my account, password reset email never arrives",
        "please change the email address on my account to {email}",
        "my account got locked after too many attempts",
        "how do I enable two factor authentication",
        "I want to delete my account and all my data",
        "someone else logged into my account from another city",
        "update my phone number on the profile",
        "I forgot my username, my email is {email}",
    ],
    "shipping": [
        "my order {order} has not arrived yet",
        "tracking for order {order} has not updated in {days} days",
        "I received a damaged item in order {order}",
        "wrong product delivered for order {order}",
        "can I change the delivery address for order {order}",
        "the courier marked {order} delivered but I never got it",
        "when will order {order} be shipped",
        "I want to return the item from order {order}",
    ],
    "feedback": [
        "love the new {feature}, great work team",
        "it would be nice if {feature} supported dark mode",
        "suggestion: add an option to export {feature} as csv",
        "the new design of {feature} is confusing",
        "your support agent was very helpful today",
        "please add hindi language support",
        "great product, would recommend to friends",
        "feature request: keyboard shortcuts in {feature}",
    ],
}
URGENT_PREFIX = ["URGENT: ", "asap please, ", "this is critical, ", "production is down! ", "immediately needed: "]
URGENT_SUFFIX = [" - our whole team is blocked", " and I need this fixed today", ", losing money every hour", ""]
LOW_SUFFIX = [", no rush", ", whenever you get time", ". just curious", ""]
FILL = {
    "amt": ["Rs 499", "Rs 1,299", "$20", "₹999", "Rs 2,500"],
    "plan": ["pro", "basic", "premium", "team", "annual"],
    "feature": ["dashboard", "reports", "the editor", "calendar", "settings page", "billing page", "chat"],
    "code": ["500", "403", "E1023", "timeout", "404", "502"],
    "email": ["new.mail@example.com", "me@example.org"],
    "order": ["#45821", "ORD-99812", "#10234", "ORD-55210"],
    "days": ["3", "5", "7", "10"],
}


def generate(n_per_class: int = 160, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for category, templates in TEMPLATES.items():
        for _ in range(n_per_class):
            text = rng.choice(templates)
            for key, values in FILL.items():
                text = text.replace("{" + key + "}", rng.choice(values))
            roll = rng.random()
            if category != "feedback" and roll < 0.3:
                priority, text = "urgent", rng.choice(URGENT_PREFIX) + text + rng.choice(URGENT_SUFFIX)
            elif roll > 0.8 or category == "feedback":
                priority, text = "low", text + rng.choice(LOW_SUFFIX)
            else:
                priority = "normal"
            rows.append({"text": text, "category": category, "priority": priority})
    rng.shuffle(rows)
    return rows
