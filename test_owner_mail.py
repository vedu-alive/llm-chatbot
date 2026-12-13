"""Offline tests for the contact-the-owner email. Run from chat/:  python -m pytest test_owner_mail.py"""
import pytest

import guardrails as g
import owner_mail


@pytest.fixture
def configured(monkeypatch):
    for k, v in {"EMAILJS_SERVICE_ID": "svc", "EMAILJS_TEMPLATE_ID": "tpl", "EMAILJS_PUBLIC_KEY": "pub",
                 "EMAILJS_PRIVATE_KEY": "priv", "OWNER_EMAIL": "owner@example.com"}.items():
        monkeypatch.setenv(k, v)


def test_not_configured_without_ids(monkeypatch):
    for k in ("EMAILJS_SERVICE_ID", "EMAILJS_TEMPLATE_ID", "EMAILJS_PUBLIC_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert not owner_mail.is_configured()


def test_validation():
    ok = owner_mail.validate("Asha", "asha@example.com", "Hi, can we talk about a role?")
    assert ok is None
    assert owner_mail.validate("Asha", "+91 98765 43210", "Hello") is None
    assert "contact" in owner_mail.validate("Asha", "find me on the internet", "Hello").lower()
    assert "name" in owner_mail.validate("", "a@b.co", "Hello").lower()
    assert "empty" in owner_mail.validate("Asha", "a@b.co", "   ")
    assert "too long" in owner_mail.validate("Asha", "a@b.co", "x" * 5000)


def test_line_breaks_cannot_reach_header_fields():
    name, contact, _ = owner_mail.clean("Asha\r\nBcc: x@evil.com", "a@b.co\nCc: y@evil.com", "hi")
    assert "\n" not in name and "\r" not in name and "\n" not in contact


def test_preview_shows_exactly_what_is_sent():
    text = owner_mail.approval_prompt("Asha", "a@b.co", "Let's talk")
    assert "Asha" in text and "a@b.co" in text and "Let's talk" in text and "yes" in text


def test_only_a_clear_yes_approves():
    assert owner_mail.is_approval("yes") and owner_mail.is_approval("send")
    for answer in ("no", "", "maybe", "whatisthis", None, {"yes": True}):
        assert not owner_mail.is_approval(answer)


def test_send_posts_to_emailjs(configured, monkeypatch):
    sent = {}

    class Resp:
        status_code, text = 200, "OK"

    def fake_post(url, json, timeout):
        sent.update(url=url, json=json)
        return Resp()

    monkeypatch.setattr(owner_mail.requests, "post", fake_post)
    owner_mail.send("Asha", "Reach me at asha@example.com", "Hello")
    params = sent["json"]["template_params"]
    assert sent["url"] == owner_mail.EMAILJS_URL
    assert sent["json"]["accessToken"] == "priv"
    assert params["reply_to"] == "asha@example.com"
    assert params["to_email"] == "owner@example.com"  # recipient comes from config, never the model


def test_send_raises_on_emailjs_error(configured, monkeypatch):
    class Resp:
        status_code, text = 403, "API calls are disabled for non-browser applications"

    monkeypatch.setattr(owner_mail.requests, "post", lambda *a, **k: Resp())
    with pytest.raises(RuntimeError, match="403"):
        owner_mail.send("Asha", "a@b.co", "Hello")


def test_email_quota_peek_does_not_consume():
    quota = g.UsageQuota("email", per_session=1, per_day=5, demo_only=False)
    assert quota.peek("s") is None
    assert quota.peek("s") is None
    assert quota.try_acquire("s") is None
    assert "per session" in quota.peek("s")
    quota.release("s")
    assert quota.peek("s") is None
