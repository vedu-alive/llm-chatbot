"""Let visitors send a message to the app's owner by email, through EmailJS.

Why EmailJS: it sends mail through your own Gmail/Outlook account with a free tier (200 emails a
month) and no mail server to run. We call its REST API from Python, so the keys stay on the
server and never reach the browser.

Why this module only ever emails the owner: the recipient is fixed in the EmailJS template (and in
OWNER_EMAIL), never taken from the model. If the agent were tricked by a prompt injection, the worst
it could do is send the owner a message that the visitor first saw and approved, not spam
strangers from your account.

EmailJS setup (one time):
  1. emailjs.com → Email Services → connect Gmail → note the Service ID.
  2. Email Templates → use an existing template or create one. Set "To Email" to your address (or {{to_email}}).
     Any of these variables work: {{name}}/{{from_name}}, {{email}}/{{reply_to}}, {{message}},
     {{contact}}, {{title}}/{{subject}}, {{time}}. Note the Template ID.
  3. Account → General: copy the Public Key and the Private Key.
  4. Account → Security: turn on "Allow EmailJS API for non-browser applications" (we call it
     from the server) and "Use Private Key".
  5. Put the four values and OWNER_EMAIL in .env (local) and in the Streamlit Cloud secrets.
"""
import os
import re
from datetime import datetime, timezone

import requests

EMAILJS_URL = "https://api.emailjs.com/api/v1.0/email/send"

OWNER_NAME = os.getenv("OWNER_NAME", "Vedansh")

MAX_NAME_CHARS = 100
MAX_CONTACT_CHARS = 200
MAX_MESSAGE_CHARS = 2000

# Loose on purpose: we only need to know the visitor left *some* way to be reached.
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE_PATTERN = re.compile(r"\+?\d[\d\s().-]{6,}\d")

# Words that count as approval. The frontend lower-cases the reply and strips everything but
# letters before resuming the graph, so "Yes!" arrives as "yes".
APPROVAL_WORDS = {"yes", "y", "yeah", "yep", "sure", "send", "confirm", "ok", "okay"}


def _config() -> dict:
    """Read the EmailJS settings at call time.

    Why at call time and not at import: on Streamlit Cloud the secrets are copied into the
    environment by the frontend, and tests change them, so a value cached at import could be stale.
    """
    return {
        "service_id": os.getenv("EMAILJS_SERVICE_ID", ""),
        "template_id": os.getenv("EMAILJS_TEMPLATE_ID", ""),
        "public_key": os.getenv("EMAILJS_PUBLIC_KEY", ""),
        "private_key": os.getenv("EMAILJS_PRIVATE_KEY", ""),
        "owner_email": os.getenv("OWNER_EMAIL", ""),
    }


def is_configured() -> bool:
    """True when the three IDs EmailJS needs are set.

    Why: without them every send would fail after the visitor already typed their message and
    approved it. Checking first lets the agent say "not set up" straight away.
    """
    cfg = _config()
    return all(cfg[k] for k in ("service_id", "template_id", "public_key"))


def _one_line(text: str) -> str:
    """Collapse whitespace and drop line breaks.

    Why: name and contact end up in email fields such as the subject and Reply-To, where a line
    break could be used to smuggle in extra headers. They never need more than one line anyway.
    """
    return " ".join(str(text or "").split())


def clean(sender_name: str, sender_contact: str, message: str) -> tuple[str, str, str]:
    """Normalise the three fields the same way for validation, preview and sending.

    Why one function: the preview the visitor approves must show exactly what will be sent.
    """
    return _one_line(sender_name), _one_line(sender_contact), str(message or "").strip()


def validate(sender_name: str, sender_contact: str, message: str) -> str | None:
    """Return a problem to tell the user, or None if the details are usable.

    Why: an email the owner can't reply to is useless, and very long text is more likely abuse
    than a real enquiry. The error text goes back to the model, which then asks the user to fix it.
    """
    name, contact, body = clean(sender_name, sender_contact, message)
    if not name:
        return "The user's name is missing. Ask the user for their name."
    if len(name) > MAX_NAME_CHARS:
        return f"The name is too long (max {MAX_NAME_CHARS} characters)."
    if not (EMAIL_PATTERN.search(contact) or PHONE_PATTERN.search(contact)):
        return "No valid contact details. Ask the user for an email address or phone number the owner can reply to."
    if len(contact) > MAX_CONTACT_CHARS:
        return f"The contact details are too long (max {MAX_CONTACT_CHARS} characters)."
    if not body:
        return "The message is empty. Ask the user what they want to say to the owner."
    if len(body) > MAX_MESSAGE_CHARS:
        return f"The message is too long (max {MAX_MESSAGE_CHARS} characters). Ask the user to shorten it."
    return None


def approval_prompt(sender_name: str, sender_contact: str, message: str) -> str:
    """Text shown to the user while the graph is paused, waiting for yes/no.

    Why a full preview: the visitor approves the exact content, so the model can't quietly change
    or invent details (for example a contact address the user never typed).
    The frontend renders this as Markdown; "  \\n" is a Markdown line break.
    """
    name, contact, body = clean(sender_name, sender_contact, message)
    return (
        f"Send this message to {OWNER_NAME} by email?\n\n"
        f"**From:** {name}  \n"
        f"**Contact:** {contact}  \n"
        f"**Message:** {body}\n\n"
        f"Reply **yes** to send or **no** to cancel."
    )


def is_approval(answer) -> bool:
    """True only for a clear "yes". Anything else, including silence or a new question, cancels."""
    return isinstance(answer, str) and answer.strip().lower() in APPROVAL_WORDS


def send(sender_name: str, sender_contact: str, message: str) -> None:
    """Send the email through EmailJS. Raises RuntimeError with a short reason on failure.

    Why template params instead of building the email here: the template (subject, layout,
    recipient) lives in EmailJS, so you can restyle the email without redeploying. EmailJS escapes
    {{param}} values, so HTML in a visitor's message is shown as text, not rendered.
    """
    cfg = _config()
    if not is_configured():
        raise RuntimeError("EmailJS is not configured")
    name, contact, body = clean(sender_name, sender_contact, message)
    found_email = EMAIL_PATTERN.search(contact)
    reply_to = found_email.group(0) if found_email else ""
    sent_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    # Why several names for the same value: EmailJS templates refer to variables by name, and the
    # built-in templates use different ones ("Contact Us" uses {{name}}/{{email}}/{{title}}/{{time}},
    # older ones {{from_name}}/{{reply_to}}). Sending all of them means an existing template works
    # as-is; EmailJS ignores the variables a template doesn't use.
    params = {
        "name": name, "from_name": name, "user_name": name,
        "email": reply_to or contact, "from_email": reply_to, "user_email": reply_to, "reply_to": reply_to,
        "contact": contact, "phone": contact if not found_email else "",
        "message": f"{body}\n\nContact: {contact}",  # contact in the body too, in case the template omits it
        "title": f"Message from {name} via your chatbot",
        "subject": f"Message from {name} via your chatbot",
        "time": sent_at, "sent_at": sent_at,
        "to_name": OWNER_NAME, "to_email": cfg["owner_email"],
    }
    payload = {
        "service_id": cfg["service_id"],
        "template_id": cfg["template_id"],
        "user_id": cfg["public_key"],
        "template_params": params,
    }
    if cfg["private_key"]:
        payload["accessToken"] = cfg["private_key"]
    try:
        resp = requests.post(EMAILJS_URL, json=payload, timeout=20)
    except requests.RequestException as e:
        raise RuntimeError(f"could not reach EmailJS ({type(e).__name__})") from e
    if resp.status_code != 200:
        # EmailJS explains failures in plain text, e.g. "The Public Key is invalid".
        raise RuntimeError(f"EmailJS returned {resp.status_code}: {resp.text[:200]}")
