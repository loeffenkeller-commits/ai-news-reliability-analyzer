"""Send the digest by email over SMTP.

Configured with environment variables (on GitHub: Settings -> Secrets and variables -> Actions):

    DIGEST_TO       where to send it; several addresses separated by commas
    SMTP_USERNAME   the account that sends it, e.g. yourname@gmail.com
    SMTP_PASSWORD   for Gmail, a 16-character App Password (not your normal password)
    SMTP_HOST       optional, default smtp.gmail.com
    SMTP_PORT       optional, default 465 (SSL). 587 uses STARTTLS.
    DIGEST_FROM     optional display sender, default SMTP_USERNAME

Recipients are sent as BCC, so people on the list don't see each other's addresses.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, make_msgid


class EmailConfigError(RuntimeError):
    pass


def settings_from_env(env: dict | None = None) -> dict:
    env = env if env is not None else os.environ
    to = [a.strip() for a in (env.get("DIGEST_TO") or "").replace(";", ",").split(",") if a.strip()]
    user = (env.get("SMTP_USERNAME") or "").strip()
    password = (env.get("SMTP_PASSWORD") or "").replace(" ", "")  # Gmail shows app passwords with spaces
    missing = [name for name, val in (("DIGEST_TO", to), ("SMTP_USERNAME", user), ("SMTP_PASSWORD", password)) if not val]
    if missing:
        raise EmailConfigError("Missing email settings: " + ", ".join(missing))
    bad = [a for a in to if "@" not in a]
    if bad:
        raise EmailConfigError(f"Not an email address: {', '.join(bad)}")
    return {
        "to": to,
        "username": user,
        "password": password,
        "host": (env.get("SMTP_HOST") or "smtp.gmail.com").strip(),
        "port": int(env.get("SMTP_PORT") or 465),
        "sender": (env.get("DIGEST_FROM") or user).strip(),
    }


def build_message(subject: str, html: str, text: str, settings: dict) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr(("Daily News Check", settings["sender"]))
    msg["To"] = settings["sender"]  # real recipients go in BCC
    msg["Message-ID"] = make_msgid(domain=settings["sender"].split("@")[-1])
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    return msg


def send(subject: str, html: str, text: str, settings: dict) -> None:
    msg = build_message(subject, html, text, settings)
    context = ssl.create_default_context()
    if settings["port"] == 465:
        with smtplib.SMTP_SSL(settings["host"], settings["port"], context=context, timeout=30) as smtp:
            smtp.login(settings["username"], settings["password"])
            smtp.send_message(msg, to_addrs=settings["to"])
    else:
        with smtplib.SMTP(settings["host"], settings["port"], timeout=30) as smtp:
            smtp.starttls(context=context)
            smtp.login(settings["username"], settings["password"])
            smtp.send_message(msg, to_addrs=settings["to"])
