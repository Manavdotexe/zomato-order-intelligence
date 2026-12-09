
import re
from urllib.parse import urlparse


# Only these domains are allowed in assistant-generated links.
ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "zomato.com",
    "support.zomato.com",
}


def mask_email(match):
    email = match.group(0)
    local, domain = email.split("@", 1)

    if len(local) <= 1:
        masked_local = "*"
    else:
        masked_local = local[0] + "***"

    return f"{masked_local}@{domain}"


def mask_mobile(match):
    number = match.group(0)
    return number[:2] + "*" * (len(number) - 4) + number[-2:]


def mask_card(match):
    number = match.group(0)
    return "*" * (len(number) - 4) + number[-4:]


def mask_sensitive_information(text):
    # Email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        mask_email,
        text,
    )

    # 16-digit card-like numbers, optionally separated by spaces or hyphens.
    text = re.sub(
        r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
        mask_card,
        text,
    )

    # Indian 10-digit mobile numbers.
    # Avoid matching numbers embedded in longer digit sequences.
    text = re.sub(
        r"(?<!\d)[6-9]\d{9}(?!\d)",
        mask_mobile,
        text,
    )

    return text


def is_allowed_url(url):
    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"}:
        return False

    hostname = (parsed.hostname or "").lower()

    return (
        hostname in ALLOWED_DOMAINS
        or hostname.endswith(".zomato.com")
    )


def remove_unapproved_urls(text):
    url_pattern = re.compile(
        r"https?://[^\s<>\"]+|www\.[^\s<>\"]+",
        re.IGNORECASE,
    )

    def replace_url(match):
        url = match.group(0)
        candidate = url if url.startswith("http") else "https://" + url

        if is_allowed_url(candidate):
            return url

        return "[link removed]"

    return url_pattern.sub(replace_url, text)


def sanitize_output(text):
    if not isinstance(text, str):
        raise TypeError("Output must be a string.")

    text = mask_sensitive_information(text)
    text = remove_unapproved_urls(text)

    return text


if __name__ == "__main__":
    sample = (
        "Contact manav@gmail.com or call 9876543210. "
        "Card: 1234567812345678. "
        "Visit https://support.zomato.com/help "
        "or https://example.com."
    )

    print("Original:")
    print(sample)

    print("\nSanitized:")
    print(sanitize_output(sample))
