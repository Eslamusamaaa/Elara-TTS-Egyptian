"""Egyptian Arabic text normalizer for TTS.

A TTS model says exactly what it reads, so digits, currencies, dates, times and abbreviations are expanded into the
words an Egyptian speaker would say ("15" -> "خمستاشر", "200" -> "ميتين", "10:45" -> "حداشر إلا ربع").
Pure Python (no model, no GPU), covered by tests/test_normalizer.py.
"""
import re

# ----------------------------
# Core lexicon (Egyptian)
# ----------------------------

_AR_DIGITS = {
    0: "صفر", 1: "واحد", 2: "اتنين", 3: "تلاتة", 4: "أربعة", 5: "خمسة",
    6: "ستة", 7: "سبعة", 8: "تمانية", 9: "تسعة", 10: "عشرة",
    11: "حداشر", 12: "اتناشر", 13: "تلتاشر", 14: "أربعتاشر", 15: "خمستاشر",
    16: "ستاشر", 17: "سبعتاشر", 18: "تمانتاشر", 19: "تسعتاشر",
}

_AR_TENS = {
    20: "عشرين", 30: "تلاتين", 40: "أربعين", 50: "خمسين",
    60: "ستين", 70: "سبعين", 80: "تمانين", 90: "تسعين",
}

_AR_HUNDREDS = {
    100: "مية", 200: "ميتين", 300: "تلتمية", 400: "أربعمية",
    500: "خمسمية", 600: "ستمية", 700: "سبعمية",
    800: "تمنمية", 900: "تسعمية",
}

_SCALES = [
    (1_000_000_000, "مليار", "مليارين", "ملايير"),
    (1_000_000, "مليون", "مليونين", "ملايين"),
    (1_000, "ألف", "ألفين", "آلاف"),
]

# 1,500,000 / 1500 / 3.5 / 3,5 (a comma followed by exactly 3 digits is a thousands separator, otherwise a decimal mark)
NUM = r"-?(?:[\d٠-٩]{1,3}(?:[,٬][\d٠-٩]{3})+(?:[.٫][\d٠-٩]+)?|[\d٠-٩]+(?:[.,٫][\d٠-٩]+)?)"

_ARABIC_TO_WESTERN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

DECIMAL_WORD = "نقطة"
PERCENT_WORD = "في المية"

# (major singular, dual, plural, minor singular, dual, plural)
_EGP = ("جنيه", "جنيهين", "جنيهات", "قرش", "قرشين", "قروش")
_USD = ("دولار", "دولارين", "دولارات", "سنت", "سنتين", "سنتات")
_EUR = ("يورو", "يورو", "يورو", "سنت", "سنتين", "سنتات")

CURRENCY = {
    "EGP": _EGP, "ج": _EGP, "جنيه": _EGP, "LE": _EGP, "£": _EGP,
    "$": _USD, "USD": _USD,
    "€": _EUR, "EUR": _EUR,
}

_AR_ORDINALS = {
    1: "الأول", 2: "التاني", 3: "التالت", 4: "الرابع", 5: "الخامس",
    6: "السادس", 7: "السابع", 8: "التامن", 9: "التاسع", 10: "العاشر",
    11: "الحداشر", 12: "الاتناشر",
}

_AR_MONTHS = {
    1: "يناير", 2: "فبراير", 3: "مارس", 4: "أبريل", 5: "مايو", 6: "يونيو",
    7: "يوليو", 8: "أغسطس", 9: "سبتمبر", 10: "أكتوبر", 11: "نوفمبر", 12: "ديسمبر",
}

# ----------------------------
# Helper functions
# ----------------------------


def normalize_arabic_digits(text: str) -> str:
    return text.translate(_ARABIC_TO_WESTERN)


def get_plural_form(n: int, singular: str, dual: str, plural: str) -> str:
    """Counted-noun rule: 1 -> singular, 2 -> dual, 3-10 -> plural, 11 and above -> singular again."""
    if n == 1:
        return singular
    if n == 2:
        return dual
    if 3 <= n % 100 <= 10:
        return plural
    return singular


def num_token_to_decimal_string(token: str) -> str:
    """'1,500.5' -> '1500.5', '3,5' -> '3.5' (western digits, '.' as the decimal mark)."""
    t = normalize_arabic_digits(token).replace("٫", ".")
    if re.fullmatch(r"-?\d{1,3}(?:[,٬]\d{3})+(?:\.\d+)?", t):
        return t.replace(",", "").replace("٬", "")
    return t.replace("٬", "").replace(",", ".")


# ----------------------------
# Number to Egyptian Arabic
# ----------------------------


def int_to_egyptian_words(n: int) -> str:
    if n < 0:
        return "سالب " + int_to_egyptian_words(-n)
    if n < 20:
        return _AR_DIGITS[n]
    if n < 100:
        tens = (n // 10) * 10
        ones = n % 10
        if ones == 0:
            return _AR_TENS[tens]
        return f"{_AR_DIGITS[ones]} و{_AR_TENS[tens]}"
    if n < 1000:
        hundreds = (n // 100) * 100
        rest = n % 100
        if rest == 0:
            return _AR_HUNDREDS[hundreds]
        return f"{_AR_HUNDREDS[hundreds]} و{int_to_egyptian_words(rest)}"

    for scale_value, scale_singular, scale_dual, scale_plural in _SCALES:
        if n >= scale_value:
            major = n // scale_value
            rest = n % scale_value

            if major == 1:
                major_words = scale_singular
            elif major == 2:
                major_words = scale_dual
            elif major <= 10:
                major_words = f"{int_to_egyptian_words(major)} {scale_plural}"
            else:
                major_words = f"{int_to_egyptian_words(major)} {scale_singular}"

            if rest:
                major_words += f" و{int_to_egyptian_words(rest)}"
            return major_words

    return str(n)


def num_token_to_words(token: str) -> str:
    t = num_token_to_decimal_string(token)

    if not re.fullmatch(r"-?\d+(\.\d+)?", t):
        return token

    neg = t.startswith("-")
    if neg:
        t = t[1:]

    if "." in t:
        a, b = t.split(".", 1)
        a_words = int_to_egyptian_words(int(a)) if a else "صفر"
        b_words = " ".join(_AR_DIGITS[int(ch)] for ch in b if ch.isdigit())
        out = f"{a_words} {DECIMAL_WORD} {b_words}".strip()
    else:
        out = int_to_egyptian_words(int(t))

    return ("سالب " + out) if neg else out


# ----------------------------
# Specific pattern normalizers
# ----------------------------


def normalize_percent(text: str) -> str:
    def repl(m):
        return f"{num_token_to_words(m.group('num'))} {PERCENT_WORD}"

    return re.sub(r"(?P<num>" + NUM + r")\s*[%٪]+", repl, text)


def normalize_currency(text: str) -> str:
    def sym_first(m):
        sym = m.group("sym")
        num = m.group("num")

        if sym not in CURRENCY:
            return m.group(0)

        major_sg, major_du, major_pl, minor_sg, minor_du, minor_pl = CURRENCY[sym]
        t = num_token_to_decimal_string(num)

        if "." in t:
            a, b = t.split(".", 1)
            a_i = int(a) if a else 0
            b_i = int((b + "00")[:2])

            major_word = get_plural_form(a_i, major_sg, major_du, major_pl)

            if b_i == 0:
                return f"{int_to_egyptian_words(a_i)} {major_word}"

            minor_word = get_plural_form(b_i, minor_sg, minor_du, minor_pl)
            return f"{int_to_egyptian_words(a_i)} {major_word} و{int_to_egyptian_words(b_i)} {minor_word}"

        a_i = int(t)
        major_word = get_plural_form(a_i, major_sg, major_du, major_pl)
        return f"{num_token_to_words(num)} {major_word}"

    text = re.sub(r"(?P<sym>[$€£])\s*(?P<num>" + NUM + r")", sym_first, text)

    def num_first(m):
        num = m.group("num")
        cur = m.group("cur").strip()

        if cur not in CURRENCY:
            return m.group(0)

        major_sg, major_du, major_pl = CURRENCY[cur][:3]
        num_normalized = num_token_to_decimal_string(num)

        if "." not in num_normalized:
            major_word = get_plural_form(abs(int(num_normalized)), major_sg, major_du, major_pl)
        else:
            major_word = major_sg

        return f"{num_token_to_words(num)} {major_word}"

    # the currency word must end at a word boundary: "5 جامعات" is not "5 ج" + "امعات"
    return re.sub(r"(?P<num>" + NUM + r")\s*(?P<cur>EGP|USD|EUR|LE|جنيه|ج)(?![؀-ۿA-Za-z])", num_first, text)


def normalize_dates(text: str) -> str:
    def repl_slash(m):
        day = int(normalize_arabic_digits(m.group("day")))
        month = int(normalize_arabic_digits(m.group("month")))
        year = int(normalize_arabic_digits(m.group("year"))) if m.group("year") else None

        # "3-1" or "10-15" are scores or ranges, not dates: leave them for the range normalizer
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return m.group(0)
        if "-" in m.group(0) and year is None:
            return m.group(0)

        day_word = _AR_ORDINALS.get(day, int_to_egyptian_words(day))
        month_word = _AR_MONTHS[month]

        if year:
            return f"{day_word} {month_word} {int_to_egyptian_words(year)}"
        return f"{day_word} {month_word}"

    return re.sub(
        r"\b(?P<day>[\d٠-٩]{1,2})[/\-](?P<month>[\d٠-٩]{1,2})(?:[/\-](?P<year>[\d٠-٩]{2,4}))?\b",
        repl_slash,
        text,
    )


def normalize_time(text: str) -> str:
    def repl(m):
        hh = int(normalize_arabic_digits(m.group("hh")))
        mm = int(normalize_arabic_digits(m.group("mm")))

        h_words = int_to_egyptian_words(hh)

        if mm == 0:
            return f"{h_words} بالظبط"
        if mm == 15:
            return f"{h_words} وربع"
        if mm == 30:
            return f"{h_words} ونص"
        if mm == 45:
            return f"{int_to_egyptian_words((hh + 1) % 24)} إلا ربع"

        if mm == 1:
            return f"{h_words} ودقيقة"
        if mm == 2:
            return f"{h_words} ودقيقتين"
        return f"{h_words} و{int_to_egyptian_words(mm)} دقيقة"

    return re.sub(r"\b(?P<hh>[0-2]?[\d٠-٩]):(?P<mm>[0-5][\d٠-٩])\b", repl, text)


def normalize_ranges(text: str) -> str:
    def repl(m):
        return f"من {num_token_to_words(m.group('a'))} لحد {num_token_to_words(m.group('b'))}"

    return re.sub(r"\b(?P<a>" + NUM + r")\s*[-–—]\s*(?P<b>" + NUM + r")\b", repl, text)


def normalize_phone_like(text: str) -> str:
    """Read phone numbers digit by digit. Only +/0-prefixed strings of 8+ digits count: 1500000 is a number."""

    def repl(m):
        raw = normalize_arabic_digits(m.group(0)).strip()
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 8 or not (raw.startswith("+") or raw.startswith("0")):
            return m.group(0)
        return " ".join(_AR_DIGITS[int(ch)] for ch in digits)

    return re.sub(r"(?<![\d٠-٩,.])(\+?[\d٠-٩][\d٠-٩\s().\-]{6,}[\d٠-٩])", repl, text)


def normalize_plain_numbers(text: str) -> str:
    return re.sub(r"(?<![A-Za-zا-ي])(" + NUM + r")(?![A-Za-zا-ي])", lambda m: num_token_to_words(m.group(0)), text)


def normalize_abbreviations(text: str) -> str:
    abbrev_map = {
        r"\bم\.": "متر",
        r"\bكم\.": "كيلومتر",
        r"\bكجم\.": "كيلوجرام",
        r"\bد\.": "دكتور",
        r"\bأ\.د\.": "أستاذ دكتور",
        r"\bش\.": "شارع",
        r"\bص\.ب\.": "صندوق بريد",
    }
    for pattern, replacement in abbrev_map.items():
        text = re.sub(pattern, replacement, text)
    return text


def normalize_text_for_tts_egyptian(text: str) -> str:
    if not text or not text.strip():
        return ""

    text = normalize_arabic_digits(text.strip())

    # order matters: structured patterns first, bare numbers last
    text = normalize_dates(text)
    text = normalize_time(text)
    text = normalize_percent(text)
    text = normalize_currency(text)
    text = normalize_ranges(text)
    text = normalize_phone_like(text)
    text = normalize_abbreviations(text)
    text = normalize_plain_numbers(text)

    return re.sub(r"\s+", " ", text).strip()
