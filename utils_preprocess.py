import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
SPC_RE = re.compile(r"\s+")

def clean_keep_emoji_infer(s: str) -> str:
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(r"\1", s)
    s = SPC_RE.sub(" ", s).strip().lower()
    return s