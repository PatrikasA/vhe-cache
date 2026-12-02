from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import re
import unicodedata


def normalize_exact_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return _WS_RE.sub(" ", normalized).strip()


_WS_RE = re.compile(r"\s+")


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", stripped)


def _fp(pattern: str) -> str:
    return _strip_marks(pattern).replace("[ii]", "i")


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(_fp(pattern))


_FOLD_SUBS: tuple[tuple[re.Pattern[str], object], ...] = (
    (re.compile(r"(?<!\w)(\d+)-(?:oje|ojoje|os|osios|o|ojo|ame|ajame|aja|aji|asis|oji)"
                r"(?=\s+(?:palat\w*|kambar\w*|lov\w*)\b)"), r"\1"),
    (re.compile(r"(?<![\d.,/])\d{1,3}(?: \d{3})+(?!\d|[.,]\d)"),
     lambda m: m.group(0).replace(" ", "")),
    (re.compile(r"[‐‑‒–—―]"), " – "),
    (re.compile(r"(?<=\d)\s*-\s*(?=\d)"), " – "),
    (re.compile(r"\.{2,}|…"), " … "),
    (re.compile(r"(?<!\w)k\s*/\s*min(?!\w)"), " bpm "),
    (re.compile(r"(?<!\w)mm\s*hg(?!\w)"), " mmhg "),
    (re.compile(r"(?<!\w)milimetr\w*\s+gyvsidabr\w*(?:\s+stulpel\w*)?"), " mmhg "),
    (re.compile(r"(?<!\w)cm\s*hg(?!\w)"), " cmhg "),
    (re.compile(r"(?<!\w)centimetr\w*\s+gyvsidabr\w*(?:\s+stulpel\w*)?"), " cmhg "),
    (re.compile(r"(?<!\w)(?:k\s*pa|kilopaskal\w*)(?!\w)"), " kpa "),
    (re.compile(r"(?<!\w)(?:cm\s*h2o|centimetr\w*\s+vandens(?:\s+stulpel\w*)?)(?!\w)"), " cmh2o "),
    (re.compile(r"°\s*c(?!\w)"), " celsius "),
    (re.compile(r"(?<!\w)laipsn\w*(?:\s+celsij\w*)?(?!\w)"), " celsius "),
    (re.compile(r"(?<!\w)t\.\s*y\.(?!\w)"), " ty "),
    (re.compile(r"(?<=[^\W\d_])\s*/\s*(?=(?:min|minut\w*|minuc\w*|val|valand\w*|h|s|sek|"
                r"sekund\w*|par\w*|dien\w*)(?!\w))"), " perflow "),
)


def fold(text: str) -> str:
    folded = _strip_marks(normalize_exact_text(text)).replace("µ", "μ")
    for pattern, repl in _FOLD_SUBS:
        folded = pattern.sub(repl, folded)
    return _WS_RE.sub(" ", folded).strip()


def _decl(stems: dict[str, int], endings: tuple[str, ...]) -> dict[str, int]:
    return {stem + ending: value for stem, value in stems.items() for ending in endings}


_ONE_FORMS = frozenset({
    "vienas", "vieno", "vienam", "viena", "vienu", "viename", "vieni", "vienus",
    "vienais", "vienuose", "vienos", "vienai", "vienoje", "vienoms", "vienomis",
    "vienose", "vienu",
})
_UNIT_WORDS: dict[str, int] = {}
_UNIT_WORDS.update({w: 0 for w in ("nulis", "nulio", "nuliui", "nuli", "nuliu", "nulyje")})
_UNIT_WORDS.update({w: 1 for w in _ONE_FORMS})
_UNIT_WORDS.update({w: 2 for w in (
    "du", "dvi", "dvieju", "dviem", "dviems", "dviejuose", "dviejose", "dviejomis",
)})
_UNIT_WORDS.update({w: 3 for w in ("trys", "triju", "trims", "tris", "trimis", "trijuose", "trijose")})
_UNIT_WORDS.update(_decl(
    {"ketur": 4, "penk": 5, "ses": 6, "septyn": 7, "astuon": 8, "devyn": 9},
    ("i", "iu", "iems", "is", "iais", "iuose", "ios", "ioms", "ias", "iomis", "iose"),
))
_UNIT_WORDS.update(_decl(
    {"dvej": 2, "trej": 3},
    ("i", "os", "u", "iems", "oms", "us", "as", "ais", "omis", "uose", "ose"),
))
_UNIT_WORDS.update(_decl(
    {"ketver": 4, "penker": 5, "seser": 6, "septyner": 7, "astuoner": 8, "devyner": 9},
    ("i", "ios", "iu", "iems", "ioms", "ius", "ias", "iais", "iomis", "iuose", "iose"),
))
_TEEN_WORDS: dict[str, int] = {
    w: 10 for w in (
        "desimt", "desimties", "desimciai", "desimcia", "desimtyje", "desimtis",
        "desimti", "desimtimi", "desimciu",
    )
}
_TEEN_WORDS.update(_decl(
    {"vienuolik": 11, "dvylik": 12, "trylik": 13, "keturiolik": 14, "penkiolik": 15,
     "sesiolik": 16, "septyniolik": 17, "astuoniolik": 18, "devyniolik": 19},
    ("a", "os", "ai", "oje"),
))
_TEN_WORDS: dict[str, int] = {}
for _stem, _value in {
    "dvidesimt": 20, "trisdesimt": 30, "keturiasdesimt": 40, "penkiasdesimt": 50,
    "sesiasdesimt": 60, "septyniasdesimt": 70, "astuoniasdesimt": 80,
    "devyniasdesimt": 90,
}.items():
    _base = _stem[:-1]
    for _form in (_stem, _stem + "ies", _stem + "is", _stem + "i", _stem + "imi",
                  _base + "ciai", _base + "cia", _base + "ciu", _stem + "yje"):
        _TEN_WORDS[_form] = _value
_HUNDRED = frozenset({
    "simtas", "simto", "simtui", "simta", "simtu", "simte", "simtai", "simtams",
    "simtus", "simtais", "simtuose",
})
_THOUSAND = frozenset({
    "tukstantis", "tukstancio", "tukstanciui", "tukstanti", "tukstanciu",
    "tukstantyje", "tukstanciai", "tukstanciams", "tukstancius", "tukstanciais",
    "tukstanciuose",
})
_ORD_STEMS = {
    "pirm": 1, "antr": 2, "treci": 3, "ketvirt": 4, "penkt": 5, "sest": 6,
    "septint": 7, "astunt": 8, "devint": 9, "desimt": 10, "vienuolikt": 11,
    "dvylikt": 12, "trylikt": 13, "keturiolikt": 14, "penkiolikt": 15,
    "sesiolikt": 16, "septyniolikt": 17, "astuoniolikt": 18, "devyniolikt": 19,
    "dvidesimt": 20, "trisdesimt": 30, "keturiasdesimt": 40, "penkiasdesimt": 50,
    "sesiasdesimt": 60, "septyniasdesimt": 70, "astuoniasdesimt": 80,
    "devyniasdesimt": 90,
}
_ORD_ENDINGS = (
    "as", "o", "am", "a", "u", "ame", "oj", "oje", "i", "iems", "us", "ais",
    "uose", "os", "ai", "oms", "omis", "ose", "asis", "oji", "ojo", "ojoje",
    "ajame", "uoju", "aji", "uju", "ieji", "osios", "ojo", "ajai", "uosius",
    "aisiais", "ajam", "osioms", "ieji", "iuju", "uju",
    "aja", "asias", "iesiems", "uosiuose", "osiomis", "osiose",
)
_ORDINALS: dict[str, int] = {}
for _stem, _value in _ORD_STEMS.items():
    for _ending in _ORD_ENDINGS:
        _form = _stem + _ending
        if _form not in _TEEN_WORDS and _form not in _TEN_WORDS:
            _ORDINALS[_form] = _value
_DISCOURSE_ORDINALS = frozenset({"pirma", "antra", "trecia"})
_DISCOURSE_RAW = {"pirma": "pirma", "antra": "antra", "trecia": "trečia"}
_DECIMAL_MARKERS = frozenset({"kablelis", "kablelio", "taskas", "tasko"})
_HALF = frozenset({"puse", "puses", "pusei", "pusele"})
_ONE_AND_HALF = frozenset({"pusantro", "pusantros", "pusantru", "pusantra", "pusantrai"})
_HALF_HOUR_RE = re.compile(r"^pusvaland\w*$")
_APPROX: dict[str, str] = {}
_APPROX.update({w: "pair" for w in ("pora", "poros", "porai", "poroje")})
_APPROX.update({w: "few" for w in (
    "keli", "keliu", "keliems", "kelis", "keliais", "keliuose", "kelios", "kelioms",
    "kelias", "keliomis", "keliose", "keletas", "keleto", "keletui", "keleta", "keletu",
    "kelete",
)})
_APPROX.update({w: "teens" for w in ("keliolika", "keliolikos", "keliolikai", "keliolikoje")})
_APPROX.update({w: "tens" for w in (
    "keliasdesimt", "keliasdesimties", "keliasdesimciai", "keliasdesimcia", "keliasdesimtyje",
)})
_MULT_ADVERBS = {
    "dukart": 2, "triskart": 3, "keturiskart": 4, "penkiskart": 5, "sesiskart": 6,
    "septyniskart": 7, "astuoniskart": 8, "devyniskart": 9, "desimtkart": 10,
}
_HALF_ORDINAL = {
    "pus" + stem + ending: Decimal(value) - Decimal("0.5")
    for stem, value in _ORD_STEMS.items() if 3 <= value <= 10
    for ending in ("o", "os")
}


def _word_value(word: str) -> tuple[str, int] | None:
    if word in _UNIT_WORDS:
        return ("unit", _UNIT_WORDS[word])
    if word in _TEEN_WORDS:
        return ("teen", _TEEN_WORDS[word])
    if word in _TEN_WORDS:
        return ("ten", _TEN_WORDS[word])
    if word in _HUNDRED:
        return ("hundred", 100)
    if word in _THOUSAND:
        return ("thousand", 1000)
    return None


_UNITS: tuple[tuple[re.Pattern[str], str, str, Decimal], ...] = tuple(
    (re.compile(p), dim, unit, Decimal(factor)) for p, dim, unit, factor in (
        (r"^(?:μg|mcg|ug|mkg|mikrogram\w*)$", "mass", "ug", "1"),
        (r"^(?:mg|miligram\w*)$", "mass", "ug", "1000"),
        (r"^(?:g|gr|gram\w*)$", "mass", "ug", "1000000"),
        (r"^(?:kg|kilogram\w*)$", "mass", "ug", "1000000000"),
        (r"^(?:ml|mililitr\w*)$", "volume", "ml", "1"),
        (r"^(?:l|litr\w*)$", "volume", "ml", "1000"),
        (r"^(?:s|sek|sekund\w*)$", "time", "s", "1"),
        (r"^(?:min|minut\w*|minuc\w*)$", "time", "s", "60"),
        (r"^(?:h|val|valand\w*)$", "time", "s", "3600"),
        (r"^(?:par(?:a|os|ai|oje|u|as|oms|omis|ose))$", "time", "s", "86400"),
        (r"^(?:dien(?:a|os|ai|oje|u|as|oms|omis|ose|e))$", "time", "s", "86400"),
        (r"^(?:savait\w*)$", "time", "s", "604800"),
        (r"^(?:menes(?:is|io|i|iu|yje|iai|ius|iams|iais|iuose))$", "time", "s", "2592000"),
        (r"^(?:met(?:ai|u|us|ams|ais|uose))$", "years", "y", "1"),
        (r"^(?:mmhg)$", "pressure", "mmhg", "1"),
        (r"^(?:cmhg)$", "pressure", "mmhg", "10"),
        (r"^kpa$", "pressure", "kpa", "1"),
        (r"^cmh2o$", "pressure", "cmh2o", "1"),
        (r"^(?:%|proc\w*)$", "percent", "percent", "1"),
        (r"^(?:celsius)$", "temperature", "c", "1"),
        (r"^(?:bpm)$", "count", "times", "1"),
        (r"^(?:kart(?:as|o|ui|a|u|e|ai|us|ams|ais|uose))$", "count", "times", "1"),
        (r"^(?:vartojim\w*)$", "count", "times", "1"),
        (r"^(?:ipursk\w*|ipursim\w*|ispursk\w*|pursk\w*|puf\w*)$", "count", "puff", "1"),
        (r"^(?:tablet\w*)$", "count", "tablet", "1"),
        (r"^(?:ampul\w*)$", "count", "ampoule", "1"),
        (r"^(?:doz(?:e|es|ei|iu|ems|emis|ese|a))$", "count", "dose", "1"),
    )
)
_TIME_UNIT_SINGULAR_RE = re.compile(
    r"^(?:valand(?:a|os|ai)|par(?:a|os|ai)|dien(?:a|os|ai)|minut(?:e|es|ei)|"
    r"sekund(?:e|es|ei)|savait(?:e|es|ei)|menes(?:i|io|is))$"
)
_SPRAY_VERB_RE = re.compile(
    r"^(?:purk\w*|pursk\w*|ipurk\w*|ipursk\w*|paspau\w*|nuspau\w*|spaus\w*|spaud\w*)$"
)
_LABEL_NOUN_RE = re.compile(r"^(?:palat\w*|kambar\w*|lov(?:a|os|oje|ai|u))$")
_SKIPPABLE_SOLUTION = frozenset({
    "tirpalo", "vaisto", "preparato", "suspensijos", "eri", "erios", "eriu", "eji", "ejos", "eju",
})
_NONINTERROGATIVE_AFTER = frozenset({
    "imanoma", "galima", "tik", "galit", "galite", "ir", "jau",
    "minejau", "sakiau", "paskirta", "nurodyta", "reikia",
})

_MEDICATIONS = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:adrenalin\w*|epinefrin\w*)(?!\w)", "epinephrine"),
    (r"(?<!\w)(?:salbutamol\w*|albuterol\w*|ventolin\w*)(?!\w)", "salbutamol"),
    (r"(?<!\w)(?:hidrokortizon\w*|hydrocortison\w*)(?!\w)", "hydrocortisone"),
    (r"(?<!\w)(?:cefuroksim\w*|cefuroxim\w*)(?!\w)", "cefuroxime"),
    (r"(?<!\w)(?:chloropiramin\w*|chloropyramin\w*|suprastin\w*)(?!\w)", "chloropyramine"),
    (r"(?<!\w)(?:deksametazon\w*|dexamethason\w*)(?!\w)", "dexamethasone"),
    (r"(?<!\w)(?:prednizolon\w*|prednisolon\w*)(?!\w)", "prednisolone"),
    (r"(?<!\w)(?:ringer\w*)(?!\w)", "ringer"),
    (r"(?<!\w)(?:natrio\s+chlorid\w*|fiziologin\w*\s+tirpal\w*)(?!\w)", "saline"),
    (r"(?<!\w)(?:antibiotik\w*)(?!\w)", "antibiotic"),
    (r"(?<!\w)(?:antihistamin\w*)(?!\w)", "antihistamine"),
    (r"(?<!\w)(?:kortikosteroid\w*|gliukokortikoid\w*)(?!\w)", "corticosteroid"),
))
_ROUTES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:i\.\s*m\.?|i/m|im|intramuskul\w*|[įi]\s+raumen\w*|raumenin\w*)(?!\w)", "im"),
    (r"(?<!\w)(?:i\.\s*v\.?|i/v|iv|intraven\w*|[įi]\s+ven(?:a|as|u|oje|ose)|venin\w*)(?!\w)", "iv"),
    (r"(?<!\w)(?:s\.\s*c\.?|s/c|sc|subkutan\w*|po\s+od(?:a|os|oje))(?!\w)", "sc"),
    (r"(?<!\w)(?:p\.\s*o\.?|p/o|per\s+os|per\s+burn\w*|geriam\w*|išgert\w*)(?!\w)", "oral"),
    (r"(?<!\w)(?:inhali(?!ator)\w*|įkvepiam\w*|nebuliz\w*|purkštuv\w*|"
     r"per\s+(?:inhaliator|tarpin|spacer)\w*)(?!\w)", "inhaled"),
))
_DRAW_AIR = r"(?:į)?trauk\w*\s+orą"
_INHALE = rf"(?:įkvėp\w*|įkvep\w*|{_DRAW_AIR})"
_INHALATION_VERB_RE = _rx(rf"(?<!\w)(?:{_INHALE}|iškvėp\w*|kvėpuo\w*)(?!\w)")

_ACTIONS = tuple((_rx(p), c, fam) for p, c, fam in (
    (r"(?<!\w)nebetęs\w*(?!\w)", "stop", "stop"),
    (r"(?<!\w)(?:nutrauk\w*|sustabd\w*|stabd\w*|nustoj\w*|nustos\w*|nustot\w*|nustok\w*|"
     r"uždar\w*|atjung\w*)(?!\w)", "stop", "stop"),
    (r"(?<!\w)(?:pradėj\w*|pradė\w*|praded\w*|pradės\w*|pradėk\w*|pradėt\w*|paleid\w*|"
     r"paleis\w*|atnaujin\w*|įjung\w*)(?!\w)", "start", "start"),
    (r"(?<!\w)(?:tęsi(?!asi|esi)\w*|tęsk\w*|tęst\w*|tęs(?:ime|ite|iu)|toliau\s+leid\w*|"
     r"toliau\s+lašin\w*)(?!\w)", "continue", "continue"),
    (r"(?<!\w)(?:suleid\w*|suleis\w*|skyr(?!i(?:us|uje|aus|ui|u|ams|ais|uose)(?!\w))\w*|skirk\w*|skirt\w*|skirs\w*|skiri\w*|skiria\w*|"
     r"dav(?:ė|iau|ėme|ėte|ei|ė)\w*|duok\w*|duot\w*|duos\w*|duod\w*|sugird\w*|sulašin\w*|"
     r"lašin\w*|leidžiam\w*|įleid\w*|įleist\w*|įleis\w*|padav\w*|tiek\w*|teik\w*)(?!\w)",
     "administer", "give"),
    (r"(?<!\w)(?:gav(?:o|ome|au|ote|usi|ęs)|gaun\w*)(?!\w)", "administer_received", "give"),
    (r"(?<!\w)(?:uždėj\w*|uždėt\w*|uždėk\w*|uždės\w*|uždėd\w*|uždedam\w*|prijung\w*|"
     r"paduod\w*|užmauk\w*|užmov\w*)(?!\w)", "apply", "give"),
    (r"(?<!\w)(?:kvieč\w*|kviet\w*|kvies\w*|kviesk\w*|iškvie\w*|skambin\w*|paskambin\w*|"
     r"paskambins\w*|informav\w*|informuo\w*|informuos\w*|informuok\w*|praneš\w*|"
     r"susisiek\w*|susisiekt\w*|susisieks\w*|kreip\w*|pasitar\w*)(?!\w)", "call_or_inform", "call_or_inform"),
    (r"(?<!\w)(?:pasak\w*|sakyk\w*|sakys\w*)(?!\w)", "tell", None),
    (r"(?<!\w)(?:paguld\w*)(?!\w)", "position_lie_down", "position_lie_down"),
    (r"(?<!\w)(?:pasodin\w*)(?!\w)", "position_sit_up", "position_sit_up"),
    (r"(?<!\w)(?:pakel\w*|pakėl\w*)(?!\w)", "position_elevate", "position_elevate"),
    (r"(?<!\w)(?:nuleisk\w*|nuleid(?:o|au|ome|ote|žia|žiu|žiam|kite)\w*)(?!\w)",
     "position_lower", "position_lower"),
    (r"(?<!\w)(?:matav\w*|pamatu\w*|matuo\w*|matuoj\w*|įvertin\w*|vertin\w*|patikrin\w*|"
     r"tikrin\w*|pasitikrin\w*|stebė\w*|stebi\w*)(?!\w)", "assess", None),
    (r"(?<!\w)(?:dokument(?:uo|av)\w*|registr\w*|užregistr\w*|pažym\w*|įraš\w*|"
     r"užfiksuo\w*|užfiksav\w*|fiksuo\w*)(?!\w)", "document", None),
    (r"(?<!\w)(?:moky\w*|mokin\w*|išmoky\w*|išmokin\w*|paaiškin\w*|aiškin\w*)(?!\w)",
     "educate", None),
))
_CRITICAL_FAMILIES = frozenset({
    "stop", "start", "continue", "give", "call_or_inform", "position_lie_down",
    "position_sit_up", "position_elevate", "position_lower",
})
_NEG_ACTIONS = tuple(
    (re.compile(r"(?<!\w)ne(?:be)?(?:si)?" + p.pattern[len(r"(?<!\w)"):]), fam)
    for p, _, fam in _ACTIONS if fam in _CRITICAL_FAMILIES
)
_ANTONYMS = frozenset(frozenset(p) for p in (
    ("stop", "start"), ("stop", "continue"),
    ("position_lie_down", "position_sit_up"), ("position_elevate", "position_lower"),
))
_ENTITIES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:infuz\w*|lašel\w*)(?!\w)", "infusion"),
    (r"(?<!\w)(?:kateter\w*|kaniul\w*|venflon\w*)(?!\w)", "cannula"),
    (r"(?<!\w)(?:deguonies(?!\s+(?:saturacij|kiek\w*\s+kraujyj|įsotinim))|deguon(?!ies)\w*|o2)(?!\w)", "oxygen"),
    (r"(?<!\w)(?:kauk(?:ė|ės|ei|ę|e|ėje|ių|es))(?!\w)", "mask"),
    (r"(?<!\w)(?:kraujospūd\w*|arterin\w*\s+(?:kraujo\s+)?spaud\w*|kraujo\s+spaudim\w*|aks)(?!\w)",
     "blood_pressure"),
    (r"(?<!\w)(?:puls\w*|širdies\s+(?:dažn|susitraukim)\w*|šsd)(?!\w)", "pulse"),
    (r"(?<!\w)(?:saturacij\w*|spo2|deguonies\s+(?:kiek\w*\s+kraujyj\w*|įsotinim\w*)|"
     r"įsotinim\w*)(?!\w)", "saturation"),
    (r"(?<!\w)(?:kvėpavimo\s+dažn\w*)(?!\w)", "respiratory_rate"),
    (r"(?<!\w)(?:sąmon\w*|gks|glasg\w*|glazg\w*)(?!\w)", "consciousness"),
    (r"(?<!\w)(?:temperatūr\w*)(?!\w)", "temperature"),
    (r"(?<!\w)(?:od(?:a|os|ai|ą|oje))(?!\w)", "skin"),
    (r"(?<!\w)(?:kvėpavimo\s+tak\w*|bronch\w*(?!\s+spazm))(?!\w)", "airway"),
    (r"(?<!\w)(?:alerg\w*)(?!\w)", "allergy"),
    (r"(?<!\w)(?:apyrank\w*)(?!\w)", "wristband"),
    (r"(?<!\w)(?:ligos\s+istorij\w*|istorij\w*|medicin\w*\s+(?:įraš\w*|dokument\w*)|"
     r"kortel\w*|paciento\s+dokument\w*|dokumentacij\w*|dokumentuose)(?!\w)", "medical_record"),
    (r"(?<!\w)(?:paskyrim\w*\s+lap\w*|vaist\w*\s+lap\w*)(?!\w)", "medication_chart"),
    (r"(?<!\w)(?:koj\w*)(?!\w)", "legs"),
    (r"(?<!\w)(?:galv(?:a|os|ai|ą|oje|ų|as))(?!\w)", "head"),
    (r"(?<!\w)(?:liemen\w*|viršutin\w*\s+kūno\w*)(?!\w)", "torso"),
    (r"(?<!\w)(?:gimimo\s+dat\w*)(?!\w)", "date_of_birth"),
    (r"(?<!\w)(?:simptom\w*|požym\w*)(?!\w)", "symptom_mention"),
    (r"(?<!\w)(?:tapatyb\w*)(?!\w)", "identity"),
    (r"(?<!\w)(?:kit(?:as|a|o|ai|am|ą|u|ame|oje|i|ie|us|os)\s+(?:pacient|ligon)\w*)(?!\w)",
     "other_patient"),
    (r"(?<!\w)(?:dangtel\w*)(?!\w)", "inhaler_cap"),
    (r"(?<!\w)(?:gaubt\w*|korpus\w*|apvalkal\w*)(?!\w)", "inhaler_casing"),
    (r"(?<!\w)(?:kandikl\w*)(?!\w)", "inhaler_mouthpiece"),
    (r"(?<!\w)(?:skaitikl\w*)(?!\w)", "dose_counter"),
    (r"(?<!\w)(?:vožtuv\w*)(?!\w)", "valve"),
    (r"(?<!\w)(?:kapsul\w*)(?!\w)", "capsule"),
    (r"(?<!\w)(?:plauč\w*\s+uždegim\w*|uždegim\w*\s+plauč\w*|pneumonij\w*)(?!\w)",
     "diagnosis:pneumonia"),
))
_INHALER_PARTS = frozenset({"inhaler_cap", "inhaler_casing", "inhaler_mouthpiece", "dose_counter", "valve",
                            "capsule"})
_DEVICES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:inhaliator\w*|talpykl\w*|tarpin\w*|spacer\w*|prietais\w*|balionėl\w*)(?!\w)",
     "inhaler"),
))
_PERSONS = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:112|greit\w*\s+pagalb\w*|skub\w*\s+pagalb\w*|reanimacij\w*)(?!\w)", "emergency_help"),
    (r"(?<!\w)(?:gydytoj\w*|medik\w*)(?!\w)", "doctor"),
    (r"(?<!\w)(?:slaugytoj\w*|komand\w*)(?!\w)", "clinical_team"),
))
_VITAL_ENTITIES = frozenset({
    "blood_pressure", "pulse", "saturation", "respiratory_rate", "temperature",
    "consciousness",
})
_VITAL_UNITS = {
    "pulse": ("count", "times", "60"),
    "respiratory_rate": ("count", "times", "60"),
    "saturation": ("percent", "percent", None),
    "blood_pressure": ("pressure", "mmhg", None),
    "temperature": ("temperature", "c", None),
    "consciousness": ("score", "gcs", None),
}
_RR_VERB_RE = _rx(r"(?<!\w)kvėpuoj\w*(?!\w)")
_BARE_PRESSURE_RE = _rx(r"(?<!\w)spaudim\w*(?!\w)")
_CLINICAL_OBJECTS = frozenset({"infusion", "oxygen", "mask", "wristband", "cannula"})
_SYMPTOMS = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:švokšt\w*|švokšč\w*|švilp\w*|cyp\w*)(?!\w)", "wheeze"),
    (r"(?<!\w)(?:dusul\w*|dūst\w*|dust\w*|uždus\w*|oro\s+trūk\w*|trūk\w*\s+oro|"
     r"sting\w*\s+(?:oro|kvėpavim\w*)|sunk\w*\s+(?:\w+\s+)?kvėpuo\w*|sunkum\w*\s+kvėpuo\w*|"
     r"kvėpuo\w*\s+(?:\w+\s+)?sunk\w*|kvėpavim\w*\s+(?:\w+\s+)?(?:pa)?blog\w*|"
     r"(?:pa)?blog\w*\s+kvėpavim\w*|kvėpavim\w*\s+(?:\w+\s+)?sunk\w*|"
     r"vos\s+(?:\w+\s+)?kvėpuo\w*)(?!\w)", "dyspnea"),
    (r"(?<!\w)(?:bėrim\w*|dilgėlin\w*)(?!\w)", "rash"),
    (r"(?<!\w)(?:raudon\w*|paraud\w*)(?!\w)", "redness"),
    (r"(?<!\w)(?:patin\w*|edem\w*|tinst\w*)(?!\w)", "swelling"),
    (r"(?<!\w)(?:niež\w*)(?!\w)", "itching"),
    (r"(?<!\w)(?:skausm\w*|skaud\w*)(?!\w)", "pain"),
    (r"(?<!\w)(?:pykin\w*|vėm\w*)(?!\w)", "nausea_or_vomiting"),
    (r"(?<!\w)(?:normal\w*\s+kvėp\w*|kvėp\w*\s+normal\w*|laisvai\s+(?:\w+\s+)?kvėpuo\w*|"
     r"kvėpuo\w*\s+laisvai)(?!\w)", "normal_breathing"),
    (r"(?<!\w)(?:kosul\w*|kosėj\w*|kosti)(?!\w)", "cough"),
    (r"(?<!\w)(?:krūtin\w*\s+(?:su)?spaud\w*|(?:su)?spau(?:d|s|ž)\w*\s+krūtin\w*|"
     r"tempim\w*\s+krūtin\w*|krūtin\w*\s+tempim\w*)(?!\w)", "chest_tightness"),
    (r"(?<!\w)(?:(?:pra|pa)bu(?:d|n|s)\w*)(?!\w)", "nocturnal_symptoms"),
    (r"(?<!\w)(?:silpn\w*)(?!\w)", "weakness"),
    (r"(?<!\w)(?:širdies\s+plak\w*|plak\w*\s+šird\w*|(?:dažn|pagreitėj|padažnėj)\w*\s+puls\w*)(?!\w)",
     "palpitations_or_tachycardia"),
    (r"(?<!\w)(?:dreb\w*)(?!\w)", "tremor"),
    (r"(?<!\w)(?:(?:su)?dirg\w*)(?!\w)", "irritation"),
    (r"(?<!\w)(?:sausum\w*|išdžiūv\w*)(?!\w)", "dryness"),
    (r"(?<!\w)(?:mėšlung\w*|traukul\w*)(?!\w)", "cramps"),
    (r"(?<!\w)(?:svaig\w*|galvos\s+sukim\w*)(?!\w)", "dizziness"),
))
_NIGHT_RE = _rx(r"(?<!\w)(?:nakt\w*)(?!\w)")
_ATTACK_RE = _rx(r"(?<!\w)(?:priepuol\w*)(?!\w)")
_SYMPTOM_OBJECT_RE = _rx(
    r"(?<!\w)(?:priepuol\w*|spazm\w*|simptom\w*|požym\w*|jaust\w*|jausti|dust\w*|kosė\w*|"
    r"spausti|skaudėt\w*|niežėt\w*)(?!\w)"
)
_TECHNIQUE = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)iškvėp\w*\s+(?:toliau\s+)?nuo\s+(?:inhaliator|tarpin|kandikl|prietais)\w*(?!\w)",
     "exhale_away_from_device"),
    (r"(?<!\w)iškvėp\w*\s+į\s+(?:inhaliator|tarpin|kandikl|prietais)\w*(?!\w)", "exhale_into_device"),
    (rf"(?<!\w)(?:lėtai\w*[^.!?]*?{_INHALE}|{_INHALE}[^.!?]*?lėtai\w*)(?!\w)", "inhale_slowly"),
    (rf"(?<!\w)(?:greitai\w*[^.!?]*?{_INHALE}|{_INHALE}[^.!?]*?greitai\w*)(?!\w)", "inhale_quickly"),
    (rf"(?<!\w)(?:giliai\w*[^.!?]*?{_INHALE}|{_INHALE}[^.!?]*?giliai\w*)(?!\w)", "inhale_deeply"),
    (r"(?<!\w)(?:papurt\w*|supurt\w*|purtyk\w*|purtyt\w*|pakrat\w*|sukrat\w*|kratyk\w*|kratyt\w*|"
     r"suplak\w*|paplak\w*)(?!\w)",
     "shake_device"),
    (r"(?<!\w)(?:išspjau\w*|išspjov\w*|spjauk\w*|spjaut\w*)(?!\w)", "spit_out"),
    (r"(?<!\w)(?:sulaik\w*|ne(?:si)?kvėpuo\w*|(?:pa)?laik\w*\s+(?:orą|kvėpavimą)|"
     r"(?:orą|kvėpavimą)\s+(?:pa)?laik\w*)(?!\w)", "hold_breath"),
    (r"(?<!\w)(?:nuryk\w*|praryk\w*|nurij\w*|prarij\w*|nuryt\w*|praryt\w*)(?!\w)", "swallow"),
    (r"(?<!\w)(?:švar(?!b)\w*|valy\w*|nuvaly\w*|išvaly\w*)(?!\w)", "clean"),
    (r"(?<!\w)(?:vertikal\w*|stačiai)(?!\w)", "hold_vertical"),
    (r"(?<!\w)(?:lūp(?:omis|ų|as|os|ose|oms))(?!\w)", "seal_lips"),
    (r"(?<!\w)(?:(?:ištrauk|išsiim|išim)\w*\s+(?:\w+\s+)?kandikl\w*|"
     r"kandikl\w*\s+(?:\w+\s+)?(?:ištrauk|išsiim|išim)\w*)(?!\w)", "remove_mouthpiece"),
))
_DEVICE_STATES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:(?:uždėk|uždėt|uždėj|uždės|uždėd|uždedam|užmauk|užmov|užmaut|uždenk|uždeng)\w*"
     r"\s+(?:\w+\s+){0,3}dangtel\w*|dangtel\w*\s+(?:\w+\s+){0,3}"
     r"(?:uždėt|uždedam|uždėj|užmauk|užmov|užmaut|uždenk|uždeng)\w*|uždengt\w*)(?!\w)", "cap_on"),
    (r"(?<!\w)(?:(?:numauk|numaut|numov|nuim|atidaryk|atidaryt|atsuk)\w*\s+(?:\w+\s+){0,3}dangtel\w*|"
     r"dangtel\w*\s+(?:\w+\s+){0,3}(?:numauk|numaut|numov|nuim|atidaryk|atidaryt|atsuk)\w*)(?!\w)", "cap_off"),
))
_DEVICE_STATE_ANTONYMS = frozenset({frozenset(("cap_on", "cap_off"))})
_DURATIONS = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:trump\w*\s+(?:po)?veik\w*|veik\w*\s+trump\w*|trumpalaik\w*)(?!\w)", "short_acting"),
    (r"(?<!\w)(?:ilg\w*\s+(?:po)?veik\w*|veik\w*\s+ilg\w*|ilgalaik\w*)(?!\w)", "long_acting"),
))
_STATES_DIRECTIONAL = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:pager\w*|gerėj\w*|gerėja|geriau|palengvėj\w*|lengvėj\w*)(?!\w)", "improving"),
    (r"(?<!\w)(?:pablog\w*|blogėj\w*|blogiau|blogesn\w*|prasčiau|prastėj\w*|prastesn\w*|"
     r"pasunkėj\w*|sunkėj\w*)(?!\w)", "worsening"),
    (r"(?<!\w)(?:aukšt(?:as|a|o|ą|ai|i|us|os|esn\w*|ėj\w*)|padidėj\w*|padažnėj\w*|dažnėj\w*|"
     r"pagreitėj\w*|kyla|kilo|kils|pakil\w*|pakyl\w*)(?!\w)", "high_or_increased"),
    (r"(?<!\w)(?:žem(?:as|a|o|ą|ai|i|us|os|esn\w*|ėj\w*)|sumažėj\w*|sulėtėj\w*|lėtėj\w*|"
     r"suretėj\w*|retėj\w*|krent\w*|krito|kris|nukrit\w*|nukris\w*)(?!\w)", "low_or_decreased"),
    (r"(?<!\w)(?:sąmoning(?:a|as|i|os))(?!\w)", "conscious"),
    (r"(?<!\w)(?:nesąmoning\w*|be\s+sąmonės)(?!\w)", "unconscious"),
    (r"(?<!\w)(?:susiaur(?:ėja|ėjo|ės|ina|ino|ins)|siaurėj(?:a|o)|sutrauk(?:ia|ė|s))(?!\w)",
     "airway_narrowing"),
    (r"(?<!\w)(?:atsiver(?:ia|s)|atsivėrė|atver(?:ia|s)|atvėrė|(?:išsi|prasi|iš)?pleči(?:a)|"
     r"(?:išsi|prasi|iš)plėtė|(?:išsi|prasi|iš)plės|atpalaiduo(?:ja|s)|atpalaidavo|"
     r"atsipalaiduo(?:ja|s)|atsipalaidavo)(?!\w)", "airway_opening"),
))
_DIRECTIONAL_ANTONYMS = frozenset(frozenset(p) for p in (
    ("improving", "worsening"), ("high_or_increased", "low_or_decreased"),
    ("conscious", "unconscious"), ("airway_narrowing", "airway_opening"),
))
_STATES_GENERIC = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:gerai|gera\s+savijauta|stabil\w*|neblog\w*)(?!\w)", "stable_or_well"),
    (r"(?<!\w)(?:blogai|bloga\s+savijauta|nestabil\w*|prastai)(?!\w)", "unwell_or_unstable"),
))
_HEDGES = _rx(
    r"(?<!\w)(?:galbūt|gal\s+būt|turbūt|tikriausiai|lyg\s+ir|abejoju|kažin|"
    r"rodos|berods|regis|kiek\s+(?:prisimenu|pamenu|atsimenu)|jei(?:gu)?\s+neklystu)(?!\w)"
)
_UNCERTAINTY = _rx(
    r"(?<!\w)(?:nežinau|nežinome|nežino|neprisimenu|neprisimename|neprisimena|nebūtinai|"
    r"nesu\s+tikr\w*|nežinia)(?!\w)"
)
_BREATHING = tuple((_rx(p), c) for p, c in (
    (rf"(?<!\w){_DRAW_AIR}(?!\w)", "inhale"),
    (r"(?<!\w)įkvėp(?:kite|k|kime|ti|iu|ia|iate|iame|iau|ėte|siu|site|sime|s)(?!\w)", "inhale"),
    (r"(?<!\w)įkvep(?:iu|ia|iate|iame)(?!\w)", "inhale"),
    (r"(?<!\w)iškvėp(?:kite|k|kime|ti|iu|ia|iate|iame|iau|ėte|siu|site|sime|s)(?!\w)", "exhale"),
    (r"(?<!\w)iškvep(?:iu|ia|iate|iame)(?!\w)", "exhale"),
))
_RESTRICTIVE = _rx(
    r"(?<!\w)(?:tik\s+(?:jei|jeigu|kai|tada|tuomet|po|tuo\s+atveju|esant)|nebent)(?!\w)"
)
_TEMPORAL = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:šiandien\w*|šiąnakt|šįryt|šįvakar)(?!\w)", "today"),
    (r"(?<!\w)(?:vakar|užvakar|vakarykšt\w*)(?!\w)", "yesterday"),
    (r"(?<!\w)(?:rytoj|poryt|rytojaus)(?!\w)", "tomorrow"),
))
_UNLISTED_DRUG_SUFFIXES = (
    "cilin", "micin", "mycin", "oksacin", "prazol", "azol", "tidin", "artan",
    "pril", "olol", "dipin", "vastatin", "parin", "farin", "zepam", "zolam",
    "profen", "fenak", "etamol", "kain", "terol", "tropi", "tropin", "filin",
    "rizin", "tadin", "fenadin", "hidramin", "klopramid", "setron", "semid",
    "renalin", "sonid", "tazon", "kazon", "lukast", "kagon", "glicerin",
)
_UNLISTED_DRUG_NAMES = (
    "aspirin", "acetilsalicil", "insulin", "heparin", "morfin", "fentanil",
    "tramadol", "ketorolak", "ketamin", "propofol", "metamizol", "nalokson",
    "vazopresin", "atropin", "dopamin", "dobutamin", "klemastin", "gliukoz",
    "magnio\\s+sulfat", "kalcio\\s+gliukonat", "kalcio\\s+chlorid",
    "kalio\\s+chlorid", "natrio\\s+bikarbonat", "amiodaron", "digoksin",
    "kodein", "oksitocin", "klopidogrel",
)
_UNLISTED_DRUG_RE = re.compile(
    r"(?<!\w)(?P<stem>[a-z]{3,}(?:" + "|".join(_UNLISTED_DRUG_SUFFIXES) + r")"
    r"|(?:" + "|".join(_UNLISTED_DRUG_NAMES) + r"))[a-z]*(?!\w)"
)
_BODY_SITES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:šlaun\w*)(?!\w)", "thigh"),
    (r"(?<!\w)(?:sėdmen\w*|sėdyn\w*)(?!\w)", "gluteal"),
    (r"(?<!\w)(?:žast\w*|deltin\w*|deltoid\w*|pet(?:ys|ies|į|yje|ims|im))(?!\w)", "upper_arm"),
    (r"(?<!\w)(?:dilb\w*)(?!\w)", "forearm"),
    (r"(?<!\w)(?:pilv\w*)(?!\w)", "abdomen"),
    (r"(?<!\w)(?:liežuv\w*)(?!\w)", "tongue"),
    (r"(?<!\w)(?:nos(?:is|ies|į|yje|ims))(?!\w)", "nose"),
))
_AMOUNT_CHANGE = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:daugiau|didesn\w*|padidin\w*|didin\w*|padvigubin\w*|dvigub\w*|"
     r"trigub\w*|greičiau|greitesn\w*|pagreitin\w*)(?!\w)", "increase"),
    (r"(?<!\w)(?:mažiau|mažesn\w*|sumažin\w*|mažin\w*|perpus|lėčiau|lėtesn\w*|"
     r"sulėtin\w*)(?!\w)", "decrease"),
))
_AMOUNT_CONTEXT_RE = _rx(r"(?<!\w)(?:doz\w*|greit(?:is|į|io|ą)|tėkm\w*|srov\w*)(?!\w)")
_RESOLUTION = _rx(
    r"(?<!\w)(?:išnyk\w*|pranyk\w*|praėj(?:o|ę|usi|ęs)|praeina|praeis|praėję|dingo|"
    r"dingsta|atslūg\w*|nebeliko|nebėra)(?!\w)"
)
_ADJ_ENDINGS = r"(?:as|a|ą|o|ui|u|ame|oje|i|ų|us|os|ose|ąjį|asis|oji|ąją|ojo|ųjų|ieji|osios|uoju)"
_ATTRIBUTES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:gelbėj\w*|gelbėt\w*|gelbst\w*|simptomin\w*)(?!\w)", "class:reliever"),
    (r"(?<!\w)(?:kontroliuojam" + _ADJ_ENDINGS + r"|kontrolin\w*|profilaktin\w*|"
     r"prevencin\w*|palaikomoj\w*|palaikomas\w*|palaikomąj\w*)(?!\w)", "class:controller"),
    (r"(?<!\w)mėlyn" + _ADJ_ENDINGS + r"(?!\w)", "colour:blue"),
    (r"(?<!\w)rud" + _ADJ_ENDINGS + r"(?!\w)", "colour:brown"),
    (r"(?<!\w)oranžin" + _ADJ_ENDINGS + r"(?!\w)", "colour:orange"),
    (r"(?<!\w)violetin" + _ADJ_ENDINGS + r"(?!\w)", "colour:purple"),
    (r"(?<!\w)žal(?:i|ia|ią|io|ios|iu|iems)(?!\w)", "colour:green"),
    (r"(?<!\w)gelton" + _ADJ_ENDINGS + r"(?!\w)", "colour:yellow"),
    (r"(?<!\w)pilk" + _ADJ_ENDINGS + r"(?!\w)", "colour:grey"),
))
_FIRST_MARKERS = frozenset({"pirmiausia", "pirmiausiai"})
_SEQUENCE_THEN = frozenset({"tada", "tuomet", "paskui", "veliau", "paskiau"})
_AFTER_BREATH_PARTICIPLES = frozenset({
    "ikvepe", "ikvepus", "ikvepusi", "ikvepes", "ikvepusios", "ikvepusiems",
    "iskvepe", "iskvepus", "iskvepusi", "iskvepes", "iskvepusios", "iskvepusiems",
})
_CHANGE_STATES = frozenset({"worsening", "high_or_increased", "low_or_decreased"})

_STATUS_HEADS = tuple((re.compile(p), s) for p, s in (
    (r"^ruos\w*$", "preparing"),
    (r"^(?:ketin|planuo|planav|zad)\w*$", "intended"),
    (r"^(?:reikes|teks|tures|turesiu|turesime|turesite|noriu|norime|noreciau)$", "intended"),
    (r"^(?:paskirta|paskirtas|paskirti|paskirtos|nurodyta|nurodytas|nurodyti|liepta|"
     r"paskyre|nurode|liepe)$", "ordered"),
    (r"^lauk\w*$", "waiting"),
    (r"^(?:reikia|reiketu|butina|butinai|privalau|privalome|privalote|privaloma|privalo|"
     r"prasau|prasome|galite|galima|gali|galime|galiu|turite|turi|turiu|turime|tenka|"
     r"verta|patartina|rekomenduojama|rekomenduoju|reiketu)$", "directive"),
))
_STATUS_SKIP = frozenset({
    "dar", "tik", "jau", "dabar", "vis", "pat", "tuoj", "netrukus", "greitai", "skubiai",
    "nedelsiant", "kuo", "greiciau", "is", "karto", "taip", "pat", "ir", "gal", "vel",
    "jums", "jus", "jai", "jam", "man", "jiems", "pacientei", "pacientui",
})
_PPP_PLANNED = frozenset({"bus", "busime", "busite", "busiu"})
_STATUS_CLASS = {"progress": "current", "future": "current"}
_ASPECT_STOP_RE = _rx(r"(?<!\w)(?:baig\w*|baik(?:ite|ime)?|liaut\w*|liauj\w*|liauk\w*|liov\w*)(?!\w)")
_NOW_WORDS = frozenset({"dabar", "dar", "jau", "siuo", "siuomet"})
_PPP_DONE = frozenset({"buvo", "yra", "jau", "buvome", "buvau"})
_YTI_PRESENT_RE = re.compile(r"(?:stabd|guld|gird)(?:au|ai|o|ome|ote|om|ot)$")
_PAST_ENDINGS = ("iau", "jau", "au", "ausi", "eme", "ete", "emes", "etes", "ome", "ote",
                 "omes", "otes", "esi", "osi", "ai", "ei")
_PRESENT_PLURAL_ENDINGS = ("ame", "ate", "ime", "ite", "ames", "ates", "imes", "ites",
                           "uosi", "asi", "iam")
_CONDITION_WORDS = frozenset({"jei", "jeigu", "kol", "nebent", "esant", "prireikus"})
_CONDITION_GERUND_RE = re.compile(
    r"^(?:pablogejus|pasunkejus|padaznejus|sumazejus|padidejus|suretejus|pajutus|kilus|"
    r"iskilus|prireikus|atsiradus|nukritus|pakilus|perdozavus|palietus|pajutusi|pajutes)$"
)
_NOT_RESTRICTIVE_AFTER_TIK = frozenset({
    "ne", "prasau", "prasome", "prasyciau", "svarbu", "noreciau", "kad", "tiek", "ka",
    "tai", "taip", "jei", "jeigu", "kai",
})
_IMPLICIT_NEG = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:praleid\w*|praleis\w*)(?!\w)", "skip"),
    (r"(?<!\w)(?:atidė(?!lio)\w*|atided\w*|atidės\w*)(?!\w)", "postpone"),
    (r"(?<!\w)(?:palik\w*|paliek\w*)\s+(?:\w+\s+)?(?:vėliau|vėlesn\w*)(?!\w)", "postpone"),
    (r"(?<!\w)vargu\s+ar(?!\w)", "hardly"),
    (r"(?<!\w)(?:atkrent\w*|atkrito)(?!\w)", "drop"),
    (r"(?<!\w)(?:apsiei\w*|apseit\w*|apsieis\w*)\s+be(?!\w)", "without"),
    (r"(?<!\w)(?:nebereik\w*|nebebūtin\w*)(?!\w)", "no_longer"),
))
_NAME_DECLENSIONS = {
    "a": ("a", "os", "ai", "oje", "u", "om", "omis"),
    "e": ("e", "es", "ei", "eje", "emis"),
    "as": ("as", "o", "ui", "a", "u", "ai", "e"),
    "us": ("us", "aus", "ui", "u", "umi", "uje"),
    "ius": ("ius", "iaus", "iui", "iu", "iumi", "iuje"),
    "is": ("is", "io", "iui", "i", "iu", "yje"),
    "fixed": ("",),
}
_NAME_STEMS = {
    "a": ("marij", "on", "monik", "marin", "janin", "iren", "ingrid", "jurgit", "laur",
          "kristin", "kotryn", "aldon", "vilij", "aurelij", "simon", "vaid", "justin",
          "sandr", "jolant", "regin", "renat", "elen", "zit", "violet", "edit", "gabij",
          "mild", "ras", "ev"),
    "e": ("agn", "ugn", "egl", "aist", "ramun", "danut", "birut", "nijol", "giedr"),
    "as": ("jon", "petr", "tom", "luk", "vyt", "algird", "kazimier", "antan", "juoz",
           "vytaut", "mindaug", "dominyk", "mant", "arn", "povil", "rok", "edvard"),
    "us": ("andri", "pauli", "dari", "julij"),
    "ius": ("jarusevic", "mar"),
    "is": ("jurg", "kestut"),
    "fixed": ("mei",),
}
_PERSONA_NAME_STEMS = frozenset({"marij", "mei", "jarusevic"})
_PERSONA_OF_STEM = {"marij": "persona:patient", "mei": "persona:patient",
                    "jarusevic": "persona:doctor"}
_NAME_FORMS: dict[str, str] = {
    _stem + _ending: _stem
    for _decl_key, _stems in _NAME_STEMS.items()
    for _stem in _stems
    for _ending in _NAME_DECLENSIONS[_decl_key]
    if len(_stem + _ending) >= 3
}
_PATIENT_SEX = (
    (re.compile(r"^(?:pacient|ligon)(?:ė|ės|ei|ę|ėje|ėms|ėmis|ių)$"), "f"),
    (re.compile(r"^(?:pacient|ligon)(?:as|o|ui|ą|u|ai|ams|us|ais)$"), "m"),
)
_PATIENT_NAME_STEMS = frozenset({"marij", "mei"})
_PRONOUN_PERSONS = {"mano": "1", "musu": "1", "jusu": "2", "tavo": "2"}
_DISCOURSE_SUBJECTS = {"as": "1", "mes": "1", "tu": "2", "jus": "2",
                       "jis": "3", "ji": "3", "jie": "3", "jos": "3"}
_DISCOURSE_SUBJECT_RE = re.compile(
    r"\b(?P<subject>as|mes|tu|jus|jis|ji|jie|jos)\s+"
    r"(?:(?:jau|tikrai|gerai|viska)\s+){0,2}"
    r"(?:ne)?(?P<verb>suprat\w*|suprant\w*|isidem\w*|perskait\w*)\b")
_PERSON_ENDINGS = (
    ("siuosi", "1"), ("simes", "1p"), ("sites", "2"), ("kimes", "1p"), ("kites", "2"),
    ("iuosi", "1"), ("uosi", "1"), ("ausi", "1"), ("sime", "1p"), ("site", "2"),
    ("kime", "1p"), ("kite", "2"), ("ames", "1p"), ("imes", "1p"), ("omes", "1p"),
    ("emes", "1p"), ("ates", "2"), ("ites", "2"), ("otes", "2"), ("etes", "2"),
    ("siu", "1"), ("iau", "1"), ("ame", "1p"), ("ime", "1p"), ("ome", "1p"), ("eme", "1p"),
    ("ate", "2"), ("ite", "2"), ("ote", "2"), ("ete", "2"), ("au", "1"),
    ("iam", "1p"),
)
_RELATIVES = _rx(
    r"(?<!\w)(?:dukr\w*|dukt(?:ė|er\w*)|sūn(?:us|aus|ui|ų|umi|ūs)|vyr(?:as|o|ui|ą|u|e)|"
    r"žmon(?:a|os|ai|ą|a)|mam(?:a|os|ai|ą|yt\w*)|motin\w*|tėv(?:as|o|ui|ą|ai|ams|us|ų)|"
    r"tėt\w*|ses(?:uo|ers|eriai|erį|erim)|brol\w*|artim(?:ieji|iesiems|ųjų|uosius|asis|ajam|"
    r"ojo|ieji|i)|giminaič\w*|globėj\w*)(?!\w)"
)
_IMPLIED_ROUTES = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:sugird\w*|girdy\w*|gird(?:au|ė|ome|o)\w*|išgerk\w*|išgėr\w*|išgert\w*|"
     r"nuryk\w*|praryk\w*)(?!\w)", "oral"),
    (r"(?<!\w)(?:sulašin\w*|lašin\w*|infuz\w*|lašel\w*)(?!\w)", "iv"),
))
_BRAND_DRUG_NAMES = (
    "berodual", "seretid", "pulmicort", "atrovent", "symbicort", "flixotid", "zinacef",
    "solu\\s*-?\\s*cortef", "solucortef", "medrol", "fenistil", "zyrtec", "claritin",
    "nurofen", "ibuprofen", "paracetamol", "no\\s*-?\\s*spa",
)
_MED_STEMS = (
    "adrenalin", "epinefrin", "salbutamol", "albuterol", "hidrokortizon", "hydrocortison",
    "cefuroksim", "cefuroxim", "chloropiramin", "deksametazon", "dexamethason",
    "prednizolon", "prednisolon",
)
_COMPOUND_MED_RE = re.compile(
    r"(?<!\w)(?P<stem>[a-z]{2,}(?:" + "|".join(_MED_STEMS) + r"))[a-z]*(?!\w)"
)
_PER_KG_WORDS = frozenset({"kilogramui", "kg", "kilogramu", "kilogramo", "kilograma"})
_BRAND_DRUG_RE = re.compile(
    r"(?<!\w)(?P<stem>(?:" + "|".join(_BRAND_DRUG_NAMES) + r")|[a-z]{3,}zonid)[a-z]*(?!\w)"
)
_SIMULTANEOUS_PAIRS = frozenset({("tuo", "pat"), ("tuo", "paciu"), ("vienu", "metu")})
_ORDER_KINDS = ("after:", "before:", "during:", "simultaneous", "urgency:later")

_QUESTION_WORDS = frozenset({
    "ar", "kaip", "kiek", "kada", "kur", "kodel", "koks", "kokia", "kokie",
    "kokios", "kokio", "kokiu", "kokius", "kokias", "kuris", "kuri", "kuria",
    "kurie", "ka", "kam",
})
_NUMBER_WORD_RX = "(?:" + "|".join(sorted(
    set(_UNIT_WORDS) | set(_TEEN_WORDS) | set(_TEN_WORDS) | _HUNDRED | _THOUSAND
    | _HALF | _ONE_AND_HALF, key=len, reverse=True,
)) + r")(?!\w)"
_BOUNDS = tuple((re.compile(p), b) for p, b in (
    (r"(?<!\w)ne\s+(?:daugiau|dazniau|ilgiau|veliau)\s+(?:kaip|nei|negu)(?!\w)", "max"),
    (r"(?<!\w)ne\s+(?:maziau|trumpiau|anksciau|reciau)\s+(?:kaip|nei|negu)(?!\w)", "min"),
    (r"(?<!\w)ne\s+(?:mazesn|zemesn|trumpesn|jaunesn)\w*\s+(?:kaip|nei|negu)(?!\w)", "min"),
    (r"(?<!\w)ne\s+(?:didesn|aukstesn|ilgesn|vyresn)\w*\s+(?:kaip|nei|negu)(?!\w)", "max"),
    (r"(?<!\w)ne\s+(?:daugiau|dazniau)(?!\w)", "max"),
    (r"(?<!\w)ne\s+maziau(?!\w)", "min"),
    (r"(?<!\w)(?:daugiausia|daugiausiai|maksimal\w*|didziausi\w*|nevirs\w*|ne\s+virs\w*)(?!\w)", "max"),
    (r"(?<!\w)(?:maziausiai|maziausia|bent|minimal\w*)(?!\w)", "min"),
    (r"(?<!\w)(?:daugiau|dazniau|ilgiau|veliau|auksciau|virs)\s+(?:kaip|nei|negu)(?!\w)", "gt"),
    (r"(?<!\w)(?:maziau|trumpiau|reciau|anksciau|zemiau)\s+(?:kaip|nei|negu)(?!\w)", "lt"),
    (r"(?<!\w)(?:didesn|aukstesn|ilgesn|vyresn)\w*\s+(?:kaip|nei|negu)(?!\w)", "gt"),
    (r"(?<!\w)(?:mazesn|zemesn|trumpesn|jaunesn)\w*\s+(?:kaip|nei|negu)(?!\w)", "lt"),
    (r"(?<!\w)(?:virs|auksciau)(?=\s+(?:\d|" + _NUMBER_WORD_RX + r"))", "gt"),
    (r"(?<!\w)zemiau(?=\s+(?:\d|" + _NUMBER_WORD_RX + r"))", "lt"),
    (r"(?<!\w)iki(?=\s+(?:\d|[^\W\d_]))", "max"),
))
_CORRECTION_RE = re.compile(
    r"(?<!\w)(?:atsiprasau|pataisau|pasitaisau|pasitaisysiu|tiksliau(?:\s+sakant)?|suklydau|"
    r"klydau|atsaukiu|noriu\s+pataisyti|turejau\s+omen(?:yje|y|e)|norejau\s+pasakyti|ne\s+ne)(?!\w)"
    r"|(?<=[,–…])\s*ne\s*,"
    r"|(?<!\w)o\s+ne\s*,"
    r"|(?<!\w)ne\s*,(?=\s*ne(?!\w))"
)
_LEXICALIZED_NEG_RE = _rx(
    r"(?<!\w)(?:nedelsiant|nedelsdam\w*|nedelsiam\w*|neatidėliojant|nemažai|nemaža|nebent|"
    r"neseniai|nepaisant|negalavim\w*|negaluo\w*|nemokam\w*|nepamiršk\w*|nepamiršt\w*|"
    r"neužmiršk\w*|neužmiršt\w*|nesirgk\w*|netrukus|neretai|nebloga\w*|nebetęs\w*|"
    r"ne(?:si)?kvėpuo\w*)(?!\w)"
    r"|(?<!\w)be\s+(?:to|abejo|delsimo|reikalo)(?!\w)"
    r"|(?<!\w)ne\s+tik(?!\w)"
)
_NEG_WORDS = (
    "ne", "nera", "nebuvo", "nebus", "nebera", "nesu", "nesi", "niekada", "niekuomet", "niekas",
    "nieko", "niekam", "niekur", "joks", "jokia", "jokio", "jokios", "jokiu",
    "jokie", "jokiems", "jokioms", "jokiomis", "jokiais", "joki", "jokius", "jokias",
)
_NEG_VERB_STEMS = (
    "sulei", "lei", "skir", "skyr", "duo", "dav", "gav", "gaun", "vartoj", "vartot",
    "vartos", "naudo", "lasin", "tiek", "teik", "prijung", "uzdej", "uzdet", "uzdek",
    "uzdes", "uzded", "ded", "dej", "det", "nutrauk", "sustabd", "stabd", "prad",
    "tes", "keis", "keit", "keic", "dar",
    "ikvep", "iskvep", "kvep", "pursk", "purk", "spaus", "spaud", "pus", "put",
    "plau", "skalau", "spjau", "ryk", "ryt", "rij", "laik", "palik", "istrauk",
    "trauk", "kratyk", "krat", "purt", "sulaik", "valg", "ger", "mieg",
    "matav", "matuo", "tikrin", "patikrin", "vertin", "ivertin", "steb", "pasteb",
    "pazym", "zym", "registr", "uzregistr", "iras", "rasy", "dokument", "fiksuo",
    "uzfiksuo", "pranes", "inform", "kviet", "kvies", "kvie", "skamb", "paskamb",
    "kreip", "klaus", "paklaus", "pasak", "sak", "saky", "aiskin", "paaiskin", "mok",
    "kalb", "nor",
    "jauc", "jaut", "tur", "gal", "reik", "prireik", "bu", "zin", "supran",
    "suprat", "prisimen", "prisimin", "atsimen", "atsimin", "spej", "spet", "spes",
    "spek", "pavyk", "svok", "dust", "dus", "patin", "niez", "skaud", "paraud",
    "pastebi", "girde", "girdi", "eik", "eit", "ein", "perkais", "perkait", "kais", "kait",
    "paguld", "pasodin", "pakel", "nuleid",
    "tinkam", "teising", "tiksl", "pakankam", "reguliar", "normal", "saug", "sveik", "svar",
    "sandar",
)
_GLOBAL_NEG_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(_NEG_WORDS) + r")(?!\w)"
    r"|(?<!\w)ne(?:be)?(?:si)?(?:" + "|".join(sorted(_NEG_VERB_STEMS, key=len, reverse=True)) + r")\w*"
    r"|(?<!\w)(?:pamirs|uzmirs)(?:au|o|ome|ote|ai|ta|tas|ti)(?!\w)"
    r"|(?<!\w)atsisak\w*"
)
_NE_WORD_RE = re.compile(r"(?<!\w)ne[^\W\d_]{3,}")
_NE_NON_NEGATING_PREFIXES = (
    "nesiot", "nesioj", "nesiok",
    "nesci", "nestuma", "nestumo", "nestumu", "nestume",
    "nerimas", "nerimo", "nerimu", "nerima", "nerime",
    "nerv", "neur", "neutral", "nebuliz", "nefr", "neonat",
    "netgi", "netekim",
    "nedels", "neatideli",
    "neaiskum",
)
_PREPOSITIONS = frozenset({
    "i", "per", "ant", "su", "nuo", "prie", "is", "po", "pries", "del", "uz",
    "tarp", "pagal", "apie", "link", "ties", "be",
})
_PRONOUNS = frozenset({
    "jus", "jums", "jusu", "jumis", "jumyse", "tu", "tau", "tavo", "tave", "as",
    "man", "mano", "mane", "ji", "jis", "jai", "jam", "jos", "jo", "ja",
})
_NAME_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_TOKEN_RE = re.compile(
    r"cmh2o|\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|%|[^\W\d_]+|[.;:!?,…–]",
    re.UNICODE,
)
_SENT_BREAK = frozenset({".", "!", "?"})
_ADDITIVE = frozenset({"ir", "bei", "dar", "plius"})
_BODY_WEIGHT_WORDS = frozenset({"kuno", "svorio", "mases"})
_REPEAT_ANY = frozenset({"dar", "plius"})
_REPEAT_DOSE = frozenset({"ir", "bei"})
_URGENT_WORDS = frozenset({
    "nedelsiant", "nedelsdami", "nedelsdamas", "nedelsdama", "nedelskite", "skubiai",
    "tuojau",
})
_CLAUSE_BREAK = frozenset({".", ";", ":", "!", "?", ",", "…", "ir", "o", "bei", "taciau", "bet"})


@dataclass
class _Tok:
    text: str
    start: int
    end: int


@dataclass
class _Val:
    first: int
    last: int
    value: str
    dim: str | None = None
    unit: str | None = None
    period: str | None = None
    qualifier: str = "plain"
    bound: str | None = None
    ordinal: bool = False
    label: str | None = None
    raw: str | None = None
    seq_key: str | None = None

    def token(self) -> str:
        if self.label is not None:
            return f"{self.label}={self.value}"
        if self.dim is None:
            core = ("ord:" if self.ordinal else "") + self.value
        else:
            core = f"{self.value}:{self.unit}"
            if self.period:
                core += f"/{self.period}"
        parts = [core]
        qualifier = self.qualifier
        if self.dim == "time" and qualifier in {"plain", "within"}:
            qualifier = "plain"
        if qualifier != "plain":
            parts.append(qualifier)
        if self.bound:
            parts.append(self.bound)
        return "|".join(parts)

    def kind(self) -> tuple:
        return (self.dim, self.unit, self.ordinal, self.label)


@dataclass(frozen=True)
class FactSignature:
    medications: tuple[str, ...]
    routes: tuple[str, ...]
    quantities: tuple[str, ...]
    free_numbers: tuple[str, ...]
    labels: tuple[str, ...]
    bindings: tuple[str, ...]
    entities: tuple[str, ...]
    persons: tuple[str, ...]
    devices: tuple[str, ...]
    clinical_symptoms: tuple[str, ...]
    technique_facts: tuple[str, ...]
    durations: tuple[str, ...]
    states_directional: tuple[str, ...]
    states_generic: tuple[str, ...]
    actions: tuple[str, ...]
    critical_actions: tuple[str, ...]
    tense: tuple[str, ...]
    question: bool
    negative: bool
    negated_facts: tuple[str, ...]
    hedge: bool
    uncertain: bool
    restrictive: bool
    breathing: tuple[str, ...]
    device_states: tuple[str, ...]
    temporal: tuple[str, ...]
    answer: str | None
    names: tuple[str, ...]
    has_dose: bool
    dosing: bool = False
    corrections: tuple[str, ...] = ()
    inherited: tuple[str, ...] = ()
    filtered_actions: tuple[str, ...] = ()
    negated_stems: tuple[str, ...] = ()
    asserted_stems: tuple[str, ...] = ()
    relations: tuple[str, ...] = ()
    body_sites: tuple[str, ...] = ()
    amount_change: tuple[str, ...] = ()
    amount_context: bool = False
    resolved: bool = False
    attributes: tuple[str, ...] = ()
    action_status: tuple[str, ...] = ()
    only_restrictions: tuple[str, ...] = ()
    condition_count: int = 0
    implicit_negation: tuple[str, ...] = ()
    negator_count: int = 0
    aspectual: tuple[str, ...] = ()
    named_persons: tuple[str, ...] = ()
    patient_sex: tuple[str, ...] = ()
    pronoun_persons: tuple[str, ...] = ()
    verb_persons: tuple[str, ...] = ()
    relatives: bool = False
    implied_routes: tuple[str, ...] = ()
    approx_values: tuple[str, ...] = ()
    value_sequences: tuple[str, ...] = ()
    pressure_units: tuple[str, ...] = ()
    medication_counts: tuple[str, ...] = ()
    not_immediate: bool = False
    not_immediate_exhale: bool = False
    hold_before_exhale: bool = False
    questions_remaining: str | None = None
    discourse_subjects: tuple[str, ...] = ()
    identification_items: tuple[str, ...] = ()

    @property
    def has_facts(self) -> bool:
        return bool(
            self.medications or self.routes or self.quantities or self.free_numbers
            or self.labels or self.entities or self.persons or self.clinical_symptoms
            or self.technique_facts or self.durations or self.states_directional
            or self.states_generic or self.actions or self.question or self.negative
            or self.negated_facts
            or self.medication_counts or self.pressure_units
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FactCompatibility:
    compatible: bool
    reasons: tuple[str, ...]
    query: FactSignature
    candidate: FactSignature
    checker_review: bool = False

    def to_dict(self) -> dict:
        out = {
            "compatible": self.compatible,
            "reasons": list(self.reasons),
            "query": self.query.to_dict(),
            "candidate": self.candidate.to_dict(),
        }
        if self.checker_review:
            out["checker_review"] = True
        return out


def _canon(value: Decimal) -> str:
    rendered = format(value.normalize(), "f")
    return "0" if rendered in {"-0", ""} else rendered


def _tokens(text: str) -> list[_Tok]:
    return [_Tok(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


class _Doc:
    def __init__(self, text: str) -> None:
        self.raw = text
        self.ft = fold(text)
        self.toks = _tokens(self.ft)
        self.words = [t.text for t in self.toks]
        self.starts = [t.start for t in self.toks]
        self.sent: list[int] = []
        self.clause: list[int] = []
        s = c = 0
        for tok in self.toks:
            if tok.text in _CLAUSE_BREAK:
                c += 1
            self.sent.append(s)
            self.clause.append(c)
            if tok.text in _SENT_BREAK:
                s += 1
                c += 1

    def tok_at(self, char: int) -> int:
        index = bisect_right(self.starts, char) - 1
        return max(index, 0)

    def is_sentence_start(self, i: int) -> bool:
        j = i - 1
        while j >= 0 and self.words[j] in {",", "–"}:
            j -= 1
        return j < 0 or self.words[j] in _SENT_BREAK


def _spans(text: str, patterns) -> list[tuple[int, int, str]]:
    found = [(m.start(), m.end(), c) for p, c in patterns for m in p.finditer(text)]
    found.sort()
    return found


def _parse_number_groups(words: list[str]) -> list[tuple[int, int, Decimal, bool, list[str]]]:
    out = []
    i, n = 0, len(words)
    while i < n:
        if _word_value(words[i]) is None:
            i += 1
            continue
        start = i
        total = 0
        current = 0
        group: list[str] = []
        while i < n:
            parsed = _word_value(words[i])
            if parsed is None:
                break
            kind, value = parsed
            if kind == "hundred":
                if group and not (1 <= current <= 9):
                    break
                current = (current or 1) * 100
            elif kind == "thousand":
                if total or (group and current == 0):
                    break
                total = (current or 1) * 1000
                current = 0
            else:
                rem = current % 100
                if group:
                    if kind == "unit":
                        allowed = (current == 0 and total > 0) or (
                            current > 0 and (rem == 0 or (rem >= 20 and rem % 10 == 0))
                        )
                        if allowed and current >= 100 and rem == 0 and i + 1 < n \
                                and words[i + 1] in _HUNDRED:
                            allowed = False
                    else:
                        allowed = rem == 0 and (current > 0 or total > 0)
                    if not allowed:
                        break
                    if value == 0:
                        break
                current += value
            group.append(words[i])
            i += 1
        out.append((start, i, Decimal(total + current), any(w in _ONE_FORMS for w in group), group))
        if i == start:
            i += 1
    return out


def _unit_at(doc: _Doc, j: int, med_tokens: set[int]):
    words = doc.words
    for skip in range(3):
        k = j + skip
        if k >= len(words):
            return None
        for pattern, dim, unit, factor in _UNITS:
            if pattern.match(words[k]):
                return k, dim, unit, factor
        if k not in med_tokens and words[k] not in _SKIPPABLE_SOLUTION:
            return None
    return None


def _first_after(vals: list[_Val], tok: int, limit: int, doc: _Doc) -> _Val | None:
    for v in vals:
        if v.first <= tok or v.first - tok > limit:
            continue
        if any(doc.words[q] in _CLAUSE_BREAK for q in range(tok + 1, v.first)):
            return None
        return v
    return None


_LABEL_KEYS = (("palat", "ward"), ("kambar", "room"), ("lov", "bed"))
_LABEL_NUMBER_WORDS = frozenset({"numeris", "numerio", "numeriu", "yra"})
_BODY_PARTS = frozenset({"legs", "head", "torso"})


def _raw_words(text: str, folded_words: list[str]) -> list[str]:
    raw = unicodedata.normalize("NFKC", str(text)).casefold()
    pool: dict[str, list[str]] = {}
    for m in _NAME_TOKEN_RE.finditer(raw):
        pool.setdefault(_strip_marks(m.group(0)), []).append(m.group(0))
    used: Counter = Counter()
    out = []
    for w in folded_words:
        forms = pool.get(w)
        if forms and used[w] < len(forms):
            out.append(forms[used[w]])
            used[w] += 1
        else:
            out.append(w)
    return out


def _morph_status(w: str, raw: str) -> str | None:
    if raw.endswith(("ęs", "usi", "usios", "usią", "usiam")):
        return "done"
    if w.endswith(("dami", "damas", "dama", "damos")):
        return "progress"
    if w.endswith(("ti", "tis")):
        return "inf"
    if w.endswith(("kite", "kites", "kime", "kimes")) or (len(w) > 3 and w.endswith("k")):
        return "directive"
    if w.endswith(("siu", "sime", "site", "siuosi", "simes", "sites", "sis")):
        return "future"
    if re.search(r"[iy]m(?:as|o|ui|a|u|e|ai|us|ams|ais|uose)$", w):
        return None
    if re.search(r"[ao]m(?:as|a|i|os|asi|us|u|ai|oji|ojo|oje)$", w):
        return "ppres"
    if re.search(r"t(?:as|a|i|os|us|ai|am|oje|u|o|ais|ose|uose)$", w):
        return "ppp"
    if _YTI_PRESENT_RE.search(w):
        return "progress"
    if w.endswith(_PAST_ENDINGS):
        return "done"
    if w.endswith(_PRESENT_PLURAL_ENDINGS):
        return "progress"
    if raw.endswith("ės") or (w.endswith("s") and not w.endswith(("as", "us"))):
        return "future"
    if w.endswith("us"):
        return "done"
    if w.endswith(("e", "o")):
        return "done"
    if w.endswith(("u", "a", "i")):
        return "progress"
    return "unknown"


def _value_sequences(vals: list[_Val], doc: _Doc) -> tuple[str, ...]:
    groups: dict[tuple, list[_Val]] = {}
    for v in sorted(vals, key=lambda x: x.first):
        if v.label is not None:
            anchor = "label"
        elif v.seq_key is not None:
            anchor = v.seq_key
        else:
            anchor = "ord" if v.ordinal else "free"
        kind = (v.label, v.dim, v.unit, v.period, v.qualifier, v.bound)
        groups.setdefault((anchor, tuple(str(x) for x in kind)), []).append(v)
    out: list[str] = []
    for (anchor, _), members in sorted(groups.items()):
        seq: list[str] = []
        prev: _Val | None = None
        for v in members:
            token = v.token()
            if prev is not None and prev.token() == token:
                between = set(doc.words[prev.last + 1:v.first])
                repeat = bool(between & _REPEAT_ANY) or (
                    v.dim in {"mass", "volume", "count", "medication_count"} and bool(between & _REPEAT_DOSE))
                if not repeat:
                    prev = v
                    continue
            seq.append(token)
            prev = v
        if len(seq) > 1:
            out.append(f"{anchor}={'>'.join(seq)}")
    return tuple(out)


_CLOSE_NEGATORS = r"(?:neturiu|neturime|nebeturiu|nebeturime|nėra|nebėra)"
_CLOSE_RE = _rx(
    r"(?<!\w)(?:klausimų\s+(?:(?:daugiau|jau)\s+)?" + _CLOSE_NEGATORS + r"|"
    + _CLOSE_NEGATORS + r"\s+(?:(?:jokių|daugiau|kitų|papildomų)\s+){0,2}klausimų)(?!\w)"
)
_QR_FILLER = (r"(?:(?:daugiau|jokiu|jokio|kokiu|kokio|nors|dar|kitu|papildomu|kelis|keleta|"
              r"viena|vienas|jau|tikrai)\s+){0,3}")
_QR_VERB = r"nebetur\w*|netur\w*|tur(?!but)\w*|nebera|nera|yra"
_QR_NOUN_FIRST_RE = re.compile(
    r"(?<!\w)klausim\w*\s+" + _QR_FILLER + r"(?P<verb>" + _QR_VERB + r")(?!\w)")
_QR_VERB_FIRST_RE = re.compile(
    r"(?<!\w)(?P<verb>" + _QR_VERB + r")\s+" + _QR_FILLER + r"klausim\w*(?!\w)")
_QR_SENTENCE_END = ".!?…;\n"
_IDENTIFICATION_ITEMS = tuple((_rx(p), c) for p, c in (
    (r"(?<!\w)(?:vard(?:as|o|ą|u|ui|ai|ų|us)|pavard\w*|"
     r"kaip\s+(?:jus|jūs|tave)\s+vadin\w*)(?!\w)", "name"),
    (r"(?<!\w)(?:gimimo\s+(?:dat|met)\w*|kada\s+(?:jūs\s+|tu\s+)?gimė\w*)(?!\w)",
     "date_of_birth"),
    (r"(?<!\w)(?:apyrank\w*)(?!\w)", "wristband"),
    (r"(?<!\w)(?:asmens\s+kod\w*)(?!\w)", "personal_code"),
))


def _questions_remaining(ft: str) -> str | None:
    found = [(m, "none_left") for m in _CLOSE_RE.finditer(ft)]
    for pattern in (_QR_NOUN_FIRST_RE, _QR_VERB_FIRST_RE):
        found += [(m, "none_left" if m.group("verb").startswith("ne") else "has_questions")
                  for m in pattern.finditer(ft)]
    values = set()
    for m, value in found:
        start = max(ft.rfind(ch, 0, m.start()) for ch in _QR_SENTENCE_END) + 1
        ends = [i for i in (ft.find(ch, m.end()) for ch in _QR_SENTENCE_END) if i >= 0]
        end = min(ends) if ends else len(ft)
        sentence = ft[start:end].strip(" ,:–-\"'„“")
        if (end < len(ft) and ft[end] == "?") or re.match(r"ar(?!\w)", sentence):
            value = "asked"
        values.add(value)
    return "|".join(sorted(values)) or None


_NOT_IMMEDIATE_RE = _rx(r"(?<!\w)ne\s+(?:iš\s+karto|iškart|tuoj(?:\s+pat)?)(?!\w)")
_DISCOURSE_COUNT_RE = re.compile(r"^(?:dalyk|punkt)(?:as|o|ai|us|u|ams|ais|uose|a)$")
_CHECK_VERB_RE = re.compile(
    r"^(?:patikrin|tikrin|paziur|pasiziur|apziur|isitikin|paklaus|suzino|ziurek)\w*$"
)
_INHALER_CONTEXT_RE = _rx(
    r"(?<!\w)(?:inhaliator\w*|kandikl\w*|balionėl\w*|dozavimo\s+talpykl\w*|"
    r"salbutamol\w*|albuterol\w*|ventolin\w*)(?!\w)"
)
_OXY_STATE_RE = _rx(
    r"(?<!\w)(?:(?:su\s+)?(?:tiekiam|teikiam)(?:as|a|u|o|i|os|am|ai)\s+deguon\w*|"
    r"deguon\w*\s+(?:yra\s+)?(?:tiekiam|teikiam)(?:as|a|u|o|i|os)\b|"
    r"(?:tiekiant|teikiant)\s+deguon\w*|"
    r"(?:dabar|šiuo\s+metu)\s+(?:\w+\s+){0,3}(?:tieki|teiki|skiri)(?:u|a|ame|ate)\s+deguon\w*|"
    r"gauna\s+(?:papildom\w*\s+)?deguon\w*)(?!\w)"
)
_TIK_PRN_RE = _rx(r"(?<!\w)tik\s+tada\s*,?\s*kai\s+(?:jo\s+|to\s+)?(?:pri)?reikia(?!\w)")
_GENERIC_MED_NOUN_RE = re.compile(r"^(?:vaist|preparat)\w*$")


def _embedded_ar(doc: _Doc, i: int) -> bool:
    end = next((k for k in range(i + 1, len(doc.words))
                if doc.words[k] in _CLAUSE_BREAK), len(doc.words))
    complement = doc.ft[doc.toks[i].end:
                        doc.toks[end].start if end < len(doc.toks) else len(doc.ft)]
    if not any(p.search(complement) for p, _ in _ENTITIES + _DEVICES):
        return False
    if any(p.search(complement) for p, _ in _MEDICATIONS) or any(
        p.search(complement) for p, _, family in _ACTIONS if family in _CRITICAL_FAMILIES
    ):
        return False
    if any(w[0].isdigit() or _word_value(w) is not None
           or re.match(r"^(?:vaist|preparat|doz|paskir|skir|recept)\w*$", w)
           for w in doc.words[i + 1:end]):
        return False
    for k in range(i - 1, max(-1, i - 6), -1):
        if _CHECK_VERB_RE.match(doc.words[k]):
            return True
        if doc.words[k] not in {",", "dar", "karta", "dabar", "atidziai"}:
            break
    return False


def _medication_count_at(doc: _Doc, i: int, meds, med_tokens: set[int]):
    words, toks = doc.words, doc.toks
    if words[i] not in _ONE_FORMS and words[i] != "1":
        return None
    if i > 0 and _word_value(words[i - 1]) is not None:
        return None
    j = i + 1
    if j >= len(words):
        return None
    mention = next(((s, e, c) for s, e, c in meds if s == toks[j].start), None)
    if mention:
        _, end, med = mention
        last = doc.tok_at(end - 1)
    elif _GENERIC_MED_NOUN_RE.match(words[j]):
        med = "medication" if words[j].startswith("vaist") else "preparation"
        last = j
    else:
        return None
    if _unit_at(doc, j, med_tokens) is not None or _unit_at(doc, last + 1, med_tokens) is not None:
        return None
    return last, med


_MASK_ALIAS_PLACEMENT_RE = re.compile(
    r"(?:ne)?(?:uzdej\w*|uzdek\w*|uzdesi\w*|nuem\w*|nuim\w*)\Z",
)
_TERMINAL_CLOSING_RE = re.compile(
    r"(?:^|[,;.!])\s*(?P<closing>kol\s+kas\s+(?:tiek|viskas))\s*[.!]?\s*\Z",
)


def _mask_alias_spans(doc: _Doc) -> list[tuple[int, int, str]]:
    spans = []
    for i, word in enumerate(doc.words):
        if word != "kauki":
            continue
        previous = [j for j in range(max(0, i - 4), i)
                    if doc.clause[j] == doc.clause[i]]
        through = bool(previous and previous[-1] == i - 1 and doc.words[i - 1] == "per")
        placed = any(_MASK_ALIAS_PLACEMENT_RE.fullmatch(doc.words[j]) for j in previous)
        if through or placed:
            spans.append((doc.toks[i].start, doc.toks[i].end, "mask"))
    return spans


def _is_terminal_closing_word(position: int, folded_text: str) -> bool:
    match = _TERMINAL_CLOSING_RE.search(folded_text)
    return bool(match and position == match.start("closing"))


_SINGULAR_CONTAINER_RE = re.compile(r"\b(?:litrą|ampulę|tabletę)\b", re.IGNORECASE)
_ADMINISTER_SURFACE_RE = re.compile(
    r"(?:ne)?(?:suleid\w*|sulasin\w*|skyr\w*|skiri\w*|isger\w*|dav\w*|duod\w*)\Z",
)
_SPACED_DECIMAL_RE = re.compile(
    r"(?<![\w.,])(?P<whole>\d+),[ \t]+(?P<fraction>\d+)"
    r"(?=[ \t]*(?:mg|kg|mcg|µg|ug|g|ml|l|%|procent\w*|proc\.)(?!\w))",
    re.IGNORECASE,
)
_SPO2_VALUE_RE = re.compile(
    r"(?<!\w)spo[2₂][ \t]*[:=]?[ \t]*(?P<value>\d+(?:[,.]\d+)?)"
    r"(?P<unit>[ \t]*(?:%|procent\w*|proc\.))?(?![\w/]|[,.]\d)",
    re.IGNORECASE,
)
_AGE_ABBREVIATION_RE = re.compile(r"(?<![\w.,])(?P<age>\d{1,3})[ \t]+m\.(?!\w)", re.IGNORECASE)
_AGE_FRAGMENT_WORDS = frozenset({
    "yra", "vardas", "pavarde", "kuri", "kuris", "kurie", "kuriai", "kuriam", "kurios",
})
_PATIENT_SURNAME_RE = re.compile(
    r"(?<!\w)(?P<first>mar(?:ij\w*?|ia|ie|y))"
    r"(?:(?P<space>\s+)(?P<sur>m[aeė][ijy]\w{0,3})|(?P<fused>m[aeė]i\w{0,2}))(?!\w)",
    re.IGNORECASE,
)


def _patient_surname(match: re.Match) -> str:
    if match.group("fused"):
        return match.group("first") + " Mei"
    canonical = "Mei" if match.group("sur")[0].isupper() else "mei"
    return match.group("first") + match.group("space") + canonical


def _expand_explicit_age(match: re.Match, text: str) -> str:
    prefix = re.split(r"[;.!?\n]", text[:match.start()])[-1]
    tokens = list(_NAME_TOKEN_RE.finditer(prefix))
    if tokens and fold(tokens[-1].group()).startswith("amzi"):
        return match.group("age") + " metų"
    patient = next((i for i in range(len(tokens) - 1, -1, -1)
                    if fold(tokens[i].group()).startswith(("pacient", "ligon"))), None)
    if patient is None:
        return match.group()
    words = [token.group() for token in tokens[patient + 1:]]
    if len(words) > 5 or any(not (fold(word) in _AGE_FRAGMENT_WORDS
            or fold(word) in _NAME_FORMS or word[0].isupper()) for word in words):
        return match.group()
    return match.group("age") + " metų"


def _canonical_numeric_surface(text: str) -> str:
    text = _PATIENT_SURNAME_RE.sub(_patient_surname, str(text))
    text = _AGE_ABBREVIATION_RE.sub(lambda match: _expand_explicit_age(match, text), text)
    text = re.sub(r"(?<!\w)nedaugiau(?=\s+klausim\w*\s+netur\w*\b)",
                  "Ne, daugiau", text, flags=re.IGNORECASE)
    text = _SPACED_DECIMAL_RE.sub(r"\g<whole>,\g<fraction>", text)

    def saturation(match: re.Match) -> str:
        tail = text[match.end():]
        if not match.group("unit") and re.match(r"\s*[\w/%]", tail):
            return match.group(0)
        ending = "." if (match.group("unit") or "").endswith(".") else ""
        return "saturacija " + match.group("value") + " procentai" + ending

    text = _SPO2_VALUE_RE.sub(saturation, text)
    text = re.sub(r"(?<!\w)o[2₂](?!\w)", "deguonis", text, flags=re.IGNORECASE)
    text = re.sub(r"\bketvirtį\s+valandos\b", "15 minučių", text, flags=re.IGNORECASE)
    insertions = []
    for match in _SINGULAR_CONTAINER_RE.finditer(text):
        prefix = re.split(r"[,;.!?:\n]", text[:match.start()])[-1]
        words_before = list(_NAME_TOKEN_RE.finditer(prefix))
        for verb in reversed(words_before[-3:]):
            if not _ADMINISTER_SURFACE_RE.fullmatch(fold(verb.group(0))):
                continue
            middle = prefix[verb.end():].strip()
            if not middle or any(pattern.fullmatch(fold(middle))
                                 for pattern, *_ in _MEDICATIONS):
                insertions.append(match.start())
            break
    for position in reversed(insertions):
        text = text[:position] + "vieną " + text[position:]
    return text


def _drop_corrected_directions(states, correction_spans, sent_of):
    keep = list(states)
    for marker_start, marker_end in correction_spans:
        sentence = sent_of(marker_start)
        corrected = {c for s, _, c in keep if s >= marker_end and sent_of(s) == sentence}
        keep = [(s, e, c) for s, e, c in keep if not (
            s < marker_start and sentence - 1 <= sent_of(s) <= sentence
            and any(frozenset((c, other)) in _DIRECTIONAL_ANTONYMS for other in corrected)
        )]
    return keep


def extract_fact_signature(text: str, *, context: str | None = None) -> FactSignature:
    text = _canonical_numeric_surface(text)
    doc = _Doc(text)
    ft, toks, words = doc.ft, doc.toks, doc.words
    n = len(toks)

    def clause_of(char: int) -> int:
        return doc.clause[doc.tok_at(char)] if n else 0

    def sent_of(char: int) -> int:
        return doc.sent[doc.tok_at(char)] if n else 0

    neg_mask = bytearray(len(ft) + 1)

    def mask(start: int, end: int) -> None:
        for k in range(start, end):
            neg_mask[k] = 1

    lexicalized_spans = [(m.start(), m.end()) for m in _LEXICALIZED_NEG_RE.finditer(ft)]
    for s, e in lexicalized_spans:
        mask(s, e)
    for pattern in (_CLOSE_RE, _NOT_IMMEDIATE_RE):
        for m in pattern.finditer(ft):
            mask(m.start(), m.end())
    bound_spans: list[tuple[int, int, str]] = []
    for pattern, label in _BOUNDS:
        for m in pattern.finditer(ft):
            if any(m.start() < e and s < m.end() for s, e, _ in bound_spans):
                continue
            bound_spans.append((m.start(), m.end(), label))
    bound_spans.sort()
    for s, e, _ in bound_spans:
        mask(s, e)
    correction_spans = [(m.start(), m.end()) for m in _CORRECTION_RE.finditer(ft)]
    for s, e in correction_spans:
        mask(s, e)
    answer: str | None = None
    for i, w in enumerate(words):
        if w in {"taip", "ne"} and doc.is_sentence_start(i) and (
            i + 1 >= n or words[i + 1] in {",", ".", "!", "…", ";", "–"}
        ) and not neg_mask[toks[i].start]:
            answer = answer or ("yes" if w == "taip" else "no")
            mask(toks[i].start, toks[i].end)

    meds = _spans(ft, _MEDICATIONS)
    for pattern in (_UNLISTED_DRUG_RE, _BRAND_DRUG_RE, _COMPOUND_MED_RE):
        for m in pattern.finditer(ft):
            if any(s < m.end() and m.start() < e for s, e, _ in meds):
                continue
            stem = re.sub(r"[^a-z]+", "_", m.group("stem")).strip("_")
            meds.append((m.start(), m.end(), "unlisted:" + stem))
    meds.sort()
    med_tokens: set[int] = set()
    for s, e, _ in meds:
        med_tokens.update(range(doc.tok_at(s), doc.tok_at(max(s, e - 1)) + 1))
    entities = _spans(ft, _ENTITIES)
    entities.extend(_mask_alias_spans(doc))
    symptoms = _spans(ft, _SYMPTOMS)
    chest = [(s, e) for s, e, c in symptoms if c == "chest_tightness"]
    vital_sents = {sent_of(s) for s, _, c in entities if c in _VITAL_ENTITIES}
    for m in _BARE_PRESSURE_RE.finditer(ft):
        if any(s <= m.start() < e for s, e in chest):
            continue
        if any(s <= m.start() < e for s, e, c in entities if c == "blood_pressure"):
            continue
        k = doc.tok_at(m.start())
        number_follows = any(
            q < n and (words[q][0].isdigit() or _word_value(words[q])) for q in range(k + 1, k + 4)
        )
        if sent_of(m.start()) in vital_sents or number_follows:
            entities.append((m.start(), m.end(), "blood_pressure"))
    for m in _RR_VERB_RE.finditer(ft):
        k = doc.tok_at(m.start())
        if any(k + d < n and (words[k + d][0].isdigit() or _word_value(words[k + d]))
               for d in (1, 2)):
            entities.append((m.start(), m.end(), "respiratory_rate"))
    entities.sort()
    attack_clauses = {clause_of(a.start()) for a in _ATTACK_RE.finditer(ft)}
    for m in _NIGHT_RE.finditer(ft):
        if clause_of(m.start()) in attack_clauses:
            symptoms.append((m.start(), m.end(), "nocturnal_symptoms"))
    symptoms.sort()
    persons = _spans(ft, _PERSONS)
    devices = _spans(ft, _DEVICES)
    technique = _spans(ft, _TECHNIQUE)
    durations = _spans(ft, _DURATIONS)
    states_dir = _drop_corrected_directions(
        _spans(ft, _STATES_DIRECTIONAL), correction_spans, sent_of,
    )
    states_gen = []
    for s, e, c in _spans(ft, _STATES_GENERIC):
        k = doc.tok_at(s)
        if c == "stable_or_well" and ft[s:e] == "gerai" and doc.is_sentence_start(k) \
                and k + 1 < n and words[k + 1] in {",", ".", "!", "–", "…"}:
            continue
        states_gen.append((s, e, c))
    temporal = _spans(ft, _TEMPORAL)
    inhalation_clauses = {clause_of(m.start()) for m in _INHALATION_VERB_RE.finditer(ft)}
    routes = [
        (s, e, c) for s, e, c in _spans(ft, _ROUTES)
        if not (c == "oral" and ft[s:e].startswith("per burn") and clause_of(s) in inhalation_clauses)
    ]

    vals: list[_Val] = []
    consumed: set[int] = set()
    groups = _parse_number_groups(words)
    num_at: dict[int, tuple[int, object, bool, bool, list[str]]] = {}
    for idx, tok in enumerate(toks):
        if tok.text[0].isdigit():
            compact = re.sub(r"\s+", "", tok.text).replace(",", ".")
            try:
                if "/" in compact:
                    value: object = "/".join(_canon(Decimal(p)) for p in compact.split("/"))
                else:
                    value = Decimal(compact)
            except InvalidOperation:
                continue
            num_at[idx] = (idx + 1, value, False, False, [tok.text])
    for start, end, value, has_one, group in groups:
        num_at[start] = (end, value, has_one, True, group)
    for start, entry in list(num_at.items()):
        end = entry[0]
        if end + 1 < n and doc.is_sentence_start(start) \
                and _DISCOURSE_COUNT_RE.match(words[end]) and words[end + 1] == ":":
            consumed.update(range(start, end))
            num_at.pop(start)
    runs: list[list[tuple]] = []
    for g in groups:
        if len(g[4]) != 1 or g[2] >= 10:
            runs.append([])
            continue
        if runs and runs[-1] and runs[-1][-1][1] == g[0]:
            runs[-1].append(g)
        else:
            runs.append([g])
    for run in runs:
        if not run:
            continue
        has_zero = any(g[2] == 0 for g in run)
        first = run[0][0]
        if not (len(run) >= 3 or (len(run) == 2 and has_zero)):
            continue
        if first > 0 and words[first - 1] in _DECIMAL_MARKERS:
            continue
        digits = "".join(str(int(g[2])) for g in run)
        run_value = Decimal(digits)
        if run[0][2] == 0:
            run_unit = _unit_at(doc, run[-1][1], med_tokens)
            if run_unit is not None and run_unit[1] in {"mass", "volume"}:
                run_value = Decimal("0." + digits[1:])
        num_at[first] = (run[-1][1], run_value, False, True, [w for g in run for w in g[4]])
        for g in run[1:]:
            num_at.pop(g[0], None)
    count_sents = {
        doc.sent[k] for k, w in enumerate(words)
        if any(p.match(w) for p, dim, _, _ in _UNITS if dim == "count") or w == "karta"
        or w in _MULT_ADVERBS
    }
    bp_clauses = {clause_of(s) for s, _, c in entities if c == "blood_pressure"}
    spray_clauses = {doc.clause[k] for k, w in enumerate(words) if _SPRAY_VERB_RE.match(w)}
    inhaler_clauses = {clause_of(m.start()) for m in _INHALER_CONTEXT_RE.finditer(ft)}
    inhaler_clauses |= spray_clauses
    injection_clauses = {clause_of(s) for s, _, r in routes if r in {"im", "iv", "sc"}}
    inhaler_clauses -= injection_clauses

    def local_medication(tok: int) -> str | None:
        local = [m for m in meds if clause_of(m[0]) == doc.clause[tok]]
        left = [m for m in local if m[0] < toks[tok].start]
        return (left[-1] if left else local[0])[2] if local else None

    def inhaler_count(tok: int) -> bool:
        return doc.clause[tok] in inhaler_clauses \
            and local_medication(tok) in {None, "salbutamol"}

    num_end = {entry[0]: start for start, entry in num_at.items()}
    denominators: list[tuple[int, int, str]] = []
    flow_after: dict[int, str] = {}
    for idx, w in enumerate(words):
        if w not in {"per", "perflow"} \
                and not (w == "i" and doc.sent[idx] in count_sents):
            continue
        k = idx + 1
        multiplier = Decimal(1)
        numbered = False
        if k < n and words[k] in _ONE_FORMS:
            k += 1
        elif k in num_at and isinstance(num_at[k][1], Decimal):
            multiplier, k, numbered = num_at[k][1], num_at[k][0], True
        if k >= n:
            continue
        factor = next((f for p, d, _, f in _UNITS if d == "time" and p.match(words[k])), None)
        if factor is None:
            continue
        period = _canon(factor * multiplier)
        if numbered and period not in {"60", "3600", "86400", "604800"}:
            continue
        if w == "perflow" and idx > 0 and any(
            p.match(words[idx - 1]) for p, d, _, _ in _UNITS if d in {"mass", "volume"}
        ):
            flow_after[idx - 1] = period
            consumed.update(range(idx, k + 1))
        elif not numbered and idx in num_end and words[k].startswith("minut"):
            denominators.append((doc.sent[idx], idx, period))
            consumed.update(range(idx, k + 1))
        elif not numbered and idx > 0 and any(
            p.match(words[idx - 1]) for p, d, _, _ in _UNITS if d in {"mass", "volume"}
        ):
            flow_after[idx - 1] = period
            consumed.update(range(idx, k + 1))
        elif doc.sent[idx] in count_sents:
            denominators.append((doc.sent[idx], idx, period))
            consumed.update(range(idx, k + 1))

    raw_value_words = _raw_words(text, words)
    approx_values: list[str] = []
    i = 0
    while i < n:
        if i in consumed:
            i += 1
            continue
        w = words[i]
        if _HALF_HOUR_RE.match(w):
            vals.append(_Val(i, i, "1800", "time", "s", raw="30"))
            consumed.add(i)
            i += 1
            continue
        if w in _MULT_ADVERBS:
            count = str(_MULT_ADVERBS[w])
            vals.append(_Val(i, i, count, "count", "times", raw=count))
            consumed.add(i)
            i += 1
            continue
        med_count = _medication_count_at(doc, i, meds, med_tokens)
        if med_count is not None:
            last, med = med_count
            vals.append(_Val(i, last, "1", "medication_count", "med_count:" + med,
                             raw="1", seq_key="med_count:" + med))
            consumed.update(range(i, last + 1))
            i = last + 1
            continue
        if w in _APPROX and i not in num_at:
            unit = _unit_at(doc, i + 1, med_tokens)
            if unit is not None and unit[1] in {"mass", "volume", "time", "count"}:
                ku, dim, cu, factor = unit
                rate = flow_after.get(ku)
                approx_values.append(f"{_canon(factor)}:{cu}" + (f"/{rate}" if rate else "")
                                     + "~" + _APPROX[w])
        half = (Decimal("1.5") if w in _ONE_AND_HALF else Decimal("0.5") if w in _HALF
                else _HALF_ORDINAL.get(w))
        if half is not None and i not in num_at:
            following = num_at.get(i + 1)
            if following is not None and words[i + 1] in (_HUNDRED | _THOUSAND) \
                    and isinstance(following[1], Decimal):
                num_at[i] = (following[0], half * following[1], False, True, [w] + following[4])
            else:
                num_at[i] = (i + 1, half, False, True, [w])
        if w in _ORDINALS and i not in num_at:
            nxt = words[i + 1] if i + 1 < n else ""
            tfac = next((f for p, d, _, f in _UNITS if d == "time" and p.match(nxt)), None) \
                if nxt else None
            if tfac is not None and i > 0 and words[i - 1] == "kas":
                vals.append(_Val(i, i + 1, _canon(tfac * _ORDINALS[w]), "time", "s"))
                consumed.update((i, i + 1))
                i += 2
                continue
            counted = bool(nxt) and (
                any(p.match(nxt) for p, _, _, _ in _UNITS) or bool(_LABEL_NOUN_RE.match(nxt))
            )
            clause_start = i == 0 or words[i - 1] in _CLAUSE_BREAK or words[i - 1] == "–"
            discourse = w in _DISCOURSE_ORDINALS and raw_value_words[i] == _DISCOURSE_RAW[w]
            if not (discourse and clause_start and not counted):
                vals.append(_Val(i, i, str(_ORDINALS[w]), ordinal=True))
            consumed.add(i)
            i += 1
            continue
        if i not in num_at:
            i += 1
            continue
        end, value, has_one, is_word, group = num_at[i]
        j = end
        raw_value = value
        if isinstance(value, Decimal) and is_word and j < n and words[j] in _ORDINALS \
                and value >= 10 and value % 10 == 0 and _ORDINALS[words[j]] < 10:
            vals.append(_Val(i, j, _canon(value + _ORDINALS[words[j]]), ordinal=True))
            consumed.update(range(i, j + 1))
            i = j + 1
            continue
        if isinstance(value, Decimal) and j + 1 < n and words[j] in _DECIMAL_MARKERS \
                and isinstance(num_at.get(j + 1, (0, None))[1], Decimal):
            k = j + 1
            digits: list[str] = []
            while isinstance(num_at.get(k, (0, None))[1], Decimal):
                e3, v3, _, isw, _ = num_at[k]
                if not (e3 - k == 1 and v3 < 10 and v3 == int(v3) and (isw or len(words[k]) == 1)):
                    break
                digits.append(str(int(v3)))
                k = e3
            if not digits:
                e2, v2, _, _, _ = num_at[j + 1]
                digits, k = [_canon(v2).replace(".", "")], e2
            value = Decimal(f"{int(value)}.{''.join(digits)}")
            raw_value = value
            j = end = k
            has_one = False
        if isinstance(value, Decimal) and j + 1 < n and words[j] == "su" and words[j + 1] in _HALF:
            value = value + Decimal("0.5")
            raw_value = value
            j = end = j + 2
        if isinstance(value, Decimal) and j + 1 < n and words[j] in {"su", "per", "ant", "prie", "is"} \
                and isinstance(num_at.get(j + 1, (0, None))[1], Decimal) \
                and doc.clause[i] in bp_clauses:
            e2, v2, _, _, _ = num_at[j + 1]
            last = e2 - 1
            bp_unit = _unit_at(doc, e2, med_tokens)
            cu, factor = "mmhg", Decimal(1)
            if bp_unit is not None and bp_unit[1] == "pressure":
                last, _, cu, factor = bp_unit
            vals.append(_Val(i, last, f"{_canon(value * factor)}/{_canon(v2 * factor)}", "pressure", cu))
            consumed.update(range(i, last + 1))
            i = last + 1
            continue
        rng = None
        if isinstance(value, Decimal) and j + 1 < n and words[j] in {"ar", "arba", "iki", "–"} \
                and isinstance(num_at.get(j + 1, (0, None))[1], Decimal):
            e2, v2, _, _, _ = num_at[j + 1]
            if _unit_at(doc, e2, med_tokens) is not None:
                rng = (value, v2)
                j = end = e2
        unit = _unit_at(doc, j, med_tokens)
        if unit is not None and unit[1] == "years" and is_word and has_one and len(group) == 1:
            unit = None
        if unit is not None and isinstance(value, Decimal):
            ku, dim, cu, factor = unit
            per_kg_at = None
            if dim in {"mass", "volume"}:
                for kq in range(ku + 1, min(n, ku + 4)):
                    if words[kq] in _PER_KG_WORDS:
                        per_kg_at = kq
                        break
                    if kq not in med_tokens and words[kq] not in _SKIPPABLE_SOLUTION \
                            and words[kq] not in _BODY_WEIGHT_WORDS:
                        break
            per_kg = per_kg_at is not None
            if per_kg:
                period = "kg/" + flow_after[per_kg_at] if per_kg_at in flow_after else "kg"
            else:
                period = flow_after.get(ku)
            if words[ku] == "bpm":
                vals.append(_Val(i, ku, _canon(value), "count", "times", period="60", raw=_canon(value)))
            elif rng is not None:
                lo, hi = _canon(rng[0] * factor), _canon(rng[1] * factor)
                vals.append(_Val(i, ku, f"{lo}-{hi}", dim, cu, period=period))
            else:
                vals.append(_Val(i, ku, _canon(value * factor), dim, cu,
                                 period=period, raw=_canon(raw_value)))
            if per_kg:
                consumed.add(per_kg_at)
            consumed.update(range(i, ku + 1))
            i = ku + 1
            continue
        if isinstance(value, str):
            last = end - 1
            cu = "mmhg"
            if unit is not None:
                last = unit[0]
                if unit[1] == "pressure":
                    cu = unit[2]
                if unit[1] == "pressure" and unit[3] != 1:
                    value = "/".join(_canon(Decimal(part) * unit[3]) for part in value.split("/"))
            vals.append(_Val(i, last, value, "pressure", cu))
            consumed.update(range(i, last + 1))
            i = last + 1
            continue
        if is_word and has_one and len(group) == 1:
            i = end
            continue
        if is_word and len(group) == 1 and (w in _HALF or w in _ONE_AND_HALF
                                            or w in _HALF_ORDINAL):
            i = end
            continue
        vals.append(_Val(i, end - 1, _canon(value), raw=_canon(value)))
        consumed.update(range(i, end))
        i = end

    bound_end_tok = {doc.tok_at(max(s, e - 1)) for s, e, _ in bound_spans}
    for idx in range(1, n):
        if idx in consumed or not _TIME_UNIT_SINGULAR_RE.match(words[idx]):
            continue
        every = words[idx - 1].startswith("kiekvien")
        if words[idx - 1] in {"kas", "per", "po", "pries", "iki"} or (idx - 1) in bound_end_tok \
                or every:
            factor = next(f for p, d, _, f in _UNITS if d == "time" and p.match(words[idx]))
            vals.append(_Val(idx, idx, _canon(factor), "time", "s",
                             qualifier="interval" if every else "plain", raw="1"))
            consumed.add(idx)
    for m in re.finditer(r"(?<!\w)kasdien\w*(?!\w)", ft):
        k = doc.tok_at(m.start())
        vals.append(_Val(k, k, "86400", "time", "s", qualifier="interval", raw="1"))
    for idx, w in enumerate(words):
        if w == "karta" and idx not in consumed and idx not in num_end:
            if any(d[0] == doc.sent[idx] for d in denominators):
                vals.append(_Val(idx, idx, "1", "count", "times", raw="1"))
                consumed.add(idx)
    vals.sort(key=lambda v: v.first)

    for v in vals:
        if v.qualifier != "plain" or v.first == 0:
            continue
        p = words[v.first - 1]
        if v.dim == "time":
            v.qualifier = {"kas": "interval", "po": "after", "pries": "before",
                           "praejus": "after", "uz": "after"}.get(p, "plain")
        elif p == "po" and v.dim in {"mass", "volume", "count"}:
            v.qualifier = "each"
    for s, e, label in bound_spans:
        target = _first_after(vals, doc.tok_at(max(s, e - 1)), 5, doc)
        if target is not None and target.bound is None:
            target.bound = label
        elif ft.startswith("ne", s):
            for k in range(s, e):
                if not any(a <= k < b for a, b in lexicalized_spans + correction_spans):
                    neg_mask[k] = 0
    for v in vals:
        if v.dim == "count" and v.period is None:
            same = [d for d in denominators if d[0] == doc.sent[v.first]]
            if same:
                v.period = min(same, key=lambda d: abs(d[1] - v.first))[2]
    for _, tok_id, period in denominators:
        for v in vals:
            if v.last == tok_id - 1 and v.dim is None and not v.ordinal:
                v.dim, v.unit, v.period = "count", "times", period
    for v in vals:
        if v.dim == "count" and v.unit == "times" and v.period is None \
                and doc.clause[v.first] in spray_clauses:
            v.unit = "puff"
        if v.dim == "count" and v.unit == "dose" and inhaler_count(v.first):
            v.unit = "puff"
        if v.qualifier == "each" and v.dim == "count" and any(
            iv.dim == "time" and iv.qualifier == "interval"
            and doc.clause[iv.first] == doc.clause[v.first]
            and local_medication(iv.first) == local_medication(v.first)
            and not any(clause_of(s) == doc.clause[v.first] and c in _VITAL_ENTITIES
                        for s, _, c in entities)
            for iv in vals
        ):
            v.qualifier = "plain"
    for v in vals:
        if v.dim is not None and not v.ordinal:
            continue
        neighbours = [v.last + 1, v.first - 1]
        j = v.first - 1
        while j >= 0 and words[j] in _LABEL_NUMBER_WORDS:
            j -= 1
        if j < v.first - 1:
            neighbours.append(j)
        for nb in neighbours:
            if 0 <= nb < n and _LABEL_NOUN_RE.match(words[nb]):
                v.label = next(key for stem, key in _LABEL_KEYS if words[nb].startswith(stem))
                v.ordinal = False
                break

    corrections: list[str] = []
    for cs, ce in correction_spans:
        first_tok = doc.tok_at(cs) if ft[cs:cs + 1].strip() else doc.tok_at(cs) + 1
        last_tok = doc.tok_at(ce - 1)
        msent = doc.sent[min(last_tok, n - 1)]
        seg_end = next((k for k in range(last_tok + 1, n) if words[k] in {".", "!", "?", ";"}), n)
        seg_end = next((k for k in range(last_tok + 1, seg_end) if words[k] in _ADDITIVE
                        or (words[k] == "taip" and k + 1 < n and words[k + 1] == "pat")), seg_end)
        after = [v for v in vals if last_tok < v.first < seg_end]
        seen: set[tuple] = set()
        for a in after:
            if a.dim == "count" and a.unit == "times" and a.period is None \
                    and local_medication(a.first) in {None, "salbutamol"} \
                    and not any(ce <= s < toks[a.first].start for s, _, _ in meds + entities + persons):
                prior_counts = [v for v in vals if v.last < first_tok
                                and doc.sent[v.first] == msent and v.dim == "count"
                                and v.unit == "puff" and v.period is None]
                if prior_counts and not any(
                    toks[prior_counts[-1].last].end <= s < cs
                    for s, _, _ in meds + entities + persons
                ):
                    a.unit = "puff"
            if a.kind() in seen:
                continue
            seen.add(a.kind())
            if any(ce <= o[0] < toks[a.first].start for o in meds + entities):
                continue
            before = [v for v in vals if v.last < first_tok and v.kind() == a.kind()
                      and doc.sent[v.first] == msent]
            if not before and a.dim is not None:
                before = [v for v in vals if v.last < first_tok and v.dim is None and not v.ordinal
                          and v.label is None and doc.sent[v.first] == msent]
            if before:
                victim = before[-1]
                vals.remove(victim)
                corrections.append(f"{victim.token()}->{a.token()}")
                if a.raw and a.raw.isdigit() and len(a.raw) >= 2:
                    prefix = next((v for v in reversed(vals) if v.last < victim.first
                                   and doc.sent[v.first] == msent and v.kind() == victim.kind()), None)
                    if prefix is not None and prefix.raw and prefix.raw.isdigit() \
                            and prefix.raw + (victim.raw or victim.value) == a.raw \
                            and words[prefix.last + 1:victim.first] == ["–"]:
                        vals.remove(prefix)
                        corrections.append(f"{prefix.token()}->{a.token()}")
        seg_end_char = toks[seg_end].start if seg_end < n else len(ft)
        for kind_list in (meds, routes):
            after_l = [o for o in kind_list if ce <= o[0] < seg_end_char]
            before_l = [o for o in kind_list if o[1] <= cs and sent_of(o[0]) == msent]
            if after_l and before_l:
                kind_list.remove(before_l[-1])
                corrections.append(f"{before_l[-1][2]}->{after_l[0][2]}")

    clinical_obj_clauses = {clause_of(s) for s, _, c in entities if c in _CLINICAL_OBJECTS}
    clinical_obj_clauses |= {clause_of(s) for s, _, _ in meds}
    body_clauses = {clause_of(s) for s, _, c in entities if c in _BODY_PARTS}
    symptom_tokens = {doc.tok_at(m.start()) for m in _SYMPTOM_OBJECT_RE.finditer(ft)}
    symptom_clauses = {clause_of(m.start()) for m in _SYMPTOM_OBJECT_RE.finditer(ft)}
    symptom_clauses |= {clause_of(s) for s, _, _ in symptoms}
    dose_clauses = {doc.clause[v.first] for v in vals
                    if v.dim in {"mass", "volume"} or (v.dim == "count" and v.unit != "times")}
    med_clauses = {clause_of(s) for s, _, _ in meds}
    person_clauses = {clause_of(s) for s, _, _ in persons}
    part_sents = {sent_of(s) for s, _, c in entities if c in _INHALER_PARTS}
    clinical_obj_sents = {sent_of(s) for s, _, c in entities if c in _CLINICAL_OBJECTS}
    clinical_obj_sents |= {sent_of(s) for s, _, _ in meds}
    action_spans: list[tuple[int, int, str, str | None]] = []
    taken: list[tuple[int, int]] = []
    for pattern, canonical, family in _ACTIONS:
        for m in pattern.finditer(ft):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            action_spans.append((m.start(), m.end(), canonical, family))
    action_spans.sort()
    for cs, ce in correction_spans:
        ck = doc.tok_at(ce - 1)
        seg_end = next((k for k in range(ck + 1, n)
                        if words[k] in {".", "!", "?", ";"} | _ADDITIVE), n)
        end_char = toks[seg_end].start if seg_end < n else len(ft)
        after_actions = [a for a in action_spans if ce <= a[0] < end_char
                         and a[3] in {"stop", "start", "continue"}]
        if not after_actions:
            continue
        a = after_actions[0]
        if any(ce <= s < a[0] for s, _, _ in meds + entities + persons):
            continue
        actor_tokens = words[ck + 1:doc.tok_at(a[0])]
        proper = _proper_names(text)
        if any(w in {"as", "tu", "jus", "mes", "jis", "ji", "jie", "jos"}
               or w in _NAME_FORMS or w[:4] in proper for w in actor_tokens):
            continue
        before_actions = [b for b in action_spans if b[1] <= cs
                          and sent_of(b[0]) == doc.sent[ck]
                          and b[3] in {"stop", "start", "continue"}]
        if not before_actions:
            continue
        victim = before_actions[-1]
        def actor_person(action):
            word = words[doc.tok_at(action[0])]
            return next((person for suffix, person in _PERSON_ENDINGS + (("iu", "1"),)
                         if word.endswith(suffix)), None)
        before_person, after_person = actor_person(victim), actor_person(a)
        if before_person and after_person and before_person != after_person:
            continue
        if victim[3] != a[3] and frozenset((victim[3], a[3])) not in _ANTONYMS:
            continue
        if any(words[k] in _ADDITIVE for k in range(doc.tok_at(victim[1] - 1) + 1, ck)):
            continue
        before_meds = {c for s, _, c in meds if clause_of(s) == clause_of(victim[0])}
        after_meds = {c for s, _, c in meds if clause_of(s) == clause_of(a[0])}
        if before_meds and after_meds and before_meds != after_meds:
            continue
        action_spans.remove(victim)
        corrections.append(f"action:{victim[3]}->action:{a[3]}")
    filtered: set[str] = set()
    raw_words = _raw_words(text, words)
    span_tok = {s: doc.tok_at(max(s, e - 1)) for s, e, _, _ in action_spans}
    tok_action = {span_tok[s]: (canonical, family) for s, e, canonical, family in action_spans}
    morph = {kk: _morph_status(words[kk], raw_words[kk]) for kk in tok_action}

    def resolve_status(kk: int, depth: int = 0) -> str | None:
        st = morph.get(kk)
        if st in {"ppp", "ppres"}:
            if st == "ppres" and not any(
                words[q] in _NOW_WORDS for q in range(n) if doc.clause[q] == doc.clause[kk]
            ):
                return None
            aux = None
            for q in range(kk - 1, max(-1, kk - 4), -1):
                if words[q] in _CLAUSE_BREAK:
                    break
                if words[q] in _PPP_PLANNED:
                    aux = "planned"
                    break
                if words[q] in _PPP_DONE:
                    aux = "done"
                    break
                if words[q] == "buti":
                    aux = "directive"
                    break
            if st == "ppp":
                return "future" if aux == "planned" else (aux or "done")
            return "future" if aux == "planned" else "progress"
        if st != "inf":
            return st
        if kk > 0 and (kk - 1) in subject_tokens and words[kk - 1].endswith(("ai", "os", "es")):
            return "done"
        for direction, limit in ((-1, 3), (1, 2)):
            steps = 0
            q = kk + direction
            while 0 <= q < n and steps < limit:
                wq = words[q]
                if wq in _CLAUSE_BREAK:
                    break
                if wq not in _STATUS_SKIP:
                    head = next((hs for hp, hs in _STATUS_HEADS if hp.match(wq)), None)
                    if head:
                        return head
                    if q in aspect_stop_tokens:
                        return None
                    if depth < 2 and q in tok_action \
                            and tok_action[q][1] in {"stop", "start", "continue"} \
                            and morph.get(q) not in (None, "inf", "unknown"):
                        if tok_action[q][1] == "stop":
                            return None
                        return resolve_status(q, depth + 1)
                    steps += 1
                q += direction
        return "directive"

    status_at: dict[int, str | None] = {}
    aspect_set: set[str] = set()
    aspect_stop_tokens: set[int] = set()
    for m in _ASPECT_STOP_RE.finditer(ft):
        q = doc.tok_at(m.start())
        if any(words[r].endswith(("ti", "tis")) and _word_value(words[r]) is None
               for r in range(q + 1, min(n, q + 3))):
            aspect_stop_tokens.add(q)
            aspect_set.add("stop")
            filtered.add("stop")
    subject_tokens = set(med_tokens) | {
        doc.tok_at(s_) for s_, _, c_ in entities if c_ in _CLINICAL_OBJECTS
    }
    oxygen_states: list[tuple[int, int, str]] = []
    oxygen_delivery_starts: set[int] = set()
    for m in _OXY_STATE_RE.finditer(ft):
        k = doc.tok_at(m.start())
        side = "during"
        if k > 0 and words[k - 1] in {"pries", "po"}:
            side = "before" if words[k - 1] == "pries" else "after"
        oxygen_states.append((m.start(), m.end(), side))
        delivery = [a for a in action_spans if m.start() <= a[0] < m.end() and a[3] == "give"]
        if delivery:
            oxygen_delivery_starts.add(delivery[-1][0])
    action_tokens: list[tuple[int, str, str | None, str | None]] = []
    for s, e, canonical, family in action_spans:
        k = doc.tok_at(s)
        ci = doc.clause[k]
        word = ft[s:e].split()[-1]
        if k > 0 and words[k - 1] == "su":
            continue
        if canonical == "call_or_inform" and (
            (k > 0 and words[k - 1] == "cia")
            or ((word in {"skambinu", "skambina", "skambiname"}
                 or (word == "skambino" and k + 1 < n and words[k + 1] in {"del", "is"}))
                and ci not in person_clauses
                and not any(words[q] in {"jums", "jum", "tau"}
                            for q in range(max(0, k - 2), min(n, k + 3))
                            if doc.clause[q] == ci))
        ):
            continue
        if canonical == "tell" and ci in person_clauses:
            canonical, family = "call_or_inform", "call_or_inform"
        if canonical == "position_lie_down" and (
            (k > 0 and words[k - 1] == "buvo")
            or any(words[q] in {"del", "ligonine", "ligonineje", "skyriu", "skyriuje"}
                   for q in range(k + 1, min(n, k + 4)))
        ):
            continue
        if canonical in {"position_elevate", "position_lower"} and ci not in body_clauses:
            filtered.add(canonical)
            continue
        aspectual = any(words[q].endswith(("ti", "tis")) and _word_value(words[q]) is None
                        for q in range(k + 1, min(n, k + 3)))
        if canonical in {"start", "continue"} and any(
            a_s == toks[q].start and a_f == "give" and words[q].endswith("ti")
            for q in range(k + 1, min(n, k + 3)) for a_s, _, _, a_f in action_spans
        ):
            filtered.add(canonical)
            continue
        attack_adjacent = any(q in symptom_tokens for q in range(max(0, k - 2), min(n, k + 3)))
        if canonical == "stop" and word.endswith("ti") and k > 0 \
                and words[k - 1] in {"jam", "jai", "ji"}:
            attacks = [m for m in _ATTACK_RE.finditer(ft)
                       if m.end() <= toks[k - 1].start and sent_of(m.start()) == doc.sent[k]]
            if attacks and not any(attacks[-1].end() <= os < s
                                   for os, _, oc in meds + entities
                                   if oc in _CLINICAL_OBJECTS or (os in {ms for ms, _, _ in meds})) \
                    and not any(attacks[-1].end() <= os < s and fam == "give"
                                for os, _, _, fam in action_spans):
                attack_adjacent = True
        if canonical in {"stop", "start", "continue"} and not word.startswith("nebetes") and (
            attack_adjacent
            or ((ci in symptom_clauses or aspectual) and ci not in clinical_obj_clauses)
        ):
            filtered.add(canonical)
            if aspectual and not attack_adjacent:
                aspect_set.add(canonical)
            continue
        if canonical == "continue" and word.endswith(("si", "asi", "esi")):
            continue
        if canonical == "administer" and word.startswith("skirt") and any(
            words[q].endswith(("ti", "tis")) and _word_value(words[q]) is None
            for q in range(k + 1, min(n, k + 4))
        ):
            continue
        if canonical == "administer_received":
            if ci not in med_clauses and ci not in dose_clauses:
                continue
            canonical = "administer"
        if canonical == "administer" and word.startswith(("tiek", "teik")) \
                and ci not in clinical_obj_clauses:
            continue
        if family == "give" and canonical in {"administer", "administer_received"} \
                and s in oxygen_delivery_starts:
            continue
        if canonical == "apply" and sent_of(s) in part_sents and sent_of(s) not in clinical_obj_sents:
            canonical, family = "apply_device", None
        verb_tense = None
        if family in _CRITICAL_FAMILIES:
            if word.endswith(("au", "eme", "ejome", "ojome")) or (
                word.endswith(("ta", "tas", "tos", "tus")) and not word.startswith("skirt")
            ) or word in {"skirta", "skirtas", "skirti", "skirtos"}:
                verb_tense = "completed"
            elif word.endswith(("siu", "sime", "site")):
                verb_tense = "intent"
            status_at[s] = (
                "done" if canonical == "stop" and word.startswith("nebe")
                else resolve_status(span_tok[s])
            )
        action_tokens.append((s, canonical, family, verb_tense))

    negated: set[str] = set()
    for pattern, family in _NEG_ACTIONS:
        for m in pattern.finditer(ft):
            if not any(a <= m.start() < b for a, b in lexicalized_spans):
                negated.add(f"action:{family}")
    removed: list[tuple[int, int]] = []

    def facts_in(lo: int, hi: int) -> list[str]:
        found = []
        for lst, cat in ((meds, "medication"), (routes, "route"), (entities, "entity"),
                         (persons, "person"), (devices, "device"), (technique, "technique"),
                         (symptoms, "symptom")):
            found.extend(f"{cat}:{c}" for s, _, c in lst if lo <= s < hi)
        found.extend(f"action:{fam}" for s, _, fam, _ in action_tokens
                     if lo <= s < hi and fam in _CRITICAL_FAMILIES)
        found.extend(f"quantity:{v.token()}" for v in vals
                     if lo <= toks[v.first].start < hi and v.dim is not None)
        return found

    action_starts = {s for s, _, _, _ in action_spans}
    for i, w in enumerate(words):
        if w not in {"ne", "be", "nebutu", "nebus", "nera", "nebuvo", "vietoj", "uzuot"} \
                or neg_mask[toks[i].start] or i + 1 >= n:
            continue
        if w not in {"ne", "be", "vietoj", "uzuot"} and words[i + 1] not in _PREPOSITIONS:
            continue
        span_to = None
        if w == "vietoj":
            k = i + 1
            while k < n and words[k] not in _CLAUSE_BREAK and k - i <= 3 \
                    and toks[k].start not in action_starts:
                k += 1
            span_to = toks[k - 1].end if k > i + 1 else None
        elif w != "ne" or words[i + 1] in _PREPOSITIONS or (i > 0 and words[i - 1] == "o"):
            k = i + 1
            while k < n and words[k] not in _CLAUSE_BREAK and k - i <= 5:
                k += 1
            span_to = toks[k - 1].end
        else:
            for k in range(i + 2, min(n, i + 8)):
                if words[k] in _SENT_BREAK:
                    break
                if words[k] == "o":
                    span_to = toks[k - 1].end
                    break
        if span_to is None:
            continue
        inside = facts_in(toks[i + 1].start, span_to)
        if not inside:
            continue
        negated.update(inside)
        removed.append((toks[i + 1].start, span_to))
        mask(toks[i].start, toks[i].end)

    def outside(char: int) -> bool:
        return not any(a <= char < b for a, b in removed)

    meds = [o for o in meds if outside(o[0])]
    routes = [o for o in routes if outside(o[0])]
    entities = [o for o in entities if outside(o[0])]
    persons = [o for o in persons if outside(o[0])]
    devices = [o for o in devices if outside(o[0])]
    technique = [o for o in technique if outside(o[0])]
    symptoms = [o for o in symptoms if outside(o[0])]
    action_tokens = [a for a in action_tokens if outside(a[0])]
    vals = [v for v in vals if v.dim is None or outside(toks[v.first].start)]

    masked_text = "".join(" " if neg_mask[k] else ch for k, ch in enumerate(ft))
    negative = any(
        not m.group(0).startswith(_NE_NON_NEGATING_PREFIXES)
        for pattern in (_GLOBAL_NEG_RE, _NE_WORD_RE) for m in pattern.finditer(masked_text)
    )
    negators = [
        i for i, tok in enumerate(toks)
        if masked_text[tok.start:tok.end] == tok.text
        and not tok.text.startswith(_NE_NON_NEGATING_PREFIXES)
        and (_GLOBAL_NEG_RE.fullmatch(tok.text) or _NE_WORD_RE.fullmatch(tok.text))
    ]
    negated_stems: list[str] = []
    for i in negators:
        w = words[i]
        if w == "ne":
            if i + 1 < n and words[i + 1].isalpha() and len(words[i + 1]) >= 4:
                negated_stems.append(words[i + 1][:5])
        elif w.startswith("ne") and len(w) >= 6:
            rest = w[2:]
            stems = {rest[:5]}
            for prefix in ("be", "si", "besi"):
                if rest.startswith(prefix) and len(rest) - len(prefix) >= 4:
                    stems.add(rest[len(prefix):][:5])
            negated_stems.extend(sorted(stems))
    in_scope = {
        k for j in negators for k in range(max(0, j - 3), min(n, j + 4))
        if doc.clause[k] == doc.clause[j]
    }
    asserted_stems = {
        w[:5] for i, w in enumerate(words)
        if w.isalpha() and len(w) >= 4 and i not in in_scope
    }

    ctx_meds: list[str] = []
    if context:
        ctx_meds = sorted({c for _, _, c in _spans(fold(context), _MEDICATIONS)})
    med_fallback = ctx_meds[0] if len(ctx_meds) == 1 else "-"

    def bind(char: int, anchors: list[tuple[int, int, str]], fallback: str) -> str:
        ci, si = clause_of(char), sent_of(char)
        same = [o for o in anchors if clause_of(o[0]) == ci]
        left = [o for o in same if o[0] < char]
        if left:
            return left[-1][2]
        right = [o for o in same if o[0] > char]
        if right:
            return right[0][2]
        prior = [o for o in anchors if o[0] < char and sent_of(o[0]) == si]
        if prior:
            return prior[-1][2]
        return fallback

    vitals = [o for o in entities if o[2] in _VITAL_ENTITIES]
    bindings: set[str] = set()
    for v in vals:
        if v.label is not None or v.ordinal or not vitals:
            continue
        if not (v.dim in (None, "pressure", "percent", "temperature")
                or (v.dim == "count" and v.unit == "times" and v.period == "60")):
            continue
        target = bind(toks[v.first].start, vitals, "-")
        if target == "-":
            continue
        dim, unit, period = _VITAL_UNITS[target]
        if v.dim is None and not (target == "blood_pressure" and "-" in v.value):
            v.dim, v.unit, v.period = dim, unit, period
        bindings.add(f"{target}>{v.token()}")
        v.seq_key = target
    if meds or ctx_meds:
        for v in vals:
            if v.label is None and not v.ordinal and v.dim in {"mass", "volume", "count"}:
                med_target = bind(toks[v.first].start, meds, med_fallback)
                bindings.add(f"{med_target}>{v.token()}")
                v.seq_key = "med:" + med_target
        for s, _, r in routes:
            bindings.add(f"{bind(s, meds, med_fallback)}>{r}")

    raw_by_sent: dict[int, set[str]] = {}
    for v in vals:
        if v.dim is not None and v.raw is not None:
            raw_by_sent.setdefault(doc.clause[v.first], set()).add(v.raw)
    vals = [v for v in vals if not (
        v.dim is None and not v.ordinal and v.label is None
        and v.value in raw_by_sent.get(doc.clause[v.first], set())
    )]

    value_sequences = _value_sequences(vals, doc)

    actions = {a[1] for a in action_tokens}
    critical = {a[2] for a in action_tokens if a[2] in _CRITICAL_FAMILIES}
    tense = {a[3] for a in action_tokens if a[3]}
    question = "?" in ft
    for i, w in enumerate(words):
        if w in _QUESTION_WORDS and not neg_mask[toks[i].start] and (
            doc.is_sentence_start(i) or (w == "ar" and i > 0 and words[i - 1] == ",")
        ):
            if w == "ar" and not doc.is_sentence_start(i) and _embedded_ar(doc, i):
                continue
            if w in {"kiek", "kaip"} and i + 1 < n and words[i + 1] in _NONINTERROGATIVE_AFTER:
                continue
            question = True
    names = _proper_names(text)
    in_bound = {
        k for s, e, _ in bound_spans
        for k in range(doc.tok_at(s), doc.tok_at(max(s, e - 1)) + 1)
    }
    relations: set[str] = set()
    not_immediate_spans = list(_NOT_IMMEDIATE_RE.finditer(ft))
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < n else ""
        if w in {"po", "pries"} and nxt.isalpha() and i + 1 not in consumed \
                and _word_value(nxt) is None and nxt not in _ONE_FORMS:
            side = "after" if w == "po" else "before"
            obj = "that" if nxt in {"to", "tai", "tol"} else nxt[:5]
            relations.add(f"{side}:{obj}")
        elif w in _AFTER_BREATH_PARTICIPLES:
            relations.add("after:" + w[:5])
        elif w in {"paskui", "veliau", "paskiau"} and i not in in_bound:
            relations.add("urgency:later")
        if (w in _URGENT_WORDS or (w == "is" and nxt == "karto") or (w == "tuoj" and nxt == "pat")
                or (w == "nieko" and nxt.startswith("nelauk"))) \
                and not any(m.start() <= toks[i].start < m.end() for m in not_immediate_spans) \
                and not (i > 0 and words[i - 1] == "ne"):
            relations.add("urgency:immediate")
        if w == "aukstyn" or (w == "i" and nxt in {"virsu", "virsun"}):
            relations.add("direction:up")
        if w == "zemyn" or (w == "i" and nxt.startswith("apacia")):
            relations.add("direction:down")
        if w == "metu" and i > 0:
            prev = words[i - 1]
            if prev == "vienu" or (i > 1 and (words[i - 2], prev) in _SIMULTANEOUS_PAIRS):
                relations.add("simultaneous")
            elif prev.isalpha() and len(prev) >= 4 and _word_value(prev) is None \
                    and prev not in {"siuo", "kuriuo", "paciu", "tokiu"}:
                relations.add(f"during:{prev[:5]}")
                if i > 1 and words[i - 2].isalpha() and len(words[i - 2]) >= 4 \
                        and _word_value(words[i - 2]) is None:
                    relations.add(f"during:{words[i - 2][:5]}")
        if w == "veliau" and i not in in_bound:
            relations.add("delay:later")
    if not_immediate_spans:
        relations.add("urgency:later")
    not_immediate_exhale = any(
        m.end() <= b.start() and not ft[m.end():b.start()].strip()
        for m in not_immediate_spans for p, code in _BREATHING if code == "exhale"
        for b in p.finditer(ft)
    )
    hold_before_exhale = any(
        hs < toks[v.first].start < b.start() and sent_of(hs) == sent_of(b.start())
        and v.dim == "time" and v.qualifier == "plain" and v.bound is None
        and re.fullmatch(r"\d+(?:\.\d+)?", v.value) and Decimal(v.value) > 0
        for hs, _, code in technique if code == "hold_breath"
        for v in vals for p, breathing_code in _BREATHING if breathing_code == "exhale"
        for b in p.finditer(ft)
    )
    for os, oe, side in oxygen_states:
        k = doc.tok_at(os)
        if k > 0 and words[k - 1] in {"pries", "po"}:
            relations.discard(f"{side}:" + words[k][:5])
        relations.add(f"{side}:oxygen")

    first_anchors = sorted(
        [(s, c) for s, _, c in meds] + [(s, c) for s, _, c in entities]
        + [(s, c) for s, _, c in persons]
    )
    for i, w in enumerate(words):
        prev = words[i - 1] if i > 0 else ""
        if not (
            w in _FIRST_MARKERS
            or (w == "pirma" and (prev == "visu" or i == 0 or prev in _CLAUSE_BREAK))
            or (w == "pradziu" and prev == "is")
        ):
            continue
        first = next(
            (c for s, c in first_anchors if s > toks[i].start and sent_of(s) == doc.sent[i]),
            None,
        )
        if first is not None:
            relations.add(f"first:{first}")
        if any(doc.sent[j] == doc.sent[i] and (
            words[j] in _SEQUENCE_THEN or (words[j] == "to" and words[j - 1] == "po")
        ) for j in range(i + 1, n)):
            relations.add("sequence")
    for i, w in enumerate(words[:-1]):
        if w == "o" and (words[i + 1] in _SEQUENCE_THEN
                         or (words[i + 1] == "po" and i + 2 < n and words[i + 2] == "to")):
            relations.add("sequence")
    amount_change = {
        c for p, c in _AMOUNT_CHANGE for m in p.finditer(ft)
        if doc.tok_at(m.start()) not in in_bound
        and not (m.group(0) == "greiciau" and doc.tok_at(m.start()) > 0
                 and words[doc.tok_at(m.start()) - 1] == "kuo")
    }
    resolved = any(clause_of(m.start()) in symptom_clauses for m in _RESOLUTION.finditer(ft))
    body_sites = {c for s, _, c in _spans(ft, _BODY_SITES) if outside(s)}
    attributes = {c for s, _, c in _spans(ft, _ATTRIBUTES) if outside(s)}

    action_status = {
        f"{fam}:{status_at[s]}" for s, _, fam, _ in action_tokens
        if fam in _CRITICAL_FAMILIES and status_at.get(s)
    }
    only_restrictions: list[str] = []
    condition_count = 0
    tik_prn_spans = [(m.start(), m.end()) for m in _TIK_PRN_RE.finditer(ft)]
    for i, w in enumerate(words):
        if w == "tik":
            if any(s <= toks[i].start < e for s, e in tik_prn_spans):
                continue
            if any(a <= toks[i].start < b for a, b in lexicalized_spans):
                continue
            if i > 0 and words[i - 1] in {"jei", "jeigu", "kai", "kiek", "kuo"}:
                continue
            nxt = words[i + 1] if i + 1 < n else ""
            if nxt.isalpha() and nxt not in _NOT_RESTRICTIVE_AFTER_TIK \
                    and _morph_status(nxt, nxt) != "directive":
                only_restrictions.append("only:" + nxt[:4])
        elif w in _CONDITION_WORDS and not _is_terminal_closing_word(toks[i].start, ft):
            condition_count += 1
        elif _CONDITION_GERUND_RE.match(w):
            condition_count += 1
    if tik_prn_spans and not condition_count:
        condition_count = 1
    implicit_negation = sorted(c for p, c in _IMPLICIT_NEG for _ in p.finditer(ft))
    named_persons = {_NAME_FORMS[w] for w in words if w in _NAME_FORMS}
    patient_sex = set()
    names_patient = bool(named_persons & _PATIENT_NAME_STEMS)
    for i, r in enumerate(raw_words):
        if r in {"paciente", "ligone"} and i > 0 and words[i - 1] == "su":
            patient_sex.add("f")
        else:
            patient_sex.update(sx for rx, sx in _PATIENT_SEX if rx.match(r)
                               and not (sx == "m" and names_patient))
    pronoun_persons = {_PRONOUN_PERSONS[w] for w in words if w in _PRONOUN_PERSONS}
    verb_persons: set[str] = set()
    for w in words:
        if len(w) >= 7 and w.isalpha():
            for ending, person in _PERSON_ENDINGS:
                if w.endswith(ending):
                    verb_persons.add(f"{w[:6]}:{person}")
                    break
    implied_routes = {c for p, c in _IMPLIED_ROUTES for m in p.finditer(ft) if outside(m.start())}
    medication_counts = {v.token() for v in vals if v.dim == "medication_count"}
    pressure_units = {words[k] for k in range(n) if words[k] in {"kpa", "cmh2o"}}

    med_set = {c for _, _, c in meds}
    entity_set = {c for _, _, c in entities}
    person_set = {c for _, _, c in persons}
    device_set = {c for _, _, c in devices}
    symptom_set = {c for _, _, c in symptoms}
    inherited: list[str] = []
    if context:
        ctx = extract_fact_signature(context)
        for name, current in (("medications", med_set), ("entities", entity_set),
                              ("persons", person_set), ("devices", device_set),
                              ("clinical_symptoms", symptom_set)):
            if not current and getattr(ctx, name):
                current.update(getattr(ctx, name))
                inherited.append(name)
    has_dose = any(v.dim in {"mass", "volume"} or (v.dim == "count" and v.unit != "times")
                   for v in vals)
    dosing = has_dose or bool(med_set and any(
        v.dim == "count" and v.period is not None for v in vals))
    return FactSignature(
        medications=tuple(sorted(med_set)),
        routes=tuple(sorted({c for _, _, c in routes})),
        quantities=tuple(sorted({v.token() for v in vals if v.dim not in {None, "medication_count"}
                                 and v.label is None})),
        free_numbers=tuple(sorted({v.token() for v in vals if v.dim is None and v.label is None})),
        labels=tuple(sorted({v.token() for v in vals if v.label is not None})),
        bindings=tuple(sorted(bindings)),
        entities=tuple(sorted(entity_set)),
        persons=tuple(sorted(person_set)),
        devices=tuple(sorted(device_set)),
        clinical_symptoms=tuple(sorted(symptom_set)),
        technique_facts=tuple(sorted({c for _, _, c in technique})),
        durations=tuple(sorted({c for _, _, c in durations})),
        states_directional=tuple(sorted({c for _, _, c in states_dir})),
        states_generic=tuple(sorted({c for _, _, c in states_gen})),
        actions=tuple(sorted(actions)),
        critical_actions=tuple(sorted(critical)),
        tense=tuple(sorted(tense)),
        question=question,
        negative=negative,
        negated_facts=tuple(sorted(negated)),
        hedge=bool(_HEDGES.search(ft)),
        uncertain=bool(_UNCERTAINTY.search(ft)),
        restrictive=any(not any(s <= m.start() < e for s, e in tik_prn_spans)
                        for m in _RESTRICTIVE.finditer(ft)),
        breathing=tuple(sorted({c for _, _, c in _spans(ft, _BREATHING)})),
        device_states=tuple(sorted({c for _, _, c in _spans(ft, _DEVICE_STATES)})),
        temporal=tuple(sorted({c for _, _, c in temporal})),
        answer=answer,
        names=tuple(sorted(names)),
        has_dose=has_dose,
        dosing=dosing,
        corrections=tuple(corrections),
        inherited=tuple(inherited),
        filtered_actions=tuple(sorted(filtered)),
        negated_stems=tuple(sorted(negated_stems)),
        asserted_stems=tuple(sorted(asserted_stems)),
        relations=tuple(sorted(relations)),
        body_sites=tuple(sorted(body_sites)),
        amount_change=tuple(sorted(amount_change)),
        amount_context=bool(
            med_set or has_dose or "give" in critical
            or (entity_set & _CLINICAL_OBJECTS) or _AMOUNT_CONTEXT_RE.search(ft)
        ),
        resolved=resolved,
        attributes=tuple(sorted(attributes)),
        action_status=tuple(sorted(action_status)),
        only_restrictions=tuple(sorted(only_restrictions)),
        condition_count=condition_count,
        implicit_negation=tuple(implicit_negation),
        negator_count=len(negators),
        aspectual=tuple(sorted(aspect_set)),
        named_persons=tuple(sorted(named_persons)),
        patient_sex=tuple(sorted(patient_sex)),
        pronoun_persons=tuple(sorted(pronoun_persons)),
        verb_persons=tuple(sorted(verb_persons)),
        relatives=bool(_RELATIVES.search(ft)),
        implied_routes=tuple(sorted(implied_routes)),
        approx_values=tuple(sorted(approx_values)),
        value_sequences=value_sequences,
        pressure_units=tuple(sorted(pressure_units)),
        medication_counts=tuple(sorted(medication_counts)),
        not_immediate=bool(not_immediate_spans),
        not_immediate_exhale=not_immediate_exhale,
        hold_before_exhale=hold_before_exhale,
        questions_remaining=_questions_remaining(ft),
        discourse_subjects=tuple(sorted({
            ("understand" if m.group("verb").startswith(("suprat", "suprant")) else
             "noted" if m.group("verb").startswith("isidem") else "read")
            + ":" + _DISCOURSE_SUBJECTS[m.group("subject")]
            for m in _DISCOURSE_SUBJECT_RE.finditer(ft)})),
        identification_items=tuple(sorted({c for _, _, c in _spans(ft, _IDENTIFICATION_ITEMS)})),
    )


_LEXICON_FOR_NAMES = (_MEDICATIONS, _ENTITIES, _PERSONS, _DEVICES, _ROUTES)


def _proper_names(text: str) -> set[str]:
    raw = unicodedata.normalize("NFKC", str(text))
    names: set[str] = set()
    for m in _NAME_TOKEN_RE.finditer(raw):
        token = m.group(0)
        if not token[0].isupper() or token.isupper() and len(token) > 1:
            continue
        before = raw[:m.start()].rstrip()
        if not before or before[-1] in ".!?…:;\"„“«(–—-":
            continue
        folded = _strip_marks(token.casefold())
        if folded in _PRONOUNS or len(folded) < 3:
            continue
        if any(p.search(folded) for lexicon in _LEXICON_FOR_NAMES for p, *_ in lexicon):
            continue
        names.add(folded[:4])
    return names


_STRICT_FIELDS = (
    "medications", "quantities", "free_numbers", "labels", "bindings", "entities",
    "clinical_symptoms", "technique_facts", "durations",
    "value_sequences",
)
_STRICT_NEGATED_PREFIXES = (
    "medication:", "route:", "quantity:", "action:", "symptom:", "entity:", "device:",
)


def _status_by_family(sig: FactSignature) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for item in sig.action_status:
        family, _, status = item.partition(":")
        out.setdefault(family, set()).add(_STATUS_CLASS.get(status, status))
    return out


_NOT_YET_CLASSES = frozenset({"intended", "preparing", "waiting", "ordered"})


def _status_sets_conflict(a: set[str], b: set[str]) -> bool:
    ra, rb = a - {"directive"}, b - {"directive"}
    if ra and rb:
        return ra != rb
    if ra or rb:
        stated = ra or rb
        return bool(stated & _NOT_YET_CLASSES)
    return False


def _order_conflict(qr: set[str], cr: set[str]) -> bool:
    if ("delay:later" in qr) != ("delay:later" in cr):
        return True
    sequenced = ("after:", "before:")
    for a, b in ((qr, cr), (cr, qr)):
        if "simultaneous" in a and "simultaneous" not in b and any(
            rel.startswith(sequenced) and not rel.endswith(":that") for rel in b
        ):
            return True
        if "simultaneous" in a and "sequence" not in a and "sequence" in b and "simultaneous" not in b:
            return True
    for kind in ("after:", "before:"):
        breath = {kind + "ikvep", kind + "iskve"}
        if qr & breath and cr & breath and qr & breath != cr & breath:
            return True
    kinds = ("after:", "before:", "during:")
    for rel in qr:
        kind = next((k for k in kinds if rel.startswith(k)), None)
        if kind is None or rel.endswith(":that"):
            continue
        obj = rel[len(kind):]
        if any(other != rel and other.endswith(":" + obj) and other.startswith(kinds)
               and other not in qr for other in cr):
            return True
    return False


def _verb_person_map(sig: FactSignature) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for item in sig.verb_persons:
        stem, _, person = item.partition(":")
        if person in {"1", "2"}:
            out.setdefault(stem, set()).add(person)
    return out


def _positive_facts(sig: FactSignature) -> set[str]:
    facts = {f"medication:{x}" for x in sig.medications}
    facts |= {f"route:{x}" for x in sig.routes}
    facts |= {f"entity:{x}" for x in sig.entities}
    facts |= {f"person:{x}" for x in sig.persons}
    facts |= {f"device:{x}" for x in sig.devices}
    facts |= {f"technique:{x}" for x in sig.technique_facts}
    facts |= {f"symptom:{x}" for x in sig.clinical_symptoms}
    facts |= {f"action:{x}" for x in sig.critical_actions}
    facts |= {f"quantity:{x}" for x in sig.quantities}
    return facts


def _relations_conflict(qr: set[str], cr: set[str]) -> bool:
    flip = {"after": "before", "before": "after"}
    for rel in qr:
        kind, _, value = rel.partition(":")
        if kind in flip and f"{flip[kind]}:{value}" in cr and rel not in cr:
            return True
    for a, b in (("urgency:immediate", "urgency:later"), ("direction:up", "direction:down")):
        if (a in qr and b in cr and b not in qr) or (b in qr and a in cr and a not in qr):
            return True
    q_after = any(rel.startswith("after:") for rel in qr)
    c_after = any(rel.startswith("after:") for rel in cr)
    immediate = "urgency:immediate"
    if (q_after and not c_after and immediate in cr and immediate not in qr) or (
        c_after and not q_after and immediate in qr and immediate not in cr
    ):
        return True
    q_first = {rel for rel in qr if rel.startswith("first:")}
    c_first = {rel for rel in cr if rel.startswith("first:")}
    if q_first and c_first and q_first.isdisjoint(c_first):
        return True
    return False


def _attributes_conflict(q: set[str], c: set[str]) -> bool:
    for kind in ("class:", "colour:"):
        qk = {value for value in q if value.startswith(kind)}
        ck = {value for value in c if value.startswith(kind)}
        if qk and ck and qk.isdisjoint(ck):
            return True
    return False


def _entities_differ(q: FactSignature, c: FactSignature) -> bool:
    qe, ce = set(q.entities), set(c.entities)
    if ("identity" in qe) != ("identity" in ce):
        generic, other = (qe, c) if "identity" in qe else (ce, q)
        if other.identification_items:
            generic.discard("identity")
    return qe != ce


def _states_value(sig: FactSignature) -> bool:
    return bool(sig.medications or sig.quantities or sig.free_numbers or sig.labels
                or sig.bindings or sig.value_sequences)


def _compare(q: FactSignature, c: FactSignature) -> list[str]:
    reasons: list[str] = []
    qq, cq = q.questions_remaining, c.questions_remaining
    if qq != cq and {qq, cq} != {"none_left", None}:
        reasons.append("questions_remaining_conflict")
    q_subjects, c_subjects = {}, {}
    for sig, subjects in ((q, q_subjects), (c, c_subjects)):
        for value in sig.discourse_subjects:
            predicate, person = value.split(":")
            subjects.setdefault(predicate, set()).add(person)
    if any(q_subjects[predicate] != c_subjects[predicate] for predicate in q_subjects.keys() & c_subjects.keys()):
        reasons.append("discourse_subject_conflict")
    for name in _STRICT_FIELDS:
        differs = (_entities_differ(q, c) if name == "entities"
                   else getattr(q, name) != getattr(c, name))
        if differs:
            reasons.append(f"{name}_mismatch")
    route_context = bool(q.medications or c.medications or q.has_dose or c.has_dose
                         or "give" in q.critical_actions or "give" in c.critical_actions
                         or q.breathing or c.breathing)
    qr, cr = set(q.routes), set(c.routes)
    if route_context:
        if qr != cr:
            reasons.append("routes_mismatch")
    elif qr and cr and qr.isdisjoint(cr):
        reasons.append("routes_conflict")
    qim, cim = set(q.implied_routes), set(c.implied_routes)
    qir, cir = qr | qim, cr | cim
    if (qim and cim and qim.isdisjoint(cim)) or (
        "routes_mismatch" not in reasons and qir and cir and qir.isdisjoint(cir)
    ):
        reasons.append("implied_route_conflict")
    if route_context and set(q.body_sites) != set(c.body_sites):
        reasons.append("body_site_mismatch")
    amount_route_context = bool(q.medications or c.medications or q.has_dose or c.has_dose
                                or "give" in q.critical_actions or "give" in c.critical_actions)
    call = "call_or_inform" in q.critical_actions or "call_or_inform" in c.critical_actions
    qp, cp = set(q.persons), set(c.persons)
    if call:
        if qp != cp:
            reasons.append("persons_mismatch")
    elif qp and cp and qp.isdisjoint(cp):
        reasons.append("persons_conflict")
    qa, ca = set(q.critical_actions), set(c.critical_actions)
    qi = qa | ({"give"} if q.dosing else set())
    ci_ = ca | ({"give"} if c.dosing else set())
    if bool(qi) != bool(ci_):
        reasons.append("critical_action_presence_mismatch")
    elif qa and ca:
        if qa.isdisjoint(ca):
            reasons.append("critical_action_conflict")
        elif any(frozenset((a, b)) in _ANTONYMS for a in qa - ca for b in ca - qa):
            reasons.append("critical_action_antonym")
        elif (qi ^ ci_) - {"give"}:
            reasons.append("critical_action_mismatch")
    elif (qa or ca) and ((qa or ca) - {"give"} or "give" not in (qi & ci_)):
        reasons.append("critical_action_presence_mismatch")
    qx, cx = qa | set(q.filtered_actions), ca | set(c.filtered_actions)
    if "critical_action_antonym" not in reasons and any(
        frozenset((a, b)) in _ANTONYMS for a in qx - cx for b in cx - qx
    ):
        reasons.append("critical_action_antonym")
    if q.tense and c.tense and set(q.tense).isdisjoint(c.tense):
        reasons.append("tense_conflict")
    if (qi or ci_) and q.question != c.question:
        reasons.append("question_mismatch")
    if q.negative != c.negative:
        reasons.append("polarity_mismatch")
    qs, cs = Counter(q.negated_stems), Counter(c.negated_stems)
    if (set(qs - cs) & set(c.asserted_stems)) or (set(cs - qs) & set(q.asserted_stems)):
        reasons.append("polarity_flip")
    if (qi or ci_ or _states_value(q) or _states_value(c)) and q.hedge != c.hedge:
        reasons.append("hedge_mismatch")
    if q.uncertain != c.uncertain:
        reasons.append("uncertainty_mismatch")
    if q.restrictive != c.restrictive:
        reasons.append("restrictive_condition_mismatch")
    q_pos, c_pos = _positive_facts(q), _positive_facts(c)
    qn, cn = set(q.negated_facts), set(c.negated_facts)
    if (qn & c_pos) or (cn & q_pos):
        reasons.append("negated_fact_asserted")
    strict_neg = {f for f in qn ^ cn if f.startswith(_STRICT_NEGATED_PREFIXES)}
    if strict_neg or (qn and cn and qn != cn):
        reasons.append("negated_fact_mismatch")
    qd, cd = set(q.states_directional), set(c.states_directional)
    if any(frozenset((a, b)) in _DIRECTIONAL_ANTONYMS for a in qd for b in cd):
        reasons.append("directional_state_conflict")
    qg, cg = set(q.states_generic), set(c.states_generic)
    if qg and cg and qg != cg:
        reasons.append("generic_state_conflict")
    qt, ct = set(q.temporal), set(c.temporal)
    if qt and ct and qt.isdisjoint(ct):
        reasons.append("temporal_conflict")
    if q.answer and c.answer and q.answer != c.answer:
        reasons.append("answer_conflict")
    if (q.answer and not q.question and c.question and not c.answer) or (
        c.answer and not c.question and q.question and not q.answer
    ):
        reasons.append("answer_vs_question")
    qb, cb = set(q.breathing), set(c.breathing)
    if qb and cb and qb.isdisjoint(cb):
        reasons.append("breathing_conflict")
    if _relations_conflict(set(q.relations), set(c.relations)):
        reasons.append("relation_conflict")
    if any(frozenset((a, b)) in _DEVICE_STATE_ANTONYMS
           for a in q.device_states for b in c.device_states):
        reasons.append("device_state_conflict")
    qnm, cnm = set(q.names), set(c.names)
    if qnm and cnm and not (qnm <= cnm or cnm <= qnm):
        reasons.append("names_conflict")
    qbs, cbs = set(q.body_sites), set(c.body_sites)
    if qbs and cbs and qbs.isdisjoint(cbs):
        reasons.append("body_site_conflict")
    if (amount_route_context or q.amount_context or c.amount_context) \
            and set(q.amount_change) != set(c.amount_change):
        reasons.append("amount_change_mismatch")
    if q.resolved != c.resolved:
        reasons.append("symptom_resolution_mismatch")
    if _attributes_conflict(set(q.attributes), set(c.attributes)):
        reasons.append("attribute_conflict")
    qch, cch = qd & _CHANGE_STATES, cd & _CHANGE_STATES
    if (qch and not cch and "stable_or_well" in cg) or (cch and not qch and "stable_or_well" in qg):
        reasons.append("state_change_vs_stable")
    qst, cst = _status_by_family(q), _status_by_family(c)
    if any(_status_sets_conflict(qst[f], cst[f]) for f in qst.keys() & cst.keys()):
        reasons.append("action_status_conflict")
    if set(q.only_restrictions) != set(c.only_restrictions) \
            or bool(q.condition_count) != bool(c.condition_count):
        reasons.append("condition_mismatch")
    if Counter(q.implicit_negation) != Counter(c.implicit_negation):
        reasons.append("implicit_negation_mismatch")
    qn_, cn_ = set(q.named_persons), set(c.named_persons)
    qp_ = {_PERSONA_OF_STEM.get(x, x) for x in qn_}
    cp_ = {_PERSONA_OF_STEM.get(x, x) for x in cn_}
    if (qn_ and cn_ and qp_ != cp_) or ((qn_ ^ cn_) - _PERSONA_NAME_STEMS and not (qn_ and cn_)):
        reasons.append("named_person_mismatch")
    if q.patient_sex and c.patient_sex and set(q.patient_sex) != set(c.patient_sex):
        reasons.append("patient_sex_conflict")
    if q.pronoun_persons and c.pronoun_persons \
            and set(q.pronoun_persons).isdisjoint(c.pronoun_persons):
        reasons.append("person_conflict")
    qvp, cvp = _verb_person_map(q), _verb_person_map(c)
    if any(qvp[stem] != cvp[stem] for stem in qvp.keys() & cvp.keys()):
        reasons.append("verb_person_mismatch")
    if q.relatives != c.relatives:
        reasons.append("relative_mismatch")
    if ("stop" in q.aspectual) != ("stop" in c.aspectual):
        reasons.append("aspectual_stop_mismatch")
    if _order_conflict(set(q.relations), set(c.relations)):
        reasons.append("order_relation_mismatch")
    if q.approx_values and c.approx_values \
            and Counter(q.approx_values) != Counter(c.approx_values):
        reasons.append("approx_value_conflict")
    if q.pressure_units != c.pressure_units:
        reasons.append("pressure_unit_mismatch")
    if q.medication_counts != c.medication_counts:
        reasons.append("medication_count_mismatch")
    if set(q.temporal) != set(c.temporal) and (q.critical_actions or c.critical_actions):
        reasons.append("temporal_with_action_mismatch")
    if q.not_immediate != c.not_immediate:
        delayed, other = (q, c) if q.not_immediate else (c, q)
        equivalent_hold = (delayed.not_immediate_exhale and other.hold_before_exhale
                           and "hold_breath" in delayed.technique_facts)
        if "urgency:later" not in other.relations and not equivalent_hold:
            reasons.append("urgency_mismatch")
    if q.device_states and c.device_states and set(q.device_states) != set(c.device_states) \
            and "device_state_conflict" not in reasons:
        reasons.append("device_state_conflict")
    return reasons


def fact_compatibility(
    query_text: str, candidate_text: str, *, context: str | None = None,
) -> FactCompatibility:
    query_normalized = normalize_exact_text(query_text)
    candidate_normalized = normalize_exact_text(candidate_text)
    query = extract_fact_signature(query_text, context=context)
    candidate = extract_fact_signature(candidate_text, context=context)
    if query_normalized == candidate_normalized:
        return FactCompatibility(True, (), query, candidate)
    reasons = _compare(query, candidate)
    return FactCompatibility(not reasons, tuple(reasons), query, candidate)


CHECKER_REVIEW_REASONS = frozenset({
    "condition_mismatch", "restrictive_condition_mismatch", "clinical_symptoms_mismatch",
})


def hard_reasons(reasons) -> tuple[str, ...]:
    return tuple(reason for reason in reasons if reason not in CHECKER_REVIEW_REASONS)


def fact_compatibility_for_review(
    query_text: str, candidate_text: str, *, context: str | None = None,
) -> FactCompatibility:
    result = fact_compatibility(query_text, candidate_text, context=context)
    if result.compatible or hard_reasons(result.reasons):
        return result
    if "clinical_symptoms_mismatch" in result.reasons and _symptoms_swapped(
            result.query, result.candidate):
        return result
    return FactCompatibility(True, result.reasons, result.query, result.candidate,
                               checker_review=True)


def _symptoms_swapped(q: FactSignature, c: FactSignature) -> bool:
    qs, cs = set(q.clinical_symptoms), set(c.clinical_symptoms)
    return bool(qs - cs) and bool(cs - qs)


def facts_compatible(
    query_text: str, candidate_text: str, *, context: str | None = None,
) -> bool:
    return fact_compatibility(query_text, candidate_text, context=context).compatible
