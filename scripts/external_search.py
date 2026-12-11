"""Object-specific search terms and publisher metadata anchors for the V2 photo pools."""

import re

# The metadata anchors describe likely subjects, not annotation labels.
SEARCH = {
    "apple": (("red apple fruit", "fresh apples in bowl", "whole apples on cutting board"),
              ("Apples",), r"\bapples?\b"),
    "banana": (("ripe banana fruit", "bunch of bananas", "bananas in fruit bowl"),
               ("Bananas",), r"\bbananas?\b"),
    "bread": (("sliced bread loaf", "bread loaf in bag", "loaves of bread on kitchen counter"),
              ("Bread", "Sliced bread"), r"\b(bread|baguettes?|sourdough)\b"),
    "egg": (("raw chicken eggs in carton", "whole chicken eggs in bowl", "brown eggs in egg box"),
            ("Chicken eggs", "Egg cartons"), r"\b(chicken eggs?|eggs? (?:carton|shells?|box)|raw eggs?|eggs?)\b"),
    "lipstick": (("lipstick tube open", "lipstick bullet makeup product", "multiple lipstick tubes"),
                 ("Lipsticks", "Lipstick"), r"\b(lipsticks?|lip rouge)\b"),
    "milk": (("cow milk carton product", "bottled milk packaging", "fresh milk jug refrigerator"),
             ("Milk cartons", "Milk bottles"), r"\bmilk\b"),
    "moisturizer": (("facial moisturizer cream jar", "face moisturiser tube", "moisturizing face cream packaging"),
                    ("Moisturizers", "Skin care"), r"\b(moisturi[sz]\w+|face cream|facial cream)\b"),
    "rice": (("uncooked rice grains bowl", "bag of uncooked rice", "rice retail packaging dry grain"),
             ("Uncooked rice", "Rice grains"), r"\brice\b"),
    "serum": (("facial serum skincare product", "vitamin C face serum bottle", "hyaluronic acid serum packaging"),
              ("Skin care",), r"\b(serums?|hyaluronic acid)\b"),
    "shampoo": (("hair shampoo bottle label", "shampoo bottles shower shelf", "shampoo product toiletries"),
                ("Shampoo",), r"\bshampoos?\b"),
    "sunscreen": (("sunscreen SPF lotion tube", "sunblock sunscreen bottle", "sunscreen stick product"),
                  ("Sunscreens",), r"\b(sunscreens?|sunblock|sun cream|suntan lotion)\b"),
    "toothbrush": (("manual toothbrush bristles", "toothbrushes in bathroom cup", "packaged toothbrush product"),
                   ("Toothbrushes",), r"\btoothbrush(?:es)?\b"),
    "multiple_instances": (("whole apples fruit bowl", "eggs in egg carton", "assorted lipstick tubes"), (),
                           r"\b(apples|eggs|lipsticks?)\b"),
    "mixed_objects": (("apples and bananas fruit bowl", "milk carton and eggs grocery", "toothbrush shampoo toiletries"), (),
                      r"\b(apples?|bananas?|milk|eggs?|toothbrush(?:es)?|shampoo)\b"),
    "negative_packaging": (("hair conditioner bottle product", "body wash bottle label", "roll on deodorant packaging"), (),
                           r"\b(conditioner|body wash|deodorant)\b"),
    "negative_food": (("orange juice carton product", "pears fruit bowl", "cooking oil bottle"), (),
                      r"\b(orange juice|pears?|cooking oil)\b"),
}
QUERIES = {name: plan[0] for name, plan in SEARCH.items()}

_METADATA_EXCLUSIONS = re.compile(
    r"\b(?:illustration|clip art|vector graphic|product mockup|empty (?:\w+ ){0,2}(?:bottles?|jars?|containers?)|"
    r"museum interior|hotel bathroom interior|explicit nudity|sexually explicit)\b", re.IGNORECASE)
_CONFUSING_TITLES = {
    "lipstick": r"\b(dressing table|museum gallery)\b",
    "milk": r"\b(metal flask|thermos flask|milk stove)\b",
    "rice": r"\b(sanitation workers?|rice padd(?:y|ies)|rice fields?)\b",
    "serum": r"\b(blood serum|test tube|laboratory vial)\b",
    "shampoo": r"\b(hotel bathroom|bathroom interior)\b",
}


def metadata_issue(name, record, *, manual=False):
    # A search phrase is never evidence. Only the original publisher's descriptions enter this check.
    title = record["title"].replace("_", " ").replace("-", " ")
    text = " ".join((title, record.get("description", ""), *record.get("publisher_categories", ())))
    text = text.replace("_", " ").replace("-", " ")
    alternative = _CONFUSING_TITLES.get(name)
    if _METADATA_EXCLUSIONS.search(text) or (alternative and re.search(alternative, title, re.IGNORECASE)):
        return "metadata_describes_an_excluded_subject"
    if not manual and not re.search(SEARCH[name][2], text, re.IGNORECASE):
        return "publisher_metadata_lacks_object_evidence"
    return ""
