"""Text for synthetic speech. Deterministic given (key, n).

Three pools: scam-call lines (the Kinvox threat), everyday phone speech, and phonetically
balanced sentences in the style of the Harvard lists (IEEE 1969, public domain; the lines below
are written for this project, not copied). Challenge phrases use the app's own word list so
clone-says-the-phrase attacks match what the product issues.
"""

from __future__ import annotations

from ..augment import rng_for

SCAM = [
    "Hi, it's me. I'm in trouble and I need you to send money right away, please don't tell anyone.",
    "I've been in a car accident and the lawyer says I need to pay the deposit today.",
    "I lost my phone, I'm calling from a friend's number. Can you read me the code they just sent you?",
    "Listen, I don't have much time. Buy the gift cards and send me the numbers on the back.",
    "I'm at the hospital and they won't start treatment until someone pays the fee.",
    "Please wire it now and I will explain everything when I get home tonight.",
    "The bank froze my account, can you transfer a few hundred dollars to this new one?",
    "Don't call mum, she'll panic. Just send it to the account I text you in a minute.",
    "I got arrested at the border and they say bail has to be paid in cash today.",
    "My wallet was stolen and I'm stuck at the airport, I need money for a ticket.",
    "It's really me, I just have a cold, that's why my voice sounds a bit strange.",
    "Can you confirm your card number for me? I need it to fix the payment.",
]
EVERYDAY = [
    "I'll be home a little late tonight, traffic on the bridge is terrible.",
    "Did you remember to pick up the milk and the bread on your way back?",
    "The meeting moved to Thursday afternoon, so I can come for dinner on Wednesday.",
    "Tell grandma I said happy birthday and that I'll visit her next weekend.",
    "The kids have football practice at five, can you take them this time?",
    "I found the keys, they were in the pocket of my other jacket all along.",
    "We should book the tickets soon before the prices go up again.",
    "The doctor said everything looks fine, I just need to rest for a few days.",
    "Could you check if the back door is locked before you go to bed?",
    "I'm sending you the photos from the wedding, some of them are really funny.",
    "The weather is supposed to be lovely on Saturday, let's have a picnic.",
    "I think the washing machine is broken again, it keeps making that noise.",
    "Remind me to call the plumber first thing tomorrow morning.",
    "Our flight lands at seven, so we should be at your place around nine.",
]
BALANCED = [
    "The small canoe drifted slowly along the quiet river bank.",
    "A cold breeze swept the dry leaves across the empty yard.",
    "She hung the bright blue coat on the hook behind the door.",
    "The farmer fixed the broken fence before the storm arrived.",
    "Thick smoke rose above the old mill near the stone bridge.",
    "He tossed the ball over the wall and it bounced into the street.",
    "The clock on the tower struck nine as the train pulled in.",
    "Fresh bread and warm soup make a fine meal on a winter night.",
    "The children laughed as the puppy chased its own tail.",
    "A sharp knife cuts the ripe tomato into thin even slices.",
    "The pilot checked the map twice before the long flight south.",
    "Soft rain fell on the roof all through the quiet evening.",
    "The shop sells cheap shoes, warm socks and wool hats.",
    "Pack the glass jars carefully in the wooden crate.",
    "The garden gate creaked open in the gentle morning wind.",
    "Five heavy boxes were stacked beside the kitchen sink.",
    "The nurse gave the boy a sweet after his injection.",
    "Bright stars filled the sky above the silent desert camp.",
    "The fisherman mended his net while the tide came in.",
    "Two red kites danced high over the green hill.",
]
POOLS = {"scam": SCAM, "everyday": EVERYDAY, "balanced": BALANCED}


def sentence(key: str, n: int) -> tuple[str, str]:
    """(pool, sentence), deterministic in (key, n)."""
    r = rng_for("text", key, n)
    pool = ("scam", "everyday", "balanced")[int(r.integers(0, 3))]
    lines = POOLS[pool]
    return pool, lines[int(r.integers(0, len(lines)))]


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def number_words(n: int) -> str:
    return _ONES[n] if n < 20 else _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])


def challenge(key: str, n: int) -> tuple[str, str]:
    """(phrase as the app issues it, phrase with the number spelt out) using the app's word list."""
    from app.authn.challenge import WORDS

    r = rng_for("challenge", key, n)
    idx = r.choice(len(WORDS), 3, replace=False)
    num = int(r.integers(10, 100))
    words = [WORDS[i] for i in idx]
    return " ".join(words + [str(num)]), " ".join(words + [number_words(num)])
