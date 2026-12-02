"""Hand-written search queries, shared by notebooks 05 and 06.

An agent of an airline's customer care team looks for past tweets that describe the same
kind of problem. Three types of query, to see where each engine is strong:
- keyword:    short, the words a tweet would literally contain (TF-IDF should do well)
- natural:    a full sentence in the customer's voice
- paraphrase: same intent but deliberately different vocabulary (embeddings should do better)
"""

_QUERIES = {
    "keyword": [
        "flight delayed hours",
        "cancelled flight rebooking",
        "lost luggage baggage claim",
        "hold time customer service phone",
        "website booking error",
        "flight attendant rude",
        "long line check-in",
        "refund not received",
        "seat wifi not working",
        "missed connection overnight",
    ],
    "natural": [
        "My flight was cancelled and nobody can tell me when I will get home",
        "I have been on hold for two hours and no one picks up",
        "My suitcase did not arrive and the airline cannot find it",
        "The website charged my card twice when I tried to change my ticket",
        "We waited on the tarmac for three hours with no information",
        "The flight attendant was rude to my elderly mother",
        "I was stuck in the security line and almost missed my flight",
        "My bag came out of the plane broken",
        "I asked for a refund weeks ago and I am still waiting",
        "The plane was delayed again and I missed my connecting flight",
    ],
    "paraphrase": [
        "my belongings never showed up at the destination",
        "the departure was pushed back so many times that I gave up",
        "nobody at the helpline ever answers, I keep listening to the same music",
        "the crew member spoke to the passengers in a disrespectful way",
        "the airline scrapped my trip the night before and left me stranded",
        "I could not modify my reservation online, the app kept failing",
        "it took ages just to drop off my bags before boarding",
        "the money for my unused trip has still not been returned",
        "my case arrived with a broken handle and torn fabric",
        "the in-flight screen and internet were useless during the whole trip",
    ],
}

QUERIES = [
    {"query_id": i, "type": kind, "text": text}
    for i, (kind, text) in enumerate((k, t) for k, texts in _QUERIES.items() for t in texts)
]
