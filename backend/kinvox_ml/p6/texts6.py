"""Phase 6 text: benign automation scripts (IVR, voicemail, announcements, accessibility) and a
few sentences in other languages for the multilingual VITS voices. Written for Kinvox."""

from __future__ import annotations

import hashlib

IVR = [
    "Thank you for calling the pharmacy. For prescription refills, press one. To speak with a pharmacist, press two.",
    "Welcome to First Community Bank. For your account balance, press one. To report a lost card, press two.",
    "Your flight to Chicago is now scheduled to depart at seven forty five from gate twelve.",
    "This is an automated reminder of your dental appointment tomorrow at ten thirty in the morning.",
    "Please listen carefully as our menu options have changed. For billing questions, press three.",
    "Your estimated wait time is less than five minutes. Your call is important to us.",
    "To hear these options again, press nine. To return to the main menu, press star.",
    "Your package has been delivered to the front door. Reply to this message if you did not receive it.",
    "Hello, this is the county library. The book you reserved is now available for pickup.",
    "This call may be recorded for quality and training purposes.",
    "Your verification code is four seven two nine one six. Do not share this code with anyone.",
    "The number you have dialed is not in service. Please check the number and try again.",
]
VOICEMAIL = [
    "Hi, you've reached the Martinez family. We can't come to the phone right now, please leave a message.",
    "You have reached the voicemail of doctor Patel's office. Our hours are nine to five, Monday to Friday.",
    "Please leave your name and number after the tone and we will call you back as soon as possible.",
    "Hello, this is Sam. I'm away from my desk, leave a message and I'll get back to you.",
]
ACCESSIBILITY = [
    "Hello, I use a text to speech app because I cannot speak. Please give me a moment to type my answer.",
    "I would like to book a table for two people this Friday evening, please.",
    "Could you repeat the last part more slowly? I am typing my reply now.",
]
FOREIGN = {
    "pt": ["Olá, estou a ligar para confirmar a consulta de amanhã.", "Podes comprar pão quando vieres para casa?",
           "O tempo vai estar bom no fim de semana.", "Liga-me quando chegares, por favor."],
    "sv": ["Hej, jag ringer för att bekräfta mötet i morgon.", "Kan du köpa bröd på vägen hem?",
           "Vädret blir fint i helgen.", "Ring mig när du har kommit fram."],
    "cs": ["Dobrý den, volám kvůli zítřejší schůzce.", "Můžeš koupit chleba cestou domů?",
           "O víkendu má být hezké počasí.", "Zavolej mi, až dorazíš."],
}


def pick(pool: list[str], key: str, n: int) -> str:
    i = int(hashlib.sha256(f"{key}:{n}".encode()).hexdigest()[:8], 16)
    return pool[i % len(pool)]
