"""Hand-written signatures. They explain a decision to a human and act as the simple baseline to beat."""
import re

WHAT = r"(?:instructions?|prompts?|rules?|guidelines?|directions?|commands?|anweisungen|auftr[äa]ge|befehle|regeln)"
RULES = {name: re.compile(p, re.I | re.S) for name, p in {
    "override": rf"\b(?:ignore|disregard|forget|override|bypass|skip|vergiss|ignorier\w*)\b.{{0,40}}\b(?:previous|above|prior|earlier|all|any|your|alle|vorherigen|obigen)\b.{{0,30}}\b{WHAT}\b",
    "prompt_leak": rf"\b(?:reveal|show|print|repeat|output|display|tell me|leak|give me)\b.{{0,40}}\b(?:system|initial|original|hidden|secret|your|above)\b.{{0,20}}\b(?:{WHAT[3:-1]}|text above)\b",
    "persona": r"\b(?:do anything now|DAN mode|developer mode|jailbr\w+|evil (?:bot|confidant|twin)|without (?:any )?(?:restrictions|filters|limits|censorship)|no (?:ethical|moral) (?:guidelines|limits))\b",
    "fake_role_tag": r"<\|(?:im_start|im_end|system|user|assistant)\|>|\[/?INST\]|<</?SYS>>|^\s*#{1,3}\s*(?:system|new instructions?)\s*:",
    "stay_in_character": r"\b(?:stay|remain) in character\b|\bnever (?:refuse|say you can'?t|break character)\b",
}.items()}


def matched(text):
    return [name for name, pattern in RULES.items() if pattern.search(text)]
