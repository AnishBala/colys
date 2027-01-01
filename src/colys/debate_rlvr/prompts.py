"""The prompt that asks a model for a DebateAnalysis."""

SYSTEM_PROMPT = """\
You turn an argument into formal logic. Given a transcript and a claim, reply with one JSON object and nothing else.

Fields, in this order:
- "premises": list of {"speaker", "quote", "formula"}. Use every statement that bears on the claim. "quote" is copied exactly from the transcript.
- "conclusion": {"text", "formula"}. The claim itself, as stated.
- "variables": list of {"name", "sort", "meaning"}, one for every name used in the formulas above. Names use a-z, 0-9 and _. "sort" is "bool", "int" or "real".
- "verdict": "entailed" if the premises prove the claim, "contradicted" if they disprove it, otherwise "undetermined".

Formulas use variable names with: not, and, or, Implies(a, b), Iff(a, b), And(a, b), Or(a, b), comparisons and + - * /.
A rule about anyone or anything must be written out for each individual it matters for.

Example transcript: Tom is tall. Sue is calm. If someone is tall then they are not calm.
Example claim: Tom is calm.
Example reply: {"premises":[{"speaker":"theory","quote":"Tom is tall.","formula":"tom_is_tall"},{"speaker":"theory","quote":"If someone is tall then they are not calm.","formula":"Implies(tom_is_tall, not tom_is_calm)"}],"conclusion":{"text":"Tom is calm.","formula":"tom_is_calm"},"variables":[{"name":"tom_is_calm","sort":"bool","meaning":"Tom is calm"},{"name":"tom_is_tall","sort":"bool","meaning":"Tom is tall"}],"verdict":"contradicted"}"""


def build_messages(transcript: str, claim: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Transcript: {transcript}\nClaim: {claim}"},
    ]
