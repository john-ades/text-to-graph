"""Prospective stress test of the exact-name acceptance criterion after discovery."""
import hashlib
import json
from pathlib import Path

# Each triplet keeps the first sentence and both names fixed while the
# second sentence explicitly establishes either identity or distinctness.
examples = [
    ("Philip Hart","Philip Hart","Philip Hart was the driver.",
     "Philip Hart was also the vehicle's registered owner.",
     "Philip Hart was the passenger, a different man who shared the driver's name."),
    ("Imani Cole","Imani Cole","Imani Cole was the youngest woman in the portrait.",
     "Imani Cole is the same woman listed as the portrait's owner.",
     "Imani Cole was her grandmother, a second woman in the portrait with the same name."),
    ("Joel Weiss","Joel Weiss","Joel Weiss was sworn in as mayor.",
     "Joel Weiss was photographed after taking that oath.",
     "Joel Weiss was his namesake and lived in a different country."),
    ("Priya Singh","Priya Singh","Priya Singh examined the patient.",
     "Priya Singh later signed the report as the examining physician.",
     "Priya Singh was the patient, who happened to share the doctor's full name."),
    ("Nadia Salem","Nadia Salem","Nadia Salem won the race on Saturday.",
     "Nadia Salem collected the medal for that victory.",
     "Nadia Salem finished second to the winner who shared her name."),
    ("Owen Price","Owen Price","Owen Price testified for the defense.",
     "Owen Price later corrected his own testimony.",
     "Owen Price cross-examined the witness, another man with the same name."),
    ("Clara West","Clara Louise West","Clara West founded the museum.",
     "Clara Louise West was the founder's full name.",
     "Clara Louise West was the founder's mother and outlived her daughter."),
    ("Mateo Cruz","Mateo Luis Cruz","Mateo Cruz was a concert pianist.",
     "Mateo Luis Cruz was the full name the pianist used on his passport.",
     "Mateo Luis Cruz was the pianist's son and accompanied his father on tour."),
    ("Nina Soto","Nina Isabel Soto","Nina Soto chaired the meeting.",
     "Nina Isabel Soto signed the minutes as chair of that meeting.",
     "Nina Isabel Soto was the chair's niece and sat next to her aunt."),
    ("Hugo Meyer","Hugo Otto Meyer","Hugo Meyer was born in Vienna.",
     "Hugo Otto Meyer was the name on his birth certificate.",
     "Hugo Otto Meyer was his grandson, born two generations later."),
    ("Sara Lin","Sara Mei Lin","Sara Lin captained the team.",
     "Sara Mei Lin used her full name when signing as team captain.",
     "Sara Mei Lin was a teammate of the captain and a different person."),
    ("Elias Costa","Elias Paulo Costa","Elias Costa was the book's translator.",
     "Elias Paulo Costa is the translator's name in full.",
     "Elias Paulo Costa was a different translator who reviewed the first man's work."),
]
root=Path("build/coref-first/pairs")
root.mkdir(exist_ok=True)
labels,inputs=[],[]
for i,(left,right,part1,positive,negative) in enumerate(examples,1):
    for same,part2 in [(True,positive),(False,negative)]:
        assert part1.startswith(left) and part2.startswith(right)
        case=f"matched-{i:02d}-{'a' if same else 'b'}"
        offset=len(part1)+1
        labels.append(dict(id=case,same=same,heading=[0,len(left)],target=[offset,offset+len(right)],kind="same spelling" if left==right else "middle added"))
        inputs.append(dict(id=case,parts=[part1,part2]))
for name,rows in [("cases",labels),("inputs",inputs)]:
    raw=(json.dumps(rows,indent=2,ensure_ascii=False)+"\n").encode()
    (root/(name+".json")).write_bytes(raw)
    print(name,len(rows),hashlib.sha256(raw).hexdigest())
