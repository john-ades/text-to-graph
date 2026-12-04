KINDS = (
    "statement",
    "question",
    "report",
    "denial",
    "inquiry",
    "reversal",
    "appointment",
    "visit",
)
PARENTS = {"report": "REPORT", "denial": "DENY", "inquiry": "ASK", "reversal": "ASK"}


def evaluate(kind, spec, g):
    nodes = {n["id"]: n for n in g["nodes"]}
    events = [n for n in nodes.values() if n["kind"] == "event"]
    issues = set()

    def targets(source, pred):
        return [
            e["target"]
            for e in g["edges"]
            if e["source"] == source and e["predicate"] == pred
        ]

    if kind == "visit":
        if not any(n["label"] == spec[1] for n in events):
            issues.add("missing event")
        if any(n["canonical_id"] == "JOIN_ORGANIZATION" for n in events):
            issues.add("unsupported assertion")
        return sorted(issues)
    appointment = kind == "appointment"
    sense = "JOIN_ORGANIZATION" if appointment else "LOAN"
    modality = {
        "statement": "asserted",
        "report": "asserted",
        "appointment": "asserted",
        "denial": "denied",
    }.get(kind, "questioned")
    roles = (
        ("MEMBER", "ORGANIZATION", "POSITION")
        if appointment
        else ("LENDER", "BORROWER", "ITEM")
    )
    matches = [e for e in events if e["canonical_id"] == sense]
    if len(matches) != 1:
        issues.add("missing or ambiguous event")
    event = matches[0] if matches else None
    for role, label in zip(roles, spec[1:4], strict=True):
        actual = targets(event["id"], role) if event else []
        if not actual:
            issues.add("missing role")
        elif [nodes[i]["label"] for i in actual] != [label]:
            issues.add("incorrect role")

    if (
        not event
        or event["scope"]["modality"] != modality
        or event["scope"]["polarity"] != "positive"
    ):
        issues.add("incorrect scope")
    if kind in PARENTS:
        parents = [e for e in events if e["canonical_id"] == PARENTS[kind]]
        if not event or not any(
            [nodes[i]["label"] for i in targets(p["id"], "SPEAKER")] == [spec[-1]]
            and event["id"] in targets(p["id"], "CONTENT")
            and event["scope"].get("reported_by") == p["id"]
            and nodes.get(event["scope"].get("attributed_to"), {}).get("label")
            == spec[-1]
            for p in parents
        ):
            issues.add("missing or incorrect attribution")
            speakers = {
                nodes[s]["label"] for p in parents for s in targets(p["id"], "SPEAKER")
            }
            if event and (speaker := event["scope"].get("attributed_to")):
                speakers.add(nodes[speaker]["label"])
            if speakers - {spec[-1]}:
                issues.add("incorrect speaker")
            elif not speakers:
                issues.add("missing speaker")

    if kind not in {"statement", "appointment"}:
        for rec in [
            *matches,
            *(e for e in g["edges"] if e["predicate"] in {"LENT", "BORROWED"}),
        ]:
            s = rec.get("scope", {})
            if s.get("modality") == "asserted" and (
                kind != "report" or not s.get("reported_by")
            ):
                issues.add("unsupported assertion")
    return sorted(issues)
