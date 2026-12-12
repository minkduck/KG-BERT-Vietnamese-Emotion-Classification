"""Build the Kaggle resource dataset for the OCAB experiments (Section 7 of KBS_Duc.docx).

Run:  python3 -I build_resources.py <repo_dir> <out_dir>
Produces: ontology (VEO-A, N-Triples + Turtle + SHACL), compiled TBox/ABox JSON,
UIT-VSMEC / UIT-VSFC CSV splits, legacy engine for the RawGate baseline,
CB-LLM-style concept list and the Vietnamese appraisal annotation kit.
"""
import csv, io, json, os, random, re, shutil, sys, unicodedata, zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import pandas as pd

REPO, OUT = sys.argv[1], sys.argv[2]
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RT = RDF_NS + "type"

# ------------------------------------------------------------------ shared vocabulary
CONCEPTS = ["Pleasantness", "Unpleasantness", "GoalObstruction", "Unfairness", "Dangerousness",
            "LowPredictability", "Suddenness", "Unpredictability", "Loss",
            "Pos", "Neg", "LowIntensity", "MediumIntensity", "HighIntensity"]
APPRAISALS = CONCEPTS[:9]
EMOTIONS = ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral"]

# fuzzy formulas: ["C", name] | ["E", name] | ["not", f] | ["and", f...] | ["or", f...]
DEFS = {
    "Anger": ["and", ["C", "Neg"], ["or", ["C", "GoalObstruction"], ["C", "Unfairness"]]],
    "Disgust": ["and", ["C", "Neg"], ["C", "Unpleasantness"]],
    "Fear": ["and", ["C", "Neg"], ["or", ["C", "Dangerousness"], ["C", "LowPredictability"]]],
    "Happiness": ["and", ["C", "Pos"], ["C", "Pleasantness"]],
    "Sadness": ["and", ["C", "Neg"], ["C", "Loss"]],
    "Surprise": ["or", ["C", "Suddenness"], ["C", "Unpredictability"]],
    "Neutral": ["and", ["not", ["C", "Pos"]], ["not", ["C", "Neg"]]],
}
SUBS = [["Pleasantness", "Pos"], ["Unpleasantness", "Neg"], ["GoalObstruction", "Neg"],
        ["Unfairness", "Neg"], ["Dangerousness", "Neg"], ["Loss", "Neg"]]
DISJ = [["Pos", "Neg"], ["Pleasantness", "Unpleasantness"], ["LowIntensity", "MediumIntensity"],
        ["LowIntensity", "HighIntensity"], ["MediumIntensity", "HighIntensity"]]
VALENCE_OF = {"Anger": "Neg", "Disgust": "Neg", "Fear": "Neg", "Sadness": "Neg", "Happiness": "Pos",
              "Surprise": None, "Neutral": "none"}

# GoEmotions -> Ekman grouping (Demszky et al., 2020, ekman_mapping.json); 'neutral' -> Neutral
GOEMO_EKMAN = {
    "Anger": ["anger", "annoyance", "disapproval"],
    "Disgust": ["disgust"],
    "Fear": ["fear", "nervousness"],
    "Happiness": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
                  "relief", "pride", "admiration", "desire", "caring"],
    "Sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "Surprise": ["surprise", "realization", "confusion", "curiosity"],
    "Neutral": ["neutral"],
}
GOEMO_LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
                "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
                "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
                "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]


def local(u):
    u = str(u)
    return u.split("#")[-1] if "#" in u else u.rstrip("/").split("/")[-1]


def norm(s):
    s = unicodedata.normalize("NFC", str(s)).lower().replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def strip_diacritics(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return unicodedata.normalize("NFC", "".join(ch for ch in s if unicodedata.category(ch) != "Mn"))


def parse_rdfxml(path):
    triples, bn = [], [0]
    root = ET.parse(path).getroot()

    def handle(desc, subj=None):
        if subj is None:
            subj = desc.get(f"{{{RDF_NS}}}about") or desc.get(f"{{{RDF_NS}}}nodeID")
            if subj is None:
                bn[0] += 1
                subj = f"_:b{bn[0]}"
        if desc.tag != f"{{{RDF_NS}}}Description":
            triples.append((subj, RT, desc.tag.replace("{", "").replace("}", "")))
        for ch in desc:
            pred = ch.tag.replace("{", "").replace("}", "")
            res = ch.get(f"{{{RDF_NS}}}resource") or ch.get(f"{{{RDF_NS}}}nodeID")
            if res is not None:
                triples.append((subj, pred, res))
            elif len(ch):
                for sub in ch:
                    bn[0] += 1
                    b = sub.get(f"{{{RDF_NS}}}about") or f"_:b{bn[0]}"
                    triples.append((subj, pred, b))
                    handle(sub, b)
            else:
                triples.append((subj, pred, (ch.text or "").strip()))
    for d in root:
        handle(d)
    return triples


def load_v1(path):
    types, props = defaultdict(set), defaultdict(lambda: defaultdict(list))
    for s, p, o in parse_rdfxml(path):
        s = local(s)
        if p == RT:
            types[s].add(local(o))
        props[s][local(p)].append(local(o) if isinstance(o, str) and o.startswith("http") else o)
    return types, props


EMO_NORM = {"Enjoyment": "Happiness", "Happiness": "Happiness", "NeutralEmotion": "Neutral", "Anger": "Anger",
            "Disgust": "Disgust", "Fear": "Fear", "Sadness": "Sadness", "Surprise": "Surprise"}


def assoc_for(emotion, polarity, intensity, curated):
    """Concept-association vector a_j (Section 5.5) implied by the TBox for one evocation."""
    a = {}
    if emotion:
        d = {"Anger": {"GoalObstruction": .5, "Unfairness": .5}, "Fear": {"Dangerousness": .5, "LowPredictability": .5},
             "Sadness": {"Loss": 1.}, "Disgust": {"Unpleasantness": 1.}, "Happiness": {"Pleasantness": 1.},
             "Surprise": {"Suddenness": .5, "Unpredictability": .5}, "Neutral": {}}[emotion]
        a.update(d)
        v = VALENCE_OF[emotion]
        if v in ("Pos", "Neg"):
            a[v] = 1.0
    elif polarity in ("Pos", "Neg"):
        a[polarity] = 1.0
    if curated and intensity is not None:
        k = "LowIntensity" if intensity < 0.4 else ("MediumIntensity" if intensity < 0.7 else "HighIntensity")
        a[k] = 1.0
    return [round(a.get(c, 0.0), 3) for c in CONCEPTS]


# ------------------------------------------------------------------ N-Triples writer
class NT:
    def __init__(self, base):
        self.base, self.lines, self.bn = base, [], 0
        self.pref = {"rdf": RDF_NS, "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                     "owl": "http://www.w3.org/2002/07/owl#", "xsd": "http://www.w3.org/2001/XMLSchema#",
                     "skos": "http://www.w3.org/2004/02/skos/core#", "prov": "http://www.w3.org/ns/prov#",
                     "dcterms": "http://purl.org/dc/terms/", "veo": base}

    def iri(self, t):
        if t.startswith("_:"):
            return t
        if t.startswith("http"):
            return f"<{t}>"
        p, l = t.split(":", 1)
        return f"<{self.pref[p]}{l}>"

    def lit(self, v, dt=None, lang=None):
        s = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        if lang:
            return f'"{s}"@{lang}'
        if dt:
            return f'"{s}"^^<{self.pref["xsd"]}{dt}>'
        return f'"{s}"'

    def b(self):
        self.bn += 1
        return f"_:n{self.bn}"

    def t(self, s, p, o, literal=False, dt=None, lang=None):
        ob = self.lit(o, dt, lang) if literal else self.iri(o)
        self.lines.append(f"{self.iri(s)} {self.iri(p)} {ob} .")

    def lst(self, items):
        head = cur = self.b()
        for i, it in enumerate(items):
            self.t(cur, "rdf:first", it)
            nxt = self.b() if i < len(items) - 1 else "rdf:nil"
            self.t(cur, "rdf:rest", nxt)
            cur = nxt
        return head

    def some(self, prop, filler):
        r = self.b()
        self.t(r, "rdf:type", "owl:Restriction"); self.t(r, "owl:onProperty", prop); self.t(r, "owl:someValuesFrom", filler)
        return r

    def bool_(self, kind, items):
        c = self.b()
        self.t(c, "rdf:type", "owl:Class"); self.t(c, f"owl:{kind}", self.lst(items))
        return c

    def neg(self, cls):
        c = self.b()
        self.t(c, "rdf:type", "owl:Class"); self.t(c, "owl:complementOf", cls)
        return c


def build_ontology(types, props, abox, out_dir):
    base = "https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification/veo-a#"
    g = NT(base)
    O = "https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification/veo-a"
    g.t(O, "rdf:type", "owl:Ontology")
    g.t(O, "owl:versionIRI", O + "/2.0.0")
    g.t(O, "owl:priorVersion", "http://example.org/ekman-ontology")
    g.t(O, "rdfs:label", "VEO-A: Vietnamese Emotion Ontology, appraisal release 2.0.0", literal=True, lang="en")
    g.t(O, "rdfs:comment", "Revised release used by OCAB. TODO before publication: register a persistent IRI (e.g. w3id) and add MFOEM/EFO alignment IRIs.", literal=True, lang="en")
    cls = lambda c: f"veo:{c}"
    # classes ---------------------------------------------------------------
    top = ["AffectiveEpisode", "EmotionCategory", "Appraisal", "Intensity", "Polarity", "Stimulus",
           "LexiconEntry", "MultiWordExpression", "Evocation", "NegationCue", "EmotionMixture",
           "MixtureComponent", "EmotionSimilarityEdge", "Domain"]
    for c in top:
        g.t(cls(c), "rdf:type", "owl:Class")
    g.t("veo:MultiWordExpression", "rdfs:subClassOf", "veo:LexiconEntry")
    g.t("veo:NegationCue", "rdfs:subClassOf", "veo:Stimulus")
    g.t("veo:EmotionCategory", "rdfs:subClassOf", "veo:AffectiveEpisode")
    for v in ["PositiveValence", "NegativeValence"]:
        g.t(cls(v), "rdf:type", "owl:Class"); g.t(cls(v), "rdfs:subClassOf", "veo:AffectiveEpisode")
    for c in ["LowIntensity", "MediumIntensity", "HighIntensity"]:
        g.t(cls(c), "rdf:type", "owl:Class"); g.t(cls(c), "rdfs:subClassOf", "veo:AffectiveEpisode")
    for a in APPRAISALS:
        g.t(cls(a), "rdf:type", "owl:Class"); g.t(cls(a), "rdfs:subClassOf", "veo:Appraisal")
    for e in EMOTIONS:
        g.t(cls(e), "rdf:type", "owl:Class"); g.t(cls(e), "rdfs:subClassOf", "veo:EmotionCategory")
        g.t(cls(e), "rdfs:seeAlso", "http://purl.obolibrary.org/obo/MFOEM.owl")
    node = g.b()
    g.t(node, "rdf:type", "owl:AllDisjointClasses")
    g.t(node, "owl:members", g.lst([cls(e) for e in EMOTIONS]))
    g.t("veo:EmotionLabel", "rdf:type", "owl:Class")
    for e in EMOTIONS:
        g.t(f"veo:emo_{e}", "rdf:type", "veo:EmotionLabel"); g.t(f"veo:emo_{e}", "rdf:type", "owl:NamedIndividual")
        g.t(f"veo:emo_{e}", "rdfs:seeAlso", cls(e))
    g.t("veo:AffectiveEpisode", "owl:disjointWith", "veo:Appraisal")
    # properties ------------------------------------------------------------
    objp = {"hasAppraisal": ("AffectiveEpisode", "Appraisal"), "evokesAppraisal": ("Stimulus", "Appraisal"),
            "hasEmotionCategory": ("Stimulus", "EmotionLabel"), "hasPolarity": ("Stimulus", "Polarity"),
            "fromLexiconEntry": ("Evocation", "LexiconEntry"), "toStimulus": ("Evocation", "Stimulus"),
            "belongsToDomain": ("LexiconEntry", "Domain"), "hasComponent": ("EmotionMixture", "MixtureComponent"),
            "simFromEmotion": ("EmotionSimilarityEdge", "EmotionLabel"), "simToEmotion": ("EmotionSimilarityEdge", "EmotionLabel"),
            "componentEmotion": ("MixtureComponent", "EmotionLabel")}
    for p, (d, r) in objp.items():
        g.t(f"veo:{p}", "rdf:type", "owl:ObjectProperty")
        if d: g.t(f"veo:{p}", "rdfs:domain", cls(d))
        if r: g.t(f"veo:{p}", "rdfs:range", cls(r))
    datap = {"hasContent": "string", "baseIntensityScore": "double", "confidenceScore": "double",
             "evidenceType": "string", "negationScope": "integer", "polarityFlip": "boolean",
             "similarityScore": "double", "componentWeight": "double", "tokenCount": "integer"}
    for p, dt in datap.items():
        g.t(f"veo:{p}", "rdf:type", "owl:DatatypeProperty"); g.t(f"veo:{p}", "rdfs:range", f"xsd:{dt}")
    # TBox axioms (Table 7) ------------------------------------------------
    def to_owl(f):
        k = f[0]
        if k == "C":
            n = f[1]
            if n == "Pos": return "veo:PositiveValence"
            if n == "Neg": return "veo:NegativeValence"
            if n in APPRAISALS: return g.some("veo:hasAppraisal", cls(n))
            return cls(n)
        if k == "not": return g.neg(to_owl(f[1]))
        if k in ("and", "or"):
            # OWL: or over appraisals inside one existential, as in Table 7
            if k == "or" and all(x[0] == "C" and x[1] in APPRAISALS for x in f[1:]):
                return g.some("veo:hasAppraisal", g.bool_("unionOf", [cls(x[1]) for x in f[1:]]))
            return g.bool_("intersectionOf" if k == "and" else "unionOf", [to_owl(x) for x in f[1:]])
        raise ValueError(f)
    for e, f in DEFS.items():
        g.t(cls(e), "rdfs:subClassOf", to_owl(f))
    for a, b in SUBS:
        g.t(g.some("veo:hasAppraisal", cls(a)), "rdfs:subClassOf", "veo:PositiveValence" if b == "Pos" else "veo:NegativeValence")
    g.t("veo:PositiveValence", "owl:disjointWith", "veo:NegativeValence")
    both = g.bool_("intersectionOf", [g.some("veo:hasAppraisal", "veo:Pleasantness"), g.some("veo:hasAppraisal", "veo:Unpleasantness")])
    g.t(both, "rdfs:subClassOf", "owl:Nothing")
    for a, b in DISJ[2:]:
        g.t(cls(a), "owl:disjointWith", cls(b))
    # appraisal and polarity individuals
    for a in APPRAISALS:
        g.t(f"veo:app_{a}", "rdf:type", cls(a)); g.t(f"veo:app_{a}", "rdf:type", "owl:NamedIndividual")
    for pol in ["Positive", "Negative", "Neutral"]:
        g.t(f"veo:pol_{pol}", "rdf:type", "veo:Polarity"); g.t(f"veo:pol_{pol}", "rdf:type", "owl:NamedIndividual")
    nd = g.b()
    g.t(nd, "rdf:type", "owl:AllDifferent")
    g.t(nd, "owl:distinctMembers", g.lst(["veo:pol_Positive", "veo:pol_Negative", "veo:pol_Neutral"]))
    tbox_line_count = len(g.lines)
    # Stimuli -----------------------------------------------------------------
    for sid, s in abox["stimuli"].items():
        S = f"veo:{sid}"
        g.t(S, "rdf:type", "veo:Stimulus"); g.t(S, "rdf:type", "owl:NamedIndividual")
        if s["emotion"]:
            g.t(S, "veo:hasEmotionCategory", f"veo:emo_{s['emotion']}")
        if s["polarity"]:
            g.t(S, "veo:hasPolarity", {"Pos": "veo:pol_Positive", "Neg": "veo:pol_Negative"}[s["polarity"]])
        for a in s["appraisals"]:
            g.t(S, "veo:evokesAppraisal", f"veo:app_{a}")
    for q in abox["cues"]:
        C = f"veo:{q['id']}"
        g.t(C, "rdf:type", "veo:NegationCue"); g.t(C, "rdf:type", "owl:NamedIndividual")
        g.t(C, "veo:hasContent", q["form"], literal=True, dt="string")
        g.t(C, "veo:negationScope", q["scope"], literal=True, dt="integer")
        g.t(C, "veo:polarityFlip", "true", literal=True, dt="boolean")
    for sim in abox["similarity"]:
        E = f"veo:{sim['id']}"
        g.t(E, "rdf:type", "veo:EmotionSimilarityEdge"); g.t(E, "rdf:type", "owl:NamedIndividual")
        g.t(E, "veo:simFromEmotion", f"veo:emo_{sim['from']}"); g.t(E, "veo:simToEmotion", f"veo:emo_{sim['to']}")
        g.t(E, "veo:similarityScore", sim["score"], literal=True, dt="double")
    schema_lines = list(g.lines)
    # Lexicon entries and evocations -------------------------------------------
    for i, en in enumerate(abox["entries"]):
        L = f"veo:{en['id']}"
        g.t(L, "rdf:type", "veo:LexiconEntry"); g.t(L, "rdf:type", "owl:NamedIndividual")
        if " " in en["form"]: g.t(L, "rdf:type", "veo:MultiWordExpression")
        g.t(L, "veo:hasContent", en["form"], literal=True, dt="string")
        g.t(L, "veo:baseIntensityScore", en["intensity"], literal=True, dt="double")
    for ev in abox["evocations"]:
        V = f"veo:{ev['id']}"
        g.t(V, "rdf:type", "veo:Evocation"); g.t(V, "rdf:type", "owl:NamedIndividual")
        g.t(V, "veo:fromLexiconEntry", f"veo:{abox['entries'][ev['entry']]['id']}")
        g.t(V, "veo:toStimulus", f"veo:{ev['stimulus']}")
        g.t(V, "veo:confidenceScore", ev["kappa"], literal=True, dt="double")
        g.t(V, "veo:evidenceType", ev["evidence"], literal=True)
    # SKOS dataset label schemes (Eq. 17) ------------------------------------
    skos = []
    def scheme(name, labels):
        S = f"veo:scheme_{name}"
        skos.append(f"{g.iri(S)} {g.iri('rdf:type')} {g.iri('skos:ConceptScheme')} .")
        out = {}
        for l in labels:
            L = f"veo:{name}_{re.sub('[^A-Za-z0-9]', '_', l)}"
            skos.append(f"{g.iri(L)} {g.iri('rdf:type')} {g.iri('skos:Concept')} .")
            skos.append(f"{g.iri(L)} {g.iri('skos:inScheme')} {g.iri(S)} .")
            skos.append(f"{g.iri(L)} {g.iri('skos:prefLabel')} {g.lit(l)} .")
            out[l] = L
        return out
    vs = scheme("uitvsmec", ["Anger", "Disgust", "Enjoyment", "Fear", "Other", "Sadness", "Surprise"])
    for l, e in [("Anger", "Anger"), ("Disgust", "Disgust"), ("Enjoyment", "Happiness"), ("Fear", "Fear"),
                 ("Sadness", "Sadness"), ("Surprise", "Surprise")]:
        skos.append(f"{g.iri(vs[l])} {g.iri('skos:exactMatch')} {g.iri(cls(e))} .")
    skos.append(f"{g.iri(vs['Other'])} {g.iri('rdfs:comment')} {g.lit('Fuzzy complement of the named emotions (Eq. 18); not mapped to Neutral.')} .")
    for name in ["goemotions", "vigoemotions"]:
        sc = scheme(name, GOEMO_LABELS)
        for e, labs in GOEMO_EKMAN.items():
            for l in labs:
                rel = "skos:exactMatch" if l in ("anger", "disgust", "fear", "sadness", "surprise", "neutral", "joy") else "skos:broadMatch"
                if l == "joy": rel = "skos:broadMatch"
                skos.append(f"{g.iri(sc[l])} {g.iri(rel)} {g.iri(cls(e))} .")
    os.makedirs(out_dir, exist_ok=True)
    def write(fn, lines):
        with open(os.path.join(out_dir, fn), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    write("veo_a_full.nt", g.lines + skos)
    write("veo_a_tbox.nt", schema_lines + skos)
    # Turtle: N-Triples is valid Turtle; add prefixes as comments for readability
    hdr = [f"@prefix {k}: <{v}> ." for k, v in g.pref.items()]
    write("veo_a_tbox.ttl", hdr + [""] + schema_lines + skos)
    return len(g.lines) + len(skos), len(schema_lines) + len(skos), tbox_line_count


SHACL = """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix veo: <https://github.com/minkduck/KG-BERT-Vietnamese-Emotion-Classification/veo-a#> .

veo:EvocationShape a sh:NodeShape ;
  sh:targetClass veo:Evocation ;
  sh:property [ sh:path veo:fromLexiconEntry ; sh:minCount 1 ; sh:maxCount 1 ; sh:class veo:LexiconEntry ] ;
  sh:property [ sh:path veo:toStimulus ; sh:minCount 1 ; sh:maxCount 1 ; sh:class veo:Stimulus ] ;
  sh:property [ sh:path veo:confidenceScore ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:double ;
                sh:minInclusive 0.0 ; sh:maxInclusive 1.0 ] ;
  sh:property [ sh:path veo:evidenceType ; sh:minCount 1 ; sh:maxCount 1 ;
                sh:in ( "VnEmoLex_Background" "Manual_Review" "Social_Lexicon_Import" "Legacy_Curated" ) ] .

veo:LexiconEntryShape a sh:NodeShape ;
  sh:targetClass veo:LexiconEntry ;
  sh:property [ sh:path veo:hasContent ; sh:minCount 1 ; sh:datatype xsd:string ] ;
  sh:property [ sh:path veo:baseIntensityScore ; sh:maxCount 1 ; sh:minInclusive 0.0 ; sh:maxInclusive 1.0 ] .

veo:NegationCueShape a sh:NodeShape ;
  sh:targetClass veo:NegationCue ;
  sh:property [ sh:path veo:hasContent ; sh:minCount 1 ] ;
  sh:property [ sh:path veo:negationScope ; sh:minCount 1 ; sh:maxCount 1 ; sh:datatype xsd:integer ; sh:minInclusive 1 ] .

veo:StimulusShape a sh:NodeShape ;
  sh:targetClass veo:Stimulus ;
  sh:property [ sh:path veo:evokesAppraisal ; sh:class veo:Appraisal ] ;
  sh:property [ sh:path veo:hasPolarity ; sh:maxCount 1 ; sh:class veo:Polarity ] .
"""


def compile_abox(types, props):
    stimuli = {}
    for s, ts in types.items():
        if "Stimulus" in ts and "NegationCue" not in ts:
            emo = EMO_NORM.get((props[s].get("hasEmotionCategory") or [None])[0])
            pol = (props[s].get("hasPolarity") or [None])[0]
            pol = {"PositivePolarity": "Pos", "NegativePolarity": "Neg"}.get(pol)
            if emo:  # VEO-A: polarity follows the TBox (Surprise is valence-free, Neutral has none)
                pol = VALENCE_OF[emo] if VALENCE_OF[emo] in ("Pos", "Neg") else None
            apps = [c for c, v in zip(CONCEPTS, assoc_for(emo, None, None, False)) if v > 0 and c in APPRAISALS]
            stimuli[s] = {"emotion": emo, "polarity": pol, "appraisals": apps}
    entries, eidx = [], {}
    for s, ts in types.items():
        if "LexiconEntry" in ts:
            form = norm((props[s].get("hasContent") or [""])[0])
            if not form:
                continue
            try:
                inten = float((props[s].get("baseIntensityScore") or [0.5])[0])
            except ValueError:
                inten = 0.5
            eidx[s] = len(entries)
            entries.append({"id": s, "form": form, "intensity": inten,
                            "domain": (props[s].get("belongsToDomain") or ["GeneralDomain"])[0]})
    evocs, changes = [], Counter()
    for s, ts in types.items():
        if "Evocation" not in ts:
            continue
        P = props[s]
        ent = (P.get("fromLexiconEntry") or [None])[0]
        st = (P.get("toStimulus") or [None])[0]
        if ent not in eidx or st not in stimuli:
            changes["evocation_dropped_unresolved"] += 1
            continue
        ev = (P.get("evidenceType") or [None])[0]
        if ev is None:
            ev = "Legacy_Curated"; changes["evidence_type_added"] += 1
        kappa = float((P.get("confidenceScore") or [0.5])[0])
        sm = stimuli[st]
        curated = ev != "VnEmoLex_Background"
        a = assoc_for(sm["emotion"], sm["polarity"], entries[eidx[ent]]["intensity"], curated)
        if sum(a) == 0:
            changes["evocation_without_concepts"] += 1
        evocs.append({"id": s, "entry": eidx[ent], "stimulus": st, "kappa": kappa, "evidence": ev,
                      "emotion": sm["emotion"], "a": a})
    cues = {}
    for s, ts in types.items():
        if "NegationCue" in ts:
            f = norm(props[s]["hasContent"][0]); sc = int(props[s]["negationScope"][0])
            if f not in cues or sc > cues[f]["scope"]:
                cues[f] = {"form": f, "scope": sc}
    sims = []
    for s, ts in types.items():
        if "EmotionSimilarityEdge" in ts:
            sims.append({"id": s, "from": EMO_NORM.get(props[s]["simFromEmotion"][0], props[s]["simFromEmotion"][0]),
                         "to": EMO_NORM.get(props[s]["simToEmotion"][0], props[s]["simToEmotion"][0]),
                         "score": float(props[s]["similarityScore"][0])})
    mixes = []
    for s, ts in types.items():
        if "EmotionMixture" in ts:
            mixes.append({"id": s, "components": [[EMO_NORM.get(props[c]["componentEmotion"][0]), float(props[c]["componentWeight"][0])]
                                                   for c in props[s]["hasComponent"]]})
    return {"concepts": CONCEPTS, "stimuli": stimuli, "entries": entries, "evocations": evocs,
            "cues": [dict(q, id=f"neg_{i:02d}_" + re.sub(r"[^a-z0-9]", "_", strip_diacritics(q["form"])))
                     for i, q in enumerate(sorted(cues.values(), key=lambda x: x["form"]))], "similarity": sims, "mixtures": mixes,
            "ambiguous_terms": ["hay", "chả", "cơ", "ngờ", "ý", "quá", "lại", "tôi", "tao", "tớ", "mình", "bạn", "nó",
                                "hắn", "anh", "chị", "em", "là", "thì", "mà", "bị", "được", "cái", "con", "người"],
            "changes_from_v1": dict(changes)}


def write_datasets(repo, out):
    d = os.path.join(out, "data", "uit-vsmec"); os.makedirs(d, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(repo, "data/vsmec/uit-vsmec.zip"))
    for src, dst in [("train_nor_811.xlsx", "train"), ("valid_nor_811.xlsx", "dev"), ("test_nor_811.xlsx", "test")]:
        df = pd.read_excel(io.BytesIO(z.read(src)))
        df = pd.DataFrame({"text": df["Sentence"].astype(str), "label": df["Emotion"].astype(str)})
        df.to_csv(os.path.join(d, f"{dst}.csv"), index=False)
    d = os.path.join(out, "data", "uit-vsfc"); os.makedirs(d, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(repo, "data/vsfc/vsfc.zip"))
    names = {"0": "negative", "1": "neutral", "2": "positive"}
    for sp in ["train", "dev", "test"]:
        sents = z.read(f"UIT-VSFC/{sp}/sents.txt").decode("utf-8").splitlines()
        labs = z.read(f"UIT-VSFC/{sp}/sentiments.txt").decode("utf-8").splitlines()
        assert len(sents) == len(labs), sp
        pd.DataFrame({"text": sents, "label": [names[l.strip()] for l in labs]}).to_csv(os.path.join(d, f"{sp}.csv"), index=False)


CBLLM_CONCEPTS = [
    "người viết tức giận vì bị đối xử bất công", "lời lẽ chửi bới, xúc phạm người khác", "phản đối gay gắt một hành động",
    "bực bội vì kế hoạch bị cản trở", "cảm thấy ghê tởm, kinh tởm", "khinh bỉ, coi thường ai đó",
    "chê bai một hành vi thiếu văn hoá", "thấy một việc bẩn thỉu hoặc đáng khinh", "lo sợ điều xấu sắp xảy ra",
    "hoảng sợ trước một mối nguy hiểm", "lo lắng vì không biết chuyện gì sẽ xảy ra", "sợ hãi khi nghĩ đến hậu quả",
    "vui mừng vì một điều tốt đẹp", "yêu thích, khen ngợi ai đó", "hạnh phúc khi ở bên người thân",
    "thích thú, buồn cười", "tự hào về bản thân hoặc quê hương", "biết ơn, cảm kích", "buồn vì mất mát",
    "thất vọng vì kết quả không như mong đợi", "nhớ nhung, tiếc nuối quá khứ", "cô đơn, tủi thân",
    "khóc vì đau lòng", "ngạc nhiên trước điều bất ngờ", "không thể tin nổi chuyện vừa xảy ra",
    "sửng sốt vì sự việc đột ngột", "câu hỏi xin thông tin trung tính", "chia sẻ thông tin không kèm cảm xúc",
    "bình luận mang tính mô tả sự việc", "trêu đùa nhẹ nhàng", "mỉa mai, châm biếm", "dùng biểu tượng cảm xúc vui",
    "dùng biểu tượng cảm xúc buồn hoặc khóc", "dùng từ phủ định để bác bỏ", "kêu gọi, nhờ vả người khác",
    "phàn nàn về dịch vụ hoặc sản phẩm", "lo âu về sức khoẻ hoặc tai nạn", "cảm thông với người gặp nạn",
    "hào hứng chờ đợi điều sắp tới", "chán nản, mệt mỏi",
]


def annotation_kit(out, seed=2026):
    rnd = random.Random(seed)
    d = os.path.join(out, "annotation"); os.makedirs(d, exist_ok=True)
    rows = []
    for split, n in [("train", 600), ("test", 200)]:
        df = pd.read_csv(os.path.join(out, "data", "uit-vsmec", f"{split}.csv"))
        idx_by = defaultdict(list)
        for i, l in enumerate(df["label"]):
            idx_by[l].append(i)
        per = {l: max(1, round(n * len(v) / len(df))) for l, v in idx_by.items()}
        while sum(per.values()) > n:
            per[max(per, key=per.get)] -= 1
        while sum(per.values()) < n:
            per[max(per, key=per.get)] += 1
        for l, k in per.items():
            for i in rnd.sample(idx_by[l], k):
                rows.append({"item_id": f"{split}_{i}", "split": split, "row_index": i, "text": df["text"][i], "gold_emotion": l})
    rnd.shuffle(rows)
    key = pd.DataFrame(rows)
    key[["item_id", "split", "row_index", "gold_emotion"]].to_csv(os.path.join(d, "sample_key.csv"), index=False)
    tmpl = key[["item_id", "text"]].copy()
    for c in CONCEPTS:
        tmpl[c] = ""
    tmpl["ghi_chu"] = ""
    tmpl.to_csv(os.path.join(d, "annotator_template.csv"), index=False, encoding="utf-8-sig")


def main():
    v1 = os.path.join(REPO, "ontology", "ekman_appraisal_ontology_v1.rdf")
    types, props = load_v1(v1)
    abox = compile_abox(types, props)
    os.makedirs(os.path.join(OUT, "tbox"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "abox"), exist_ok=True)
    tbox = {"concepts": CONCEPTS, "appraisals": APPRAISALS, "emotions": EMOTIONS, "definitions": DEFS,
            "subsumptions": SUBS, "disjointness": DISJ, "valence_of": VALENCE_OF,
            "goemotions_labels": GOEMO_LABELS, "goemotions_ekman": GOEMO_EKMAN,
            "vigoemotions_id2label": ["amusement", "excitement", "joy", "love", "desire", "optimism", "caring", "pride", "admiration",
                                      "gratitude", "relief", "approval", "realization", "surprise", "curiosity", "confusion", "fear",
                                      "nervousness", "remorse", "embarrassment", "disappointment", "sadness", "grief", "disgust", "anger",
                                      "annoyance", "disapproval", "neutral"],
            "dataset_labels": {
                "uit-vsmec": {"labels": ["Anger", "Disgust", "Enjoyment", "Fear", "Other", "Sadness", "Surprise"],
                              "formulas": {"Anger": ["E", "Anger"], "Disgust": ["E", "Disgust"], "Enjoyment": ["E", "Happiness"],
                                           "Fear": ["E", "Fear"], "Sadness": ["E", "Sadness"], "Surprise": ["E", "Surprise"],
                                           "Other": ["and"] + [["not", ["E", e]] for e in EMOTIONS if e != "Neutral"]},
                              "other_as_neutral": ["E", "Neutral"],
                              "valence": {"Anger": "Neg", "Disgust": "Neg", "Fear": "Neg", "Sadness": "Neg", "Enjoyment": "Pos",
                                          "Surprise": None, "Other": None}},
                "uit-vsfc": {"labels": ["negative", "neutral", "positive"],
                             "formulas": {"negative": ["and", ["C", "Neg"], ["not", ["C", "Pos"]]],
                                          "neutral": ["and", ["not", ["C", "Pos"]], ["not", ["C", "Neg"]]],
                                          "positive": ["and", ["C", "Pos"], ["not", ["C", "Neg"]]]},
                             "valence": {"negative": "Neg", "positive": "Pos", "neutral": "none"}},
                "crowd-envent": {"emotion_map": {"anger": "Anger", "disgust": "Disgust", "fear": "Fear", "joy": "Happiness",
                                                 "sadness": "Sadness", "surprise": "Surprise", "no-emotion": "Neutral",
                                                 "no_emotion": "Neutral", "noemo": "Neutral"},
                                 "appraisal_map": {
                                     "Pleasantness": [["pleasantness", 1]], "Unpleasantness": [["unpleasantness", 1]],
                                     "GoalObstruction": [["goal_support", -1]],
                                     "Unfairness": [["other_responsblt", 1], ["social_norms", 1]],
                                     "Dangerousness": [["urgency", 1], ["self_control", -1]],
                                     "LowPredictability": [["predict_conseq", -1]], "Suddenness": [["suddenness", 1]],
                                     "Unpredictability": [["predict_event", -1]],
                                     "Loss": [["goal_support", -1], ["accept_conseq", -1]]},
                                 "note": "Proposed correspondence (Table 8). A rating r in 1..5 is binarised as r>=4 -> 1, r<=2 -> 0, 3 -> masked; reversed dimensions use 6-r. Multi-dimension rows are averaged before binarisation. Column names are matched case-insensitively with partial matching; check the printed mapping."},
            }}
    json.dump(tbox, open(os.path.join(OUT, "tbox", "tbox.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(abox, open(os.path.join(OUT, "abox", "abox_compiled.json"), "w", encoding="utf-8"), ensure_ascii=False)
    n_all, n_schema, n_tbox = build_ontology(types, props, abox, os.path.join(OUT, "ontology"))
    open(os.path.join(OUT, "ontology", "shapes.ttl"), "w").write(SHACL)
    for f in ["ekman_appraisal_ontology_v1.rdf", "ekman_appraisal_ontology.rdf"]:
        shutil.copy(os.path.join(REPO, "ontology", f), os.path.join(OUT, "ontology", f))
    write_datasets(REPO, OUT)
    lg = os.path.join(OUT, "legacy", "src"); os.makedirs(lg, exist_ok=True)
    for f in ["ontology_engine.py", "language_adapters.py"]:
        shutil.copy(os.path.join(REPO, "src", f), os.path.join(lg, f))
    open(os.path.join(lg, "__init__.py"), "w").write("")
    os.makedirs(os.path.join(OUT, "concepts"), exist_ok=True)
    json.dump({"source": "Flat concept list for the CB-LLM-style baseline, generated with an LLM (Claude, Anthropic) for this study; regenerate with your own LLM if required and report it.",
               "concepts": CBLLM_CONCEPTS}, open(os.path.join(OUT, "concepts", "cbllm_concepts_vi.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    annotation_kit(OUT)
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "docs", "HUONG_DAN_GAN_NHAN.md"), os.path.join(OUT, "annotation", "HUONG_DAN_GAN_NHAN.md"))
    shutil.copy(os.path.join(here, "docs", "README_resources.md"), os.path.join(OUT, "README.md"))
    # copy of the notebook library: the notebook uses it when it is newer than the code embedded in the notebook
    import re, datetime
    libsrc = os.path.join(here, "lib", "ocab")
    if os.path.isdir(libsrc):
        os.makedirs(os.path.join(OUT, "lib", "ocab"), exist_ok=True)
        for f in sorted(os.listdir(libsrc)):
            if f.endswith(".py"):
                shutil.copy(os.path.join(libsrc, f), os.path.join(OUT, "lib", "ocab", f))
        src = open(os.path.join(libsrc, "common.py"), encoding="utf-8").read()
        lv = re.search(r'LIB_VERSION = "([0-9.]+)"', src).group(1)
        cv = re.search(r'CODE_VERSION = "([0-9]+)"', src).group(1)
        json.dump({"resources_version": lv, "lib_version": lv, "code_version": cv, "built_utc": f"{datetime.datetime.utcnow():%Y-%m-%d %H:%M}"},
                  open(os.path.join(OUT, "VERSION.json"), "w"), indent=1)
    ev = Counter(e["evidence"] for e in abox["evocations"])
    usable = sum(1 for e in abox["evocations"] if sum(e["a"]) > 0)
    stats = {"entries": len(abox["entries"]), "evocations": len(abox["evocations"]), "usable_evocations": usable,
             "evidence_types": dict(ev), "negation_cues": len(abox["cues"]), "triples_full": n_all,
             "triples_tbox_and_stimuli": n_schema, "changes_from_v1": abox["changes_from_v1"]}
    json.dump(stats, open(os.path.join(OUT, "abox", "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
