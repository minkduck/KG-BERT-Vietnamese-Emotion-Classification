"""Re-run the ontology-usage checks of the diagnostic study (Section 4 of the OCAB manuscript) with the repository's own
OntologyEngine, so that the numbers come from the code that produced the published results.

Run from the root of https://github.com/minkduck/kg-bert-vietnamese-emotion-classification :
    pip install rdflib unidecode numpy
    python check_ontology_usage.py                                   # VEO v1 (90,420 triples), as in the paper (~10 s)
    python check_ontology_usage.py ontology/ekman_appraisal_ontology.rdf   # any other release

Each line prints the value found by the engine and the value reported in the manuscript (Table 4, Fig. 2).
Expected on VEO v1: every line [OK]; these are the values of Section 4.2, Table 4 and Fig. 2 of the OCAB manuscript.
"""
import collections
import os
import sys

import types

import numpy as np

from rdflib import RDF, URIRef  # noqa: E402
from unidecode import unidecode  # noqa: E402

# Load src/ontology_engine.py without running src/__init__.py (which imports torch, pandas, sklearn, yaml).
_pkg = types.ModuleType("src")
_pkg.__path__ = [os.path.join(os.getcwd(), "src")]
sys.modules["src"] = _pkg
from src.language_adapters import BaseLanguageAdapter  # noqa: E402
from src.ontology_engine import OntologyEngine  # noqa: E402


class SplitAdapter(BaseLanguageAdapter):
    """Whitespace tokenizer: building the lexicon never tokenizes text, so PyVi is not needed for these checks."""

    def tokenize(self, text):
        return [self.normalize_token(t) for t in str(text).lower().split() if self.normalize_token(t)]

class RecordingEngine(OntologyEngine):
    """Unchanged engine logic; only records which Evocation individual produced each compiled lexicon entry."""

    def _build_strict_lexicon(self):
        self._cur, self.kept_evocations = None, set()
        orig = self.g.query

        def query(q, *args, **kwargs):
            if "?evoc a ekman:Evocation" not in q:
                return orig(q, *args, **kwargs)
            res = orig(q.replace("SELECT ?word", "SELECT ?evoc ?word", 1), *args, **kwargs)

            def rows():
                for r in res:
                    self._cur = r.evoc
                    yield r
            return rows()
        self.g.query = query
        try:
            return super()._build_strict_lexicon()
        finally:
            del self.g.query
            self._cur = None

    def _infer_attributes(self, resource, emotions):  # called once per row that passed every filter
        if getattr(self, "_cur", None) is not None:
            self.kept_evocations.add(self._cur)
        return super()._infer_attributes(resource, emotions)


PAPER = {"triples": 90420, "evocations": 6509, "compiled": 1316, "entries": 1355, "shared_iri": 113, "neg_ind": 21, "neg_forms": 16, "neg_reach": 1,
         "sim_edges": 14, "mixtures": 6, "restrictions": 31, "disjoint": 5,
         "forms": {"Disgust": 981, "Anger": 89, "Happiness": 80, "Fear": 65, "Sadness": 52, "Surprise": 32, "Neutral": 7}}


def line(name, value, paper):
    ok = "OK " if value == paper else "DIFF"
    print(f"[{ok}] {name}: {value}   (manuscript: {paper})")


def main(path):
    eng = RecordingEngine(path, verbose=False, language_adapter=SplitAdapter())
    g, ek = eng.g, eng.EKMAN
    OWL = "http://www.w3.org/2002/07/owl#"
    individuals = lambda t: set(g.subjects(RDF.type, t))  # noqa: E731
    print(f"Ontology: {path}\n")
    line("RDF triples", len(g), PAPER["triples"])

    # 1. Emotion-similarity edges and the similarity matrix actually built by the engine
    line("EmotionSimilarityEdge individuals", len(individuals(ek.EmotionSimilarityEdge)), PAPER["sim_edges"])
    S = eng.sim_matrix
    line("similarity matrix used by the engine is the identity", bool(np.allclose(S, np.eye(len(S)))), True)

    # 2. Negation cues: declared vs reachable through the Evocation -> LexiconEntry query of the engine
    neg = individuals(ek.NegationCue)
    forms = {eng._norm(str(o)) for s in neg for o in g.objects(s, ek.hasContent)}
    line("NegationCue individuals", len(neg), PAPER["neg_ind"])
    line("distinct negation surface forms", len(forms), PAPER["neg_forms"])
    # one entry object per compiled Evocation row; it is stored under the word and under its form without diacritics
    entries = {id(e): (k, e) for k, lst in eng.lexicon_map.items() for e in lst}
    keys_of = collections.defaultdict(list)
    for k, lst in eng.lexicon_map.items():
        for e in lst:
            keys_of[id(e)].append(k)

    def original_word(eid):  # an entry is stored under its word and, if different, under the word without diacritics
        ks = keys_of[eid]
        with_diac = [k for k in ks if eng._norm(unidecode(k)) != k]
        return with_diac[0] if with_diac else ks[0]
    neg_reach = sorted({original_word(i) for i, (_, e) in entries.items() if e["isnegation"]})
    line("negation forms reachable by the feature extractor", len(neg_reach), PAPER["neg_reach"])
    print(f"       reachable forms: {neg_reach}")

    # 3. Evocations compiled into the lexicon (one entry per compiled Evocation row of the engine's query)
    line("Evocation individuals", len(individuals(ek.Evocation)), PAPER["evocations"])
    evocs = individuals(ek.Evocation)
    line("evocations that reach the 24-d feature vector", len(eng.kept_evocations), PAPER["compiled"])
    print(f"       share: {100 * len(eng.kept_evocations) / max(1, len(evocs)):.1f}%")
    shared = sum(1 for e in evocs if len(set(g.objects(e, ek.fromLexiconEntry))) > 1)
    line("evocation IRIs shared by two or more lexical entries", shared, PAPER["shared_iri"])
    line("compiled lexicon entries (one per evocation-entry pair)", len(entries), PAPER["entries"])

    # 4. Other components (expected to be unused by the extractor)
    line("EmotionMixture individuals", len(individuals(ek.EmotionMixture)), PAPER["mixtures"])
    line("existential restrictions (owl:Restriction)", len(individuals(URIRef(OWL + "Restriction"))), PAPER["restrictions"])
    line("owl:AllDisjointClasses axioms", len(individuals(URIRef(OWL + "AllDisjointClasses"))), PAPER["disjoint"])
    n_mix = sum(1 for _, e in entries.values() if len(e["emotions"]) > 1)
    # appraisal/intensity slots of the 24-d vector are filled only by names in the engine's own class lists
    n_app = sum(1 for _, e in entries.values() if set(e["appraisals"]) & set(eng.ALLAPPRAISALS))
    n_int = sum(1 for _, e in entries.values() if set(e["intensities"]) & set(eng.INTENSITY_CLASSES))
    line("compiled entries that use a mixture", n_mix, 0)
    line("compiled entries that fill an appraisal slot", n_app, 0)
    line("compiled entries that fill an intensity slot", n_int, 0)

    # 5. Fig. 2(b): unique surface forms per emotion in the compiled lexicon
    per = collections.defaultdict(set)
    for i, (_, e) in entries.items():
        if e["emotions"]:
            per[max(e["emotions"], key=e["emotions"].get)].add(original_word(i))
    total = sum(len(v) for v in per.values())
    print("\nUnique surface forms per emotion (Fig. 2b, 1,306 forms):")
    for emo in PAPER["forms"]:
        line(f"  {emo}", len(per.get(emo, ())), PAPER["forms"][emo])
    if total:
        print(f"       Disgust share: {100 * len(per.get('Disgust', ())) / total:.1f}% of {total} forms (manuscript: 75%)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ontology/ekman_appraisal_ontology_v1.rdf")
