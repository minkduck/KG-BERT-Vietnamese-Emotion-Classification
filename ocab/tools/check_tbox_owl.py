"""Check the OWL TBoxes with HermiT: consistency and unsatisfiable classes.

    pip install owlready2        # bundles HermiT; needs Java (java -version)
    python check_tbox_owl.py resources/tbox/owl/*.owl
"""
import shutil
import sys

import owlready2


def check(path):
    owlready2.JAVA_EXE = shutil.which("java") or "java"
    world = owlready2.World()
    onto = world.get_ontology("file://" + path).load()
    try:
        with onto:
            owlready2.sync_reasoner_hermit(world, infer_property_values=False, debug=0)
        consistent = True
    except owlready2.OwlReadyInconsistentOntologyError:
        consistent = False
    unsat = sorted(c.name for c in world.inconsistent_classes() if c is not owlready2.Nothing)
    n_cls = len(list(onto.classes()))
    print(f"{path}: consistent={consistent}, classes={n_cls}, unsatisfiable={unsat or 'none'}")
    return consistent and not unsat


if __name__ == "__main__":
    ok = [check(p) for p in sys.argv[1:]]
    sys.exit(0 if all(ok) else 1)
