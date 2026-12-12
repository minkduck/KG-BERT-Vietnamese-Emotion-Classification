"""Fill a web-tool template with its items and write a stand-alone HTML page.

    python make_page.py annotation   <ocab-resources dir>              annotation.html
    python make_page.py adjudication adjudication_items_B_D.json       adjudication.html
    python make_page.py tbox_review  tbox_review_train_items.json      tbox_review.html
    python make_page.py abox_curator abox_curator_items.json           abox_curator.html

The pages were used in the study as private web pages with a shared store; opened as local files they keep each
person's work in the browser (localStorage); use the "Sao chép CSV" (copy CSV) button and save the text as a UTF-8 .csv.
The annotation page shows the 200 UIT-VSMEC test comments of annotation/sample_key.csv in file order, as in the study.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = {"annotation": ("annotation_template.html", "__ITEMS__"),
             "adjudication": ("adjudication_template.html", "__ITEMS__"),
             "tbox_review": ("tbox_review_template.html", "__TRAIN__"),
             "abox_curator": ("abox_curator_template.html", "__ITEMS__")}


def annotation_items(res):
    key = pd.read_csv(os.path.join(res, "annotation", "sample_key.csv"))
    test = pd.read_csv(os.path.join(res, "data", "uit-vsmec", "test.csv"))
    key = key[key.split == "test"]
    return [[i, str(test.text[r])] for i, r in zip(key.item_id, key.row_index)]


def main(kind, src, out):
    tmpl, ph = TEMPLATES[kind]
    items = annotation_items(src) if kind == "annotation" else json.load(open(src, encoding="utf-8"))
    page = open(os.path.join(HERE, tmpl), encoding="utf-8").read()
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    open(out, "w", encoding="utf-8").write(page.replace(ph, payload, 1))
    print(f"wrote {out} ({len(items) if isinstance(items, list) else len(items.get('items', []))} items)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
