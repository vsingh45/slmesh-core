"""CWE id -> name and description, from MITRE's XML (downloaded data: read only)."""
import io, json, sys, zipfile
import xml.etree.ElementTree as ET
z = zipfile.ZipFile(sys.argv[1]); name = next(n for n in z.namelist() if n.endswith(".xml"))
root = ET.fromstring(z.read(name)); ns = root.tag.split("}")[0] + "}"
out = {}
for w in root.iter(ns + "Weakness"):
    d = w.find(ns + "Description")
    out["CWE-" + w.get("ID")] = {"name": w.get("Name"), "desc": " ".join("".join(d.itertext()).split()) if d is not None else ""}
for tag in ("Category", "View"):
    for w in root.iter(ns + tag):
        if w.get("ID") and w.get("Name"):
            out.setdefault("CWE-" + w.get("ID"), {"name": w.get("Name"), "desc": ""})
json.dump(out, open(sys.argv[2], "w"))
print(root.get("Version"), root.get("Date"), len(out))
for k in ("CWE-787", "CWE-122", "CWE-862", "CWE-284"): print(k, out[k]["name"], "|", out[k]["desc"][:120])
