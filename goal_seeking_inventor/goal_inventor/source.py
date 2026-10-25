"""Extract DOCX case definitions without Word, python-docx, or an LLM."""
import csv
import hashlib
import io
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_document(path):
    path = Path(path)
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    cases, current, text = [], None, []
    body = root.find(W + "body")
    for element in body:
        if element.tag == W + "p":
            value = "".join(
                t.text or "" for t in element.iter(W + "t"))
            text.append(value)
            match = re.match(r"Dataset (\d+):\s*(.+)", value)
            if match:
                current = {"id": int(match[1]), "title": match[2],
                           "provenance": "document_detailed", "paragraphs": [],
                           "parameters": [], "sample_rows": []}
                cases.append(current)
            elif value.startswith("Datasets 11"):
                current = None
            elif current:
                current["paragraphs"].append(value)
                if value.startswith("Domain:"):
                    current["domain"] = value.partition(":")[2].strip()
                if value.startswith("Target Parameter:"):
                    current["target"] = value.partition(":")[2].strip()
        elif element.tag == W + "tbl":
            rows = [["".join(t.text or "" for t in cell.iter(W + "t"))
                     for cell in row.findall(W + "tc")]
                    for row in element.findall(W + "tr")]
            text.extend(" | ".join(row) for row in rows)
            if current and rows and rows[0][:2] == ["Parameter", "Symbol"]:
                current["parameters"] = [dict(zip(rows[0], row)) for row in rows[1:]]
            elif rows and rows[0][0] == "#":
                for row in rows[1:]:
                    if len(row) >= 4 and row[0].isdigit():
                        cases.append({"id": int(row[0]), "title": row[1],
                                      "target": row[2], "inputs": row[3],
                                      "provenance": "document_summary"})
    for case in cases:
        paragraphs = case.get("paragraphs", [])
        header = next((p for p in paragraphs if p.startswith("timestamp,")), None)
        if header:
            start = paragraphs.index(header)
            data = [header] + [p for p in paragraphs[start+1:] if re.match(r"^\d+(\.\d+)?,", p)]
            case["sample_rows"] = list(csv.DictReader(io.StringIO("\n".join(data))))
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case identifiers in source document")
    return {"source_filename": path.name,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "document_case_count": len(cases),
            "missing_case_ids": sorted(set(range(1, 31)) - set(ids)),
            "cases": cases, "extracted_text": "\n".join(text)}


def audit_source(manifest):
    """Check the table/sample positional schema and declared numeric ranges."""
    violations,counts,schema_warnings = [],{},[]
    pattern = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(-?\d+(?:\.\d+)?)\s*$")
    for case in manifest["cases"]:
        rows = case.get("sample_rows",[])
        if not rows:
            continue
        counts[str(case["id"])] = len(rows)
        fields = [k for k in rows[0] if k not in {"timestamp","state","system_state","fault_indicator"}]
        parameters = case.get("parameters",[])
        if len(fields)!=len(parameters):
            schema_warnings.append({"case_id":case["id"],"parameter_count":len(parameters),"sample_column_count":len(fields)})
            continue
        for parameter,field in zip(parameters,fields):
            match = pattern.match(parameter.get("Range",""))
            if not match:
                continue
            low,high = map(float,match.groups())
            for index,row in enumerate(rows):
                value = float(row[field])
                if not low<=value<=high:
                    violations.append({"case_id":case["id"],"sample_index":index,
                        "timestamp":row["timestamp"],"field":field,"parameter":parameter["Parameter"],
                        "value":value,"declared_range":[low,high]})
    return {"source_sha256":manifest["source_sha256"],
            "document_case_count":manifest["document_case_count"],
            "missing_case_ids":manifest["missing_case_ids"],
            "sample_counts":counts,"total_sample_rows":sum(counts.values()),
            "range_violations":violations,"schema_warnings":schema_warnings,
            "mapping_assumption":"Parameter table rows correspond to sample columns in the same order, excluding timestamp and state.",
            "scope":"Source consistency checks, not evidence that the supplied observations or models are physically valid."}
