from pathlib import Path
import json
import tempfile
import unittest
from zipfile import ZipFile

from goal_inventor.source import extract_document, audit_source


class SourceTests(unittest.TestCase):
    def test_supplied_extraction_has_nineteen_cases_not_thirty(self):
        manifest = json.loads((Path(__file__).resolve().parents[1]/"data/source_cases.json").read_text(encoding="utf-8"))
        audit = audit_source(manifest)
        self.assertEqual(manifest["document_case_count"],19)
        self.assertEqual(manifest["missing_case_ids"],list(range(20,31)))
        self.assertEqual(audit["total_sample_rows"],112)
        self.assertEqual(audit["schema_warnings"],[])
        self.assertTrue(any(v["field"]=="vibration" and v["value"]>15 for v in audit["range_violations"]))

    def test_split_docx_runs_and_missing_cases(self):
        xml = '''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
        <w:p><w:r><w:t>Dataset </w:t></w:r><w:r><w:t>1: Pump</w:t></w:r></w:p>
        <w:p><w:r><w:t>Domain: Pumping</w:t></w:r></w:p>
        <w:p><w:r><w:t>Target Parameter: Flow</w:t></w:r></w:p>
        </w:body></w:document>'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"example.docx"
            with ZipFile(path,"w") as f:
                f.writestr("word/document.xml",xml)
            result = extract_document(path)
            self.assertEqual(result["cases"][0]["title"],"Pump")
            self.assertEqual(result["cases"][0]["domain"],"Pumping")
            self.assertEqual(len(result["missing_case_ids"]),29)


if __name__=="__main__":
    unittest.main()
