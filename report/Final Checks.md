# Final coursework handoff

The latest layout revision is available in [Word](formatted/2522821_20240709_Bodhinagoda.docx)
and [PDF](formatted/2522821_20240709_Bodhinagoda.pdf), with confirmed cover details.
See the [19 November formatting checks](formatted/Formatting%20Checks.md).
The earlier report pair and its verification record below remain unchanged.

The report is available as editable Word and PDF. Each contains the main
report, references, the complete text-code Appendix A and the AI assistance
Appendix B. Report.md is the editable prose source; Code Appendix.md is a
plain-text copy of the appendix. code_manifest.json records each source block.

## Requirements and evidence

| Brief requirement | Evidence |
| --- | --- |
| EDA and supported insights, p. 3 | Corpus preparation section, contract plot, exploration notebook |
| KNN, logistic regression, random forest, p. 3 | Methodology, baseline/tuning tables, src/models.py and src/train.py |
| Preprocessing and hyperparameter tuning, p. 3 | Complete fold-fitted pipelines, 18 candidates and 90 fold fits |
| Evaluation and both settings, p. 3 | Baseline/tuned CV and test comparisons; user-approved interpretation, lecturer wording unconfirmed |
| Development ethics and proposed post-deployment strategies, p. 3 | Ethics section distinguishes implemented actions from proposals |
| Public Git URL, p. 4 | Cover and introduction link to https://github.com/hashnb/ML-coursework |
| All source code as text, p. 4 | Appendix A includes all project Python/PowerShell files and every notebook code cell, plus supporting configuration |
| Main report at most 2,000 words, pp. 4 and 9 | Conservative count recorded on cover and in code_manifest.json; includes headings/captions/citations |
| Attribution and production evidence, pp. 10-12 | References, main AI acknowledgement and selected genuine prompts in Appendix B |

## Verification

The final project checks rerun all sixteen tests, the exploration notebook,
the majority reference and the final comparison notebook. The notebooks
execute 8 and 11 code cells respectively. Test evaluation reproduces the
fixed configurations; searches are not reopened. KNN remains the selected
model even though logistic regression has higher test F1.

The document checks compare appendix text against every current source block,
check each table against saved CSV values, reconcile report results with
the frozen evaluation and inspect rendered pages. The verification record
contains the final counts and file hashes. A PDF text check confirms the code
appendix is searchable text, not screenshots.

Text-file checksums use UTF-8 text with LF newlines so Git's line-ending
normalisation does not change the result. Word/PDF checksums use exact bytes.

## Open before submission

- Review the report and source code personally; correct any factual detail that does not match your own work or instructions.
- Confirm Moodle's required filename, cover identifiers, file type and upload/dropbox instructions. Word and PDF were requested here, but no Moodle-specific rule was supplied.
- Confirm the deadline clock time/timezone and viva arrangements. The supplied Part 1 brief states 15 December 2026.
- Confirm the lecturer's intended meaning of both experimental settings if clarification is available. Baseline versus tuned is the user's accepted working interpretation.
- Upload only when ready and authorised. Keep the exact uploaded copy, receipt and genuine production evidence. No Moodle submission has been performed.
- Practise explaining the pipeline, selection rule, test results and limitations. No viva attendance or demonstrated understanding is claimed.

## Rebuild the report

Use the project Python environment for the report figures:

~~~powershell
.\.venv312\Scripts\python.exe scripts/build_report.py --plots
~~~

The document builder needs python-docx from report/requirements.txt. It reads
the existing outputs and does not train or tune models:

~~~powershell
.\.venv312\Scripts\python.exe -m pip install -r report/requirements.txt
.\.venv312\Scripts\python.exe scripts/build_report.py
pwsh -File scripts/export_report.ps1
~~~

The PDF export command uses installed Microsoft Word on Windows. Rebuild after
any source change so the complete text appendix stays current, then inspect
the new Word/PDF layout. The delivered reports were built using Codex's bundled
document runtime and exported with Word. Rendering and verification do not
constitute university acceptance or a guaranteed grade.
