# S08: Comparative Analysis — UAT

```bash
pytest tests/test_analysis.py -v   # 16 passed
pytest tests/ -v                    # 214 passed
python -m offshore_dl.analysis.compare  # prints ranked tables + saves reports/
ls reports/                         # *.tex, comparison_summary.md, statistical_tests.json
cat dvc.yaml                        # pipeline stages defined
```
