# Contributing

1. Keep the repository offline by default. Do not add API keys, private traces, hardware credentials, personal data, raw vendor files or unlicensed CAD.
2. Add deterministic seeds and a focused unit test for new controller or audit behavior.
3. Preserve the separation between generated `runs/` traces and reviewed `results/` summaries.
4. State model assumptions, units, timing and failure conditions in the experiment note.
5. Run `python -m tianshu verify` and `python -m unittest discover -s tests -v` before opening a pull request.
6. Do not describe a simulation pass as a physical flight, safety certification or guaranteed load rating.

Pull requests that change acceptance thresholds should include old and new scorecards and explain why the change is justified.

Only submit work you have the right to contribute under [Apache-2.0](LICENSE). Keep applicable notices and document any external sources in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
