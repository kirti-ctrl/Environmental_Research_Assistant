# Environmental & Climate Research Assistant

An offline-first, tool-integrated assistant for environmental research, basic CO2 and
solar-yield estimates, and controlled environmental knowledge lookup.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python environmental_research_assistant.py
```

The default command runs the built-in test suite and prints an audit summary. To use
the web interface, run:

```powershell
python environmental_research_assistant.py --web --port 8765
```

Then open http://127.0.0.1:8765. The assistant uses deterministic mock data and runs
without external API credentials. The generated interaction log is
`environmental_research_interaction_log.csv`.

## Case study

See [the Experiment 03 case study](docs/Case%20Study%20-%20Environmental%20%26%20Climate%20Research%20Assistant%20with%20Tool%20Integration.pdf).
