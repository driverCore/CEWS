# DTR: RL-Based Cognitive Jamming Simulation

A high-fidelity simulation platform for demonstrating RL-based cognitive jamming of an FHSS UAV link.

## Project Structure

- `engine.py`: FastAPI backend, FHSS environment, DQN agent, threaded simulation manager
- `app.py`: Streamlit mission-control UI (live run + tactical sidebar + live metrics table)
- `results.py`: Post-simulation analytical plots (4 critical graphs)
- `visuals.py`: Optional 3D digital twin layer (kept for reference, not used by default UI)
- `requirements.txt`: Python dependencies
- `.gitignore`: Excludes local environments, cache files, and build artifacts
- `LICENSE`: Project license text

## Quick Start

1. Create and activate a Python environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the backend API:
   ```bash
   uvicorn engine:app --reload --port 8000
   ```
4. Start Streamlit:
   ```bash
   streamlit run app.py
   ```

## Notes

- The backend runs simulation/training in a separate thread to keep the UI responsive.
- Streamlit pulls real-time telemetry from API endpoints and updates the live view without page refresh.
- The live panel includes a dynamic metrics table for channel detection, jamming state vs actual channel, and SNR level.
- Hop rate supports very low values (down to 1 Hz) for slower, presentation-friendly real-time interpretation.
- Defense mode swaps deterministic PRNG hopping for QRNG-like behavior (true-random channel jumps), reducing jammer pattern-lock capability.

## License

This project is licensed under the DTR Attribution and Research Credit License. See [LICENSE](LICENSE) for the full text.
