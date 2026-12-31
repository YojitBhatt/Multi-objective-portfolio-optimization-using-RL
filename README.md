# Multi-objective-portfolio-optimization-using-RL

# Multi-Objective Portfolio Optimization Using Deep Learning and Reinforcement Learning

A reproducible research and prototyping platform that combines a Deep Reinforcement Learning (PPO) agent with causal market-regime detection, bounded-simplex allocation constraints (2%–35%), and a 10 bps transaction-cost model, benchmarked against Equal Weight, Buy & Hold, and Markowitz Mean-Variance Optimization.

## Project Structure
- `data/`: Data collection (`collector.py`) and cleaning (`cleaner.py`)
- `features/`: Financial feature engineering (`engineer.py`)
- `regimes/`: Causal rule-based market regime detector (`detector.py`)
- `portfolio/`: Classical baselines (`baselines.py`), Markowitz MVO (`markowitz.py`), and bounded-simplex projection (`risk_engine.py`)
- `environment/`: Custom Gymnasium portfolio environment (`portfolio_env.py`)
- `models/`: PPO training (`train_ppo.py`) and inference wrapper (`agent.py`)
- `backtesting/`: Chronological backtesting engine (`engine.py`) and Java REST bridge (`simulator_bridge.py`)
- `evaluation/`: Financial metrics (`metrics.py`) and research table/plot generator (`generate_research_tables.py`)
- `backend/`: FastAPI REST service (`main.py`, `schemas.py`)
- `dashboard/`: Streamlit analytics dashboard (`app.py`)
- `simulator/java/`: Object-oriented Java 17+ virtual trading simulator
- `tests/`: Automated unit, property-based, timing, parity, and leakage tests

## Setup & Running

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Offline Data, Training & Evaluation Pipeline
```bash
python -m data.collector
python -m data.cleaner
python -m features.engineer
python -m regimes.detector
python -m models.train_ppo
python -m evaluation.generate_research_tables
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Start the Prototype (3 Processes)
1. **Java Virtual Trading Simulator** (port 8088):
   ```bash
   javac -d simulator/java/bin simulator/java/src/*.java
   java -cp simulator/java/bin SimulatorServer
   ```
2. **FastAPI Backend** (port 8000):
   ```bash
   uvicorn backend.main:app --port 8000
   ```
3. **Streamlit Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```
