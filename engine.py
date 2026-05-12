import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


FREQ_MIN_GHZ = 2.40
CHANNEL_BW_GHZ = 0.005
NUM_CHANNELS = 20
NOISE_DBM = -22.5
QPSK_FAILURE_SINR_DB = 3.0
TARGET_DEGRADATION_DB = 12.0


def channel_to_freq_ghz(channel_idx: int) -> float:
    return FREQ_MIN_GHZ + channel_idx * CHANNEL_BW_GHZ


def dbm_to_mw(dbm: float) -> float:
    return 10 ** (dbm / 10.0)


def mw_to_db(value_mw: float) -> float:
    eps = 1e-12
    return 10.0 * math.log10(max(value_mw, eps))


def calc_sinr_db(signal_mw: float, interference_mw: float, noise_mw: float) -> float:
    sinr_linear = signal_mw / max(interference_mw + noise_mw, 1e-12)
    return mw_to_db(sinr_linear)


class SimulationConfig(BaseModel):
    hop_rate_hz: int = Field(default=20, ge=1, le=100)
    duration_s: float = Field(default=1.2, ge=0.5, le=60.0)
    prng_seed: int = Field(default=22, ge=0, le=2**31 - 1)
    jammer_latency_ms: float = Field(default=1.0, ge=0.0, le=5.0)
    learning_rate: float = Field(default=0.001, ge=0.0001, le=0.01)
    defense_mode: bool = False


class StartResponse(BaseModel):
    run_id: str
    status: str


class DQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        # 3 hidden layers (128 units each), matching the requested DQN profile.
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        # Experience replay stabilizes training by decorrelating samples.
        self.buffer: Deque[Tuple[np.ndarray, int, float,
                                 np.ndarray, float]] = deque(maxlen=capacity)

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: float) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class FHSSJammingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: SimulationConfig):
        super().__init__()
        self.cfg = cfg
        self.action_space = gym.spaces.Discrete(NUM_CHANNELS)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(NUM_CHANNELS,), dtype=np.float32)

        # Time resolution follows hop rate (e.g., 200 Hz -> 5 ms).
        self.dt_s = 1.0 / cfg.hop_rate_hz
        self.max_steps = max(1, int(cfg.duration_s / self.dt_s))
        # Latency forces the jammer to aim ahead (prediction) rather than react.
        self.latency_steps = max(
            1, int(round((cfg.jammer_latency_ms / 1000.0) / self.dt_s)))

        self.signal_mw = dbm_to_mw(-8.0)
        self.noise_mw = dbm_to_mw(NOISE_DBM)
        self.strong_jam_mw = dbm_to_mw(4.0)
        self.weak_jam_mw = dbm_to_mw(-30.0)

        self.np_rng = np.random.default_rng(cfg.prng_seed)
        self.step_idx = 0
        self.current_channel = 0
        self.future_hops: Deque[int] = deque()

        self.lcg_a = 1664525
        self.lcg_c = 1013904223
        self.lcg_m = 2**32
        self.lcg_state = cfg.prng_seed

    def _next_hop_channel(self) -> int:
        # Defense mode approximates QRNG behavior using true-random channel picks.
        if self.cfg.defense_mode:
            return int(self.np_rng.integers(0, NUM_CHANNELS))

        # Deterministic LCG hopping for repeatable adversarial learning.
        self.lcg_state = (self.lcg_a * self.lcg_state +
                          self.lcg_c) % self.lcg_m
        return int(self.lcg_state % NUM_CHANNELS)

    def _build_observation(self, ch: int) -> np.ndarray:
        obs = np.zeros(NUM_CHANNELS, dtype=np.float32)
        obs[ch] = 1.0
        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.np_rng = np.random.default_rng(seed)
        self.step_idx = 0
        self.lcg_state = self.cfg.prng_seed
        self.current_channel = self._next_hop_channel()

        self.future_hops.clear()
        for _ in range(self.latency_steps + 2):
            self.future_hops.append(self._next_hop_channel())

        return self._build_observation(self.current_channel), {}

    def step(self, action: int):
        self.step_idx += 1

        # Agent action is compared against the latency-shifted target channel.
        target_channel = self.future_hops[0]
        is_match = int(action == target_channel)

        reward = 1.0 if is_match else -0.35

        if is_match:
            interference_mw = self.strong_jam_mw
            # Match triggers deliberate 12 dB degradation during pattern lock.
            sinr_db = calc_sinr_db(
                self.signal_mw, interference_mw, self.noise_mw) - TARGET_DEGRADATION_DB
        else:
            interference_mw = self.weak_jam_mw
            sinr_db = calc_sinr_db(
                self.signal_mw, interference_mw, self.noise_mw)

        pdr_pct = 20.0 if sinr_db <= QPSK_FAILURE_SINR_DB else 90.0

        self.current_channel = self.future_hops.popleft()
        self.future_hops.append(self._next_hop_channel())

        done = self.step_idx >= self.max_steps

        info = {
            "is_match": bool(is_match),
            "target_channel": int(target_channel),
            "uav_channel": int(self.current_channel),
            "sinr_db": float(sinr_db),
            "pdr_pct": float(pdr_pct),
            "time_s": float(self.step_idx * self.dt_s),
        }

        return self._build_observation(self.current_channel), reward, done, False, info


@dataclass
class RuntimeState:
    run_id: str = "idle"
    status: str = "idle"
    config: Optional[SimulationConfig] = None
    started_at: float = 0.0

    live_events: Deque[Dict] = field(
        default_factory=lambda: deque(maxlen=3000))
    full_events: List[Dict] = field(default_factory=list)


class SimulationManager:
    def __init__(self):
        self.state = RuntimeState()
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    def start(self, cfg: SimulationConfig) -> str:
        with self.lock:
            if self.state.status == "running":
                raise HTTPException(
                    status_code=409, detail="Simulation already running")

            run_id = f"run-{int(time.time() * 1000)}"
            self.state = RuntimeState(
                run_id=run_id, status="running", config=cfg, started_at=time.time())

            # Simulation and DQN loop run in a background thread to keep UI responsive.
            self.thread = threading.Thread(
                target=self._run_simulation, args=(run_id, cfg), daemon=True)
            self.thread.start()
            return run_id

    def _run_simulation(self, run_id: str, cfg: SimulationConfig) -> None:
        env = FHSSJammingEnv(cfg)
        state, _ = env.reset(seed=cfg.prng_seed)

        state_dim = NUM_CHANNELS
        action_dim = NUM_CHANNELS

        q_net = DQNetwork(state_dim, action_dim)
        target_net = DQNetwork(state_dim, action_dim)
        target_net.load_state_dict(q_net.state_dict())
        optimizer = optim.Adam(q_net.parameters(), lr=cfg.learning_rate)

        replay = ReplayBuffer(capacity=10000)

        gamma = 0.99
        epsilon = 1.0
        epsilon_min = 0.05
        epsilon_decay = 0.995
        batch_size = 64

        cumulative_reward = 0.0
        rolling_matches: Deque[int] = deque(maxlen=20)
        last_loss: Optional[float] = None

        done = False
        step = 0

        while not done:
            step += 1

            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                q_vector = q_net(state_t).squeeze(0)
                q_values = q_vector.detach().cpu().tolist()
                best_action = int(torch.argmax(q_vector, dim=0).item())

            if np.random.rand() < epsilon:
                action = int(np.random.randint(0, action_dim))
            else:
                action = best_action

            next_state, reward, done, _, info = env.step(action)
            replay.add(state, action, reward, next_state, float(done))
            state = next_state
            cumulative_reward += reward

            rolling_matches.append(1 if info["is_match"] else 0)
            accuracy = 100.0 * float(sum(rolling_matches)) / \
                max(len(rolling_matches), 1)

            if len(replay) >= batch_size:
                states, actions, rewards, next_states, dones = replay.sample(
                    batch_size)

                states_t = torch.tensor(states, dtype=torch.float32)
                actions_t = torch.tensor(
                    actions, dtype=torch.int64).unsqueeze(1)
                rewards_t = torch.tensor(
                    rewards, dtype=torch.float32).unsqueeze(1)
                next_states_t = torch.tensor(next_states, dtype=torch.float32)
                dones_t = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

                q_values = q_net(states_t).gather(1, actions_t)
                with torch.no_grad():
                    next_q = target_net(next_states_t).max(
                        dim=1, keepdim=True)[0]
                    # Bellman update: Q(s,a) <- r + gamma * max_a' Q_target(s',a')
                    target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

                loss = nn.functional.mse_loss(q_values, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                last_loss = float(loss.item())

                if step % 25 == 0:
                    target_net.load_state_dict(q_net.state_dict())

            epsilon = max(epsilon_min, epsilon * epsilon_decay)

            event = {
                "step": step,
                "time_s": info["time_s"],
                "uav_channel": info["uav_channel"],
                "uav_freq_ghz": channel_to_freq_ghz(info["uav_channel"]),
                "pred_channel": int(action),
                "pred_freq_ghz": channel_to_freq_ghz(action),
                "status": "LOCKED" if info["is_match"] else "SEARCHING",
                "reward": reward,
                "cumulative_reward": cumulative_reward,
                # Rolling intelligence estimate: moving average over last 20 hops.
                "accuracy_pct": accuracy,
                "epsilon": float(epsilon),
                "loss": last_loss,
                "q_values": [float(v) for v in q_values],
                "q_best_action": best_action,
                "sinr_db": info["sinr_db"],
                "pdr_pct": info["pdr_pct"],
            }

            with self.lock:
                if self.state.run_id != run_id:
                    return
                self.state.live_events.append(event)
                self.state.full_events.append(event)

            time.sleep(max(env.dt_s * 0.65, 0.001))

        with self.lock:
            if self.state.run_id == run_id:
                self.state.status = "completed"

    def status(self) -> Dict:
        with self.lock:
            return {
                "run_id": self.state.run_id,
                "status": self.state.status,
                "config": self.state.config.model_dump() if self.state.config else None,
                "event_count": len(self.state.full_events),
            }

    def get_live_since(self, since_step: int) -> Dict:
        with self.lock:
            events = [e for e in self.state.live_events if e["step"] > since_step]
            return {
                "run_id": self.state.run_id,
                "status": self.state.status,
                "events": events,
            }

    def get_results(self) -> Dict:
        with self.lock:
            if self.state.status != "completed":
                raise HTTPException(
                    status_code=409, detail="Simulation not completed yet")
            return {
                "run_id": self.state.run_id,
                "config": self.state.config.model_dump() if self.state.config else None,
                "events": list(self.state.full_events),
            }


sim_manager = SimulationManager()
app = FastAPI(title="DTR Cognitive Jamming Engine")

# Allow local UI/iframe telemetry polling from Streamlit embedded components.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/simulation/start", response_model=StartResponse)
def start_simulation(cfg: SimulationConfig):
    run_id = sim_manager.start(cfg)
    return StartResponse(run_id=run_id, status="running")


@app.get("/simulation/status")
def simulation_status():
    return sim_manager.status()


@app.get("/simulation/live")
def simulation_live(since_step: int = 0):
    return sim_manager.get_live_since(since_step=since_step)


@app.get("/simulation/results")
def simulation_results():
    return sim_manager.get_results()
