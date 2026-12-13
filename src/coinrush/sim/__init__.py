"""Closed-loop 2D physics simulator and scenario generator for offline validation."""

from coinrush.sim.physics import (
    NoiseProfile,
    SimChandelier,
    SimCliff,
    SimCollectible,
    SimObstacle,
    SimStepResult,
    SimWorld,
    WorldConfig,
)
from coinrush.sim.runner import (
    EpisodeResult,
    SimSuiteReport,
    TuneCandidateResult,
    TuneResult,
    evaluate_policy_suite,
    score_report,
    simulate_episode,
    tune_bot_config,
)
from coinrush.sim.scenarios import (
    ScenarioTrack,
    generate_scenario,
    make_chained_chandelier_scenario,
    make_cliff_chandelier_scenario,
    make_flat_safe_scenario,
    make_laser_chandelier_scenario,
)

__all__ = [
    "EpisodeResult",
    "NoiseProfile",
    "ScenarioTrack",
    "SimChandelier",
    "SimCliff",
    "SimCollectible",
    "SimObstacle",
    "SimStepResult",
    "SimSuiteReport",
    "SimWorld",
    "TuneCandidateResult",
    "TuneResult",
    "WorldConfig",
    "evaluate_policy_suite",
    "generate_scenario",
    "make_chained_chandelier_scenario",
    "make_cliff_chandelier_scenario",
    "make_flat_safe_scenario",
    "make_laser_chandelier_scenario",
    "score_report",
    "simulate_episode",
    "tune_bot_config",
]
