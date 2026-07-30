from dataclasses import dataclass
from typing import Dict



@dataclass(frozen=True)
class PracticeParams:
    adoption_cost: float   # $/ha  (negative = saves money)
    yield_effect:  float   # kg/ha
    carbon_effect: float   # tCO2e/ha


@dataclass(frozen=True)
class MRVParams:
    fixed_cost:    float = 300.0   # 200 base + 100 absorbed from transaction costs
    variable_cost: float = 80.0
    delta:         float = 0.7


@dataclass(frozen=True)
class FarmerParams:
    farm_size_min:            float = 1
    farm_size_max:            float = 10   # ha
    selling_price:            float = 0.27
    farmer_soc_min:           float = 30
    farmer_soc_max:           float = 80
    soc_saturation:           float = 200
    h:                        float = 0.02   # HUM pool decomposition rate yr^-1 (Coleman & Jenkinson)
    adoption_cost_low:        float = 0    # U[low, high] multiplier on base adoption cost
    adoption_cost_high:       float = 1
    effort_low:               float = 0.2   # effort when carbon payment doesn't cover adoption cost
    effort_high:              float = 1.0   # effort when carbon payment covers adoption cost


@dataclass(frozen=True)
class EnvConfig:
    num_farmers:             int          = 100
    carbon_market_price:     float        = 60.0
    contract_type:           str          = "hybrid"
    action_payment_scale:    float        = 100.0
    num_seasons:             int          = 5
    carbon_obs_std:          float        = 0.5     # Gaussian noise std (tCO2e) on carbon observations
    rejection_penalty:       float        = 0.0   # Per-farmer penalty when contract is rejected (in scaled reward units)
    farmer_params:           FarmerParams = FarmerParams()


# 5-practice subset (faster training / ablations)
PRACTICES_5: Dict[str, PracticeParams] = {
    "crop_residue_retention":         PracticeParams(-140, 150, 1.10),
    "sri_water_management":           PracticeParams(   0, 300, 0.60),
    "integrated_nutrient_management": PracticeParams(   0, 100, 0.85),
    "biochar_application":            PracticeParams( 400, 300, 2.20),
    "high_biomass_variety":           PracticeParams( -80, 100, 0.70),
}

# Full 12-practice set (Table 2)
PRACTICES_12: Dict[str, PracticeParams] = {
    "crop_residue_retention":         PracticeParams(-140,   150, 1.10),
    "reduced_tillage":                PracticeParams( -80,  -100, 0.32),
    "mid_season_drainage":            PracticeParams( -80,  -100, 0.40),
    "alternate_wetting_drying":       PracticeParams( -80,    50, 0.55),
    "sri_water_management":           PracticeParams(   0,   300, 0.60),
    "optimised_n_application":        PracticeParams( 120,   100, 0.35),
    "integrated_nutrient_management": PracticeParams(   0,   100, 0.85),
    "manure_application":             PracticeParams( 125,   120, 0.50),
    "biochar_application":            PracticeParams( 400,   300, 2.20),
    "raised_bed_cultivation":         PracticeParams( 600,   450, 1.50),
    "early_maturing_variety":         PracticeParams( -80,     0, 0.30),
    "high_biomass_variety":           PracticeParams( -80,   100, 0.70),
}

# PRACTICES = PRACTICES_5
PRACTICES = PRACTICES_12

# Training seeds — expand for multi-seed runs
# TRAIN_SEEDS = [415, 1987, 5649, 7623]


@dataclass(frozen=True)
class TrainConfig:
    seed:                     int            = 1445
    n_envs:                   int            = 24
    device:                   str            = "cuda"
    learning_rate:            float          = 3e-4
    batch_size:               int            = 1024
    gradient_steps:           int            = 2
    buffer_size:              int            = 500_000
    ent_coef:                 str | float    = "auto"
    gamma:                    float          = 1.0
    net_arch:                 tuple | None   = (256, 256, 256)
    learning_starts:          int            = 5_000
    save_path:                str            = "./runs/single"
    phase1_timesteps:         int            = 25_000
    phase1_num_seasons:       int            = 1
    phase1_rejection_penalty: float          = 0.3
    phase2_timesteps:         int            = 25_000
    phase2_num_seasons:       int            = 3
    phase2_rejection_penalty: float          = 0.1
    phase3_timesteps:         int            = 25_000
    phase3_num_seasons:       int            = 5
    phase3_rejection_penalty: float          = 0.1
    phase4_timesteps:         int            = 100_000


MRV    = MRVParams()
FARMER = FarmerParams()
DEFAULT_CONFIG = EnvConfig()

RUNS_DIR = "runs/check"
TRAIN_SEEDS = [2018]
# TRAIN_SEEDS = [2132, 4179 ,8880, 3869, 4001]
# TRAIN_SEEDS = [2018, 5649, 415, 1987, 7623, 2132, 3869, 4001, 4179, 8880]
# TRAIN_SEEDS = [2018, 5649, 415, 1987, 7623, 2132, 3869, 4001, 4179, 8880, 
#                509, 588, 620, 1524, 1635, 1779, 1924, 2386, 3682, 3757, 4112, 4606, 7012, 9035, 9774]