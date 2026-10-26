"""Chargement et validation de la configuration YAML.

La configuration est validée par pydantic au chargement : une valeur incohérente
(LGD > 1, taux d'acceptation hors [0, 1], etc.) échoue immédiatement plutôt que
de produire silencieusement un cut-off faux en aval.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT_ENV_VAR = "SCORING_ROOT"


class _Strict(BaseModel):
    """Base des modèles de configuration : clés inconnues interdites, objets immuables."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectConfig(_Strict):
    """Identité du projet et graine globale."""

    name: str
    seed: int


class PathsConfig(_Strict):
    """Répertoires de travail, résolus en chemins absolus au chargement."""

    raw: Path
    interim: Path
    processed: Path
    logs: Path
    schemas: Path
    reports: Path


class KaggleConfig(_Strict):
    """Source des données.

    ``official_competition`` reste la référence d'origine. Quand ``source`` est un
    dataset tiers, les tailles officielles (``TableConfig.bytes``) sont vérifiées.
    """

    source: Literal["competition", "dataset"]
    ref: str
    official_competition: str


class MlflowConfig(_Strict):
    """Paramètres du tracking MLflow."""

    tracking_uri: str
    artifact_location: str
    experiment: str


class LoggingConfig(_Strict):
    """Paramètres de journalisation."""

    level: str = "INFO"


class TableConfig(_Strict):
    """Contrat minimal d'une table brute."""

    file: str
    bytes: int | None = Field(default=None, gt=0)
    key: list[str] = Field(default_factory=list)
    target: str | None = None
    encoding: str = "utf8"


class SensitivityConfig(_Strict):
    """Grilles de sensibilité des paramètres économiques."""

    ead_factor: list[float]
    lgd: list[float]
    net_margin: list[float]


class AcceptanceConfig(_Strict):
    """Contraintes de taux d'acceptation (décision D9)."""

    main: float = Field(gt=0.0, le=1.0)
    sensitivity: list[float]

    @field_validator("sensitivity")
    @classmethod
    def _fractions(cls, values: list[float]) -> list[float]:
        if any(not 0.0 < v <= 1.0 for v in values):
            raise ValueError("les taux d'acceptation doivent être dans ]0, 1]")
        return values


class EconomicsConfig(_Strict):
    """Hypothèses économiques de la fonction de profit (décision D5)."""

    ead_factor: float = Field(gt=0.0, le=1.0)
    lgd: float = Field(gt=0.0, le=1.0)
    net_margin: float = Field(gt=0.0, lt=1.0)
    sensitivity: SensitivityConfig
    acceptance: AcceptanceConfig

    @property
    def break_even_pd(self) -> float:
        """PD au-delà de laquelle le profit attendu d'un crédit devient négatif.

        Dérivée de (1 - PD) * m - PD * LGD = 0, soit PD* = m / (m + LGD).
        """
        return self.net_margin / (self.net_margin + self.lgd)


class ValidationConfig(_Strict):
    """Stratégie de découpage (Phase 3)."""

    holdout_folds: int = Field(ge=3)
    cv_folds: int = Field(ge=2)
    strata: list[str]


class BinningParams(_Strict):
    """Contraintes du binning optimal supervisé."""

    min_bin_size: float = Field(gt=0.0, lt=0.5)
    max_n_bins: int = Field(ge=2)
    max_n_prebins: int = Field(ge=2)
    cat_cutoff: float = Field(gt=0.0, lt=0.5)
    default_trend: str


class SelectionParams(_Strict):
    """Seuils de sélection des variables."""

    iv_min: float = Field(ge=0.0)
    iv_suspect: float = Field(gt=0.0)
    iv_fold_cv_max: float = Field(gt=0.0)
    psi_new_population_max: float = Field(gt=0.0)
    corr_max: float = Field(gt=0.0, le=1.0)
    vif_max: float = Field(gt=1.0)
    max_features: int = Field(ge=1)
    min_auc_gain: float = Field(ge=0.0)


class FeatureConfig(_Strict):
    """Configuration de la Phase 4 (``configs/binning.yaml``)."""

    binning: BinningParams
    exclude: dict[str, list[str]]
    exclude_suffixes: list[str]
    sensitive: list[str]
    category_merges: dict[str, dict[str, str]] = Field(default_factory=dict)
    trends: dict[Literal["ascending", "descending"], dict[str, str]]
    selection: SelectionParams

    def exclusion_reason(self, column: str) -> str | None:
        """Motif d'exclusion d'une colonne, ou ``None`` si elle est candidate."""
        for reason, columns in self.exclude.items():
            if column in columns:
                return reason
        if any(column.endswith(s) for s in self.exclude_suffixes):
            return "redundant_family"
        return None

    def trend_for(self, column: str) -> str:
        """Sens de risque imposé par le métier, sinon la monotonie par défaut."""
        for trend, columns in self.trends.items():
            if column in columns:
                return trend
        return self.binning.default_trend


class ScalingConfig(_Strict):
    """Mise à l'échelle des points (score élevé = risque faible)."""

    base_score: float
    base_odds: float = Field(gt=0.0)
    pdo: float = Field(gt=0.0)


class CalibrationConfig(_Strict):
    """Méthodes de calibration comparées."""

    methods: list[Literal["platt", "isotonic"]]
    cv_folds: int = Field(ge=2)


class ScorecardConfig(_Strict):
    """Configuration de la Phase 5 (``configs/scorecard.yaml``)."""

    scaling: ScalingConfig
    calibration: CalibrationConfig
    central_tendency: float = Field(gt=0.0, lt=1.0)
    significance_level: float = Field(gt=0.0, lt=1.0)
    legacy_features: list[str]


class ChallengerConfig(_Strict):
    """Configuration de la Phase 6 (``configs/challenger.yaml``)."""

    learning_rate: float = Field(gt=0.0, le=1.0)
    max_rounds: int = Field(ge=10)
    early_stopping_rounds: int = Field(ge=5)
    n_trials: int = Field(ge=1)
    rounds_multiplier: float = Field(ge=1.0)
    search_space: dict[str, list[float]]


class RatingConfig(_Strict):
    """Construction des classes de risque."""

    max_grades: int = Field(ge=3)
    min_share: float = Field(gt=0.0, lt=0.5)


class EvaluationConfig(_Strict):
    """Configuration de la Phase 7 (``configs/evaluation.yaml``)."""

    n_bootstrap: int = Field(ge=100)
    rating: RatingConfig
    binomial_alpha: float = Field(gt=0.0, lt=0.5)
    min_segment_defaults: int = Field(ge=1)


class DeploymentConfig(_Strict):
    """Configuration de la Phase 10 (``configs/deployment.yaml``)."""

    model_name: str
    cutoff_scenario: str
    manual_review_relative_band: float = Field(ge=0.0, lt=1.0)
    max_batch_size: int = Field(ge=1)
    external_score_features: list[str] = Field(default_factory=list)


class Config(_Strict):
    """Configuration complète du projet."""

    root: Path
    project: ProjectConfig
    paths: PathsConfig
    kaggle: KaggleConfig
    mlflow: MlflowConfig
    logging: LoggingConfig
    tables: dict[str, TableConfig]
    economics: EconomicsConfig
    validation: ValidationConfig
    features: FeatureConfig
    scorecard: ScorecardConfig
    challenger: ChallengerConfig
    evaluation: EvaluationConfig
    deployment: DeploymentConfig


def find_project_root() -> Path:
    """Localise la racine du dépôt.

    Ordre de priorité : variable d'environnement ``SCORING_ROOT``, puis premier
    répertoire parent du répertoire courant contenant ``pyproject.toml``.

    Raises:
        FileNotFoundError: si aucune racine n'est trouvée.
    """
    if env_root := os.environ.get(ROOT_ENV_VAR):
        return Path(env_root).resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"Racine du projet introuvable depuis {cwd} ; définir {ROOT_ENV_VAR}.")


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    if not isinstance(content, dict):
        raise ValueError(f"{path} doit contenir un mapping YAML à la racine.")
    return content


def load_config(root: Path | None = None) -> Config:
    """Charge ``configs/base.yaml``, ``economics.yaml`` et ``validation.yaml``.

    Args:
        root: racine du dépôt ; détectée automatiquement si absente.

    Returns:
        Configuration validée, avec des chemins absolus.
    """
    root = (root or find_project_root()).resolve()
    base = _read_yaml(root / "configs" / "base.yaml")
    base["economics"] = _read_yaml(root / "configs" / "economics.yaml")
    base["validation"] = _read_yaml(root / "configs" / "validation.yaml")
    base["features"] = _read_yaml(root / "configs" / "binning.yaml")
    base["scorecard"] = _read_yaml(root / "configs" / "scorecard.yaml")
    base["challenger"] = _read_yaml(root / "configs" / "challenger.yaml")
    base["evaluation"] = _read_yaml(root / "configs" / "evaluation.yaml")
    base["deployment"] = _read_yaml(root / "configs" / "deployment.yaml")
    base["paths"] = {name: root / rel for name, rel in base["paths"].items()}
    base["root"] = root
    return Config.model_validate(base)
