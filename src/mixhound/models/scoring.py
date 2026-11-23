from pydantic import BaseModel, ConfigDict, Field, model_validator


class ScoringWeights(BaseModel):
    """Relative weights of the signals in the published similarity score."""

    model_config = ConfigDict(frozen=True)

    llm_weight: float = Field(
        default=0.6, ge=0, le=1, description="Weight of the model's similarity estimate"
    )
    graph_weight: float = Field(
        default=0.25, ge=0, le=1, description="Weight of the recording's graph score"
    )
    audio_weight: float = Field(
        default=0.15, ge=0, le=1, description="Weight of the measured audio similarity"
    )

    @model_validator(mode="after")
    def require_positive_weight(self) -> ScoringWeights:
        """Require at least one enabled scoring signal."""
        if self.llm_weight + self.graph_weight + self.audio_weight == 0:
            raise ValueError("At least one scoring weight must be positive")
        return self
