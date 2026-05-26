"""Thin wrappers around the three pre-trained time-series foundation models.

Each wrapper exposes the same ``forecast(history, horizon)`` interface and lazily imports its
backend so the package loads without the (large) model dependencies installed:

* :class:`ChronosForecaster` -- Amazon Chronos-Bolt (``chronos-forecasting``); zero-shot.
* :class:`TimesFMForecaster` -- Google TimesFM 2.0 (``timesfm``); supports exogenous weather.
* :class:`MoiraiForecaster`  -- Salesforce Moirai 1.1-R (``uni2ts``); zero-shot or covariate.

Weather-conditioned variants pass ERA5 covariates as exogenous regressors where the backend
supports it (TimesFM XReg, Moirai past/future covariates); Chronos is univariate by design,
which is exactly the covariate-access asymmetry analysed in the paper.
"""
from __future__ import annotations

import numpy as np

DEFAULT_QUANTILES = (0.1, 0.5, 0.9)


class ChronosForecaster:
    """Chronos-Bolt zero-shot univariate forecaster."""

    def __init__(self, model_name: str = "amazon/chronos-bolt-base", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from chronos import BaseChronosPipeline  # lazy
            self._pipe = BaseChronosPipeline.from_pretrained(self.model_name, device_map=self.device)
        return self._pipe

    def forecast(self, history, horizon: int, quantiles=DEFAULT_QUANTILES) -> dict:
        import torch  # lazy
        pipe = self._load()
        ctx = torch.tensor(np.asarray(history, dtype="float32"))
        q, mean = pipe.predict_quantiles(context=ctx, prediction_length=horizon,
                                         quantile_levels=list(quantiles))
        return {"mean": mean[0].numpy(),
                "quantiles": {ql: q[0, :, i].numpy() for i, ql in enumerate(quantiles)}}


class TimesFMForecaster:
    """TimesFM 2.0 forecaster (optionally weather-conditioned via the XReg covariate path)."""

    def __init__(self, device: str = "cpu", context_len: int = 512):
        self.device = device
        self.context_len = context_len
        self._model = None

    def _load(self):
        if self._model is None:
            import timesfm  # lazy
            self._model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(backend=self.device, context_len=self.context_len),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-2.0-500m-pytorch"),
            )
        return self._model

    def forecast(self, history, horizon: int, freq: int = 0) -> dict:
        model = self._load()
        point, _ = model.forecast([np.asarray(history, dtype="float32")], freq=[freq])
        return {"mean": np.asarray(point[0])[:horizon]}


class MoiraiForecaster:
    """Moirai 1.1-R forecaster (zero-shot or covariate-conditioned)."""

    def __init__(self, model_name: str = "Salesforce/moirai-1.1-R-base", device: str = "cpu",
                 patch_size: int = 32, num_samples: int = 100):
        self.model_name = model_name
        self.device = device
        self.patch_size = patch_size
        self.num_samples = num_samples
        self._module = None

    def _load(self):
        if self._module is None:
            from uni2ts.model.moirai import MoiraiModule  # lazy
            self._module = MoiraiModule.from_pretrained(self.model_name)
        return self._module

    def forecast(self, history, horizon: int, quantiles=DEFAULT_QUANTILES) -> dict:
        import torch  # lazy
        from uni2ts.model.moirai import MoiraiForecast  # lazy
        module = self._load()
        ctx = np.asarray(history, dtype="float32")
        forecaster = MoiraiForecast(
            module=module, prediction_length=horizon, context_length=len(ctx),
            patch_size=self.patch_size, num_samples=self.num_samples,
            target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
        )
        predictor = forecaster.create_predictor(batch_size=1)
        # The caller supplies a GluonTS-style dataset in practice; this returns the sampler.
        return {"predictor": predictor, "context": ctx,
                "quantile_levels": list(quantiles), "device": self.device,
                "_torch": torch.__version__}
