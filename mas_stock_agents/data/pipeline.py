from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd
import yaml


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    kind: str = "equity"
    asset_class: str = "unknown"
    role: str = "tradeable"
    tradable: bool = True
    yahoo: Optional[str] = None
    stooq: Optional[str] = None
    source: str = "auto"
    currency: str = "USD"

    def provider_symbol(self, provider: str) -> Optional[str]:
        provider = provider.lower().strip()
        if provider == "yahoo":
            return self.yahoo or self.symbol
        if provider == "stooq":
            if self.stooq:
                return self.stooq
            if re.fullmatch(r"[A-Z0-9]{1,8}", self.symbol):
                return f"{self.symbol}.US"
            return None
        raise KeyError(f"Unknown provider: {provider}")


@dataclass
class DatasetPipelineConfig:
    start: str
    end: str
    out_csv: str = "data/market_real.csv"
    raw_cache_dir: str = "data/raw"
    interval: str = "1d"
    provider_priority: List[str] = field(default_factory=lambda: ["stooq", "yahoo"])
    adjust_prices: bool = True
    allow_network: bool = True
    refresh_cache: bool = False
    retries: int = 5
    timeout_sec: int = 60
    min_steps: int = 2000
    min_coverage_ratio: float = 0.88
    required_symbols: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "TLT", "GLD", "DBC"])
    base_calendar_symbol: str = "SPY"
    max_ffill_days: int = 5
    vol_window: int = 30
    min_vol_periods: int = 10
    return_mode: str = "simple"
    save_wide: bool = True
    fail_on_required_missing: bool = True


@dataclass
class FetchResult:
    spec: SymbolSpec
    provider: str
    provider_symbol: str
    from_cache: bool
    cache_path: Path
    frame: pd.DataFrame


@dataclass
class DatasetPipelineResult:
    out_csv: Path
    meta_path: Path
    rows: int
    n_steps: int
    n_symbols: int
    date_min: str
    date_max: str
    kept_symbols: List[str]
    dropped_symbols: Dict[str, str]


def setup_dataset_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _default_universe() -> List[SymbolSpec]:
    rows: List[SymbolSpec] = []

    def add(symbol: str, kind: str, asset_class: str, role: str = "tradeable", tradable: bool = True, **extra: Any) -> None:
        rows.append(SymbolSpec(symbol=symbol, kind=kind, asset_class=asset_class, role=role, tradable=tradable, **extra))

    for s in ["SPY", "IVV", "VOO", "VTI", "QQQ", "DIA", "IWM", "MDY"]:
        add(s, "equity_etf", "us_equity")

    for s in ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC"]:
        add(s, "sector_etf", "us_sector")

    for s in ["MTUM", "USMV", "QUAL", "VLUE", "SIZE"]:
        add(s, "factor_etf", "us_factor")

    for s in ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "AGG", "BND", "EMB"]:
        add(s, "bond_proxy", "fixed_income")

    for s in ["EFA", "EEM", "VEA", "VWO", "EWJ", "EWU", "EWZ", "EWC"]:
        add(s, "international_etf", "international_equity")

    for s in ["GLD", "SLV", "DBC", "USO", "UUP", "FXE", "FXY"]:
        add(s, "commodity_currency_etf", "macro_tradeable")

    for s in ["VNQ", "IYR"]:
        add(s, "real_estate_etf", "real_estate")

    for s in [
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "GOOGL",
        "META",
        "TSLA",
        "JPM",
        "BAC",
        "XOM",
        "CVX",
        "UNH",
        "JNJ",
        "PG",
        "COST",
        "HD",
        "WMT",
        "KO",
        "PEP",
        "AMD",
    ]:
        add(s, "large_cap_stock", "single_stock")

    feature_only = [
        ("^GSPC", "index", "macro_index", "^GSPC"),
        ("^IXIC", "index", "macro_index", "^IXIC"),
        ("^DJI", "index", "macro_index", "^DJI"),
        ("^RUT", "index", "macro_index", "^RUT"),
        ("^VIX", "volatility_index", "macro_volatility", "^VIX"),
        ("DX-Y.NYB", "currency_index", "macro_currency", "DX-Y.NYB"),
        ("CL=F", "futures_continuous", "macro_energy", "CL=F"),
        ("GC=F", "futures_continuous", "macro_metals", "GC=F"),
        ("SI=F", "futures_continuous", "macro_metals", "SI=F"),
        ("HG=F", "futures_continuous", "macro_metals", "HG=F"),
        ("^IRX", "yield_index", "macro_rates", "^IRX"),
        ("^FVX", "yield_index", "macro_rates", "^FVX"),
        ("^TNX", "yield_index", "macro_rates", "^TNX"),
        ("^TYX", "yield_index", "macro_rates", "^TYX"),
    ]
    for symbol, kind, asset_class, yahoo in feature_only:
        add(symbol, kind, asset_class, role="feature_only", tradable=False, yahoo=yahoo, source="yahoo")

    return rows


def _coerce_symbol_spec(raw: Dict[str, Any]) -> SymbolSpec:
    return SymbolSpec(
        symbol=str(raw["symbol"]).strip(),
        kind=str(raw.get("kind", "equity")),
        asset_class=str(raw.get("asset_class", raw.get("kind", "unknown"))),
        role=str(raw.get("role", "tradeable")),
        tradable=bool(raw.get("tradable", str(raw.get("role", "tradeable")) != "feature_only")),
        yahoo=None if raw.get("yahoo") is None else str(raw.get("yahoo")),
        stooq=None if raw.get("stooq") is None else str(raw.get("stooq")),
        source=str(raw.get("source", "auto")),
        currency=str(raw.get("currency", "USD")),
    )


def _resolve_symbols(raw: Dict[str, Any]) -> List[SymbolSpec]:
    universe_cfg = raw.get("universe", {}) if isinstance(raw.get("universe"), dict) else {}
    symbols_raw = raw.get("symbols")
    if isinstance(symbols_raw, list) and symbols_raw:
        specs = [_coerce_symbol_spec(x) for x in symbols_raw]
    else:
        preset = str(universe_cfg.get("preset", "expanded_us_macro")).lower()
        if preset != "expanded_us_macro":
            raise ValueError(f"Unknown universe preset: {preset}")
        specs = _default_universe()

    by_symbol = {s.symbol: s for s in specs}

    include = universe_cfg.get("include_symbols", [])
    if isinstance(include, list):
        defaults = {s.symbol: s for s in _default_universe()}
        for sym in include:
            sym = str(sym)
            if sym in defaults:
                by_symbol[sym] = defaults[sym]

    exclude = {str(s) for s in universe_cfg.get("exclude_symbols", []) or []}
    return [s for s in by_symbol.values() if s.symbol not in exclude]


def load_pipeline_config(path: str | Path) -> tuple[DatasetPipelineConfig, List[SymbolSpec], Dict[str, Any]]:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Dataset pipeline config must be a mapping")
    ds = raw.get("dataset", raw)
    if not isinstance(ds, dict):
        raise ValueError("'dataset' config section must be a mapping")

    cfg = DatasetPipelineConfig(start=str(ds.get("start")), end=str(ds.get("end")))
    cfg.out_csv = str(ds.get("out_csv", "data/market_real.csv"))
    cfg.raw_cache_dir = str(ds.get("raw_cache_dir", cfg.raw_cache_dir))
    cfg.interval = str(ds.get("interval", cfg.interval))
    cfg.provider_priority = [str(x).lower() for x in ds.get("provider_priority", cfg.provider_priority)]
    cfg.adjust_prices = bool(ds.get("adjust_prices", cfg.adjust_prices))
    cfg.allow_network = bool(ds.get("allow_network", cfg.allow_network))
    cfg.refresh_cache = bool(ds.get("refresh_cache", cfg.refresh_cache))
    cfg.retries = int(ds.get("retries", cfg.retries))
    cfg.timeout_sec = int(ds.get("timeout_sec", cfg.timeout_sec))
    cfg.min_steps = int(ds.get("min_steps", cfg.min_steps))
    cfg.min_coverage_ratio = float(ds.get("min_coverage_ratio", cfg.min_coverage_ratio))
    cfg.required_symbols = [str(x) for x in ds.get("required_symbols", cfg.required_symbols)]
    cfg.base_calendar_symbol = str(ds.get("base_calendar_symbol", cfg.base_calendar_symbol))
    cfg.max_ffill_days = int(ds.get("max_ffill_days", cfg.max_ffill_days))
    cfg.vol_window = int(ds.get("vol_window", cfg.vol_window))
    cfg.min_vol_periods = int(ds.get("min_vol_periods", cfg.min_vol_periods))
    cfg.return_mode = str(ds.get("return_mode", cfg.return_mode)).lower()
    cfg.save_wide = bool(ds.get("save_wide", cfg.save_wide))
    cfg.fail_on_required_missing = bool(ds.get("fail_on_required_missing", cfg.fail_on_required_missing))

    if cfg.start in {"None", ""} or cfg.end in {"None", ""}:
        raise ValueError("dataset.start and dataset.end are required")
    if cfg.return_mode not in {"simple", "log"}:
        raise ValueError("dataset.return_mode must be 'simple' or 'log'")

    return cfg, _resolve_symbols(raw), raw


def _file_symbol(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", symbol).strip("_") or "symbol"


def _cache_path(root: Path, provider: str, symbol: str, start: str, end: str, interval: str) -> Path:
    return root / provider / f"{provider}_{_file_symbol(symbol)}_{start}_{end}_{interval}.csv"


def _cache_candidates(root: Path, provider: str, symbol: str, cfg: DatasetPipelineConfig) -> List[Path]:
    exact = _cache_path(root, provider, symbol, cfg.start, cfg.end, cfg.interval)
    out = [exact]
    provider_dir = root / provider
    if provider_dir.exists():
        pattern = f"{provider}_{_file_symbol(symbol)}_*_{cfg.interval}.csv"
        for path in sorted(provider_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True):
            if path != exact:
                out.append(path)
    return out


def _normalise_raw_frame(raw: pd.DataFrame, adjust_prices: bool) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("raw frame is empty")

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if len(df.columns.levels) >= 2:
            df.columns = [str(c[0]) for c in df.columns.to_flat_index()]
        else:
            df.columns = [str(c) for c in df.columns]
    df = df.reset_index() if "date" not in {str(c).lower() for c in df.columns} else df
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    if "date" not in df.columns:
        for candidate in ["datetime", "index"]:
            if candidate in df.columns:
                df = df.rename(columns={candidate: "date"})
                break
    if "date" not in df.columns:
        raise ValueError(f"No date column. Columns: {list(df.columns)}")

    close_col = "close"
    if adjust_prices and "adj_close" in df.columns:
        close_col = "adj_close"
    if close_col not in df.columns:
        raise ValueError(f"No close column. Columns: {list(df.columns)}")

    dates = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    out = pd.DataFrame(
        {
            "date": dates,
            "close": pd.to_numeric(df[close_col], errors="coerce"),
            "volume": pd.to_numeric(df["volume"], errors="coerce") if "volume" in df.columns else np.nan,
        }
    )
    out = out.dropna(subset=["date", "close"])
    out = out[out["close"] > 0].copy()
    out["volume"] = out["volume"].fillna(0.0)
    out = out.sort_values("date").drop_duplicates(["date"], keep="last").reset_index(drop=True)
    if out.empty:
        raise ValueError("normalised frame is empty")
    return out


def _read_cache(path: Path, adjust_prices: bool) -> pd.DataFrame:
    return _normalise_raw_frame(pd.read_csv(path), adjust_prices=adjust_prices)


def _cache_looks_complete(frame: pd.DataFrame, cfg: DatasetPipelineConfig) -> bool:
    clipped = _date_range_mask(frame, cfg)
    if clipped.empty:
        return False
    req_start = pd.Timestamp(cfg.start)
    req_end = pd.Timestamp(cfg.end)
    requested_span = max(1, int((req_end - req_start).days))
    cached_span = max(0, int((clipped["date"].max() - clipped["date"].min()).days))
    min_span_ratio = max(0.50, min(0.98, cfg.min_coverage_ratio * 0.95))
    return (cached_span / requested_span) >= min_span_ratio


def _write_cache(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10g")


def _download_yahoo(provider_symbol: str, cfg: DatasetPipelineConfig) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        provider_symbol,
        start=cfg.start,
        end=cfg.end,
        interval=cfg.interval,
        auto_adjust=False,
        actions=False,
        threads=False,
        timeout=cfg.timeout_sec,
        progress=False,
    )
    return _normalise_raw_frame(raw, adjust_prices=cfg.adjust_prices)


def _download_stooq(provider_symbol: str, cfg: DatasetPipelineConfig) -> pd.DataFrame:
    d1 = pd.Timestamp(cfg.start).strftime("%Y%m%d")
    d2 = pd.Timestamp(cfg.end).strftime("%Y%m%d")
    url = f"https://stooq.com/q/d/l/?s={quote(provider_symbol.lower())}&d1={d1}&d2={d2}&i=d"
    with urlopen(url, timeout=cfg.timeout_sec) as resp:
        payload = resp.read().decode("utf-8", errors="replace")
    if "No data" in payload or len(payload.strip().splitlines()) <= 1:
        raise RuntimeError(f"Stooq returned no data for {provider_symbol}")
    return _normalise_raw_frame(pd.read_csv(io.StringIO(payload)), adjust_prices=False)


def _download_provider(provider: str, provider_symbol: str, cfg: DatasetPipelineConfig) -> pd.DataFrame:
    if provider == "yahoo":
        return _download_yahoo(provider_symbol, cfg)
    if provider == "stooq":
        return _download_stooq(provider_symbol, cfg)
    raise KeyError(f"Unknown provider: {provider}")


def _fetch_one(spec: SymbolSpec, cfg: DatasetPipelineConfig) -> FetchResult:
    providers = [spec.source.lower()] if spec.source.lower() not in {"", "auto"} else cfg.provider_priority
    errors: List[str] = []
    cache_root = Path(cfg.raw_cache_dir)

    for provider in providers:
        provider_symbol = spec.provider_symbol(provider)
        if not provider_symbol:
            errors.append(f"{provider}: no provider symbol")
            continue

        cache_path = _cache_path(cache_root, provider, spec.symbol, cfg.start, cfg.end, cfg.interval)
        if not cfg.refresh_cache:
            for candidate in _cache_candidates(cache_root, provider, spec.symbol, cfg):
                if not candidate.exists():
                    continue
                try:
                    frame = _read_cache(candidate, adjust_prices=cfg.adjust_prices)
                    if _cache_looks_complete(frame, cfg):
                        return FetchResult(spec, provider, provider_symbol, True, candidate, frame)
                    errors.append(f"{provider}: cache too short at {candidate}")
                except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
                    errors.append(f"{provider}: cache read failed at {candidate}: {exc}")

        if not cfg.allow_network:
            errors.append(f"{provider}: network disabled and no usable cache")
            continue

        last_exc: Optional[BaseException] = None
        for attempt in range(1, max(1, cfg.retries) + 1):
            try:
                frame = _download_provider(provider, provider_symbol, cfg)
                _write_cache(cache_path, frame)
                return FetchResult(spec, provider, provider_symbol, False, cache_path, frame)
            except (HTTPError, URLError, RuntimeError, ValueError, OSError) as exc:
                last_exc = exc
                if attempt < cfg.retries:
                    delay = min(30.0, (1.4 ** attempt) + 0.25 * math.sin(attempt))
                    time.sleep(delay)
        errors.append(f"{provider}: download failed: {last_exc}")

    raise RuntimeError("; ".join(errors))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _date_range_mask(df: pd.DataFrame, cfg: DatasetPipelineConfig) -> pd.DataFrame:
    start = pd.Timestamp(cfg.start)
    end = pd.Timestamp(cfg.end)
    return df[(df["date"] >= start) & (df["date"] <= end)].copy()


def _base_calendar(results: Sequence[FetchResult], cfg: DatasetPipelineConfig) -> pd.DatetimeIndex:
    by_symbol = {r.spec.symbol: r for r in results}
    chosen = by_symbol.get(cfg.base_calendar_symbol)
    if chosen is None:
        tradeable = [r for r in results if r.spec.tradable]
        chosen = tradeable[0] if tradeable else results[0]
        LOGGER.warning("Base calendar symbol %s missing; using %s", cfg.base_calendar_symbol, chosen.spec.symbol)
    frame = _date_range_mask(chosen.frame, cfg)
    dates = pd.DatetimeIndex(frame["date"].drop_duplicates().sort_values())
    if len(dates) == 0:
        raise RuntimeError(f"Base calendar has no dates: {chosen.spec.symbol}")
    return dates


def _aligned_symbol_frame(result: FetchResult, base_dates: pd.DatetimeIndex, cfg: DatasetPipelineConfig) -> tuple[pd.DataFrame, float]:
    spec = result.spec
    raw = _date_range_mask(result.frame, cfg).set_index("date").sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    aligned = raw.reindex(base_dates)

    observed_dates = pd.Series(base_dates, index=base_dates).where(aligned["close"].notna())
    last_observed = pd.to_datetime(observed_dates.ffill())
    close = aligned["close"].ffill()
    base_series = pd.Series(base_dates, index=base_dates)
    stale_delta = base_series - last_observed
    stale_days = stale_delta.dt.days.astype(float)
    stale_days = stale_days.where(last_observed.notna(), np.inf)
    close = close.where(stale_days <= cfg.max_ffill_days)

    volume = aligned["volume"].fillna(0.0)
    coverage = float(close.notna().mean()) if len(close) else 0.0
    out = pd.DataFrame(
        {
            "date": base_dates,
            "symbol": spec.symbol,
            "kind": spec.kind,
            "asset_class": spec.asset_class,
            "role": spec.role,
            "tradable": bool(spec.tradable),
            "currency": spec.currency,
            "source": result.provider,
            "provider_symbol": result.provider_symbol,
            "close": close.to_numpy(dtype=float),
            "volume": volume.to_numpy(dtype=float),
        }
    )
    return out, coverage


def _compute_returns_and_vol(df: pd.DataFrame, cfg: DatasetPipelineConfig) -> pd.DataFrame:
    out = df.sort_values(["symbol", "date"]).copy()
    ret_parts: List[pd.Series] = []
    vol_parts: List[pd.Series] = []
    dollar_parts: List[pd.Series] = []
    for _, g in out.groupby("symbol", sort=False):
        close = g["close"].astype(float)
        if cfg.return_mode == "log":
            ret = np.log(close).diff().fillna(0.0)
        else:
            ret = close.pct_change().fillna(0.0)
        ret = ret.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        vol = ret.rolling(cfg.vol_window, min_periods=cfg.min_vol_periods).std()
        vol = vol.bfill().fillna(ret.std()).fillna(0.0)
        ret_parts.append(ret)
        vol_parts.append(vol)
        dollar_parts.append((g["close"].astype(float) * g["volume"].astype(float)).fillna(0.0))
    out["ret"] = pd.concat(ret_parts).sort_index()
    out["vol_est"] = pd.concat(vol_parts).sort_index()
    out["dollar_volume"] = pd.concat(dollar_parts).sort_index()
    return out


def _validate_output(df: pd.DataFrame, cfg: DatasetPipelineConfig) -> None:
    required = {"time", "date", "symbol", "kind", "close", "ret", "vol_est"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Built dataset missing columns: {sorted(missing)}")
    if df.duplicated(["time", "symbol"]).any():
        dup = df[df.duplicated(["time", "symbol"], keep=False)].head(10)
        raise RuntimeError(f"Duplicates by (time,symbol):\n{dup}")
    for col in ["time", "close", "ret", "vol_est"]:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            bad = df[values.isna() | ~np.isfinite(values.to_numpy())].head(10)
            raise RuntimeError(f"Column {col} contains NaN/inf:\n{bad}")
    per_date = df.groupby("date")["symbol"].nunique()
    if (per_date != df["symbol"].nunique()).any():
        raise RuntimeError("Dataset is not a full dense panel after alignment")
    if int(df["time"].nunique()) < cfg.min_steps:
        raise RuntimeError(f"Too few steps: {df['time'].nunique()} < {cfg.min_steps}")


class DatasetPipeline:
    def __init__(self, cfg: DatasetPipelineConfig, symbols: Sequence[SymbolSpec], raw_config: Optional[Dict[str, Any]] = None) -> None:
        if not symbols:
            raise ValueError("DatasetPipeline requires at least one symbol")
        self.cfg = cfg
        self.symbols = list(symbols)
        self.raw_config = raw_config or {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DatasetPipeline":
        cfg, symbols, raw = load_pipeline_config(path)
        return cls(cfg, symbols, raw_config=raw)

    def run(self) -> DatasetPipelineResult:
        LOGGER.info("Dataset build started: %s symbols, %s..%s", len(self.symbols), self.cfg.start, self.cfg.end)
        fetched: List[FetchResult] = []
        dropped: Dict[str, str] = {}

        for i, spec in enumerate(self.symbols, start=1):
            try:
                result = _fetch_one(spec, self.cfg)
                fetched.append(result)
                mark = "cache" if result.from_cache else "download"
                LOGGER.info("[%03d/%03d] %-10s %s via %s", i, len(self.symbols), spec.symbol, mark, result.provider)
            except (HTTPError, URLError, RuntimeError, ValueError, OSError, KeyError, pd.errors.ParserError) as exc:
                dropped[spec.symbol] = f"fetch_failed: {exc}"
                LOGGER.warning("[%03d/%03d] %-10s dropped: %s", i, len(self.symbols), spec.symbol, exc)

        required_missing_fetch = [s for s in self.cfg.required_symbols if s in dropped and s not in {r.spec.symbol for r in fetched}]
        if required_missing_fetch and self.cfg.fail_on_required_missing:
            raise RuntimeError(f"Required symbols failed to fetch: {required_missing_fetch}")
        if not fetched:
            raise RuntimeError("No symbols fetched")

        base_dates = _base_calendar(fetched, self.cfg)
        aligned_frames: List[pd.DataFrame] = []
        coverage_rows: List[Dict[str, Any]] = []
        for result in fetched:
            frame, coverage = _aligned_symbol_frame(result, base_dates, self.cfg)
            coverage_rows.append(
                {
                    "symbol": result.spec.symbol,
                    "provider": result.provider,
                    "coverage_ratio": coverage,
                    "from_cache": result.from_cache,
                    "cache_path": str(result.cache_path),
                }
            )
            if coverage < self.cfg.min_coverage_ratio and result.spec.symbol not in self.cfg.required_symbols:
                dropped[result.spec.symbol] = f"coverage_below_threshold: {coverage:.3f} < {self.cfg.min_coverage_ratio:.3f}"
                continue
            if coverage < self.cfg.min_coverage_ratio and result.spec.symbol in self.cfg.required_symbols and self.cfg.fail_on_required_missing:
                raise RuntimeError(f"Required symbol {result.spec.symbol} coverage too low: {coverage:.3f}")
            aligned_frames.append(frame)

        if not aligned_frames:
            raise RuntimeError("No symbols survived coverage filtering")

        dense = pd.concat(aligned_frames, ignore_index=True)
        close_wide = dense.pivot(index="date", columns="symbol", values="close").sort_index()
        complete_dates = close_wide.dropna(axis=0).index
        dense = dense[dense["date"].isin(complete_dates)].copy()
        dense = dense.sort_values(["date", "symbol"]).reset_index(drop=True)
        if dense.empty:
            raise RuntimeError("No dense dates left after alignment")

        date_to_time = {d: i for i, d in enumerate(pd.DatetimeIndex(sorted(dense["date"].unique())))}
        dense["time"] = dense["date"].map(date_to_time).astype(int)
        dense = _compute_returns_and_vol(dense, self.cfg)
        dense = dense.sort_values(["time", "symbol"]).reset_index(drop=True)

        ordered = [
            "time",
            "date",
            "symbol",
            "kind",
            "asset_class",
            "role",
            "tradable",
            "currency",
            "source",
            "provider_symbol",
            "close",
            "ret",
            "vol_est",
            "volume",
            "dollar_volume",
        ]
        dense = dense[ordered]
        dense["date"] = pd.to_datetime(dense["date"]).dt.strftime("%Y-%m-%d")
        _validate_output(dense, self.cfg)

        out_csv = Path(self.cfg.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        dense.to_csv(out_csv, index=False, float_format="%.10g")

        if self.cfg.save_wide:
            wide_close = dense.pivot(index="date", columns="symbol", values="close").sort_index()
            wide_ret = dense.pivot(index="date", columns="symbol", values="ret").sort_index()
            wide_close.to_csv(out_csv.with_suffix(".close_wide.csv"), float_format="%.10g")
            wide_ret.to_csv(out_csv.with_suffix(".ret_wide.csv"), float_format="%.10g")

        kept_symbols = sorted(dense["symbol"].unique().tolist())
        meta = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(self.cfg),
            "raw_config": self.raw_config,
            "symbols_requested": [asdict(s) for s in self.symbols],
            "symbols_kept": kept_symbols,
            "symbols_dropped": dropped,
            "coverage": coverage_rows,
            "rows": int(len(dense)),
            "n_steps": int(dense["time"].nunique()),
            "n_symbols": int(dense["symbol"].nunique()),
            "date_min": str(dense["date"].min()),
            "date_max": str(dense["date"].max()),
            "columns": list(dense.columns),
            "sha256": _sha256(out_csv),
        }
        meta_path = out_csv.with_suffix(out_csv.suffix + ".meta.json")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        result = DatasetPipelineResult(
            out_csv=out_csv,
            meta_path=meta_path,
            rows=int(len(dense)),
            n_steps=int(dense["time"].nunique()),
            n_symbols=int(dense["symbol"].nunique()),
            date_min=str(dense["date"].min()),
            date_max=str(dense["date"].max()),
            kept_symbols=kept_symbols,
            dropped_symbols=dropped,
        )
        LOGGER.info(
            "Dataset saved: %s | rows=%s | steps=%s | symbols=%s | %s..%s",
            result.out_csv,
            result.rows,
            result.n_steps,
            result.n_symbols,
            result.date_min,
            result.date_max,
        )
        LOGGER.info("Manifest saved: %s", result.meta_path)
        return result


def build_dataset_from_yaml(path: str | Path) -> DatasetPipelineResult:
    return DatasetPipeline.from_yaml(path).run()
