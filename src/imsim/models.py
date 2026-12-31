from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


# CSD plans with 28-day months: checked against OP, safety stock, CP, LP, days of
# supply and ASQ (#101).
DEFAULT_DAYS_PER_MONTH = 28.0
# CSD averages ASQ over a product's usage months, six for every product checked (#117).
ASQ_USAGE_MONTHS = 6
RESULT_TONES = ("success", "warning", "info")


def _valid_days_per_month(value: Any) -> float:
    """Days per month, at least 1. A missing value falls back to the default."""
    if value in (None, ""):
        return DEFAULT_DAYS_PER_MONTH
    return max(1.0, float(value))


@dataclass(frozen=True, slots=True)
class UsageRate:
    """How fast an item sells, stored as units per day.

    Create one with ``from_monthly_usage`` or ``from_daily_usage`` so the days per
    month is applied in one place. Calculations then only multiply by days.
    """

    units_per_day: float = 0.0

    @classmethod
    def from_monthly_usage(cls, usage: float, days_per_month: float) -> UsageRate:
        return cls(usage / days_per_month)

    @classmethod
    def from_daily_usage(cls, daily_usage: float) -> UsageRate:
        return cls(daily_usage)

    def daily(self) -> float:
        return self.units_per_day

    def usage(self, days: float) -> float:
        return self.units_per_day * days


@dataclass(slots=True)
class AsqSettings:
    enabled: bool = True
    min_hits: int = 3
    include_transfers: bool = False
    max_amount_diff: float = 2500.0
    period_days: int = 28

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AsqSettings:
        data = data or {}
        return cls(
            enabled=_bool(data.get("enabled", True)),
            min_hits=int(data.get("min_hits", 3)),
            include_transfers=_bool(data.get("include_transfers", False)),
            max_amount_diff=float(data.get("max_amount_diff", 2500.0)),
            period_days=max(1, int(data.get("period_days", 28))),
        )


@dataclass(slots=True)
class GlobalSettings:
    review_cycle_days: int = 14
    review_cycle_override_days: int | None = None
    # Days per month used to turn monthly usage into daily amounts.
    days_per_month: float = DEFAULT_DAYS_PER_MONTH
    replenishment_cost: float = 8.0  # "R-Cost" in the UI: cost to place one order
    carrying_cost_rate: float = 0.18  # "K-Cost %" in the UI: annual holding cost rate
    stockout_penalty: float = 5.0
    expedite_rate: float = 0.03
    gross_margin: float = 0.15  # "GM %" in the UI
    realization: float = 1.0
    auto_po_enabled: bool = False
    asq: AsqSettings = field(default_factory=AsqSettings)

    def __post_init__(self) -> None:
        self.days_per_month = _valid_days_per_month(self.days_per_month)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GlobalSettings:
        data = data or {}
        override = data.get("review_cycle_override_days")
        return cls(
            review_cycle_days=int(data.get("review_cycle_days", 14)),
            review_cycle_override_days=(None if override in (None, "") else max(1, int(override))),
            # v1.2.2 and earlier saved this as day_basis.
            days_per_month=data.get(
                "days_per_month", data.get("day_basis", DEFAULT_DAYS_PER_MONTH)
            ),
            replenishment_cost=float(data.get("replenishment_cost", 8.0)),
            carrying_cost_rate=float(data.get("carrying_cost_rate", 0.18)),
            stockout_penalty=float(data.get("stockout_penalty", 5.0)),
            expedite_rate=float(data.get("expedite_rate", 0.03)),
            gross_margin=float(data.get("gross_margin", 0.15)),
            realization=float(data.get("realization", 1.0)),
            auto_po_enabled=_bool(data.get("auto_po_enabled", False)),
            asq=AsqSettings.from_dict(data.get("asq")),
        )


@dataclass(slots=True)
class Receipt:
    receipt_id: str
    qty: float
    eta_day: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Receipt:
        return cls(
            receipt_id=str(data.get("receipt_id", data.get("id", ""))),
            qty=float(data.get("qty", 0.0)),
            eta_day=int(data.get("eta_day", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.receipt_id,
            "receipt_id": self.receipt_id,
            "qty": self.qty,
            "eta_day": self.eta_day,
        }


@dataclass(slots=True)
class ServiceMetrics:
    orders: int = 0
    orders_stockout: int = 0
    units_ordered: float = 0.0
    units_shipped: float = 0.0
    units_backordered: float = 0.0
    zero_on_hand_hits: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ServiceMetrics:
        data = data or {}
        return cls(
            orders=int(data.get("orders", 0)),
            orders_stockout=int(data.get("orders_stockout", 0)),
            units_ordered=float(data.get("units_ordered", 0.0)),
            units_shipped=float(data.get("units_shipped", 0.0)),
            units_backordered=float(data.get("units_backordered", 0.0)),
            zero_on_hand_hits=int(data.get("zero_on_hand_hits", 0)),
        )


@dataclass(slots=True)
class CostMetrics:
    ordering: float = 0.0
    holding: float = 0.0
    stockout: float = 0.0
    expedite: float = 0.0
    purchases: float = 0.0
    total: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CostMetrics:
        data = data or {}
        return cls(
            ordering=float(data.get("ordering", 0.0)),
            holding=float(data.get("holding", 0.0)),
            stockout=float(data.get("stockout", 0.0)),
            expedite=float(data.get("expedite", 0.0)),
            purchases=float(data.get("purchases", 0.0)),
            total=float(data.get("total", 0.0)),
        )


@dataclass(slots=True)
class SalesMetrics:
    revenue: float = 0.0
    cogs: float = 0.0
    units_sold: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SalesMetrics:
        data = data or {}
        return cls(
            revenue=float(data.get("revenue", 0.0)),
            cogs=float(data.get("cogs", 0.0)),
            units_sold=float(data.get("units_sold", 0.0)),
        )


@dataclass(slots=True)
class AnalyticsMetrics:
    inv_value_daysum: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AnalyticsMetrics:
        data = data or {}
        return cls(inv_value_daysum=float(data.get("inv_value_daysum", 0.0)))


@dataclass(slots=True)
class HistoryPoint:
    day: int
    total_on_hand: float
    total_on_order: float
    total_backorder: float
    total_pna: float
    cumulative_orders: int | None = None
    cumulative_stockouts: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> HistoryPoint:
        data = data or {}
        return cls(
            day=int(data.get("day", 1)),
            total_on_hand=float(data.get("total_on_hand", 0.0)),
            total_on_order=float(data.get("total_on_order", 0.0)),
            total_backorder=float(data.get("total_backorder", 0.0)),
            total_pna=float(data.get("total_pna", 0.0)),
            cumulative_orders=data.get("cumulative_orders"),
            cumulative_stockouts=data.get("cumulative_stockouts"),
        )


@dataclass(slots=True)
class ExceptionRecord:
    day: int
    item_index: int
    code: str
    message: str
    op: float
    op_base_raw: float
    asq: float
    item_cost: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExceptionRecord:
        return cls(
            day=int(data.get("day", 0)),
            item_index=int(data.get("item_index", 0)),
            code=str(data.get("code", "")),
            message=str(data.get("message", "")),
            op=float(data.get("op", 0.0)),
            op_base_raw=float(data.get("op_base_raw", 0.0)),
            asq=float(data.get("asq", 0.0)),
            item_cost=float(data.get("item_cost", 0.0)),
        )


def log_exception(
    state: SimulationState, code: str, message: str, item_index: int, item: InventoryItem
) -> None:
    state.exception_center.append(
        ExceptionRecord(
            day=int(state.day),
            item_index=int(item_index),
            code=code,
            message=message,
            op=float(item.op),
            op_base_raw=float(item.op_base_raw),
            asq=float(item.asq_last_value),
            item_cost=float(item.item_cost),
        )
    )


@dataclass(slots=True)
class MonthlySales:
    """One item's order lines (hits) and units sold (usage) in a month."""

    hits: int = 0
    usage: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MonthlySales:
        return cls(hits=int(data.get("hits", 0)), usage=float(data.get("usage", 0.0)))


@dataclass(slots=True)
class InventoryItem:
    monthly_usage: float  # What people enter and upload. CSD calls it the usage rate.
    lead_time: float
    item_cost: float
    safety_allowance: float
    standard_pack: float
    hits_per_month: float
    # Built from monthly_usage and the session's days per month. Not saved.
    daily_usage_rate: UsageRate = field(default_factory=UsageRate)
    op: float = 0.0
    lp: float = 0.0
    eoq: float = 0.0
    oq: float = 0.0
    surplus_line: float = 0.0
    cp: float = 0.0
    on_hand: float = 0.0
    pipeline: list[Receipt] = field(default_factory=list)
    backorder: float = 0.0
    stockout_today: bool = False
    # Sales in the current month, and in completed months from oldest to newest.
    asq_hits_period: int = 0
    asq_usage_period: float = 0.0
    asq_history: list[MonthlySales] = field(default_factory=list)
    # The latest ASQ and the hits behind it. Settings changes reuse them.
    asq_last_value: float = 0.0
    asq_last_hits: int = 0
    asq_last_applied_day: int = 0
    op_base_raw: float = 0.0  # OP before ASQ, "Raw OP" in the UI
    pna: float = 0.0
    pna_days: float = 0.0
    pna_days_from_op: float = 0.0
    soq: float = 0.0
    proposed_pna: float = 0.0
    proposed_pna_days_from_op: float = 0.0
    no_pna_days_from_op: float = 0.0
    ats_days_from_op: float = 0.0
    ats_days_to_stockout: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any], days_per_month: float) -> InventoryItem:
        # v1.2.2 and earlier saved this as usage_rate.
        monthly_usage = float(data.get("monthly_usage", data.get("usage_rate", 0.0)))
        safety_allowance = data.get(
            "safety_allowance",
            float(data.get("safety_allowance_pct", 0.0)) / 100.0,
        )
        return cls(
            monthly_usage=monthly_usage,
            lead_time=float(data.get("lead_time", data.get("lead_time_days", 0.0))),
            item_cost=float(data.get("item_cost", 0.0)),
            safety_allowance=float(safety_allowance),
            standard_pack=max(1.0, float(data.get("standard_pack", 1.0))),
            hits_per_month=max(0.01, float(data.get("hits_per_month", 1.0))),
            daily_usage_rate=UsageRate.from_monthly_usage(monthly_usage, days_per_month),
            op=float(data.get("op", 0.0)),
            lp=float(data.get("lp", 0.0)),
            eoq=float(data.get("eoq", 0.0)),
            oq=float(data.get("oq", 0.0)),
            surplus_line=float(data.get("surplus_line", 0.0)),
            cp=float(data.get("cp", 0.0)),
            on_hand=float(data.get("on_hand", data.get("pna", 0.0))),
            pipeline=[Receipt.from_dict(rec) for rec in data.get("pipeline", [])],
            backorder=float(data.get("backorder", 0.0)),
            stockout_today=_bool(data.get("stockout_today", False)),
            asq_hits_period=int(data.get("asq_hits_period", 0)),
            asq_usage_period=float(data.get("asq_usage_period", 0.0)),
            asq_history=[MonthlySales.from_dict(month) for month in data.get("asq_history", [])],
            asq_last_value=float(data.get("asq_last_value", 0.0)),
            asq_last_hits=int(data.get("asq_last_hits", 0)),
            asq_last_applied_day=int(data.get("asq_last_applied_day", 0)),
            op_base_raw=float(data.get("op_base_raw", data.get("op", 0.0))),
            pna=float(data.get("pna", 0.0)),
            pna_days=float(data.get("pna_days", 0.0)),
            pna_days_from_op=float(data.get("pna_days_from_op", 0.0)),
            soq=float(data.get("soq", 0.0)),
            proposed_pna=float(data.get("proposed_pna", 0.0)),
            proposed_pna_days_from_op=float(data.get("proposed_pna_days_from_op", 0.0)),
            no_pna_days_from_op=float(data.get("no_pna_days_from_op", 0.0)),
            ats_days_from_op=float(data.get("ats_days_from_op", 0.0)),
            ats_days_to_stockout=float(data.get("ats_days_to_stockout", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        del data["daily_usage_rate"]
        data["pipeline"] = [receipt.to_dict() for receipt in self.pipeline]
        data["lead_time_days"] = self.lead_time
        data["safety_allowance_pct"] = self.safety_allowance * 100.0
        return data


@dataclass(slots=True)
class TrainingProfile:
    training_schema_version: int = 4
    current_view: str = "main_menu"
    active_level_id: str | None = None
    highest_unlocked_level: int = 1
    completed_levels: list[str] = field(default_factory=list)
    simulator_unlocked: bool = False
    auto_po_reward_unlocked: bool = False
    lesson_status: str = "idle"
    lesson_intro_dismissed: bool = False
    last_result_title: str = ""
    last_result_message: str = ""
    # Alert color for the result: "success", "warning" or "info". Stored with the
    # message because returning to the menu resets lesson_status to "idle".
    last_result_tone: str = ""
    guided_orders_placed: int = 0
    guided_orders_below_op: int = 0
    guided_orders_below_lp: int = 0
    custom_orders_placed: int = 0
    parameter_updates_applied: int = 0
    emergency_review_cycle_applied: bool = False
    emergency_bridge_orders_placed: int = 0
    emergency_review_cycle_restored: bool = False

    @staticmethod
    def _migrate_training_data(data: dict[str, Any]) -> dict[str, Any]:
        migrated = deepcopy(data)
        schema_version = max(1, int(migrated.get("training_schema_version", 1)))
        if schema_version < 2:
            completed_levels = [str(level_id) for level_id in migrated.get("completed_levels", [])]
            migrated["completed_levels"] = list(
                dict.fromkeys(
                    "level-8" if level_id == "level-7" else level_id
                    for level_id in completed_levels
                )
            )
            active_level_id = migrated.get("active_level_id")
            if active_level_id == "level-7":
                migrated["active_level_id"] = "level-8"
            highest_unlocked_level = max(1, int(migrated.get("highest_unlocked_level", 1)))
            if highest_unlocked_level >= 7:
                highest_unlocked_level = 8
            if migrated.get("simulator_unlocked") or migrated.get("auto_po_reward_unlocked"):
                highest_unlocked_level = max(highest_unlocked_level, 8)
            if "level-8" in migrated["completed_levels"]:
                highest_unlocked_level = max(highest_unlocked_level, 8)
            migrated["highest_unlocked_level"] = highest_unlocked_level
            migrated["training_schema_version"] = 2
            schema_version = 2
        if schema_version < 3:
            level_map = {
                "level-1": "level-1",
                "level-2": "level-2",
                "level-3": "level-8",
                "level-4": "level-16",
                "level-5": "level-10",
                "level-6": "level-13",
                "level-7": "level-17",
                "level-8": "level-18",
            }
            completed_levels = [str(level_id) for level_id in migrated.get("completed_levels", [])]
            migrated["completed_levels"] = list(
                dict.fromkeys(level_map.get(level_id, level_id) for level_id in completed_levels)
            )
            active_level_id = migrated.get("active_level_id")
            if active_level_id in level_map:
                migrated["active_level_id"] = level_map[str(active_level_id)]
            highest_map = {
                1: 1,
                2: 2,
                3: 3,
                4: 9,
                5: 10,
                6: 13,
                7: 17,
                8: 18,
            }
            highest_unlocked_level = max(1, int(migrated.get("highest_unlocked_level", 1)))
            migrated["highest_unlocked_level"] = highest_map.get(
                min(highest_unlocked_level, 8),
                highest_unlocked_level,
            )
            if migrated.get("simulator_unlocked") or migrated.get("auto_po_reward_unlocked"):
                migrated["highest_unlocked_level"] = max(migrated["highest_unlocked_level"], 18)
            if "level-18" in migrated["completed_levels"]:
                migrated["highest_unlocked_level"] = max(migrated["highest_unlocked_level"], 18)
            migrated["training_schema_version"] = 3
            schema_version = 3
        if schema_version < 4:
            completed_levels = [str(level_id) for level_id in migrated.get("completed_levels", [])]
            migrated["completed_levels"] = [
                "level-19" if level_id == "level-18" else level_id for level_id in completed_levels
            ]
            if migrated.get("active_level_id") == "level-18":
                migrated["active_level_id"] = "level-19"
            highest_unlocked_level = max(1, int(migrated.get("highest_unlocked_level", 1)))
            if migrated.get("simulator_unlocked") or migrated.get("auto_po_reward_unlocked"):
                highest_unlocked_level = max(highest_unlocked_level, 19)
            if "level-19" in migrated["completed_levels"]:
                highest_unlocked_level = max(highest_unlocked_level, 19)
            migrated["highest_unlocked_level"] = highest_unlocked_level
            migrated["training_schema_version"] = 4
        return migrated

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TrainingProfile:
        data = cls._migrate_training_data(data or {})
        completed_levels = [str(level_id) for level_id in data.get("completed_levels", [])]
        return cls(
            training_schema_version=max(4, int(data.get("training_schema_version", 4))),
            current_view=str(data.get("current_view", "main_menu")),
            active_level_id=(
                None
                if data.get("active_level_id") in (None, "")
                else str(data.get("active_level_id"))
            ),
            highest_unlocked_level=max(1, int(data.get("highest_unlocked_level", 1))),
            completed_levels=completed_levels,
            simulator_unlocked=_bool(data.get("simulator_unlocked", False)),
            auto_po_reward_unlocked=_bool(data.get("auto_po_reward_unlocked", False)),
            lesson_status=str(data.get("lesson_status", "idle")),
            lesson_intro_dismissed=_bool(data.get("lesson_intro_dismissed", False)),
            last_result_title=str(data.get("last_result_title", "")),
            last_result_message=str(data.get("last_result_message", "")),
            last_result_tone=(
                str(data.get("last_result_tone"))
                if data.get("last_result_tone") in RESULT_TONES
                else ""
            ),
            guided_orders_placed=max(0, int(data.get("guided_orders_placed", 0))),
            guided_orders_below_op=max(0, int(data.get("guided_orders_below_op", 0))),
            guided_orders_below_lp=max(0, int(data.get("guided_orders_below_lp", 0))),
            custom_orders_placed=max(0, int(data.get("custom_orders_placed", 0))),
            parameter_updates_applied=max(0, int(data.get("parameter_updates_applied", 0))),
            emergency_review_cycle_applied=_bool(data.get("emergency_review_cycle_applied", False)),
            emergency_bridge_orders_placed=max(
                0, int(data.get("emergency_bridge_orders_placed", 0))
            ),
            emergency_review_cycle_restored=_bool(
                data.get("emergency_review_cycle_restored", False)
            ),
        )


@dataclass(slots=True)
class SimulationState:
    revision: int = 0
    global_settings: GlobalSettings = field(default_factory=GlobalSettings)
    items: list[InventoryItem] = field(default_factory=list)
    day: int = 1
    is_initialized: bool = False
    service_today: ServiceMetrics = field(default_factory=ServiceMetrics)
    service_totals: ServiceMetrics = field(default_factory=ServiceMetrics)
    costs: CostMetrics = field(default_factory=CostMetrics)
    sales: SalesMetrics = field(default_factory=SalesMetrics)
    exception_center: list[ExceptionRecord] = field(default_factory=list)
    analytics: AnalyticsMetrics = field(default_factory=AnalyticsMetrics)
    history: list[HistoryPoint] = field(default_factory=list)
    training: TrainingProfile = field(default_factory=TrainingProfile)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SimulationState:
        data = deepcopy(data or {})
        global_settings = GlobalSettings.from_dict(data.get("global_settings"))
        return cls(
            revision=max(0, int(data.get("revision", 0))),
            global_settings=global_settings,
            items=[
                InventoryItem.from_dict(item, global_settings.days_per_month)
                for item in data.get("items", [])
            ],
            day=int(data.get("day", 1)),
            is_initialized=_bool(data.get("is_initialized", False)),
            service_today=ServiceMetrics.from_dict(data.get("service_today")),
            service_totals=ServiceMetrics.from_dict(data.get("service_totals")),
            costs=CostMetrics.from_dict(data.get("costs")),
            sales=SalesMetrics.from_dict(data.get("sales")),
            exception_center=[
                ExceptionRecord.from_dict(rec) for rec in data.get("exception_center", [])
            ],
            analytics=AnalyticsMetrics.from_dict(data.get("analytics")),
            history=[HistoryPoint.from_dict(point) for point in data.get("history", [])],
            training=TrainingProfile.from_dict(data.get("training")),
        )

    def clone(self) -> SimulationState:
        return SimulationState.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["items"] = [item.to_dict() for item in self.items]
        return data

    def record_history(self) -> None:
        point = HistoryPoint(
            day=int(self.day),
            cumulative_orders=self.service_totals.orders,
            cumulative_stockouts=self.service_totals.orders_stockout,
            total_on_hand=sum(item.on_hand for item in self.items),
            total_on_order=sum(
                sum(receipt.qty for receipt in item.pipeline) for item in self.items
            ),
            total_backorder=sum(item.backorder for item in self.items),
            total_pna=sum(item.pna for item in self.items),
        )
        if self.history and self.history[-1].day == point.day:
            self.history[-1] = point
            return
        self.history.append(point)


def default_state() -> SimulationState:
    return SimulationState()
