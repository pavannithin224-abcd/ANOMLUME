"""Drain3 template mining with stable event ids and memoization.

Input should already be masked (see redaction.mask_content). Because masked lines repeat
heavily, we memoize masked-string -> event_id and only call Drain3 on first sight.
Event ids: 0 = PAD, 1 = UNK (reserved), real events start at ``first_event_id`` (2) and are
assigned in order of first appearance, so identical input order gives identical ids.
"""

from __future__ import annotations

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


class LogParser:
    def __init__(
        self,
        sim_th: float = 0.9,  # high on purpose: 0.4-0.8 merges rare 'Interrupted.' into 'terminating'
        depth: int = 4,
        max_children: int = 100,
        first_event_id: int = 2,
    ) -> None:
        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = sim_th
        cfg.drain_depth = depth
        cfg.drain_max_children = max_children
        cfg.profiling_enabled = False
        self._miner = TemplateMiner(persistence_handler=None, config=cfg)
        self._first = first_event_id
        self._memo: dict[str, int] = {}
        self._cluster_to_event: dict[int, int] = {}
        self._counts: dict[int, int] = {}
        self.lines = 0
        self.drain_calls = 0

    def parse(self, masked: str) -> int:
        """Return the event id for an already-masked message."""
        self.lines += 1
        eid = self._memo.get(masked)
        if eid is None:
            self.drain_calls += 1
            res = self._miner.add_log_message(masked)
            cid = res["cluster_id"]
            eid = self._cluster_to_event.get(cid)
            if eid is None:
                eid = self._first + len(self._cluster_to_event)
                self._cluster_to_event[cid] = eid
            self._memo[masked] = eid
        self._counts[eid] = self._counts.get(eid, 0) + 1
        return eid

    def masked_map(self) -> list[tuple[str, int]]:
        """Distinct masked strings with their event ids, in first-seen order.

        Only these strings ever reached Drain3, so replaying them in this order through a
        fresh parser reproduces the exact cluster state (see from_masked_map).
        """
        return list(self._memo.items())

    @classmethod
    def from_masked_map(cls, rows: list[tuple[str, int]], **kwargs) -> LogParser:
        """Rebuild a parser deterministically from a saved masked_map.

        Counts are not restored (they live in templates.parquet); ids must come out identical.
        """
        parser = cls(**kwargs)
        for masked, expected in rows:
            got = parser.parse(masked)
            if got != expected:
                raise ValueError(f"replay mismatch for {masked!r}: {got} != {expected}")
        parser.lines = 0
        parser._counts.clear()
        return parser

    def match(self, masked: str) -> int | None:
        """Event id of an existing template matching ``masked`` (no learning), else None."""
        eid = self._memo.get(masked)
        if eid is not None:
            return eid
        cluster = self._miner.match(masked, full_search_strategy="fallback")
        if cluster is None:
            return None
        return self._cluster_to_event.get(cluster.cluster_id)

    def templates(self) -> list[dict]:
        """Final templates (they can generalise as more lines arrive), ordered by event id."""
        by_event = {self._cluster_to_event[c.cluster_id]: c for c in self._miner.drain.clusters}
        return [
            {
                "event_id": eid,
                "template": by_event[eid].get_template(),
                "count": self._counts.get(eid, 0),
            }
            for eid in sorted(by_event)
        ]
