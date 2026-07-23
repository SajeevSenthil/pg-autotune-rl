"""Conservative catalog-based maintenance baseline."""
from typing import Any
def choose_action(state: dict[str,Any]) -> dict[str,Any]:
    tables=state.get("table_statistics",[]); dead=max(tables,key=lambda x:x.get("dead_rows",0),default=None)
    return {"type":"vacuum","table":dead["table"]} if dead and dead.get("dead_rows",0)>0 else {"type":"analyze"}
