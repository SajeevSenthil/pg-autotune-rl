"""Restore and verify the immutable PostgreSQL episode snapshot."""
from __future__ import annotations
import subprocess
from pathlib import Path

class DBSnapshot:
    def __init__(self, container_name: str, dump_path: str | Path, database_name: str="dvdrental", user: str="postgres") -> None:
        self.container_name, self.dump_path, self.database_name, self.user = container_name, Path(dump_path), database_name, user
    def _run(self, command: list[str]) -> str:
        result=subprocess.run(command,capture_output=True,text=True,check=False)
        if result.returncode: raise RuntimeError(f"Command failed: {' '.join(command)}\n{result.stderr.strip()}")
        return result.stdout
    def restore(self) -> None:
        if not self.dump_path.is_file(): raise FileNotFoundError(f"Snapshot not found: {self.dump_path}")
        target=f"/tmp/{self.dump_path.name}"
        self._run(["docker","cp",str(self.dump_path),f"{self.container_name}:{target}"])
        try:
            # Episode restoration must not be blocked by a previous pgbench or psycopg session.
            self._run(["docker","exec",self.container_name,"dropdb","-U",self.user,"--if-exists","--force",self.database_name])
            self._run(["docker","exec",self.container_name,"createdb","-U",self.user,self.database_name])
            self._run(["docker","exec",self.container_name,"pg_restore","--exit-on-error","-U",self.user,"-d",self.database_name,target])
        finally: self._run(["docker","exec",self.container_name,"rm","-f",target])
    def verify_restore(self) -> bool:
        try:
            output=self._run(["docker","exec",self.container_name,"psql","-U",self.user,"-d",self.database_name,"-Atqc","SELECT count(*) FROM information_schema.tables WHERE table_schema='public'"])
            return int(output.strip()) > 0
        except (RuntimeError, ValueError): return False

def reset_to_snapshot(container_name: str, dump_path: str | Path) -> None:
    snapshot=DBSnapshot(container_name,dump_path); snapshot.restore()
    if not snapshot.verify_restore(): raise RuntimeError("Snapshot restoration verification failed")
