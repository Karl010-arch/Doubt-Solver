"""Optional PostgreSQL adapter; local SQLite remains the default."""
import os
from contextlib import contextmanager
from pathlib import Path
from .store import Store

class Row(dict):
    def __getitem__(self,key):
        return tuple(self.values())[key] if isinstance(key,int) else super().__getitem__(key)

class Cursor:
    def __init__(self, cursor): self.cursor=cursor
    def fetchone(self):
        r=self.cursor.fetchone()
        return Row(r) if r is not None else None
    def __iter__(self):
        for r in self.cursor: yield Row(r)

class Connection:
    def __init__(self,conn): self.conn=conn
    def execute(self,sql,args=()):
        return Cursor(self.conn.execute(sql.replace("?", "%s"),args))

class PostgresStore(Store):
    def __init__(self,url):
        self.url=url
        # Parent initializes the common schema via the overridden connection.
        super().__init__(Path("data")/"postgres-placeholder")
    @contextmanager
    def connect(self):
        import psycopg
        from psycopg.rows import dict_row
        with psycopg.connect(self.url,row_factory=dict_row) as conn:
            yield Connection(conn)
    @staticmethod
    def migrate(conn,table,columns):
        for name,definition in columns.items():
            conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {definition}")

def make_store(path):
    url=os.getenv("DATABASE_URL")
    return PostgresStore(url) if url else Store(path)
