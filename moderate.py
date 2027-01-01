"""Administrator-only report review via direct database access."""
import argparse
import json
import os
from pathlib import Path
from backend.database import make_store
from backend.platform import Platform

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["list","dismiss","remove"])
    parser.add_argument("id",nargs="?")
    parser.add_argument("--confirm",action="store_true",help="Required for permanent content removal")
    args=parser.parse_args()
    store=make_store(os.getenv("DOUBT_DB",str(Path(__file__).resolve().parent/"data"/"doubts.sqlite3")))
    Platform(store)
    with store.write_lock,store.connect() as c:
        if args.action=="list":
            for r in c.execute("SELECT id,kind,item_id,reason,created_at,status FROM reports WHERE status='open' ORDER BY created_at"):print(json.dumps(dict(r),ensure_ascii=False))
            return
        report=c.execute("SELECT * FROM reports WHERE id=? AND status='open'",(args.id,)).fetchone()
        if not report:parser.error("Open report not found.")
        if args.action=="dismiss":
            c.execute("UPDATE reports SET status='dismissed' WHERE id=?",(args.id,))
            return
        if not args.confirm:parser.error("Removal is permanent. Back up the database and use --confirm.")
        target=report["item_id"]
        if report["kind"]=="answer":
            c.execute("UPDATE doubts SET accepted_answer_id=NULL WHERE accepted_answer_id=?",(target,))
            c.execute("DELETE FROM answer_votes WHERE item_id=?",(target,))
            c.execute("DELETE FROM answers WHERE id=?",(target,))
        else:
            ids=[r["id"] for r in c.execute("SELECT id FROM answers WHERE doubt_id=?",(target,))]
            for aid in ids:c.execute("DELETE FROM answer_votes WHERE item_id=?",(aid,))
            c.execute("DELETE FROM answers WHERE doubt_id=?",(target,))
            c.execute("DELETE FROM question_votes WHERE item_id=?",(target,))
            c.execute("DELETE FROM doubts WHERE id=?",(target,))
        c.execute("UPDATE reports SET status='removed' WHERE id=?",(args.id,))
    print("Reported content removed.")
if __name__=="__main__":main()
