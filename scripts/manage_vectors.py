"""
manage_vectors.py
Interactive Qdrant collection manager — browse, inspect, and delete vectors.

Usage:
    python scripts/manage_vectors.py
"""
import os
import sys
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

QDRANT_URL  = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION  = os.getenv("QDRANT_COLLECTION", "second_brain")

client = QdrantClient(url=QDRANT_URL, timeout=60)


# ─── helpers ────────────────────────────────────────────────────

def total_count(filt=None):
    try:
        return client.count(collection_name=COLLECTION, count_filter=filt, exact=True).count
    except Exception:
        return 0


def get_breakdown():
    """Sample up to 10,000 points and count by source / source_tag."""
    source_counts  = Counter()
    tag_counts     = Counter()
    offset = None
    scanned = 0
    while scanned < 10_000:
        result, offset = client.scroll(
            collection_name=COLLECTION,
            limit=1000,
            offset=offset,
            with_payload=["source", "source_tag"],
            with_vectors=False,
        )
        for pt in result:
            source_counts[pt.payload.get("source") or "—"] += 1
            tag_counts[pt.payload.get("source_tag") or "—"] += 1
        scanned += len(result)
        if offset is None:
            break
    return source_counts, tag_counts, scanned


def delete_by_filter(filt: Filter, label: str):
    before = total_count(filt)
    if before == 0:
        print(f"  Nincs ilyen rekord: {label}")
        return
    confirm = input(f"\n  FIGYELEM: {before:,} chunk törlődik ({label})! Folytatja? (igen/nem): ")
    if confirm.strip().lower() != "igen":
        print("  Megszakítva.")
        return
    client.delete(collection_name=COLLECTION, points_selector=filt)
    after = total_count(filt)
    print(f"  ✓ Törölve: {before - after:,} chunk. Maradt: {after:,}")


def delete_all():
    before = total_count()
    if before == 0:
        print("  A kollekció már üres.")
        return
    print(f"\n  !! Ez az összes {before:,} vektort törli a '{COLLECTION}' kollekcióból !!")
    confirm = input("  Biztosan törli az ÖSSZES adatot? (igen/nem): ")
    if confirm.strip().lower() != "igen":
        print("  Megszakítva.")
        return
    client.delete_collection(COLLECTION)
    print(f"  ✓ Kollekció törölve. A DataBridge újraindításakor automatikusan újralétrejön.")


# ─── menu ───────────────────────────────────────────────────────

def print_header():
    print(f"\n{'═'*55}")
    print(f"  Qdrant: {QDRANT_URL}  │  Kollekció: {COLLECTION}")
    print(f"  Összes vektor: {total_count():,}")
    print(f"{'═'*55}")


def show_breakdown():
    print("\n  Elemzés folyamatban (max 10,000 pont mintavétel)…")
    src, tag, scanned = get_breakdown()
    print(f"\n  ── source mező (DataBridge) ── ({scanned:,} pont vizsgálva)")
    for k, v in src.most_common():
        print(f"     {k:<25} {v:>8,}")
    print(f"\n  ── source_tag mező (second_brain pipeline) ──")
    for k, v in tag.most_common():
        print(f"     {k:<25} {v:>8,}")


def menu_delete_by_source():
    print("\n  Törlés source szerint (DataBridge értékek):")
    print("  Példák: filesystem, gmail, google_sheets, discord")
    val = input("  source értéke: ").strip()
    if not val:
        return
    delete_by_filter(
        Filter(must=[FieldCondition(key="source", match=MatchValue(value=val))]),
        f"source='{val}'"
    )


def menu_delete_by_tag():
    print("\n  Törlés source_tag szerint (second_brain pipeline értékek):")
    print("  Példák: telenor, egis, gmail, filesystem")
    val = input("  source_tag értéke: ").strip()
    if not val:
        return
    delete_by_filter(
        Filter(must=[FieldCondition(key="source_tag", match=MatchValue(value=val))]),
        f"source_tag='{val}'"
    )


def menu_delete_by_title():
    print("\n  Törlés dokumentum cím (title) szerint — részleges egyezés NEM támogatott,")
    print("  pontosan a megadott értéket keresi.")
    val = input("  title értéke: ").strip()
    if not val:
        return
    delete_by_filter(
        Filter(must=[FieldCondition(key="title", match=MatchValue(value=val))]),
        f"title='{val}'"
    )


def main():
    print_header()

    while True:
        print("""
  ┌─────────────────────────────────────────┐
  │  Mit szeretne tenni?                    │
  │                                         │
  │  1  Adatbontás megtekintése             │
  │  2  Törlés  →  source alapján           │
  │  3  Törlés  →  source_tag alapján       │
  │  4  Törlés  →  dokumentum cím alapján   │
  │  5  ÖSSZES adat törlése                 │
  │  0  Kilépés                             │
  └─────────────────────────────────────────┘""")

        choice = input("  Választás: ").strip()

        if choice == "1":
            show_breakdown()
        elif choice == "2":
            menu_delete_by_source()
        elif choice == "3":
            menu_delete_by_tag()
        elif choice == "4":
            menu_delete_by_title()
        elif choice == "5":
            delete_all()
        elif choice == "0":
            print("  Viszlát!\n")
            sys.exit(0)
        else:
            print("  Érvénytelen választás.")

        print_header()


if __name__ == "__main__":
    main()
