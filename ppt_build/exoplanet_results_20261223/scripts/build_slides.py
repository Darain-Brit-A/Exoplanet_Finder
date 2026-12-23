import importlib, sys, traceback
for n in (map(int, sys.argv[1:]) if sys.argv[1:] else range(1, 15)):
    try: importlib.import_module(f"slide_{n:02d}").build(); print(n, "ok")
    except Exception as e: print(n, "FAILED", type(e).__name__, str(e)[:500])
