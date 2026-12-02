from barge.data.panel import build_panel

if __name__ == "__main__":
    import sys
    build_panel(refresh="--refresh" in sys.argv, rebuild=True)
