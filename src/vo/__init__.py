"""Visual odometry: stereo, SVD triangulation and 3D-3D alignment."""


def main(argv=None):
    """Entry point `vo`; imported lazily so that `import vo.*` does not load torch."""
    from vo.cli import main as cli_main

    return cli_main(argv)
