import subprocess as sp

base = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/"


def get(u, limit=18000000):
    return sp.check_output(
        [
            "curl",
            "-q",
            "--compressed",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-filesize",
            str(limit),
            "--max-time",
            "40",
            "--retry",
            "1",
            u,
        ],
        timeout=95,
    )
