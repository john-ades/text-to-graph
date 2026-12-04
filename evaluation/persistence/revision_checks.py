"""Check raw ingestion layouts and durability across a disposable Homebrew server restart."""

import json
import os
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable
from pruning import public_checks

from text_to_graph.encoders import encoders
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import Store, configured_store


def restart_check(version=3):
    dist = (
        Path(subprocess.check_output(["brew", "--prefix", "neo4j"], text=True).strip())
        / "libexec"
    )
    java = (
        Path(
            subprocess.check_output(
                ["brew", "--prefix", "openjdk@21"], text=True
            ).strip()
        )
        / "libexec/openjdk.jdk/Contents/Home"
    )
    with tempfile.TemporaryDirectory(prefix="ttg-revision-check-") as directory:
        root = Path(directory)
        for name in ("bin", "licenses", "lib", "web", "products"):
            (root / name).symlink_to(dist / name, target_is_directory=True)
        conf = root / "conf"
        conf.mkdir()
        for name in ("server-logs.xml", "user-logs.xml"):
            (conf / name).write_bytes((dist / "conf" / name).read_bytes())
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        (conf / "neo4j.conf").write_text(f"""server.default_listen_address=127.0.0.1
server.bolt.listen_address=127.0.0.1:{port}
server.bolt.advertised_address=127.0.0.1:{port}
server.http.enabled=false
server.https.enabled=false
server.memory.heap.initial_size=128m
server.memory.heap.max_size=384m
server.memory.pagecache.size=64m
dbms.security.auth_enabled=true
""")
        env = {
            **os.environ,
            "NEO4J_HOME": str(root),
            "NEO4J_CONF": str(conf),
            "JAVA_HOME": str(java),
        }
        pw = secrets.token_urlsafe(30)
        subprocess.run(
            [root / "bin/neo4j-admin", "dbms", "set-initial-password", pw],
            env=env,
            stdout=subprocess.DEVNULL,
            check=True,
        )

        def control(arg):
            subprocess.run(
                [root / "bin/neo4j", arg],
                env=env,
                stdout=subprocess.DEVNULL,
                check=True,
            )

        def connect():
            driver = GraphDatabase.driver(
                f"bolt://127.0.0.1:{port}", auth=("neo4j", pw)
            )
            for _ in range(120):
                try:
                    driver.verify_connectivity()
                    break
                except ServiceUnavailable:
                    time.sleep(0.5)
            s = Store(driver)
            s.resolver_version = version
            s.setup()
            return s

        col = "eval-revision-restart-" + uuid4().hex
        control("start")
        try:
            store = connect()
            texts = [
                "A cup hit a bowl.",
                "It cracked.",
                "Only the cup cracked.",
                "Only the bowl cracked.",
                "Correction: only the bowl cracked.",
            ]

            def submit(i):
                return ingest_passage(
                    store, texts[i], "story", i, col, models=encoders()
                )["delta_ids"][0]

            def read():
                with store.session() as session:
                    return session.execute_read(store.read, target)

            submit(0)
            target = submit(1)
            submit(2)
            witness = submit(3)
            before = read()
            with store.session() as session:
                before_claims = session.execute_read(store.read, target, 2)
                witness_before = session.execute_read(store.read, witness)
            assert before["mentions"][0]["resolution"]["state"] == "disputed"
            store.driver.close()
            control("stop")
            control("start")
            store = connect()
            assert read() == before
            with store.session() as session:
                assert before_claims == session.execute_read(store.read, target, 2)
                assert witness_before == session.execute_read(store.read, witness)
                if version == 4:
                    assert witness_before["claims"]
            correction = submit(4)
            assert submit(4) == correction
            states = [r["state"] for r in read()["mentions"][0]["decisions"]]
            assert states == ["pending", "resolved", "disputed", "resolved"]
            store.driver.close()
        finally:
            control("stop")
        return {
            "collection": col,
            "original": target,
            "equal_after_restart": True,
            "states": states,
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--version", type=int, choices=(3, 4), default=3)
    args = p.parse_args()
    store = configured_store()
    store.resolver_version = args.version
    (args.directory / "public.json").write_text(
        json.dumps(public_checks(store, encoders()), indent=2) + "\n"
    )
    (args.directory / "restart.log").write_text(
        json.dumps(restart_check(args.version)) + "\n"
    )
