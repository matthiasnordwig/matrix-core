"""Gegenprobe der von Matrix erzeugten Nachweise mit dem offiziellen OpenTimestamps-Client (opentimestamps-client 0.8.0,
python-opentimestamps 0.5). Aufgerufen von `gegenprobe_tests.rs` mit dem Python des venv, in dem der Client liegt:

    python -I ots_gegenprobe.py <ordner>

Der Ordner enthält `manifest.json` ({"headers": {Höhe: Kopf-Hex}, "files": [{"ots", "expect", "height", "digest"?}],
"trees": [{"leaves": [Hex], "root": Hex}]}) und die Dateien. Je `.ots`: Lesen und Zurückschreiben (gleiche Bytes),
`ots info`, `ots verify` (Ziel = Dateiname ohne `.ots`, der Client vergleicht dessen SHA-256; mit `digest` stattdessen
`-d <digest>`, für Nachweise, deren Datei nicht dabei ist; mit `verify` genau diese Argumente, im Ordner ausgeführt, wie
der Befehl aus dem Paket sie der Shell übergibt) gegen einen nachgebildeten
Bitcoin-Knoten mit den drei Abfragen aus AP0/R4 (`getblockcount`, `getblockhash`, `getblockheader`), im Prozess statt
als JSON-RPC-Dienst, weil lokale Sockets in der Sandbox gesperrt sind. `ots upgrade` (das in `verify` steckt) ist
abgeschaltet: kein Netz. Je Baum: `make_merkle_tree` des Clients über die Blätter. Ausgabe: JSON auf stdout.
"""
import contextlib
import hashlib
import io
import json
import logging
import os
import sys
from pathlib import Path

import bitcoin.rpc
from bitcoin.core import CBlockHeader

ordner = Path(sys.argv[1])
manifest = json.loads((ordner / "manifest.json").read_text())
koepfe = {int(h): bytes.fromhex(x) for h, x in manifest["headers"].items()}
nach_hash = {hashlib.sha256(hashlib.sha256(k).digest()).digest(): k for k in koepfe.values()}
abfragen = []


class Knoten:
    """Nachgebildeter Bitcoin-Knoten: nur die drei Abfragen, die `ots verify` stellt."""

    def __init__(self, *a, **k):
        pass

    def getblockcount(self):
        abfragen.append("getblockcount")
        return max(koepfe, default=0) + 20

    def getblockhash(self, h):
        abfragen.append("getblockhash")
        if h not in koepfe:
            raise IndexError(h)
        return hashlib.sha256(hashlib.sha256(koepfe[h]).digest()).digest()

    def getblockheader(self, bh, verbose=False):
        abfragen.append("getblockheader")
        return CBlockHeader.deserialize(nach_hash[bh])


bitcoin.rpc.Proxy = Knoten
import otsclient.args  # noqa: E402
import otsclient.cmds  # noqa: E402
from opentimestamps.core.serialize import BytesDeserializationContext, BytesSerializationContext  # noqa: E402
from opentimestamps.core.timestamp import DetachedTimestampFile, Timestamp, make_merkle_tree  # noqa: E402

otsclient.cmds.upgrade_timestamp = lambda timestamp, args: False


class Sammler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.zeilen = []

    def emit(self, record):
        self.zeilen.append(record.getMessage())


sammler = Sammler()
logging.getLogger().addHandler(sammler)
logging.getLogger().setLevel(logging.INFO)


def befehl(argv):
    """Ein `ots`-Befehl; (Exit-Code, Ausgabe, Protokollzeilen)."""
    sammler.zeilen = []
    out = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out):
        try:
            a = otsclient.args.parse_ots_args(argv)
            a.cmd_func(a)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        except Exception as e:  # noqa: BLE001 — jede Ausnahme ist ein Befund
            code = 99
            sammler.zeilen.append(f"Ausnahme: {e!r}")
    return code, out.getvalue(), list(sammler.zeilen)


ergebnis = {"files": [], "trees": []}
for f in manifest["files"]:
    pfad = ordner / f["ots"]
    roh = pfad.read_bytes()
    try:
        d = DetachedTimestampFile.deserialize(BytesDeserializationContext(roh))
        ctx = BytesSerializationContext()
        d.serialize(ctx)
        rundlauf = ctx.getbytes() == roh
    except Exception as e:  # noqa: BLE001
        rundlauf = f"Ausnahme: {e!r}"
    info_code, info_out, _ = befehl(["info", str(pfad)])
    if f.get("verify"):
        vorher = os.getcwd()
        os.chdir(ordner)
        try:
            verify_code, _, zeilen = befehl(["verify", *f["verify"]])
        finally:
            os.chdir(vorher)
    else:
        ziel = ["-d", f["digest"]] if f.get("digest") else []
        verify_code, _, zeilen = befehl(["verify", *ziel, str(pfad)])
    erfolg = [z for z in zeilen if z.startswith("Success! Bitcoin block")]
    ergebnis["files"].append({"ots": f["ots"], "rundlauf": rundlauf, "info": info_code == 0 and "File sha256 hash" in info_out,
                              "verify_code": verify_code, "erfolg": erfolg, "zeilen": zeilen[-3:]})
for t in manifest["trees"]:
    wurzel = make_merkle_tree([Timestamp(bytes.fromhex(x)) for x in t["leaves"]])
    ergebnis["trees"].append(wurzel.msg.hex() == t["root"])
ergebnis["abfragen"] = sorted(set(abfragen))
print(json.dumps(ergebnis))
