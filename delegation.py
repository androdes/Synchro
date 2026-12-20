"""Délégation et fusion SQLite transactionnelle sur NVMe avec verrouillage strict des plages."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
import tempfile

from fabrique import RACINE, Projet, publier
from donnees import sources_huggingface


def extraire_recette(config_json):
    cfg = json.loads(config_json)
    sources = cfg[2]
    items = []
    for s in sources:
        ds, cfg_nom, col, poids = s[0], s[1] or "", s[2], s[3]
        ident = f"{ds}:{cfg_nom}:{col}" if cfg_nom else f"{ds}::{col}"
        items.append(f"{ident}={poids}")
    return ", ".join(items)


def preparer_kit(
        projet_src,
        projet_dst,
        mode="relais",
        saut_parallele=400000,
        avec_moteurs=False,
        base=RACINE,
):
    base = Path(base)
    dir_ann = base / "annotations"
    src_sqlite = dir_ann / f"{projet_src}.sqlite"
    if not src_sqlite.is_file():
        raise FileNotFoundError(f"Base source introuvable : {src_sqlite}")

    archive_out = (base.parent / f"kit_{mode}_{projet_dst}.tar.gz").resolve()

    with tempfile.TemporaryDirectory(prefix=".syncro_kit_", dir=base) as tmp_dir:
        tmp = Path(tmp_dir)
        kit_ann = tmp / "corpus_qwen" / "annotations"
        kit_ann.mkdir(parents=True)
        dst_sqlite = kit_ann / f"{projet_dst}.sqlite"

        # 1. Sauvegarde transactionnelle SQLite cohérente
        src_db = sqlite3.connect(src_sqlite.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0)
        dst_db = sqlite3.connect(dst_sqlite)
        try:
            src_db.backup(dst_db)
        finally:
            src_db.close()

        # 2. Allègement du squelette et verrouillage des plages réservées
        with dst_db:
            dst_db.execute('UPDATE docs SET texte="", notes="[]"')
            dst_db.execute(
                "CREATE TABLE IF NOT EXISTS delegation_plage(src INTEGER PRIMARY KEY, debut INT, decalage INT)"
            )
            positions_courantes = dst_db.execute("SELECT src, rang FROM positions").fetchall()

            if mode == "parallele":
                loc_db = sqlite3.connect(src_sqlite, timeout=30.0)
                try:
                    with loc_db:
                        loc_db.execute(
                            "CREATE TABLE IF NOT EXISTS plages_reservees(src INTEGER PRIMARY KEY, rang_max INT)"
                        )
                        for src_id, rang in positions_courantes:
                            nouveau_rang = rang + saut_parallele
                            loc_db.execute(
                                "INSERT OR REPLACE INTO plages_reservees VALUES (?, ?)",
                                (src_id, nouveau_rang),
                            )
                            dst_db.execute("UPDATE positions SET rang = ? WHERE src = ?", (nouveau_rang, src_id))
                            dst_db.execute(
                                "INSERT OR REPLACE INTO delegation_plage VALUES (?, ?, ?)",
                                (src_id, nouveau_rang, saut_parallele),
                            )
                finally:
                    loc_db.close()
            else:
                for src_id, rang in positions_courantes:
                    dst_db.execute(
                        "INSERT OR REPLACE INTO delegation_plage VALUES (?, ?, 0)",
                        (src_id, rang),
                    )
            meta_row = dst_db.execute("SELECT config FROM meta").fetchone()
        dst_db.execute("VACUUM")
        dst_db.close()

        # 3. Sauvegarde de la recette exacte
        if meta_row:
            (tmp / "corpus_qwen" / f"recette_{projet_dst}.txt").write_text(
                extraire_recette(meta_row[0]) + "\n", encoding="utf-8"
            )

        # 4. Copie du tokenizer BPE (et des moteurs uniquement si demandé)
        bpe_src = dir_ann / f"{projet_src}.bpe.json"
        if bpe_src.is_file():
            shutil.copy2(bpe_src, kit_ann / f"{projet_dst}.bpe.json")

        if avec_moteurs:
            moteurs_src = base / "moteurs"
            if moteurs_src.is_dir():
                shutil.copytree(moteurs_src, tmp / "corpus_qwen" / "moteurs")

        # 5. Compression sur NVMe
        with tarfile.open(archive_out, "w:gz") as tar:
            tar.add(tmp / "corpus_qwen", arcname="corpus_qwen")

    taille_mo = archive_out.stat().st_size / (1024 * 1024)
    print(f"Kit [{mode}] créé sur NVMe : {archive_out} ({taille_mo:.1f} Mo)")
    if mode == "parallele":
        print(f"Plafond anti-rattrapage verrouillé sur {projet_src} (+{saut_parallele} lignes/source).")
def fusionner_bases(projet_local, sqlite_distante, seuil=30, exporter=True, base=RACINE):
    base = Path(base)
    local_path = base / "annotations" / f"{projet_local}.sqlite"
    dist_path = Path(sqlite_distante)
    if not local_path.is_file() or not dist_path.is_file():
        raise FileNotFoundError("Base locale ou base distante introuvable.")

    db_loc = sqlite3.connect(local_path, timeout=30.0)
    db_dist = sqlite3.connect(dist_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30.0)

    try:
        meta_loc = db_loc.execute("SELECT config FROM meta").fetchone()[0]
        meta_dist = db_dist.execute("SELECT config FROM meta").fetchone()[0]
        if meta_loc != meta_dist:
            raise ValueError("Configurations incompatibles entre la base locale et la base distante.")

        avant = db_loc.execute("SELECT COUNT(*) FROM docs WHERE texte != ''").fetchone()[0]
        ajoutes = 0

        plages_dist = {}
        if db_dist.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delegation_plage'"
        ).fetchone():
            for src_id, debut, decalage in db_dist.execute(
                    "SELECT src, debut, decalage FROM delegation_plage"
            ):
                plages_dist[src_id] = (debut, decalage)

        curseur = db_dist.execute(
            "SELECT id, src, rang, groupe, texte, notes, score, decision FROM docs WHERE notes != '[]'"
        )
        with db_loc:
            for row in curseur:
                res = db_loc.execute(
                    "INSERT OR IGNORE INTO docs VALUES (?,?,?,?,?,?,?,?)", row
                )
                ajoutes += res.rowcount

            # Une plage reçue en avance reste en attente jusqu'à la fermeture du trou.
            db_loc.execute("CREATE TABLE IF NOT EXISTS plages_recues("
                           "src INTEGER, debut INTEGER, fin INTEGER, PRIMARY KEY(src,debut,fin))")
            for src_id, rang_dist in db_dist.execute("SELECT src, rang FROM positions"):
                actuel = db_loc.execute("SELECT rang FROM positions WHERE src=?", (src_id,)).fetchone()
                rang_loc = actuel[0] if actuel else 0
                debut_dist, _ = plages_dist.get(src_id, (0, 0))
                db_loc.execute("INSERT OR IGNORE INTO plages_recues VALUES(?,?,?)",
                               (src_id, debut_dist, rang_dist))
                fin = rang_loc
                for debut, borne in db_loc.execute(
                        "SELECT debut,fin FROM plages_recues WHERE src=? ORDER BY debut", (src_id,)):
                    if debut > fin:
                        break
                    fin = max(fin, borne)
                if fin > rang_loc:
                    db_loc.execute("INSERT OR REPLACE INTO positions VALUES (?,?)", (src_id, fin))
                    if db_loc.execute("SELECT 1 FROM sqlite_master WHERE name='plages_reservees'").fetchone():
                        db_loc.execute("DELETE FROM plages_reservees WHERE src=? AND rang_max<=?", (src_id,fin))
                db_loc.execute("DELETE FROM plages_recues WHERE src=? AND fin<=?", (src_id,fin))

        apres = db_loc.execute("SELECT COUNT(*) FROM docs WHERE texte != ''").fetchone()[0]
        print(f"Fusion terminée : +{ajoutes} documents intégrés ({apres - avant} retenus avec texte).")

        if exporter:
            cfg = json.loads(meta_loc)
            recette_txt = extraire_recette(meta_loc)
            sources = sources_huggingface(recette_txt)
            c = Projet(
                nom=projet_local,
                modele=cfg[1],
                recette=recette_txt,
                validation=cfg[3],
                segment=cfg[4],
                plafond=cfg[5],
                filtre=cfg[6],
                seuil=seuil,
                export_seul=True,
            )
            resultat = publier(db_loc, c, sources, base)
            print(f"Corpus unifié exporté (seuil={seuil}) : {resultat['dossier']}")
            print(f"Documents retenus : {dict(resultat['documents'])}")
    finally:
        db_dist.close()
        db_loc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Délégation multi-machines sur NVMe pour la Fabrique Syncro.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_relais = sub.add_parser("relais", help="Prépare un kit pour reprendre la suite sur une autre machine")
    p_relais.add_argument("--src", default="corpus_demo")
    p_relais.add_argument("--dst", default="corpus_demo_suite")
    p_relais.add_argument("--avec-moteurs", action="store_true", help="Inclure les 5,9 Go de moteurs locaux")

    p_para = sub.add_parser("parallele", help="Prépare un kit décalé avec plafond anti-rattrapage")
    p_para.add_argument("--src", default="corpus_demo")
    p_para.add_argument("--dst", default="corpus_demo_cloud")
    p_para.add_argument("--saut", type=int, default=400000, help="Décalage de lignes par source")
    p_para.add_argument("--avec-moteurs", action="store_true", help="Inclure les 5,9 Go de moteurs locaux")

    p_fus = sub.add_parser("fusion", help="Fusionne une base distante dans la base locale et réexporte")
    p_fus.add_argument("--local", default="corpus_demo")
    p_fus.add_argument("--distante", required=True, help="Chemin vers le fichier .sqlite récupéré")
    p_fus.add_argument("--seuil", type=int, default=30, help="Seuil de qualité d'origine du projet")
    p_fus.add_argument("--sans-export", action="store_true")

    args = parser.parse_args()
    if args.cmd == "relais":
        preparer_kit(args.src, args.dst, mode="relais", avec_moteurs=args.avec_moteurs)
    elif args.cmd == "parallele":
        preparer_kit(
            args.src, args.dst, mode="parallele", saut_parallele=args.saut, avec_moteurs=args.avec_moteurs
        )
    elif args.cmd == "fusion":
        fusionner_bases(args.local, args.distante, seuil=args.seuil, exporter=not args.sans_export)
