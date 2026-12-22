"""Index statique du moteur. Bibliothèque standard uniquement, sans importer Synchro."""
import argparse
import ast
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
import warnings
import time

ROOT = Path(__file__).resolve().parents[1]


def code(value):
    return "`" + str(value).replace("|", "&#124;").replace("`", "′").replace("\n", " ") + "`"


def expr(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ast.unparse(node)


def calls(tree):
    return sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)), key=lambda n: n.lineno)


def cli(tree):
    assignments = {n.value: ast.unparse(n.targets[0]) for n in ast.walk(tree)
                   if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)}
    owners = {}
    groups = defaultdict(list)
    for call in calls(tree):
        method = call.func.attr
        parent = ast.unparse(call.func.value)
        opts = {k.arg: expr(k.value) for k in call.keywords}
        if method == "add_argument":
            names = [expr(a) for a in call.args]
            if opts.get("action") == "argparse.BooleanOptionalAction":
                names += ["--no-" + name[2:] for name in names if name.startswith("--")]
            details = [k + "=" + code(v) for k, v in opts.items()
                       if k in ("choices", "default", "required", "action", "type", "nargs")]
            help_text = opts.get("help", "").replace("%%", "%").replace("|", "\\|")
            groups[owners.get(parent, "")].append(
                f"| {', '.join(map(code, names))} | {' · '.join(details)} | {help_text} |")
        elif method in ("add_parser", "add_mutually_exclusive_group", "add_argument_group"):
            name = owners.get(parent, "")
            if method == "add_parser":
                name = expr(call.args[0])
                if "aliases" in opts:
                    name += " · alias " + opts["aliases"]
                groups[name]
            owners[assignments.get(call, ast.unparse(call))] = name
    return groups


def profiles(tree, js):
    # Les familles construites par boucle partagent la première colonne de chaque tuple.
    names = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("presets"):
            continue
        tables = {ast.unparse(n.targets[0]): n.value for n in fn.body if isinstance(n, ast.Assign)}
        for n in ast.walk(fn):
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Dict):
                names.update(k.value for k in n.value.keys if isinstance(k, ast.Constant))
            if not isinstance(n, (ast.For, ast.comprehension)):
                continue
            table = tables.get(ast.unparse(n.iter), n.iter)
            if not isinstance(table, (ast.List, ast.Tuple)) or not isinstance(n.target, ast.Tuple):
                continue
            keys = [a.elts[0].value for a in table.elts if isinstance(a, ast.Tuple)
                    and isinstance(a.elts[0], ast.Constant)]
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Subscript) and ast.unparse(sub.value) in ("presets", "catalogue"):
                    pattern = sub.slice
                elif isinstance(sub, ast.DictComp):
                    pattern = sub.key
                else:
                    continue
                if isinstance(pattern, ast.JoinedStr):
                    template = expr(pattern)[2:-1]
                    names.update(template.replace("{" + n.target.elts[0].id + "}", str(k)) for k in keys)
    names.update(re.findall(r"\bliste\.(\w+)\s*=\s*\{", js))
    names.update(re.findall(r"\bregler\(([A-Z_]+)\)", js))
    return sorted(names)


class Controls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.view = "commun"
        self.controls = defaultdict(dict)
        self.sections = []
        self.select = None
        self.options = defaultdict(list)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "section":
            self.sections.append(self.view)
            if "view" in a.get("class", "").split():
                self.view = a["id"]
        if tag in ("input", "select", "textarea", "button"):
            name = a.get("name") or a.get("id") or next(
                (k+"="+str(v) for k, v in attrs if k.startswith("data-")), None)
            if name:
                self.controls[self.view][name] = tag
            if tag == "select":
                self.select = name
        if tag == "option" and self.select and a.get("value"):
            self.options[self.select].append(a["value"])

    def handle_endtag(self, tag):
        if tag == "select":
            self.select = None
        if tag == "section" and self.sections:
            self.view = self.sections.pop()


def generate(root=ROOT):
    trees = {}
    for path in sorted([*root.glob("*.py"), *root.glob("ollama_local/*.py")]):
        if not path.name.startswith("test_"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                trees[path.relative_to(root).as_posix()] = ast.parse(path.read_text(encoding="utf-8"), str(path))
    controls = Controls()
    controls.feed((root/"studio_web/index.html").read_text(encoding="utf-8"))
    # Controls created by the bilingual skills panels at runtime.
    skills = (root/"studio_web/competences.js").read_text(encoding="utf-8")
    for tag, key in re.findall(r'<(button|select) [^>]*?id="(skill-[a-z-]+)', skills):
        if key=="skill-pick-":
            controls.controls["audit"].update({key+str(i):tag for i in range(2)})
        else:
            controls.controls["run" if key=="skill-freq" else "chat"][key]=tag
    js = "\n".join(f.read_text(encoding="utf-8") for f in sorted((root/"studio_web").glob("*.js")))
    relay = (root/"studio_web/collab.js").read_text(encoding="utf-8")
    fields = controls.controls["collab"]
    for tag, key in re.findall(r'<(input|select) [^>]*?id="(relay-[a-z-]+)"',relay):
        fields[key] = tag
    for key in re.findall(r"\['([a-z]+)',t\(",relay):
        fields["relay-"+key] = "input"
    for action in re.findall(r"bouton\('([a-z]+)'",relay)+["replace","pause","resume"]:
        fields["data-relay="+action] = "button"
    commands, routes, models, modules = [], [], [], []
    legacy = [k.value for n in trees["profils.py"].body if isinstance(n, ast.Assign)
              and expr(n.targets[0]) == "PROFILS" and isinstance(n.value, ast.Dict)
              for k in n.value.keys if isinstance(k, ast.Constant)]
    for file, tree in trees.items():
        link = f"[{file}]({file})"
        for command, rows in cli(tree).items():
            commands.extend([f"### {code('python ' + file + (' ' + command if command else ''))}", "",
                             "| Argument | Déclaration | Aide |", "|---|---|---|", *rows, ""])
        bases = {"BaseModel"}
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and bases.intersection(map(expr, n.bases)):
                bases.add(n.name)
                models.extend([f"### {n.name} · {link}", "", "Hérite de " + ", ".join(map(expr, n.bases)), ""])
                for field in n.body:
                    if isinstance(field, ast.AnnAssign):
                        models.append("- " + code(ast.unparse(field)).replace("&#124;", "|"))
                models.append("")
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if file == "worker.py" and n.name in ("do_GET", "do_POST", "traiter"):
                    method = "GET" if n.name == "do_GET" else "POST"
                    for check in ast.walk(n):
                        if isinstance(check, ast.Compare) and expr(check.left) in ("self.path", "action"):
                            for url in check.comparators:
                                if isinstance(url, ast.Constant) and str(url.value).startswith("/"):
                                    routes.append(f"| {method} | {code(url.value)} | {link} · {code(n.name)} |")
                for d in n.decorator_list:
                    if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.args and d.func.attr in (
                            "get", "post", "put", "patch", "delete", "websocket", "api_route"):
                        routes.append(f"| {d.func.attr.upper()} | {code(expr(d.args[0]))} | {link} · {code(n.name)} |")
        symbols = [code(n.name) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                   and not n.name.startswith("_")]
        doc = (ast.get_docstring(tree) or "").splitlines()
        modules.append(f"- **{link}** " + (doc[0] if doc else ""))
        if symbols:
            modules.append("  - " + ", ".join(symbols))
    out = ["# Synchro · catalogue des capacités", "",
           "Généré par [tools/capabilities.py](tools/capabilities.py). Modifier les sources puis exécuter `python3 tools/capabilities.py`.", "",
           "[Architecture et compatibilités](ARCHITECTURE.md) · [Fiche de modèle](MODEL_CARD.md) · [Consignes agents](AGENTS.md)", "",
           "Inventaire statique des déclarations. Les options peuvent être conditionnelles. Les valeurs calculées, les contrôles créés à l’exécution et les restrictions matérielles demandent une vérification dans le moteur. Aucun checkpoint local n’est inspecté.", "",
           "## Profils du Studio", "", "Identifiants repérés dans [studio.py](studio.py) et [les scripts du Studio](studio_web/). Le Studio complète le catalogue de `GET /api/presets` côté navigateur.", "",
           ", ".join(map(code, profiles(trees["studio.py"], js))), "",
           "Profils de [profils.py](profils.py) · " + ", ".join(map(code, legacy)), "",
           "## Commandes", "", "Les chemins et constantes symboliques sont résolus à l’exécution. Consulter aussi [config.py](config.py) et l’aide de chaque sous-commande.", "",
           *commands, "## API HTTP", "", "Les routes appartiennent à différents serveurs. Le protocole des workers est défini dans [worker.py](worker.py).", "",
           "| Méthode | Route | Définition |", "|---|---|---|", *routes, "",
           "## Schémas de requête", "", "Champs déclarés par classe. Consulter aussi la classe parente et les validateurs.", "", *models,
           "## Studio", "", "Commandes de [index.html](studio_web/index.html) et contrôles dynamiques des compétences et de Relay, regroupés par vue.", ""]
    for view, fields in controls.controls.items():
        out.extend([f"### {view}", ""])
        for tag in ("input", "select", "textarea", "button"):
            keys = [k for k, t in fields.items() if t == tag]
            if tag == "select":
                for key in keys:
                    values = ", ".join(map(code, controls.options[key])) or "voir Studio"
                    out.append(f"- Menu {code(key)} · {values}")
            elif keys:
                out.append(f"- {tag} · " + ", ".join(map(code, keys)))
        out.append("")
    out.extend(["## Modules et symboles publics", "", *modules])
    return "\n".join(out).rstrip()+"\n"


def actualiser(root=ROOT, *, check=False):
    target = root/"CAPABILITIES.md"
    content = generate(root).encode()
    if target.is_file() and target.read_bytes() == content:
        return False
    if check:
        sys.exit("CAPABILITIES.md à régénérer avec python3 tools/capabilities.py")
    tmp = target.with_suffix(".md.tmp")
    tmp.write_bytes(content)
    tmp.replace(target)
    return True


def surveiller(root=ROOT):
    precedent = None
    while True:
        try:
            fichiers = [*root.glob("*.py"), *root.glob("ollama_local/*.py"),
                        *root.glob("studio_web/*.js"), root/"studio_web/index.html"]
            etat = {f: f.stat().st_mtime_ns for f in fichiers if not f.name.startswith("test_")}
            if etat != precedent:
                if actualiser(root):
                    print("CAPABILITIES.md actualisé.", flush=True)
                precedent = etat
        except (OSError, SyntaxError, UnicodeError, KeyError) as exc:
            print(f"Sources incomplètes, nouvelle tentative dans une seconde · {exc}", file=sys.stderr)
        time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Signaler un catalogue absent ou périmé sans écrire")
    mode.add_argument("--watch", action="store_true", help="Actualiser le catalogue pendant le développement")
    args = parser.parse_args()
    if args.watch:
        try:
            surveiller()
        except KeyboardInterrupt:
            pass
    else:
        actualiser(check=args.check)
