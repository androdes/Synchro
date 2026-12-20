"""Contrastes fixes pour le banc d’essai, séparés du flux d’entraînement."""
import torch


def contrastes():
    for nom, texte, a, b, x, y in (
        ("Français", "Le carton contient {}. On y trouve donc", "un livre", "une lampe", " un livre", " une lampe"),
        ("Anglais", "The door is {}. It is", "open", "closed", " open", " closed"),
        ("Espagnol", "En la caja hay {}. Dentro está", "un libro", "una llave", " el libro", " la llave"),
        ("Allemand", "Im Glas ist {}. Ich trinke", "Wasser", "Milch", " Wasser", " Milch"),
        ("Italien", "Ho preso {}. Ora ho", "una mela", "un libro", " una mela", " un libro"),
        ("Portugais", "A cor da parede é {}. A parede é", "azul", "verde", " azul", " verde"),
        ("Chinois", "盒子里有{}。里面是", "苹果", "香蕉", "苹果", "香蕉"),
        ("Arabe", "لون الباب {}. الباب", "أحمر", "أزرق", " أحمر", " أزرق"),
        ("Russe", "В сумке {}. Внутри лежит", "книга", "ручка", " книга", " ручка"),
        ("Japonais", "箱の中には{}があります。中身は", "本", "時計", "本", "時計"),
        ("Mathématiques", "Douze {} trois donne", "moins", "plus", " neuf", " quinze"),
        ("Sciences", "À pression normale, l’eau pure à {} °C est", "-10", "20", " solide", " liquide"),
        ("Logique", "Tous les cubes sont bleus. Cet objet est {}. Est-il forcément bleu ?", "un cube", "une sphère", " Oui", " Non"),
        ("Dialogue", "Human: Réponds uniquement par le mot {}.\nAssistant:", "lune", "soleil", " lune", " soleil"),
        ("JSON", 'La valeur booléenne {} en JSON est', "vraie", "fausse", " true", " false"),
        ("XML", "<{}>42</", "prix", "total", "prix>", "total>"),
        ("Markdown", "Écris un titre Markdown de niveau {}. Préfixe :", "un", "deux", " #", " ##"),
        ("Expressions régulières", "Does the pattern ^[0-9]+$ match {}?", "123", "abc", " Yes", " No"),
        ("SQL", "SELECT COUNT(*) FROM (VALUES (1),(2)) AS t(x) WHERE x > {}; -- result:", "0", "1", " 2", " 1"),
        ("HTML", "<{}>Titre</", "h1", "h2", "h1>", "h2>"),
        ("CSS", "/* set the text color to {} */ p {{ color:", "red", "blue", " red", " blue"),
        ("Débogage", "def f(x): return x + {}\nassert f(2) == 4\n# assertion", "2", "3", " passes", " fails"),
    ):
        yield nom, texte.format(a), x, y
        yield nom, texte.format(b), y, x
    for nom, expr in (
        ("Python","print(3 {} 2)"), ("JavaScript","console.log(3 {} 2);"),
        ("TypeScript","const n: number = 3 {} 2; console.log(n);"),
        ("Java","System.out.println(3 {} 2);"), ("C",'printf("%d", 3 {} 2);'),
        ("C++","std::cout << (3 {} 2);"), ("C#","Console.WriteLine(3 {} 2);"),
        ("Go","fmt.Println(3 {} 2)"), ("Rust",'println!("{{}}", 3 {} 2);'),
        ("PHP","<?php echo 3 {} 2; ?>"), ("Shell","echo $((3 {} 2))"),
        ("PowerShell","Write-Output (3 {} 2)"), ("Kotlin","println(3 {} 2)"),
        ("CUDA","__device__ int f() {{ return 3 {} 2; }}"),
    ):
        for op, a, b in (("+"," 5"," 1"),("-"," 1"," 5")):
            yield nom, nom+"\n"+expr.format(op)+"\nResult:", a, b


@torch.inference_mode()
def mesurer(model, tok, job, groupe="tous"):
    from config import BOS, UNK
    from collectif import EXCLUS

    model.eval()
    resultats = []
    for nom, amorce, oui, non in contrastes():
        if groupe not in ("tous",nom):
            continue
        job["progression"] = nom
        prefixe = [BOS]+tok.encode(amorce,add_special_tokens=False).ids
        fins = [tok.encode(t,add_special_tokens=False).ids for t in (oui,non)]
        if any(not f or UNK in prefixe+f or len(prefixe)+len(f)-1>model.contexte for f in fins):
            continue
        scores, charges = [], []
        for j, fin in enumerate(fins):
            x = torch.tensor([prefixe+fin],device=model.token.weight.device)
            ctx = h = model.entree(x[:,:-1])
            valeurs = []
            for i in range(model.nb_etages):
                routeurs = model.routeurs(i) if not j else []
                r = routeurs[-1] if routeurs else None
                if r is not None:
                    ancien = r.observe,r.routes
                    r.observe = True
                try:
                    h = model.executer_etage(i,h,ctx)
                    if not j:
                        # Une seule lecture du préfixe, sans BOS ni réponse proposée.
                        charges.append(torch.bincount(r.routes[0,1:len(prefixe)].flatten(),
                                                       minlength=len(r.experts)).tolist() if r is not None else [])
                finally:
                    if r is not None:
                        r.observe,r.routes = ancien
                logits = model.projeter_vocab(i,h[:,-len(fin):]).float()
                logits[...,list(EXCLUS)] = -torch.inf
                valeurs.append(float(logits.log_softmax(-1).gather(2,x[:,-len(fin):,None]).sum()))
            scores.append(valeurs)
        resultats.append(dict(nom=nom,amorce=amorce,attendu=oui,alternative=non,charges=charges,
                              marges=[a-b for a,b in zip(*scores)]))
    return resultats
