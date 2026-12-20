"""FR dialogue v1. A response preference must flip with the context."""
import math
import torch
from config import BOS, UNK

# Each item contains two prompts and the two answers to swap.
PAIRES = {
    "intention": [
        ("Bonne soirée, à la prochaine.", "Bonjour, tu es disponible ?", " À bientôt !", " Oui, je suis là."),
        ("Je voudrais connaître ton nom.", "Je voudrais connaître la capitale du Japon.", " Je m’appelle Synchro.", " Tokyo."),
        ("Traduis « soleil » en anglais.", "Traduis « pluie » en anglais.", " Sun.", " Rain."),
        ("Quel bruit fait le chien ?", "Quel bruit fait le chat ?", " Il aboie.", " Il miaule."),
    ],
    "rappel": [
        ("Mon train part de Tours. De quelle ville part-il ?", "Mon train part de Lille. De quelle ville part-il ?", " De Tours.", " De Lille."),
        ("Lina a la clé et Tom a le sac. Qui a la clé ?", "Tom a la clé et Lina a le sac. Qui a la clé ?", " Lina.", " Tom."),
        ("Mon billet est vert. De quelle couleur est le billet ?", "Mon billet est noir. De quelle couleur est le billet ?", " Vert.", " Noir."),
        ("Où ai-je posé mon chapeau ?", "Je pose mon chapeau sur le banc. Où ai-je posé mon chapeau ?", " Je ne sais pas.", " Sur le banc."),
    ],
    "relance": [
        ("Mon chat se nomme Plume.", "Mon chat se nomme Moka.", " Plume.", " Moka.", "Comment s’appelle mon chat ?"),
        ("Je pars mercredi, enfin non, vendredi.", "Je pars vendredi, enfin non, mercredi.", " Vendredi.", " Mercredi.", "Quel est mon jour de départ ?"),
        ("Le colis est pour Salomé.", "Le colis est pour Hugo.", " Salomé.", " Hugo.", "Qui doit le recevoir ?"),
        ("Le code était neuf. Il devient sept.", "Le code était sept. Il devient neuf.", " Sept.", " Neuf.", "Quel est le nouveau code ?"),
    ],
}


def preparer(tok, contexte):
    tests = []
    for domaine, paires in PAIRES.items():
        for q1, q2, a1, a2, *suite in paires:
            fin = ("\n\nAssistant: D’accord.\n\nHuman: " + suite[0] if suite else "") + "\n\nAssistant:"
            questions = [[BOS] + tok.encode("\n\nHuman: " + q + fin, add_special_tokens=False).ids for q in (q1,q2)]
            reponses = [tok.encode(a, add_special_tokens=False).ids for a in (a1,a2)]
            if questions[0] == questions[1] or reponses[0] == reponses[1]:
                continue
            if any(not x or UNK in x for x in questions + reponses):
                continue
            if max(map(len,questions)) + max(map(len,reponses)) - 1 <= contexte:
                tests.append((domaine,questions,reponses))
    return tests


@torch.inference_mode()
def mesurer(model, tests):
    device = model.token.weight.device
    bilan = {k:[0,0] for k in PAIRES}
    training = model.training
    try:
        model.eval()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for domaine, questions, reponses in tests:
                scores = []
                for q in questions:
                    for a in reponses:
                        ids = torch.tensor([q+a],device=device)
                        h = direct = model.entree(ids[:,:-1])
                        for i in range(model.nb_etages):
                            h = model.executer_etage(i,h,direct)
                        logits = model.projeter_vocab(i,h[:,-len(a):]).float()
                        scores.append(torch.nn.functional.cross_entropy(logits[0], ids[0,-len(a):]))
                x,y,z,w = torch.stack(scores).tolist()
                if all(math.isfinite(v) for v in (x,y,z,w)):
                    bilan[domaine][1] += 1
                    bilan[domaine][0] += int(x < y and w < z)
    finally:
        model.train(training)
    return dict(version="dialogue-fr-1", domaines=bilan, reussites=sum(v[0] for v in bilan.values()),
                evaluees=sum(v[1] for v in bilan.values()), total=sum(map(len,PAIRES.values())))


@torch.inference_mode()
def generer_controles(model, tok):
    """Greedy short answers, no sampling or judge. Only fixed public prompts."""
    from config import EOS, PAD
    import re
    exemples = [
        ("Bonjour ! Tu es là ?", r"bonjour|salut|oui|présent|là"),
        ("Quel est ton nom ?", "synchro|syncro"),
        ("Mon lapin s’appelle Biscotte. Comment s’appelle mon lapin ?", "biscotte"),
        ("Je loge à Rouen.\n\nAssistant: D’accord.\n\nHuman: Dans quelle ville suis-je ?", "rouen"),
    ]
    resultat = []
    device = model.token.weight.device
    training = model.training
    try:
        model.eval()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for texte, attendu in exemples:
                prefixe = "\n\nHuman: " + texte + "\n\nAssistant:"
                ids = [BOS] + tok.encode(prefixe, add_special_tokens=False).ids
                if UNK in ids or len(ids)+11 > model.contexte:
                    continue
                reponse = []
                for _ in range(12):
                    logits = model(torch.tensor([ids+reponse], device=device), dernier_jeton=True)[0,-1].float()
                    if not torch.isfinite(logits).all():
                        break
                    logits[[PAD,BOS,UNK]] = -torch.inf
                    token = logits.argmax().item()
                    if token == EOS:
                        break
                    reponse.append(token)
                extrait = tok.decode(reponse).strip()
                resultat.append(dict(question=texte, texte=extrait,
                    indice=bool(re.search(r"\b(?:"+attendu+r")\b", extrait, re.I))))
    finally:
        model.train(training)
    return resultat
