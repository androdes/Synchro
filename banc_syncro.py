"""Microbenchmark local sur poids neufs et sonde de rappel sur checkpoint."""
import argparse
import gc
import time
from pathlib import Path
from types import SimpleNamespace
import torch

from modele import Modele
from optimiseurs import optimiser


def mesurer(moteur, groupe, pas, device, adam8bit=False):
    gc.collect()
    if device.type=="cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(123)
    model = Modele(8192,256,width=192,layers=8,etages=4,experts=8,top_k=2,
                   attention_config=dict(groupe=groupe)).to(device)
    args = SimpleNamespace(moteur=moteur,adam8bit=adam8bit,liberer=True,lr=1e-4)
    opt = optimiser(model,model.parameters(),device,args,False)
    x = torch.randint(0,8192,(4,257),device=device)
    def synchro():
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    for i in range(pas+5):
        if i==5:
            synchro()
            t = time.perf_counter()
        with torch.autocast(device.type,dtype=torch.bfloat16):
            logits = model(x[:,:-1])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].flatten())
        loss.backward()
        opt.step()
        del logits
    synchro()
    debit = pas*1024/(time.perf_counter()-t)
    pic = torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else 0
    print(f"{moteur} tri={groupe} Adam8={adam8bit} · {debit:.0f} tok/s · {pic:.1f} Mio CUDA · perte finale {loss.item():.4f}",flush=True)


def rappel(base, longueur, device):
    from evaluation import charger_inference, mode_modele
    from modeling_syncro import iterer_jetons
    from config import BOS
    m,t,_ = charger_inference(base,mode_modele(base),device)
    if longueur>m.contexte:
        raise ValueError("Le palier dépasse le contexte du checkpoint.")
    def encoder(s):
        return t.encode(s,add_special_tokens=False).ids
    fond = encoder(" Les sentiers traversent la forêt et rejoignent le village.")
    question = encoder("\nQuel est le code du coffre ? Le code du coffre est")
    mesures=[]
    for i, fraction in enumerate((.05,.5,.95)):
        code = str(37162+113*i)
        cle = encoder(f" Le code du coffre est {code}.")
        n = longueur-len(cle)-len(question)-1
        if n<1:
            raise ValueError("Contexte trop court.")
        texte = (fond*(1+n//len(fond)))[:n]
        p = int(fraction*n)
        ids = [BOS]+texte[:p]+cle+texte[p:]+question
        suite = list(iterer_jetons(m,ids,12,0.,123))
        reponse = t.decode(suite)
        mesures.append(dict(position=round(fraction*100),ok=code in reponse))
        print(f"Position {fraction:.0%} · attendu {code} · rappel {code in reponse} · {reponse!r}",flush=True)

    return mesures

def million(device):
    """Test de plomberie uniquement, sur séquence synthétique et poids aléatoires."""
    from modeling_syncro import iterer_jetons
    torch.manual_seed(42)
    taille = 1_048_576
    config = dict(kv_heads=1, fenetres=[512,1024], distantes=[0,2], page=512, bits=4, facteur=32)
    m = Modele(64, taille, width=64, layers=2, etages=2, attention_config=config)
    m.eval().bfloat16().to(device)
    ids = [1]+[6]*(taille-1)
    debut = time.perf_counter()
    jetons = list(iterer_jetons(m,ids,2,0.,123))
    print(f"{taille} tokens synthétiques · {len(jetons)} générés · {time.perf_counter()-debut:.2f} s")
    if device.type=="cuda":
        print(f"Pic PyTorch {torch.cuda.max_memory_allocated(device)/2**20:.1f} Mio")
    print("Poids aléatoires. Ce test ne mesure ni le rappel ni la qualité.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--million", action="store_true", help="Test synthétique de préremplissage à 1 M")
    mode.add_argument("--base",type=Path,help="Checkpoint pour tester le rappel au lieu du microbenchmark")
    cli.add_argument("--longueur",type=int,default=2048)
    cli.add_argument("--pas",type=int,default=20)
    cli.add_argument("--adam8bit",action="store_true")
    args=cli.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.million:
        million(device)
    elif args.base:
        rappel(args.base,args.longueur,device)
    else:
        print(torch.cuda.get_device_name() if device.type=="cuda" else "CPU")
        for moteur in ("adamw","lion8","lion4","hybride8","hybride4","hybride-adafactor"):
            for groupe in (False,True):
                mesurer(moteur,groupe,args.pas,device,args.adam8bit and not moteur.startswith("lion"))
