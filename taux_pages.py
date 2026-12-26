"""Calendrier en pas globaux pour AdamW et Lion paginé."""
import math

DEFAUTS = dict(lr_plan="auto", lr_chauffe=-1, lr_fin=.25, lr_patience=4,
               lr_reduction=.5, lr_lion=1., lr_routeur=.5)


def options(args):
    return {k:getattr(args,k,v) for k,v in DEFAUTS.items()}


class Calendrier:
    def __init__(self,c,pas,ancien=None):
        self.base = c["lr"]
        self.phase = [c.get("actif",-1),bool(c.get("sft")),bool(c.get("couture")),c.get("segment")]
        self.plan = c.get("lr_plan","fixe")
        if self.plan=="auto":
            self.plan = ("fixe" if pas and ancien is None and not c.get("nouvelle_phase")
                         else "cosinus" if c.get("segment") else "plateau")
        self.debut = pas
        self.duree = max(1,c.get("budget_phase",1))
        self.fin = c.get("lr_fin",.25)
        self.patience = c.get("lr_patience",4)
        self.reduction = c.get("lr_reduction",.5)
        self.lion = c.get("lr_lion",1.)
        self.routeur = c.get("lr_routeur",1. if self.plan=="fixe" else .5)
        chauffe = c.get("lr_chauffe",-1)
        if not (self.plan in ("fixe","cosinus","plateau") and 0<self.fin<=1 and
                0<self.reduction<1 and 0<self.lion<=4 and 0<self.routeur<=4 and
                self.patience>=2 and chauffe>=-1 and math.isfinite(self.base) and self.base>0):
            raise ValueError("Calendrier LR paginé invalide.")
        self.chauffe = min(max(1,self.duree-1),max(1,min(500,(self.duree+10)//20)) if chauffe<0 else chauffe)
        self.meilleur = self.temoin = None
        self.stagnation = self.baisses = 0
        self.facteur = 1.
        self.plafond = self.base
        if ancien and ancien["phase"]==self.phase and not c.get("nouvelle_phase"):
            if c.get("lr_plan")=="auto" and ancien["plan"]=="fixe":
                self.plan="fixe"
                self.routeur=ancien["routeur"]
            if self.plan==ancien["plan"] and self.base==ancien["base"]:
                # Une extension conserve le calendrier initial et son plancher.
                for k in ("debut","duree","chauffe","fin","plafond","meilleur","temoin",
                          "stagnation","baisses","facteur"):
                    setattr(self,k,ancien[k])
            elif self.plan!="fixe":
                self.plafond=min(self.base,ancien["dernier"])
                self.chauffe=0
        elif pas and not c.get("nouvelle_phase") and not ancien:
            self.chauffe=0
            if c.get("lr_plan","auto")=="auto":
                self.routeur=self.lion=1.
        if self.plan=="fixe":
            self.chauffe=0
        if c.get("segment") and self.plan=="plateau":
            self.plan="cosinus"
        self.dernier=self.taux(max(pas,self.debut+1))

    def taux(self,pas):
        k=max(1,pas-self.debut)
        if self.plan=="fixe":
            return self.base
        if k<=self.chauffe:
            return self.plafond*k/self.chauffe
        x=min(1,(k-max(1,self.chauffe))/max(1,self.duree-max(1,self.chauffe)))
        return self.plafond*max(self.fin,self.facteur*(self.fin+(1-self.fin)*(.5+.5*math.cos(math.pi*x))))

    def observer(self,pas,perte,temoin):
        if self.plan!="plateau" or pas<=self.debut+self.chauffe or not math.isfinite(perte):
            return
        if self.temoin!=temoin:
            self.meilleur=None
            self.temoin=temoin
        if self.meilleur is None or perte<self.meilleur*.999:
            self.meilleur,self.stagnation=perte,0
        else:
            self.stagnation+=1
            if self.stagnation>=self.patience and self.taux(pas)>self.plafond*self.fin:
                self.facteur*=self.reduction
                self.baisses+=1
                self.stagnation=0
                self.meilleur=perte

    def bilan(self,pas):
        self.dernier=self.taux(pas)
        return dict(plan=self.plan,commun=self.dernier,lion=self.dernier*self.lion,
                    routeur=self.dernier*self.routeur,chauffe=self.chauffe,
                    stagnation=self.stagnation,baisses=self.baisses,suivant=self.taux(pas+1),
                    validation=self.temoin is not None,patience=self.patience)


def appliquer(opt,routeurs,taux,cal):
    for r in routeurs:
        r.banque.lr=taux*cal.lion
    for g in opt.param_groups:
        g["lr"]=taux*(cal.routeur if g.get("routage") else 1.)


def separer(opt,routeurs):
    # Scinder après chargement et réunir avant sérialisation pour conserver
    # les indices et moments AdamW des anciens checkpoints.
    if not routeurs:
        return
    ids={id(p) for r in routeurs for p in r.routeur.parameters()}
    groupe=opt.param_groups[0]
    params=groupe["params"]
    opt.ordre_initial=params
    groupe["params"]=[p for p in params if id(p) not in ids]
    opt.param_groups.append(dict(groupe,params=[p for p in params if id(p) in ids],routage=True))


def etat(opt):
    if not hasattr(opt,"ordre_initial"):
        return opt.state_dict()
    groupes=opt.param_groups
    try:
        opt.param_groups=[dict(groupes[0],params=opt.ordre_initial)]
        return opt.state_dict()
    finally:
        opt.param_groups=groupes
