'use strict';
// Les options restent absentes des anciennes recettes lorsqu'elles sont désactivées.
const efficacite=(()=>{
  const champ=k=>document.getElementById('eff-'+k);
  const defauts={professeur:'',influence:.2,positions:64,temperature:2,frequence:1,ciblage:'non',gel:1,
    patience:3,gain:.5,machines:1,rang:0,adresse:'127.0.0.1',port:29500};
  let modeles=[];
  const maitre=c=>modeles.find(m=>m.id===c.efficacite?.professeur);
  function catalogue(liste){
    modeles=liste.filter(m=>m.config&&!m.config.vision);
    const el=champ('professeur'),avant=el.value;
    el.replaceChildren(new Option('Aucun professeur',''),...modeles.map(m=>new Option(
      (m.int4?'[INT4] ':'')+(m.alias||m.nom)+' · '+tailleModele(m)+' · pas '+n(m.pas),m.id)));
    if(avant&&!modeles.some(m=>m.id===avant))el.add(new Option('Professeur indisponible',avant));
    el.value=avant;
  }
  function restaurer(o){
    for(const [k,v] of Object.entries(defauts))champ(k).value=k==='gain'&&o?100*(o.gain??.005):o?.[k]??v;
  }
  function lire(c){
    const o={};
    for(const [k,v] of Object.entries(defauts))o[k]=typeof v==='string'?champ(k).value.trim():+champ(k).value;
    o.gain/=100;
    for(const [id,actif] of Object.entries({distill:!!o.professeur,fixe:o.ciblage==='manuel',auto:o.ciblage==='auto',reseau:o.machines>1})){
      const bloc=champ(id);
      bloc.hidden=!actif;
      for(const el of bloc.querySelectorAll('input'))el.disabled=!actif;
    }
    champ('aide-gel').hidden=o.ciblage==='non';
    if(!o.professeur&&o.ciblage==='non'&&o.machines===1)return;
    if(o.ciblage!=='manuel')o.gel=0;
    if(o.machines===1){o.rang=0;o.adresse=defauts.adresse;o.port=defauts.port;}
    c.efficacite=o;
    const prof=maitre(c);
    if(prof&&c.mode==='nouveau'&&!c.reprise_pages)c.vocab=prof.config.vocab;
  }
  function erreur(c){
    const o=c.efficacite;
    if(!o)return '';
    if(c.profondeur!==0||c.vision||c.offload||c.workers.trim()||c.etage_actif!==-1||c.construction_int4||c.parcours_int4||
       !['nouveau','resume'].includes(c.mode)||c.experience||c.recits!=null)
      return 'Ces options exigent le pré-entraînement texte global. Termine la croissance ou le cycle puis reprends tous les étages, sans workers d’étages ni offload.';
    if(o.professeur&&!maitre(c))return 'Resélectionne un professeur disponible dans Budget.';
    if(o.professeur&&maitre(c).config.contexte<c.contexte)return 'Réduis le contexte ou choisis un professeur ayant une fenêtre suffisante.';
    if(o.professeur&&maitre(c).config.vocab!==c.vocab)return 'Choisis un professeur qui partage le vocabulaire du checkpoint.';
    if(o.ciblage!=='non'&&(c.etages<2||o.gel>=c.etages))return 'Le ciblage doit laisser au moins un étage actif. E0 seul doit rester entraînable.';
    if(o.machines>1){
      if(!c.atelier_corpus?.packing||c.batch%o.machines||o.rang>=o.machines)
        return 'Active l’atelier et le remplissage dans Données. Le batch doit être divisible par le nombre de machines et chaque rang doit être inférieur à ce nombre.';
      if(c.collectif||c.liberer||c.adam8bit||c.moteur!=='adamw')
        return 'Répliques · conserve AdamW standard pour les poids communs et désactive la libération anticipée des gradients et les arbitres.';
    }
    return '';
  }
  function lignes(c){
    const o=c.efficacite,a=c.atelier_corpus,r=[];
    if(a?.pedagogie)r.push(['Sélection · '+(a.pedagogie==='domaine'?'par domaine':a.pedagogie==='recit'?'récit':'explication'),a.seuil+' / 100 minimum']);
    if(a?.proches)r.push(['Quasi-doublons','512 signatures récentes']);
    if(!o)return r;
    if(o.professeur)r.push(['Professeur CPU',maitre(c)?.nom||'Indisponible'],['Distillation',n(o.influence*100)+' % · 1 lot sur '+n(o.frequence)]);
    if(o.ciblage!=='non')r.push(['Ciblage',o.ciblage==='auto'?'Plateau · '+n(o.patience)+' contrôles':n(o.gel)+' étage(s) gelé(s)']);
    if(o.machines>1)r.push(['Rang local',o.rang+' sur '+o.machines+' répliques'],['Batch par réplique',n(c.batch/o.machines)]);
    return r;
  }
  function simuler(c,m,params,profils){
    const o=c.efficacite,prof=maitre(c),message=[];
    champ('resume').textContent=o?' · '+[prof&&'professeur',o.ciblage!=='non'&&'ciblage',o.machines>1&&o.machines+' répliques'].filter(Boolean).join(' · '):'';
    champ('prevision').hidden=!o;
    if(!o)return;
    const local=Math.ceil(c.batch/Math.max(1,o.machines));
    if(prof){
      const p=prof.config,poids=prof.params||parametresTexte(p).total;
      const pos=Math.min(local*c.contexte,o.positions);
      const scores=pos*c.vocab*16;
      const ram=4*poids+local*c.contexte*p.width*48+scores;
      m.residentCpu+=ram;
      if(c.device!=='cpu')m.vram+=scores;
      message.push('Professeur · '+n(Math.ceil(c.pas/Math.max(1,o.frequence)))+' passages CPU environ. Provision RAM '+gio(ram)+' en équivalent FP32, indicative pour les pages INT4. Vocabulaire de l’élève · '+n(c.vocab)+'.');
    }
    const gel=o.ciblage==='manuel'?o.gel:0;
    const actifs=params-profils.slice(0,gel).reduce((s,p)=>s+p.poids,0)-(gel?c.width*c.vocab:0);
    if(o.ciblage!=='non')message.push('Entraînables au départ · environ '+n(Math.max(0,actifs))+' paramètres. Les estimations gardent la réserve des optimiseurs et des validations.');
    if(o.machines>1){
      const reserve=4*Math.max(c.vocab*c.width,...profils.map(p=>Math.max(4*c.width*c.width,p.wExpert*(c.stockage==='standard'?1:c.tranche))));
      m.residentCpu+=reserve;
      message.push(n(c.batch)+' séquences → '+o.machines+' répliques × '+n(c.batch/o.machines)+'. Jusqu’à environ '+gio(4*Math.max(0,actifs))+' de gradients FP32 à réduire par pas et par réplique si tous les experts travaillent. '+(c.stockage&&c.stockage!=='standard'?'Le rang 0 redistribue aussi les pages INT4 mises à jour, jusqu’à environ '+gio(136/128*Math.max(0,actifs))+' par pas et par destinataire. ':'')+'Le trafic réel dépend du réseau. Les jauges gardent le lot global pour la validation.');
    }
    message.push(erreur(c)||'Débit à mesurer sur ce réglage. Le filtrage, le professeur et les échanges peuvent ralentir le run.');
    champ('prevision').textContent=message.join(' ');
  }
  function afficher(o){
    const zone=champ('live');
    zone.hidden=!o;
    if(!o)return;
    const valeurs=[];
    if(o.ciblage!=='non')valeurs.push(['Prochaine mise à jour',o.gel?'E'+o.gel+' à E'+(o.etages-1):'Tous les étages'],['Contrôles stables',n(o.stable)]);
    if(o.professeur)valeurs.push(['Lots distillés',n(o.distillations)+' / '+n(o.lots)],['Positions locales',n(o.positions)],['Écart KL × T²',o.kl==null?'—':n(o.kl)],['Temps distillation',temps(o.secondes_prof)]);
    if(o.machines>1)valeurs.push(['Rang / répliques',o.rang+' / '+o.machines],['Tenseurs réduits',gio(o.octets_reduits)],['Pages diffusées',gio(o.octets_diffuses||0)],['Temps réseau',temps(o.secondes_reseau)]);
    htmlSiChange(zone,'<h2>Apprentissage · depuis le démarrage</h2>'+tiles(valeurs)+'<small>Les réductions mesurent la taille locale des tenseurs synchronisés. Une baisse de l’écart avec le professeur ne garantit pas une meilleure validation.</small>');
  }
  return {catalogue,restaurer,lire,erreur,lignes,simuler,afficher};
})();
